# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The state file, version 2 (io/state_file.py; docs/design/restart.md,
section 12).

    Write           D7 of Handoff BG: the name as given, the path returned,
                    and a write that is killed leaves the file there before
    Fingerprint     D8 and `structure`: a State of another mesh, of another
                    field table or with a history array of another shape is
                    refused, by name; one whose model differs in controls,
                    a load curve or a material constant is read; a term with
                    history that the file lacks is an error where a run from
                    the State needs it; a file of version 1 is read
    Provenance      the package, the input's sha256, whether the run failed
    AddedSteps      a State written at the end of a model is continued on
                    the same model with a step added after its own
"""

import json
import pathlib
import re
import tempfile
import unittest
import warnings
from unittest import mock

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, run
from febio_warp.io import read_feb_string, state_file
from febio_warp.io.state_file import read_state, write_state

wp.config.quiet = True

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems" / "inputs"
#: The end state of a continued run against the uninterrupted one, relative
#: to the largest displacement (CPU; the arithmetic is the same).
CLOSE = 1e-9


def text(case):
    return (CASES / f"{case}.feb").read_text()


def system_of(feb_text):
    return build_system(read_feb_string(feb_text), device=DEVICE)


def end_of(feb_text, keep_states=True):
    system = system_of(feb_text)
    results, states = run(system, keep_states=True)
    return system, results, states


def without_step(feb_text, step_id):
    """The input without its step `step_id`."""
    out, count = re.subn(rf'\s*<step id="{step_id}".*?</step>', "", feb_text, flags=re.DOTALL)
    assert count == 1
    return out


def with_a_wire(feb_text):
    """The input with a `linear-beam` element between the first two nodes
    of its first element: those two nodes gain a rotation."""
    a, b = re.search(r'<elem id="\d+">(\d+),(\d+),', feb_text).groups()
    wire = f'<Elements type="line2" name="Wire"><elem id="9001">{a},{b}</elem></Elements>'
    material = (
        '<material id="99" name="wire" type="linear-beam"><density>1</density><E>10</E><G>4</G><A>1</A>'
        "<A1>0.8</A1><A2>0.7</A2><I1>0.05</I1><I2>0.08</I2></material></Material>"
    )
    return (
        feb_text.replace("<NodeSet", wire + "<NodeSet", 1)
        .replace("</Material>", material, 1)
        .replace("</MeshDomains>", '<BeamDomain name="Wire" mat="wire" type="linear-beam"/></MeshDomains>')
    )


def folder(test):
    tmp = tempfile.TemporaryDirectory()
    test.addCleanup(tmp.cleanup)
    return pathlib.Path(tmp.name)


class Write(unittest.TestCase):
    """D7: `write_state` wrote in place and through np.savez, which adds
    ".npz" to a name without it."""

    @classmethod
    def setUpClass(cls):
        cls.system, _, cls.states = end_of(text("bk_two_step_fix"))

    def test_the_name_is_used_as_given(self):
        where = folder(self)
        self.assertEqual(write_state(where / "run.state", self.states[2]), where / "run.state")
        self.assertTrue((where / "run.state").is_file())
        self.assertFalse((where / "run.state.npz").exists())
        # ".npz" only where the name has no suffix.
        self.assertEqual(write_state(where / "run", self.states[2]), where / "run.npz")

    def test_a_killed_write_leaves_the_file_before(self):
        where = folder(self)
        path = where / "state.npz"
        write_state(path, self.states[2])
        real = np.savez

        def killed(target, **arrays):
            # Part of an archive, then the process is stopped.
            if hasattr(target, "write"):
                target.write(b"PK\x03\x04 a part of an archive")
            else:
                pathlib.Path(target).write_bytes(b"PK\x03\x04 a part of an archive")
            raise KeyboardInterrupt

        with mock.patch.object(state_file.np, "savez", killed), self.assertRaises(KeyboardInterrupt):
            write_state(path, self.states[5])
        self.assertIs(np.savez, real)
        again = read_state(path, system_of(text("bk_two_step_fix")))
        self.assertEqual(again.time, self.states[2].time)
        np.testing.assert_array_equal(again.u.numpy(), self.states[2].u.numpy())
        # And no temporary file is left beside it.
        self.assertEqual(sorted(p.name for p in where.iterdir()), ["state.npz"])


#: Sticky contact holds history: the anchors, one row per integration point
#: of the primary surface.
STICKY = "st_block_on_slab"


def last_state(feb_text, where, fingerprint=True):
    """The last State of a run, written to a file, and the State. Without
    `fingerprint` the file has no structure (a version 1 file's checks)."""
    system, _, states = end_of(feb_text)
    path = where / "state.npz"
    if fingerprint:
        return write_state(path, states[-1], system), states[-1]
    write_state(path, states[-1])
    return path, states[-1]


class History(unittest.TestCase):
    """D8: `read_state` did not check the shapes of a term's history
    arrays, and reset a term with history that the file lacks without a
    word. Files written without a fingerprint, so that these are the term
    checks alone."""

    def test_a_history_array_of_another_shape(self):
        """The sticky primary surface with a facet less: fewer anchors."""
        feb = text(STICKY)
        changed = feb.replace('<quad4 id="4">73,74,77,76</quad4>', "", 1)
        self.assertNotEqual(changed, feb)
        path, _ = last_state(feb, folder(self), fingerprint=False)
        with self.assertRaisesRegex(ValueError, r"the history 'facet' of 'hold' has the shape \[\d+\] in the state"):
            read_state(path, system_of(changed))

    def test_a_term_with_history_the_file_lacks(self):
        """D8: a State written without the sticky interface, read onto the
        model with it: the anchors would start afresh without a word."""
        feb = text(STICKY)
        bare = re.sub(r"\s*<Contact>.*?</Contact>", "", feb, flags=re.DOTALL)
        self.assertNotEqual(bare, feb)
        where = folder(self)
        path, _ = last_state(bare, where, fingerprint=False)
        with self.assertRaisesRegex(ValueError, "'hold' keeps history .* but the state has none of it"):
            read_state(path, system_of(feb))


class Fingerprint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.where = pathlib.Path(tempfile.mkdtemp())
        cls.path, cls.state = last_state(text(STICKY), cls.where)

    @classmethod
    def tearDownClass(cls):
        import shutil

        shutil.rmtree(cls.where)

    def refused(self, feb_text, pattern):
        with self.assertRaisesRegex(ValueError, pattern):
            read_state(self.path, system_of(feb_text))

    def accepted(self, feb_text):
        """Read, and continued to the end of the changed model."""
        system = system_of(feb_text)
        state = read_state(self.path, system)
        np.testing.assert_array_equal(state.u.numpy(), self.state.u.numpy())
        return run(system, start=state)

    def test_one_element_more(self):
        """The slab with a ninth element on nodes it has."""
        feb = text(STICKY)
        last = re.findall(r'(<elem id="(\d+)">([\d,]+)</elem>)', feb)
        first_of_block = re.search(r'<Elements type="hex8" name="Block">\s*<elem id="\d+">([\d,]+)</elem>', feb)
        extra = f'<elem id="{int(last[-1][1]) + 1}">{first_of_block.group(1)}</elem>'
        changed = feb.replace(last[-1][0], last[-1][0] + extra, 1)
        self.refused(changed, r"part 'Block' has \d+ elements in the state and \d+ in the model")

    def test_a_variable_more_at_a_node(self):
        """A beam element on two nodes of the block gives them a rotation."""
        self.refused(with_a_wire(text(STICKY)), "the variables at the nodes differ")

    def test_a_history_array_of_another_shape(self):
        """The sticky primary surface with a facet less: fewer anchors."""
        feb = text(STICKY)
        changed = feb.replace('<quad4 id="4">73,74,77,76</quad4>', "", 1)
        self.assertNotEqual(changed, feb)
        self.refused(
            changed, r"the history 'facet' of 'hold' has the shape \[\d+\] in the state and \[\d+\] in the model"
        )

    def test_a_dtol_differs(self):
        self.accepted(text(STICKY).replace("<dtol>", "<dtol>0.5e", 1).replace("0.5e1e-", "0.5e-", 1))

    def test_a_load_curve_differs(self):
        feb = text(STICKY)
        changed = re.sub(
            r"(<load_controller id=\"1\".*?<pt>)([^<]*)(</pt>)", r"\g<1>0,0\g<3>", feb, count=1, flags=re.DOTALL
        )
        self.accepted(changed)

    def test_a_material_constant_differs(self):
        feb = text(STICKY)
        changed = re.sub(r"<E>([^<]*)</E>", lambda m: f"<E>{2 * float(m.group(1))}</E>", feb, count=1)
        self.assertNotEqual(changed, feb)
        self.accepted(changed)

    def test_a_file_of_version_1(self):
        """Read, with one line that it has no fingerprint."""
        where = folder(self)
        path = where / "old.npz"
        with np.load(self.path, allow_pickle=False) as file:
            arrays = {name: file[name] for name in file.files}
        meta = json.loads(str(arrays.pop("meta")))
        meta["version"] = 1
        for key in ("structure", "provenance"):
            meta.pop(key)
        np.savez(path, meta=np.array(json.dumps(meta)), **arrays)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            state = read_state(path, system_of(text(STICKY)))
        said = [str(w.message) for w in caught if "fingerprint" in str(w.message)]
        self.assertEqual(len(said), 1)
        self.assertEqual(state.time, self.state.time)

    def test_a_file_of_another_version_is_refused(self):
        where = folder(self)
        path = where / "new.npz"
        with np.load(self.path, allow_pickle=False) as file:
            arrays = {name: file[name] for name in file.files}
        meta = json.loads(str(arrays.pop("meta")))
        meta["version"] = 3
        np.savez(path, meta=np.array(json.dumps(meta)), **arrays)
        with self.assertRaisesRegex(ValueError, "of version 1 or 2"):
            read_state(path, system_of(text(STICKY)))


class Provenance(unittest.TestCase):
    def test_the_three_facts(self):
        from febio_warp import __version__
        from febio_warp.io.state_file import read_provenance

        system, _, states = end_of(text("bk_two_step_fix"))
        where = folder(self)
        source = CASES / "bk_two_step_fix.feb"
        path = write_state(where / "a.npz", states[-1], system, source=source, failed=True)
        facts = read_provenance(path)
        self.assertEqual(facts["package"], __version__)
        import hashlib

        self.assertEqual(facts["input_sha256"], hashlib.sha256(source.read_bytes()).hexdigest())
        self.assertTrue(facts["failed"])
        self.assertIn("commit", facts)
        self.assertFalse(read_provenance(write_state(where / "b.npz", states[-1], system))["failed"])


def sticky_with_a_relative_step():
    """`st_block_snap_in_step` with the block moved by a condition of step 1
    to -0.03 and on from there by a `relative` condition of step 2 to -0.3:
    the step that declares the sticky interface also brings the relative
    condition. The motion is that of the input."""
    feb = text("st_block_snap_in_step")
    move = re.search(r'\s*<bc name="move_block".*?</bc>', feb, flags=re.DOTALL).group(0)
    feb = feb.replace(move, "", 1)
    step_1 = move.replace('lc="1">1<', 'lc="1">1<')
    on = (
        '<bc name="move_on" node_set="block_bottom" type="prescribed displacement"><dof>z</dof>'
        '<value lc="3">1</value><relative>1</relative></bc>'
    )
    feb = re.sub(
        r'(<step id="1".*?</Control>)',
        lambda m: m.group(1) + f"<Boundary>{step_1}</Boundary>",
        feb,
        count=1,
        flags=re.DOTALL,
    )
    feb = re.sub(
        r'(<step id="2".*?</Control>)',
        lambda m: m.group(1) + f"<Boundary>{on}</Boundary>",
        feb,
        count=1,
        flags=re.DOTALL,
    )
    feb = feb.replace("<pt>2,-0.3</pt>", "<pt>2,-0.03</pt>", 1).replace(
        "</LoadData>",
        '<load_controller id="3" type="loadcurve"><interpolate>LINEAR</interpolate><extend>CONSTANT</extend>'
        "<points><pt>1,0</pt><pt>2,-0.27</pt></points></load_controller></LoadData>",
    )
    return feb


class AddedSteps(unittest.TestCase):
    """A State written at the end of a model, continued on the same model
    with a step added after its own: against the uninterrupted run of the
    longer model."""

    def check(self, longer, last_step_id):
        shorter = without_step(longer, last_step_id)
        system, _, states = end_of(shorter)
        where = folder(self)
        path = write_state(where / "end.npz", states[-1], system)
        full_system, full, kept = end_of(longer)
        fresh = system_of(longer)
        continued, again = run(fresh, keep_states=True, start=read_state(path, fresh))
        scale = max(float(np.abs(s.u.numpy()).max()) for s in kept)
        self.assertAlmostEqual(again[-1].time, kept[-1].time, delta=1e-12)
        np.testing.assert_allclose(again[-1].u.numpy(), kept[-1].u.numpy(), rtol=0, atol=CLOSE * scale)
        # The time steps of the added step, and their iterations.
        added = len(continued.iterations)
        self.assertGreater(added, 0)
        if not DEVICE.startswith("cuda"):
            self.assertEqual(continued.iterations, full.iterations[-added:])
        return continued

    def test_a_third_step(self):
        self.check(text("bk_constraints_in_step"), 3)

    def test_an_added_step_with_sticky_contact_and_a_relative_condition(self):
        longer = sticky_with_a_relative_step()
        continued = self.check(longer, 2)
        # The interface attached in the added step.
        self.assertTrue(continued.states)

    def test_an_added_step_with_a_new_variable_is_refused(self):
        """The longer model with a variable at a node the State does not
        have (a beam element on two of the block's nodes)."""
        feb = text("bk_constraints_in_step")
        system, _, states = end_of(without_step(feb, 3))
        path = write_state(folder(self) / "end.npz", states[-1], system)
        with self.assertRaisesRegex(ValueError, "the variables at the nodes differ"):
            read_state(path, system_of(with_a_wire(feb)))


if __name__ == "__main__":
    unittest.main()
