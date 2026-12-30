# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A settled state (analysis/settle.py; docs/design/stop_at_rest.md): the
check, the search, and the two inputs it writes, run here and by FEBio.

Inputs and FEBio's results: references/settled_state (made by its make.py).
FEBio develop ran them. The block and the fold, which has contact, both end
while the model still moves.
"""

import copy
import importlib.util
import json
import os
import pathlib
import re
import tempfile
import unittest
from unittest import mock

import numpy as np
import warp as wp
from support import DEVICE, all_tier, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device)

from febio_warp.analysis import settle
from febio_warp.analysis.choices import FEBIO_WARP
from febio_warp.analysis.steps import build_system, run
from febio_warp.assembly.system import SolveError
from febio_warp.io import read_feb
from febio_warp.io.feb import read_feb_string
from febio_warp.sensitivity.adjoint import parameter_gradient
from febio_warp.sensitivity.over_steps import run_gradient

wp.config.quiet = True

CLOSURE = pathlib.Path(os.environ.get("FEBIO_MODEL_REPOSITORY", "/nonexistent"), "project_134", "P2Prolapse_Mitral.feb")
HAVE_CUDSS = importlib.util.find_spec("nvmath") is not None and importlib.util.find_spec("cupy") is not None
CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "settled_state"


def final(path, **choices):
    """The system of an input, and the States and Results of its run."""
    system = build_system(read_feb(path), device=DEVICE, **choices)
    results, states = run(system, keep_states=True)
    return system, states, results


def text_of(path):
    """The bytes of a text file with LF line endings: Git may check out the stored file with CRLF."""
    return path.read_bytes().replace(b"\r\n", b"\n")


def far(system, a, b):
    """The largest distance of a node between two States."""
    rows = system.fields.entries_of("displacement", np.arange(len(system.model.mesh.nodes)))
    return float(np.linalg.norm((a.u.numpy() - b.u.numpy())[rows[rows >= 0]], axis=1).max())


def equilibrium_of_the_block():
    """The displacement of the corner node (1, 1, 1) at rest: a neo-Hookean
    cube (E 1, v 0.3) with a Cauchy stress of 0.05 along z and none across,
    sigma_i = (mu (l_i^2 - 1) + lam ln J) / J, by bisection on J."""
    mu, lam, pull = 0.5 / 1.3, 0.3 / (1.3 * 0.4), 0.05
    across = lambda J: 1.0 - lam * np.log(J) / mu  # the square of the stretch
    along = lambda J: 1.0 + (pull * J - lam * np.log(J)) / mu
    low, high = 1.0, 1.1
    for _ in range(80):
        J = 0.5 * (low + high)
        low, high = (J, high) if across(J) * np.sqrt(along(J)) > J else (low, J)
    return np.array([np.sqrt(across(J)), np.sqrt(across(J)), np.sqrt(along(J))]) - 1.0


class Check(unittest.TestCase):
    def test_the_distance_against_the_closed_form(self):
        system, states, results = final(CASES / "block.feb")
        root = equilibrium_of_the_block()
        corner = lambda state: state.u.numpy()[system.fields.entries_of("displacement", [7])[0]]
        # Measured: 2e-4 off at the end of the run, 3 % at the first time step.
        for k, tolerance in ((1, 0.05), (20, 1e-3), (-1, 1e-3)):
            true = np.linalg.norm(corner(states[k]) - root)
            found = settle.settled(system, states[k])
            self.assertLess(abs(found.distance - true), tolerance * true, msg=str(found))
            self.assertEqual(found.node, 8)
            self.assertIsNone(found.movement)
        self.assertIn("not known", str(found))
        # The system is left as it was: the same run again.
        again = run(system)
        np.testing.assert_allclose(again.states[-1].displacement, results.states[-1].displacement, atol=1e-12)

    def test_a_movement_that_is_not_known_does_not_settle(self):
        # States with one missing before the end, as those kept at must
        # points: the check cannot say that the model did not pass at speed.
        system, states, _ = final(CASES / "block.feb")
        known = settle.settled(system, states[-1], states=states)
        self.assertGreater(known.movement, 0.0)
        self.assertTrue(known.within(1.0))
        for given in (None, [], states[-1:], states[:-2] + states[-1:], states[-3:]):
            found = settle.settled(system, states[-1], states=given)
            self.assertIsNone(found.movement)
            self.assertFalse(found.within(1.0))
        # A time step longer than the interval: the State before it is used.
        with mock.patch.object(settle, "INTERVAL", 1e-9):
            found = settle.settled(system, states[-1], states=states)
        self.assertAlmostEqual(found.movement, far(system, states[-1], states[-2]), places=15)

    def test_a_static_stiffness_that_cannot_be_solved_with(self):
        system, states, _ = final(CASES / "block.feb")
        integration = system.time_integration
        with mock.patch.object(settle, "solve", side_effect=SolveError("singular")):
            found = settle.settled(system, states[-1])
        self.assertTrue(found.singular)
        self.assertFalse(found.within(1e9))
        self.assertIn("singular", str(found))
        self.assertIs(system.time_integration, integration)


class Search(unittest.TestCase):
    def write(self, text, **options):
        with tempfile.TemporaryDirectory() as folder:
            source = pathlib.Path(folder) / "in.feb"
            source.write_text(text)
            return settle.write(source, pathlib.Path(folder) / "out.feb", device=DEVICE, **options)

    def test_a_swing_through_the_equilibrium_is_not_settled(self):
        # At time 7.4 the block passes its equilibrium at 1.4e-4 of its
        # displacement, moving; a while later it is farther away again.
        tol = 2e-4
        written = self.write((CASES / "block.feb").read_text(), settle_tol=tol)
        near = [c for c in written.checks if c.relative <= tol]
        self.assertAlmostEqual(near[0].time, 7.4, places=9)
        self.assertGreater(near[0].movement, 1.5 * tol * near[0].displacement)
        self.assertFalse(near[0].within(tol))
        self.assertGreater(max(c.relative for c in written.checks if c.time > near[0].time), tol)
        self.assertAlmostEqual(written.time, 8.9, places=9)
        self.assertTrue(written.checks[-1].within(tol))
        self.assertAlmostEqual(written.checks[-1].time, written.time, places=9)

    def test_the_end_judged_is_that_of_the_written_input(self):
        # With a time stepper the end time clips the last time step, so a run
        # that ends there is not the one that went on. The search used to
        # clip it at each interval: no convergence at time 7.4 for the first,
        # and an end at 1.8e-4 reported as 9.9e-5 for the second.
        for longest in (0.15, 0.5):
            stepper = (
                '<time_stepper type="default"><max_retries>5</max_retries><opt_iter>30</opt_iter>'
                f"<dtmin>1e-3</dtmin><dtmax>{longest}</dtmax></time_stepper>"
            )
            text = (CASES / "block.feb").read_text().replace("<solver type", stepper + "<solver type")
            with self.subTest(longest=longest), tempfile.TemporaryDirectory() as folder:
                source, out = pathlib.Path(folder) / "in.feb", pathlib.Path(folder) / "out.feb"
                source.write_text(text)
                written = settle.write(source, out, device=DEVICE)
                system, states, _ = final(out)
                check = settle.settled(system, states[-1], states=states)
                self.assertTrue(check.within(), msg=str(check))
                self.assertAlmostEqual(check.time, written.time, places=9)
                np.testing.assert_allclose(
                    [written.check.distance, written.check.movement],
                    [check.distance, check.movement],
                    atol=1e-3 * settle.SETTLE_TOL * check.displacement,
                )

    def test_a_proposal_that_fails_its_own_run_is_not_written(self):
        text, runs, real = (CASES / "block.feb").read_text(), [], settle._settled

        def judged(system, state, solver, states, time_steps):
            found = real(system, state, solver, states, time_steps)
            whole = system.model.steps[-1].control.get("time_steps") == time_steps
            if whole:
                runs.append(time_steps)
                if len(runs) == 1:
                    found.singular = True
            return found

        with mock.patch.object(settle, "_settled", side_effect=judged):
            written = self.write(text)
        self.assertEqual(runs, [95, 101])  # two intervals on, not one
        self.assertEqual(written.time_steps, 101)

    def test_a_static_step_from_far_away(self):
        # A truss still on its way: the static step converges from the first
        # intervals, to roots 1.4e5 away or to one the motion only passes.
        z = lambda system, state: float(state.u.numpy()[system.fields.entries_of("displacement", [2])[0], 2])
        text = (CASES / "truss.feb").read_text()
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "out.feb"
            path.write_bytes(settle._edited(text.encode(), "static", 40))
            system, states, _ = final(path)
            self.assertGreater(abs(z(system, states[-1])), 1e4)
            written = settle.write(CASES / "truss.feb", path, settle="static", device=DEVICE)
            self.assertEqual(text_of(path), text_of(CASES / "truss_static.feb"))
            system, states, _ = final(path)
            end = z(system, states[-1])
            self.assertAlmostEqual(written.jump, abs(end - z(system, states[-2])), places=8)
            self.assertLess(written.jump, settle.MAX_JUMP * abs(z(system, states[-2])))
            reference = json.loads((CASES / "truss_static.json").read_text())
            record = next(r for r in reference["records"] if r["data"] == ["ux", "uy", "uz"])
            self.assertAlmostEqual(end, record["values"][-1][-1][-1], places=8)
            # Where the motion goes, with a longer run.
            path.write_bytes(settle._edited(text.encode(), "dynamic", 600))
            system, states, _ = final(path)
            self.assertAlmostEqual(end, z(system, states[-1]), places=3)
        # Two equilibria: -0.60, which the motion passes, and -2.14, where it
        # ends. Within `max_factor` it does not come near enough to either.
        text = (
            text.replace(">-0.2<", ">-0.05<")
            .replace("<C>0.3<", "<C>0.05<")
            .replace("<time_steps>38<", "<time_steps>20<")
        )
        with self.assertRaisesRegex(settle.NotSettled, "no static step"):
            self.write(text, settle="static")

    def test_a_static_root_that_is_unstable(self):
        # The truss with a rise of 3 at 0.97 of the load that snaps it, 1.4929
        # by its closed form. The motion slows down near the top of its path,
        # where Newton finds the unstable equilibrium, and ends at -6.504.
        text = (CASES / "truss.feb").read_text()
        for old, new in ((">0,0,1<", ">0,0,3<"), (">-0.2<", ">-1.4481<"), ("<C>0.3<", "<C>2<"), ("s>38<", "s>20<")):
            self.assertEqual(text.count(old), 1)
            text = text.replace(old, new)

        def end(judge):
            with tempfile.TemporaryDirectory() as folder, mock.patch.object(settle, "unstable_directions", judge):
                source, out = pathlib.Path(folder) / "in.feb", pathlib.Path(folder) / "out.feb"
                source.write_text(text)
                written = settle.write(source, out, settle="static", device=DEVICE)
                system, states, _ = final(out)
            z = states[-1].u.numpy()[system.fields.entries_of("displacement", [2])[0], 2]
            return float(z), written, system, states

        counted = settle.unstable_directions
        z, written, system, states = end(lambda *_: (None, "not looked at"))
        self.assertAlmostEqual(z, -1.5668, places=3)
        self.assertIsNone(written.unstable)  # taken, and said
        self.assertEqual(written.unstable_why, "not looked at")
        self.assertEqual(counted(system, states[-1]), (1, ""))
        # The system is left as it was at the State.
        self.assertLess(settle.settled(system, states[-1]).relative, 1e-9)
        z, written, system, states = end(counted)
        self.assertAlmostEqual(z, -6.5040, places=3)
        self.assertEqual((written.unstable, written.unstable_why), (0, ""))

    def test_a_part_that_comes_to_rest_where_it_started(self):
        # The block with its load taken off at once: there is no displacement
        # to take a share of, and the error names the length to give.
        text = (CASES / "block.feb").read_text().replace("<pt>20,1</pt>", "<pt>1,0</pt>")
        for kind, key in (("dynamic", "settle_length"), ("static", "jump_length")):
            with self.subTest(kind=kind):
                with self.assertRaisesRegex(settle.NotSettled, f"give {key}"):
                    self.write(text, settle=kind, max_factor=1.5)
                written = self.write(text, settle=kind, settle_length=1e-4, jump_length=1e-2)
                self.assertTrue(written.check.within(length=1e-4))

    def test_each_part_against_its_own_size(self):
        # A part that moves a thousandth of another, and nodes that are carried.
        part = lambda name, size, distance: settle.PartMoves(name, distance, size, 0.0)
        check = lambda *parts: settle.SettledCheck(1.0, 1e-3, 1.0, 1, movement=0.0, parts=list(parts), nothing=1e-12)
        self.assertTrue(check(part("a", 1.0, 5e-5), part("b", 1e-3, 5e-8)).within(1e-4))
        self.assertFalse(check(part("a", 1.0, 5e-5), part("b", 1e-3, 5e-7)).within(1e-4))
        self.assertTrue(check(part("a", 1.0, 5e-5), part("b", 0.0, 1e-13)).within(1e-4))  # round-off
        self.assertFalse(check(part("b", 0.0, 1e-9)).within(1e-4))
        self.assertTrue(check(part("b", 0.0, 1e-9)).within(1e-4, length=1e-8))
        self.assertIn("'b'", str(check(part("a", 1.0, 5e-5), part("b", 1e-3, 5e-7))))
        system = build_system(read_feb(CASES / "fold.feb"), device=DEVICE)
        parts = settle._Parts(system)
        self.assertEqual([name for name, _ in parts.parts], [b.name for b in system.model.mesh.blocks])
        free = np.asarray(system.fields.free)
        for _, entries in parts.parts:
            self.assertTrue((free[entries] != 0.0).any(axis=1).all())

    def test_an_undamped_model_never_settles(self):
        text = re.sub(r'<body_load elem_set="Part1".*?</body_load>', "", (CASES / "block.feb").read_text(), flags=re.S)
        with self.assertRaises(settle.NotSettled) as caught:
            self.write(text, max_factor=2.0)
        self.assertAlmostEqual(caught.exception.state.time, 9.8, places=6)  # 98 of 100 steps
        self.assertGreater(len(caught.exception.checks), 10)


class WrittenInput(unittest.TestCase):
    """What is written is what FEBio ran, and changes only what the note says."""

    def compare(self, case):
        for kind in ("dynamic", "static"):
            with self.subTest(case=case, kind=kind), tempfile.TemporaryDirectory() as folder:
                out = pathlib.Path(folder) / "out.feb"
                settle.write(CASES / f"{case}.feb", out, settle=kind, max_factor=8.0, device=DEVICE)
                self.assertEqual(text_of(out), text_of(CASES / f"{case}_{kind}.feb"))

    def test_the_block(self):
        self.compare("block")

    def test_the_block_with_a_load_of_its_step(self):
        self.compare("block_in_step")

    @comprehensive_tier("the search on 54 shells with chords and contact, both inputs: about 20 s; the block is quick")
    def test_the_fold(self):
        self.compare("fold")

    def test_only_these_elements_change(self):
        for case in ("block", "block_in_step", "fold"):
            with self.subTest(case=case):
                source, dynamic = ((CASES / f"{case}{k}.feb").read_text().splitlines() for k in ("", "_dynamic"))
                changed = [b for a, b in zip(source, dynamic, strict=True) if a != b]
                self.assertEqual(len(changed), 1)
                self.assertIn("<time_steps>", changed[0])

                a, b = (read_feb(CASES / f"{case}{k}.feb") for k in ("", "_static"))
                np.testing.assert_array_equal(a.mesh.nodes, b.mesh.nodes)
                same = lambda x, y: len(x) == len(y) and all(p.equals(q) for p, q in zip(x, y))
                self.assertTrue(same(a.boundary, b.boundary) and same(a.contact, b.contact))
                self.assertTrue(same([d.params for d in a.domains], [d.params for d in b.domains]))
                self.assertTrue(a.output.equals(b.output))
                self.assertEqual(len(b.steps), len(a.steps) + 1)
                first, static = b.steps[-2], b.steps[-1]
                expected = copy.deepcopy(a.steps[-1].control)
                expected.set("time_steps", first.control.get("time_steps"))
                self.assertTrue(first.control.equals(expected))
                # The loads act in the dynamic step as before.
                by_name = lambda records: sorted(records, key=lambda r: (r.type, r.name or ""))
                self.assertTrue(same(by_name([*a.loads, *a.steps[-1].loads]), by_name([*b.loads, *first.loads])))
                # And in the static one, all but the damping, unsymmetrized.
                self.assertEqual({r.type for r in static.loads}, {"pressure"})
                self.assertEqual({r.get("symmetric_stiffness") for r in static.loads}, {0})
                self.assertNotIn("mass damping", [r.type for r in b.loads])
                self.assertEqual(static.control.get("analysis"), "STATIC")
                self.assertIsNone(static.control.child("time_stepper"))
                self.assertEqual(static.control.child("solver").get("symmetric_stiffness"), "non-symmetric")

    def test_a_damping_load_in_two_dynamic_steps(self):
        # Declared in each, under a name of its own: C is a parameter.
        text = (CASES / "block_in_step.feb").read_text()
        step = re.search(r'\t\t<step id="1".*?</step>\n', text, re.S).group(0)
        text = text.replace(step, step + step.replace('id="1"', 'id="2"').replace("pull_step", "pull_again"))
        for name, expected in (("", ["mass damping 1.C", "mass damping 2.C"]), ("m", ["m.C", "m #2.C"])):
            with self.subTest(name=name):
                named = text.replace("<body_load ", f'<body_load name="{name}" ') if name else text
                model = read_feb_string(settle._edited(named.encode(), "static", 7))
                self.assertEqual([s.id for s in model.steps], [1, 2, 3])
                self.assertEqual([s.control.get("time_steps") for s in model.steps], [50, 7, 1])
                system = build_system(model, device=DEVICE)
                self.assertEqual([k for k in system.parameters() if k.endswith(".C")], expected)
                self.assertEqual([load.steps for load in system.all_damping_loads], [(0,), (1,)])

    def test_xml_in_other_forms(self):
        # An empty element, a ">" in an attribute, single quotes, a comment
        # that looks like an element; every other byte is kept.
        source = b"<a b='x>y'><!-- <c>1</c> --><c>1</c><d/></a>"
        self.assertEqual(settle._with_child(source, "c", "2"), b"<a b='x>y'><!-- <c>1</c> --><c>2</c><d/></a>")
        self.assertEqual(settle._with_child(b'<d e=">"/>', "c", "2"), b'<d e=">"><c>2</c></d>')
        self.assertEqual(settle._named(b"<d e='&lt;'/>", "n"), b'<d e="&lt;" name="n"/>')


class AgainstFebio(unittest.TestCase):
    """The written inputs run by FEBio and by this code, from the start."""

    def compare(self, case, tolerance):
        ends = {}
        for kind in ("dynamic", "static"):
            with self.subTest(case=case, kind=kind):
                path = CASES / f"{case}_{kind}.feb"
                reference = json.loads(path.with_suffix(".json").read_text())
                system, states, results = final(path)
                record = next(r for r in reference["records"] if r["data"] == ["ux", "uy", "uz"])
                self.assertAlmostEqual(states[-1].time, record["times"][-1], places=9)
                mine = results.states[-1].displacement
                np.testing.assert_allclose(
                    mine[system.model.mesh.node_index(record["items"])],
                    np.array(record["values"][-1]),
                    atol=tolerance * np.abs(mine).max(),
                    rtol=0.0,
                )
                ends[kind] = system, states
        system, dynamic = ends["dynamic"]
        _, static = ends["static"]
        # (c) is the static solution, and (b) as far from it as the check says.
        self.assertLess(settle.settled(ends["static"][0], static[-1]).relative, 1e-9)
        check = settle.settled(system, dynamic[-1], states=dynamic)
        self.assertTrue(check.within(), msg=str(check))
        self.assertLess(abs(far(system, dynamic[-1], static[-1]) - check.distance), 0.05 * check.distance)
        return static[-1]

    def test_the_block(self):
        # Measured: 4e-13 for the static end, 1e-12 for the dynamic one.
        end = self.compare("block", 1e-8)
        np.testing.assert_allclose(end.u.numpy()[-1], equilibrium_of_the_block(), atol=1e-9)

    def test_a_load_repeated_in_the_static_step(self):
        self.compare("block_in_step", 1e-8)

    @comprehensive_tier(
        "54 shells with chords and contact against FEBio, 313 time steps: about 15 s; the block is quick"
    )
    def test_the_fold(self):
        self.compare("fold", 1e-8)  # measured 3e-13


class Gradient(unittest.TestCase):
    def differences(self, system, key, index, output, step=1e-3):
        array = system.parameters()[key]
        base = array.numpy().copy()
        values = []
        for sign in (1.0, -1.0):
            trial = base.copy()
            trial.flat[index] *= 1.0 + sign * step
            array.assign(trial)
            values.append(output(run(system, keep_states=True)[1][-1]))
        array.assign(base)
        return (values[0] - values[1]) / (2.0 * step * base.flat[index])

    def compare(self, system, states, keys, node):
        """At the static end: one adjoint solve, the sweep over the run and
        differences of whole runs of the written input."""
        end = states[-1]
        self.assertIsNotNone(end.v_material)  # the velocity the dynamic step left
        row = system.fields.entries_of("displacement", system.model.mesh.node_index([node]))[0]
        dJ = np.zeros_like(end.u.numpy())
        dJ[row] = end.u.numpy()[row] / np.linalg.norm(end.u.numpy()[row])
        gradient, _ = parameter_gradient(system, end, dJ)
        sweep = run_gradient(system, states, {-1: dJ})
        for key in gradient:
            np.testing.assert_allclose(sweep[key], gradient[key], rtol=1e-8, atol=1e-12, err_msg=key)
        for key, index in keys:
            difference = self.differences(system, key, index, lambda s: float((s.u.numpy() * dJ).sum()))
            self.assertLess(
                abs(gradient[key].flat[index] - difference), 1e-5 * abs(difference) + 1e-11, msg=f"{key} {index}"
            )
        return gradient

    def test_the_block(self):
        system, states, _ = final(CASES / "block_static.feb")
        gradient = self.compare(system, states, [("Part1.material", 0), ("pull #2.pressure", 0)], 8)
        # The pressure of the dynamic step moves no root, nor does the damping.
        self.assertEqual(float(gradient["pull.pressure"][0]), 0.0)
        self.assertEqual(float(gradient["mass damping.C"][0]), 0.0)

    @comprehensive_tier(
        "a shell fold with a slack chord: 7 runs of 64 time steps, about 27 s on the CPU; the block is quick"
    )
    def test_a_fold_with_a_slack_chord(self):
        system, states, results = final(
            CASES / "fold_static.feb", trusses="smooth", truss_smoothing_strain=1e-3, contact="smooth"
        )
        keys = [("Leaflet.material", 1), ("Chords.rest_length", 0), ("FlapChord.rest_length", 0)]
        gradient = self.compare(system, states, keys, 29)
        self.assertEqual(float(gradient["FlapChord.rest_length"][0]), 0.0)  # slack
        self.assertLess(float(gradient["Chords.rest_length"][0]), -0.1)


@unittest.skipUnless(DEVICE.startswith("cuda") and HAVE_CUDSS, "needs a CUDA device and cuDSS")
@unittest.skipUnless(CLOSURE.is_file(), "FEBIO_MODEL_REPOSITORY with project_134 is not here")
class MitralClosure(unittest.TestCase):
    """The open closure of model repository project 134, with the preset of
    this package (smooth contact). FEBio is not run on it. The gradient is of
    the mean displacement of the leaflet nodes of chord set A1."""

    @all_tier("the project 134 closure: two searches, four runs, a sweep over 400 time steps; 20 min on a shared GPU")
    def test_both_settled_states_and_their_gradients(self):
        options = {"linear_solver": "cudss", "factor_dtype": "float64"}
        body = re.search(r'<DiscreteSet name="A1">(.*?)</DiscreteSet>', CLOSURE.read_text(), re.S).group(1)
        leaflet = sorted({int(b) for b in re.findall(r"<delem>\d+,(\d+)</delem>", body)})
        ends, gradients = {}, {}
        for kind in ("static", "dynamic"):
            with tempfile.TemporaryDirectory() as folder:
                path = pathlib.Path(folder) / "closure.feb"
                written = settle.write(CLOSURE, path, settle=kind, device=DEVICE, choices=FEBIO_WARP, **options)
                system = build_system(read_feb(path), device=DEVICE, **FEBIO_WARP)
            print(kind, written.original_time_steps, written.time_steps, *written.checks, sep="\n  ", flush=True)
            self.assertFalse(written.checks[0].within())
            _, states = run(system, keep_states=True, **options)
            end = ends[kind] = states[-1]
            check = settle.settled(system, end, "cudss", states)
            if kind == "static":
                self.assertLess(check.relative, 1e-7)  # measured 1.3e-9
                rows = system.fields.entries_of("displacement", system.model.mesh.node_index(leaflet))
                rows = rows[rows >= 0]
                mean = end.u.numpy()[rows].mean(axis=0)
                dJ = np.zeros_like(end.u.numpy())
                dJ[rows] = mean / np.linalg.norm(mean) / len(rows)
                gradients[kind], _ = parameter_gradient(system, end, dJ, "cudss")
                # c1 of the leaflet, against runs of the written input: measured 8e-5.
                array = system.parameters()["Part3.material"]
                base = array.numpy().copy()
                values = []
                for sign in (1.0, -1.0):
                    trial = base.copy()
                    trial.flat[1] *= 1.0 + 1e-3 * sign
                    array.assign(trial)
                    last = []
                    run(system, on_state=lambda s, last=last: last.__setitem__(slice(None), [s]), **options)
                    values.append(float((last[0].u.numpy() * dJ).sum()))
                array.assign(base)
                difference = (values[0] - values[1]) / (2e-3 * base.flat[1])
                self.assertLess(abs(gradients[kind]["Part3.material"].flat[1] / difference - 1.0), 1e-3)
            else:
                self.assertTrue(check.within(), msg=str(check))
                apart = far(system, end, ends["static"])
                print("  apart", apart, check, flush=True)
                self.assertLess(abs(apart - check.distance), 0.05 * check.distance)
                gradients[kind] = run_gradient(system, states, {-1: dJ}, "cudss")
        # The two gradients agree as far as the States do and the tolerances
        # of the input (dtol 1e-3, etol 1e-2) let the sweep: each entry to 1.5 %
        # of its own size (c1 0.16 %).
        for key, tolerance in (("Part3.material", 0.02), ("A1.rest_length", 0.02)):
            a, b = gradients["static"][key].ravel(), gradients["dynamic"][key].ravel()
            print("  ", key, a, b, flush=True)
            np.testing.assert_allclose(b, a, rtol=tolerance, atol=1e-9 * np.abs(a).max(), err_msg=key)


class Refused(unittest.TestCase):
    """Before any run, with the reason."""

    def refused(self, text, error, reason, kind="static"):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(settle, "run") as never:
            source = pathlib.Path(folder) / "in.feb"
            source.write_text(text)
            with self.assertRaisesRegex(error, reason):
                settle.write(source, pathlib.Path(folder) / "out.feb", settle=kind, device=DEVICE)
            never.assert_not_called()
            self.assertFalse((pathlib.Path(folder) / "out.feb").exists())

    def test_a_load_that_changes_after_the_end_time(self):
        text = (CASES / "block.feb").read_text()
        for kind in ("dynamic", "static"):
            self.refused(text.replace("<pt>20,1</pt>", "<pt>20,2</pt>"), ValueError, "load controller 1", kind)

    def test_which_controllers_change(self):
        text = (CASES / "block.feb").read_text()

        def changes(points, extend="CONSTANT", interpolate="LINEAR"):
            new = text.replace("<extend>CONSTANT", f"<extend>{extend}").replace("LINEAR", interpolate)
            new = re.sub(r"<points>.*?</points>", f"<points>{points}</points>", new, flags=re.S)
            (controller,) = read_feb_string(new).load_controllers
            return settle._changes_after(controller, 5.0, 25.0)

        ramp = "<pt>0,0</pt><pt>5,1</pt>"
        self.assertFalse(changes(ramp))
        self.assertFalse(changes(ramp, interpolate="SMOOTH"))
        self.assertFalse(changes(ramp + "<pt>9,1</pt>", "EXTRAPOLATE"))
        self.assertTrue(changes(ramp, "EXTRAPOLATE"))
        self.assertTrue(changes(ramp, "REPEAT"))
        self.assertTrue(changes("<pt>0,0</pt><pt>5.1,1</pt>"))
        self.assertTrue(changes(ramp + "<pt>100,1</pt><pt>101,0</pt>"))
        self.assertFalse(changes("<pt>0,1</pt><pt>1,1</pt>", "REPEAT"))

    def test_a_free_rigid_body(self):
        text = (CASES.parent / "small_problems" / "inputs" / "rb_spin.feb").read_text()
        for kind in ("dynamic", "static"):
            self.refused(text, NotImplementedError, "dependent entries", kind)

    def test_a_static_last_step(self):
        self.refused((CASES / "block_static.feb").read_text(), ValueError, "is static", "dynamic")

    def test_what_a_static_step_cannot_hold(self):
        fold = (CASES / "fold.feb").read_text()
        contact = re.search(r"<Contact>.*?</Contact>", fold, re.S).group(0)
        in_step = (CASES / "block_in_step.feb").read_text()
        block = (CASES / "block.feb").read_text()
        end = "</Loads>\n\t\t</step>"
        self.assertEqual(in_step.count(end), 1)
        declare = lambda xml: in_step.replace(end, f"</Loads>\n{xml}\n\t\t</step>")
        held = (
            '<Boundary><bc name="hold" node_set="z0" type="prescribed displacement"><dof>z</dof><value lc="1">0</value>'
            "<relative>1</relative></bc></Boundary>"
        )
        history = re.sub(
            r'<material id="1".*?</material>',
            '<material id="1" name="m" type="viscoelastic"><density>1</density><g1>0.5</g1><t1>1</t1>'
            '<elastic type="neo-Hookean"><density>1</density><E>1</E><v>0.3</v></elastic></material>',
            block,
            flags=re.S,
        )
        self.refused(declare(held), NotImplementedError, "relative condition 'hold'")
        self.refused(history, NotImplementedError, "material with history")
        self.assertIn("surface_pair", contact)
        sticky = read_feb_string(fold)
        sticky.contact[0].attrs["type"] = "sticky"
        system = mock.Mock(model=sticky, all_terms=[])
        with self.assertRaisesRegex(NotImplementedError, "sticky or has friction"):
            settle._check_static(system)
        sticky.contact[0].attrs["type"] = "contact potential"
        settle._check_static(system)
        sticky.steps[0].contact, sticky.contact = sticky.contact, []
        with self.assertRaisesRegex(NotImplementedError, "last step declares contact self"):
            settle._check_static(system)


if __name__ == "__main__":
    unittest.main()
