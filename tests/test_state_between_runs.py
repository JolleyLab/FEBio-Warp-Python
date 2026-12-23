# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""What a system and a State carry from one solve to the next, for every term
with history and every field (docs/design/restart.md, sections 3 and 4).

`SecondRun`: a second run of one system equals the first, for the static
inputs of the restart and retry tests (tests/test_retry_path.py, `TERMS`) and
one with rigid outputs. The runs that start dynamic are in
tests/test_second_run_dynamic.py. On the CPU alone: on a GPU round-off changes
the iterations of a second run in one process (section 13).

`Fields`: every field that a State of a static step has, `equilibrate` with
nothing changed and a State file return. A new field fails until an input here
sets it, or `LEFT_OUT` says why it is not kept.
"""

import dataclasses
import functools
import pathlib
import tempfile
import unittest

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)
from test_retry_path import CASES, TERMS, from_file, with_time_stepper

from febio_warp.analysis.restart import equilibrate
from febio_warp.analysis.steps import build_system, run
from febio_warp.assembly.system import RestartRecord, State
from febio_warp.io import read_feb_string
from febio_warp.io.state_file import read_state, write_state

wp.config.quiet = True

#: Of the largest value of each array over the run.
SAME = 1e-9
#: An array can be round-off itself: a multiplier of 3e-14 of a revolute joint.
ROUND_OFF = 1e-12

DYNAMIC_ONLY = "of a dynamic step only: `equilibrate` takes such a State to rest, and a file holds what a run reads"
#: The fields no input of `Fields` has to bring back, and why.
LEFT_OUT = {
    "a_mass": DYNAMIC_ONLY,
    "rotation_increment": DYNAMIC_ONLY,
    "alpha_f": DYNAMIC_ONLY,
    "u_alpha": DYNAMIC_ONLY,
    "v_alpha": DYNAMIC_ONLY,
    "u_previous": DYNAMIC_ONLY,
    "energy_reference": DYNAMIC_ONLY,
    "history": "`equilibrate` refuses a material with history; a file has it in the record of the term",
    "newton_iteration": "of the solve at hand",
    "follows": "of the list a continued run keeps, which neither State is in",
}


def arrays_of(state):
    """{name: array} of the displacements, the terms and the rigid outputs."""
    out = {"u": state.u.numpy().copy()}
    for term, data in state.restart.terms.items():
        values = dict(data)
        if "where" in values:
            # Contact coordinates of a point on no facet: nothing reads them,
            # and a second run has those the first ended with.
            values["where"] = np.where(values["facet"][:, None] < 0, 0.0, values["where"])
        out |= {f"{term} {key}": x for key, x in values.items()}
    return out | {f"rigid output {key}": x for key, x in state.restart.rigid_outputs.items()}


@unittest.skipIf(DEVICE.startswith("cuda"), "round-off changes the iterations of a second run in one process")
@comprehensive_tier("two runs of every input of TERMS")
class SecondRun(unittest.TestCase):
    def test_equals_the_first(self):
        for name, make in {**TERMS, "rigid outputs": lambda: from_file("ou_rigid_lock")}.items():
            with self.subTest(name):
                system = make()()
                first, second = ([(s.time, arrays_of(s)) for s in run(system, keep_states=True)[1]] for _ in range(2))
                self.assertEqual([(t, sorted(x)) for t, x in first], [(t, sorted(x)) for t, x in second])
                self.assertEqual(name == "rigid outputs", any(key.startswith("rigid output") for key in first[-1][1]))
                for key in {key for _, x in first for key in x}:
                    one, two = ([np.asarray(x[key], float) for _, x in runs if key in x] for runs in (first, second))
                    size = max(np.abs(x).max(initial=0.0) for x in one)
                    off = max(np.abs(x - y).max(initial=0.0) for x, y in zip(one, two, strict=True))
                    self.assertLessEqual(off, SAME * size + ROUND_OFF, key)


def set_in(state):
    """The names of the fields of a State and its record that are not at their default."""
    out = set()
    for part in (state, state.restart):
        for f in dataclasses.fields(part):
            value = getattr(part, f.name)
            default = f.default if f.default_factory is dataclasses.MISSING else f.default_factory()
            if isinstance(value, wp.array) or (value is not None and value != default):
                out.add(f.name)
    return out


@functools.cache
def last_static(case):
    """The system of an input, and the last State of its last static step."""
    text = (CASES / f"{case}.feb").read_text(encoding="latin-1")
    # A rigid body gives its outputs only if asked.
    text = text.replace("</plotfile>", '<var type="rigid velocity"/></plotfile>') if "rigid body" in text else text
    system = build_system(with_time_stepper(read_feb_string(text)), device=DEVICE)
    return system, [s for s in run(system, keep_states=True)[1] if s.a_mass is None][-1]


class Fields(unittest.TestCase):
    RIGID, BEAMS = "rb_lid_dynamic_static", "bm_static_after_dynamic"  # after a dynamic step
    RELATIVE = "sh_relative_hold_ring_static"  # static steps alone

    def stays(self, case):
        system, state = last_static(case)
        solved, _ = equilibrate(system, state)
        with tempfile.TemporaryDirectory() as folder:
            read = [read_state(write_state(pathlib.Path(folder) / "s.npz", s, system), system) for s in (state, solved)]
        for source, got, by in (
            (state, solved, "equilibrate"),
            (state, read[0], "the file"),
            (solved, read[1], "the file of the State equilibrate gave"),
        ):
            self.assertEqual(set_in(source) - set_in(got) - set(LEFT_OUT), set(), f"lost by {by}")

    def test_a_rigid_body_after_a_dynamic_step(self):
        self.stays(self.RIGID)

    def test_beams_after_a_dynamic_step(self):
        self.stays(self.BEAMS)
        # The rotations stay as they are, and as the next time step composes
        # with: returned as given, and solved again (`balanced` 0). At the
        # first static State, where the two are 7e-2 apart.
        system, _ = last_static(self.BEAMS)
        state = next(s for s in run(system, keep_states=True)[1] if s.a_mass is None)
        self.assertGreater(np.abs(state.u.numpy() - state.rotation_total.numpy()).max(), 1e-2)
        for solved in (equilibrate(system, state, balanced=1e-6)[0], equilibrate(system, state, balanced=0.0)[0]):
            for name in ("u", "rotation_total"):
                one, two = (getattr(s, name).numpy() for s in (state, solved))
                np.testing.assert_allclose(two, one, rtol=0, atol=SAME * np.abs(one).max(), err_msg=name)

    def test_a_relative_condition(self):
        self.stays(self.RELATIVE)

    def test_every_field_is_decided(self):
        seen = {"equilibrated"}.union(*(set_in(last_static(c)[1]) for c in (self.RIGID, self.BEAMS, self.RELATIVE)))
        names = {f.name for part in (State, RestartRecord) for f in dataclasses.fields(part)}
        self.assertEqual(names - seen - set(LEFT_OUT), set(), "set by no input here: add one, or say why in LEFT_OUT")
        self.assertEqual(set(LEFT_OUT) - names, set(), "not a field")


if __name__ == "__main__":
    unittest.main()
