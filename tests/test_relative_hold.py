# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""An edge moved in one step and held with `relative` in the next, against FEBio.

The cases `sh_relative_hold_ring_*` of references/small_problems
(generate_relative_hold.py; docs/design/constraints.md, section 4): the ring
of the suture cases, 72 Lee-Sacks shells, its inner edge pinned. In step 1
the front face of an arc of the outer edge (the annulus) is moved toward the
axis by one `prescribed displacement` per node and component, declared in
the step, so they end with it; the rest of the annulus and every back face
are free. In step 2 `prescribed displacement` and `prescribed shell
displacement` conditions with `relative` 1, declared in the step, hold the
whole annulus, both faces, where step 1 left it, and a pressure loads the
ring. FEBio adds the value each component has when the step starts to the
condition's value (FEPrescribedNodeSet::Activate, m_rval).

    static     both steps static
    dynamic    both steps dynamic, mass damping
    value      the hold also moves the annulus by 0.3 in x, front and back
               face: the value is added to where step 1 left it
    top_level  the inner edge held by such conditions at the top level,
               activated at time zero, where they are zero: the static run

What is compared: the displacement of every node and the stress of every
element at all 21 states against FEBio 4.13.0's log, the iteration counts
of each step, and what the hold keeps in step 2.

Observed on December 5, 2026, on CPU: 5e-13 of the largest displacement
(static). Tolerances as tests/test_suture_ring.py.
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import FEBIO_4_13
from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.assembly.system import State
from febio_warp.io import read_feb
from febio_warp.sensitivity.adjoint import adjoint_solve

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
CUDA = DEVICE.startswith("cuda")
AGAINST_FEBIO = 1e-7 if CUDA else 1e-9
COUNT = 2  # iterations per step against FEBio (tests/test_suture_ring.py)
STEP_1 = 10
AROUND = 36  # annulus nodes, IDs 1 to 36
SHIFT = 0.3  # the value of the hold in x, in the case `value`
HELD = 1e-12  # a held component is written, not solved for

# FEBio 4.13.0's iterations in each step, from its log of the run that made
# the reference (the reference stores the states, not the counts).
FEBIO_ITERATIONS = {
    "static": (44, 30),
    "dynamic": (200, 70),
    "value": (44, 30),
    "top_level": (44, 30),
}


def load(case):
    ref = json.loads((CASES / "febio" / f"sh_relative_hold_ring_{case}.json").read_text())
    deck = CASES / ref["input"]
    if hashlib.sha256(deck.read_bytes()).hexdigest() != ref["input_sha256"]:
        raise ValueError(f"{deck.name} is not the input its FEBio reference was made from")
    return ref, read_feb(deck)


class _Ring:
    case = ""

    @classmethod
    def setUpClass(cls):
        cls.ref, cls.model = load(cls.case)
        cls.system = build_system(cls.model, device=DEVICE, **FEBIO_4_13)
        cls.results = run(cls.system)
        rec = next(r for r in cls.ref["records"] if "ux" in r["data"])
        cls.u_febio = np.array(rec["values"])
        cls.u = np.stack([s.displacement[cls.model.mesh.node_index(rec["items"])] for s in cls.results.states])
        cls.annulus = cls.model.mesh.node_index(list(range(1, AROUND + 1)))

    def test_against_febio(self):
        self.assertEqual(self.u.shape, self.u_febio.shape)
        self.assertLess(abs(self.u - self.u_febio).max() / abs(self.u_febio).max(), AGAINST_FEBIO)
        srec = next(r for r in self.ref["records"] if "sx" in r["data"])
        logged = np.array(srec["values"])
        stress = np.stack([s.stress["Ring"] for s in self.results.states])
        self.assertEqual(stress.shape, logged.shape)
        self.assertLess(abs(stress - logged).max() / abs(logged).max(), AGAINST_FEBIO)
        counts = [s.iterations for s in self.results.states[1:]]
        febio = FEBIO_ITERATIONS[self.case]
        self.assertLessEqual(abs(sum(counts[:STEP_1]) - febio[0]), COUNT)
        self.assertLessEqual(abs(sum(counts[STEP_1:]) - febio[1]), COUNT)

    def test_coverage(self):
        report = inspect_model(self.model)
        self.assertTrue(report.runnable, report.table())

    def test_annulus_is_held_where_step_1_left_it(self):
        """Front and back face of every annulus node, the free ones of step 1 too."""
        start = self.results.states[STEP_1]
        shift = np.array([SHIFT, 0.0, 0.0]) if self.case == "value" else np.zeros(3)
        t0, t1 = self.results.times[STEP_1], self.results.times[-1]
        for state, t in zip(self.results.states[STEP_1:], self.results.times[STEP_1:]):
            f = (t - t0) / (t1 - t0)  # the curve of the hold rises over step 2
            for field in ("displacement", "shell_displacement"):
                np.testing.assert_allclose(
                    getattr(state, field)[self.annulus],
                    getattr(start, field)[self.annulus] + f * shift,
                    rtol=0,
                    atol=HELD,
                )

    def test_back_face_moved_in_step_1(self):
        """The back faces were free in step 1: what the hold keeps is where they drifted."""
        start = self.results.states[STEP_1]
        self.assertGreater(abs(start.shell_displacement[self.annulus]).max(), 1e-3)


class StaticTests(_Ring, unittest.TestCase):
    case = "static"

    def test_gradients_are_refused(self):
        """The offset is the state the step starts from, which the adjoint does not follow."""
        self.assertTrue(self.system.fields.relative_in_a_step())
        end = self.results.states[-1]
        u = wp.array(end.displacement, dtype=wp.vec3d, device=self.system.device)
        state = State(end.time, u, step=self.system.step)
        with self.assertRaisesRegex(NotImplementedError, "relative = 1"):
            adjoint_solve(self.system, state, np.zeros_like(end.displacement))


class DynamicTests(_Ring, unittest.TestCase):
    case = "dynamic"


class ValueTests(_Ring, unittest.TestCase):
    case = "value"


class TopLevelTests(_Ring, unittest.TestCase):
    case = "top_level"

    def test_same_as_static(self):
        ref, _ = load("static")
        rec = next(r for r in ref["records"] if "ux" in r["data"])
        np.testing.assert_allclose(self.u, np.array(rec["values"]), rtol=0, atol=AGAINST_FEBIO * abs(self.u).max())

    def test_top_level_offsets_are_zero(self):
        """The inner edge's conditions are at the top level: activated at time zero, their offset zero."""
        top = [p for f in self.system.fields.steps for p in f.prescribed if p.relative and p.declared is None]
        self.assertTrue(top)
        for p in top:
            np.testing.assert_array_equal(p.offset, 0.0)


if __name__ == "__main__":
    unittest.main()
