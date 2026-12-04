# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A dynamic step in which nothing moves and no load acts.

`sh_two_step_idle_map` of references/small_problems: the dome of
`sh_two_step_held_map` with every value of its maps zero, so step 1 (ten
dynamic time steps with mass damping) prescribes a displacement of zero and
nothing acts; step 2 declares the pressure. The case of a band annuloplasty
with a = 0 (docs/design/steps.md, section 12).

What FEBio does there (FESolidSolver2::Quasin, read at e4df3f8). The
residual of the state at rest is round-off, and the reference norms of the
time step are taken from it, so the relative tests on the residual, energy
and displacement compare round-off with round-off. What converges the time
step is the absolute test: a residual norm below `min_residual` (1e-20
here) after an iteration is taken as "no force acting on the system".
FEBio 4.13.0 does that in each of the ten time steps, in one iteration, and
so does this code: the convergence test is FEBio's, unchanged.

The same test does not converge the valve: with 7,200 shells the round-off
residual of the band input at a = 0 is between 1e-21 and 1e-18, above the
input's `min_residual`, and FEBio 4.13.0 ends that input in error in its
first time step (December 4, 2026), where this code stops in its third. So
what this case holds is FEBio's rule followed, not the valve made to run.

Tolerances as tests/test_two_step_held_map.py: FEBio's log has 12 digits;
1e-9 on CPU, the input's dtol on CUDA, iteration counts of a run of
hundreds of iterations within 2.
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, run
from febio_warp.io import read_feb

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
CASE = "sh_two_step_idle_map"

CUDA = DEVICE.startswith("cuda")
AGAINST_FEBIO = 1e-7 if CUDA else 1e-9
LONG_RUN_COUNT = 2
STEP_1 = 10  # time steps of the idle step
# FEBio 4.13.0: one iteration in each idle time step, 312 in the ten
# time steps of step 2.
FEBIO_STEP_2 = 312
# The state at rest is round-off: a displacement far below anything a load
# would give (the pressure of step 2 moves the center by about 1).
AT_REST = 1e-12


def load():
    ref = json.loads((CASES / "febio" / f"{CASE}.json").read_text())
    deck = CASES / ref["input"]
    if hashlib.sha256(deck.read_bytes()).hexdigest() != ref["input_sha256"]:
        raise ValueError(f"{deck.name} is not the input its FEBio reference was made from")
    return ref, read_feb(deck)


def record(ref, name):
    rec = next(r for r in ref["records"] if name in r["data"])
    return rec["items"], np.array(rec["values"])


class IdleDynamicStepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref, cls.model = load()
        # FEBio's path: its BFGS settings and the damping stiffness of FEBio 4.13.0.
        cls.results = run(build_system(cls.model, device=DEVICE, nonlinear="input", damping_tangent="febio-4.13"))

    def test_each_idle_time_step_converges_in_one_iteration(self):
        states = self.results.states
        self.assertEqual(len(states), 31)
        self.assertEqual([s.iterations for s in states[1 : STEP_1 + 1]], [1] * STEP_1)
        for s in states[1 : STEP_1 + 1]:
            self.assertLess(float(abs(s.displacement).max()), AT_REST)

    def test_step_2_against_febio(self):
        items, logged = record(self.ref, "ux")
        nodes = self.model.mesh.node_index(items)
        u = np.stack([s.displacement[nodes] for s in self.results.states])
        self.assertEqual(u.shape, logged.shape)
        self.assertLess(abs(u - logged).max() / abs(logged).max(), AGAINST_FEBIO)
        _, logged_s = record(self.ref, "sx")
        stress = np.stack([s.stress["Part1"] for s in self.results.states])
        self.assertEqual(stress.shape, logged_s.shape)
        self.assertLess(abs(stress - logged_s).max() / abs(logged_s).max(), AGAINST_FEBIO)
        iterations = sum(s.iterations for s in self.results.states[STEP_1 + 1 :])
        self.assertLessEqual(abs(iterations - FEBIO_STEP_2), LONG_RUN_COUNT)


if __name__ == "__main__":
    unittest.main()
