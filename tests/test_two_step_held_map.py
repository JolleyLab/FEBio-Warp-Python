# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A per-node displacement applied in one step and held through the next.

The pattern of a band annuloplasty (docs/design/valve_workflow.md, section
4.2): step 1 moves boundary nodes by a NodeData map on a load curve, step 2
loads the shell with the boundary held where step 1 left it. What is
covered:

    febio       `sh_two_step_held_map` of references/small_problems against
                FEBio 4.13.0 (commit e4df3f8, built on WS02 without MKL): the
                displacement of all 49 nodes and the stress of all 36
                elements at every one of the 30 time steps of both steps
    held        the moved nodes are where the map puts them at every state
                of step 2, front face and back face, and the pinned nodes at
                zero
    released    the same conditions declared inside step 1 are released when
                it ends (FEBio's rule, docs/design/steps.md, section 3), so
                the top-level declaration is what holds the boundary
    coverage    the report gives the input as runnable, with the same
                constrained components in both steps

How the hold is written. A prescribed condition declared in a step is off
when the step ends, and `relative` is refused, so the conditions are
declared at the top level on a load curve that rises over step 1 and is
constant after. The back face (sx, sy, sz) is prescribed from the same
maps: FEBio's director is D0 + u - su (FESSIShellDomain.cpp), so a node
whose front face is moved while its back face stays fixed at zero has its
director sheared by the whole displacement.

Tolerances. FEBio's log has 12 digits. On FEBio's iteration path (FEBio's
BFGS settings and its damping stiffness) the difference observed on
November 29, 2026 was 3e-12 in displacement and 1.4e-12 in stress, on CPU
and on a Quadro RTX 8000, with FEBio's iteration counts (171 and 277). With
the defaults of a run (full Newton, the exact damping tangent) the path is
another one and the two agree to the input's convergence tolerance: 1.5e-8
observed against dtol 1e-7.
"""

import copy
import hashlib
import json
import pathlib
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from warp_febio.analysis.steps import build_system, inspect_model, run
from warp_febio.io import read_feb

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
CASE = "sh_two_step_held_map"

CUDA = DEVICE.startswith("cuda")
# Against FEBio on FEBio's path, relative to the largest value compared.
# Observed 3e-12 on both devices. 1e-9 on CPU, as tests/test_steps.py; on
# CUDA the convergence tolerance of the input, since sums are accumulated
# in another order there and a count, and the path with it, can move.
AGAINST_FEBIO = 1e-7 if CUDA else 1e-9
# Another iteration path to the same states: dtol of the input is 1e-7 per
# time step, over 30 time steps of a damped dynamic run. Observed 1.5e-8.
OTHER_PATH = 1e-6
# A prescribed value is the map times the load curve, written to the state
# and read back: round-off of a product, not of a solve. Compared at 1e-12
# of the largest displacement of the map (0.4), far above that round-off
# and far below anything a released or wrongly scaled condition would give.
ON_THE_MAP = 1e-12
# Iteration counts of a run of hundreds of iterations: within 2 on every
# device (tests/test_steps.py, LONG_RUN_COUNT).
LONG_RUN_COUNT = 2
STEP_1 = 10  # time steps of the reduction


def load():
    ref = json.loads((CASES / "febio" / f"{CASE}.json").read_text())
    deck = CASES / ref["input"]
    if hashlib.sha256(deck.read_bytes()).hexdigest() != ref["input_sha256"]:
        raise ValueError(f"{deck.name} is not the input its FEBio reference was made from")
    return ref, read_feb(deck)


def record(ref, name):
    rec = next(r for r in ref["records"] if name in r["data"])
    return rec["items"], np.array(rec["values"])


def against_febio(case, ref, model, results):
    """Largest difference from FEBio's log over all states, relative to the
    largest logged value: (displacement, stress)."""
    items, logged = record(ref, "ux")
    nodes = model.mesh.node_index(items)
    u = np.stack([s.displacement[nodes] for s in results.states])
    case.assertEqual(u.shape, logged.shape)
    _, logged_s = record(ref, "sx")
    stress = np.stack([s.stress["Part1"] for s in results.states])
    case.assertEqual(stress.shape, logged_s.shape)
    return abs(u - logged).max() / abs(logged).max(), abs(stress - logged_s).max() / abs(logged_s).max()


def the_map(model):
    """Nodes of the moved set and their displacement at full load curve."""
    nodes = model.mesh.node_set_indices("moved")
    return nodes, np.column_stack([model.node_data(f"reduce_d{a}").value[:, 0] for a in "xyz"])


class FebioAgreementTests(unittest.TestCase):
    def test_febio_path(self):
        """FEBio's BFGS settings and FEBio's damping stiffness: FEBio's
        iteration counts, so the difference is round-off and the 12 digits
        of the log."""
        ref, model = load()
        results = run(build_system(model, device=DEVICE, nonlinear="input", damping_tangent="febio"))
        self.assertEqual(len(results.states), 31)
        du, ds = against_febio(self, ref, model, results)
        self.assertLess(du, AGAINST_FEBIO)
        self.assertLess(ds, AGAINST_FEBIO)
        iterations = [s.iterations for s in results.states[1:]]
        self.assertLessEqual(abs(sum(iterations[:STEP_1]) - 171), LONG_RUN_COUNT)
        self.assertLessEqual(abs(sum(iterations[STEP_1:]) - 277), LONG_RUN_COUNT)

    def test_default_path_and_the_hold(self):
        """The defaults of a run. Both steps move the patch (so the
        comparison is not of zeros), and the boundary stays on the map
        through step 2."""
        ref, model = load()
        results = run(build_system(model, device=DEVICE))
        du, ds = against_febio(self, ref, model, results)
        self.assertLess(du, OTHER_PATH)
        self.assertLess(ds, OTHER_PATH)
        moved, want = the_map(model)
        band = model.mesh.node_set_indices("band")
        states = results.states
        # Halfway up the curve in step 1, then held: prescribed values are
        # written, not solved for.
        atol = ON_THE_MAP * abs(want).max()
        np.testing.assert_allclose(states[STEP_1 // 2].displacement[moved], 0.5 * want, rtol=0, atol=atol)
        for state in states[STEP_1:]:
            np.testing.assert_allclose(state.displacement[moved], want, rtol=0, atol=atol)
            np.testing.assert_allclose(state.shell_displacement[moved], want, rtol=0, atol=atol)
            self.assertEqual(float(abs(state.displacement[band]).max()), 0.0)
            self.assertEqual(float(abs(state.shell_displacement[band]).max()), 0.0)
        # The pressure of step 2 lifts the interior on top of the reduction.
        center = model.mesh.node_index([25])[0]
        self.assertGreater(states[-1].displacement[center, 2] - states[STEP_1].displacement[center, 2], 0.1)


class ReleasedWhenDeclaredInTheStep(unittest.TestCase):
    def test_conditions_of_step_1_do_not_hold(self):
        """The same model with the six prescribed conditions declared inside
        step 1. FEBio opens their components when the step ends
        (FEPrescribedNodeSet::Deactivate), and so does the replay here: the
        boundary is on the map at the end of step 1 and leaves it under the
        pressure of step 2. No FEBio reference: the rule is checked against
        FEBio on suite ms03 and bk_two_step_fix (tests/test_steps.py)."""
        _, model = load()
        model = copy.deepcopy(model)
        inside = [r for r in model.boundary if r.name.startswith("reduce_")]
        self.assertEqual(len(inside), 6)
        for r in inside:
            model.boundary.remove(r)
            model.steps[0].boundary.append(r)
        results = run(build_system(model, device=DEVICE))
        moved, want = the_map(model)
        atol = ON_THE_MAP * abs(want).max()
        np.testing.assert_allclose(results.states[STEP_1].displacement[moved], want, rtol=0, atol=atol)
        away = abs(results.states[-1].displacement[moved] - want).max()
        self.assertGreater(away, 0.01 * abs(want).max())


class CoverageTests(unittest.TestCase):
    def test_report(self):
        _, model = load()
        report = inspect_model(model)
        self.assertTrue(report.runnable, report.table())
        table = report.table()
        self.assertEqual(table.count("one value per node, from a NodeData map"), 6)
        # 7 pinned nodes and 17 moved ones, six components each, in both steps.
        self.assertEqual(table.count("constrained components: 42 fixed, 102 prescribed"), 2)


if __name__ == "__main__":
    unittest.main()
