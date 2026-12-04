# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The linear constraint that is a boundary condition, by elimination.

DRAFT (Handoff K, December 2026). Design note: docs/design/constraints.md.

FEBio's <bc type="linear constraint"> (FELinearConstraint,
FELinearConstraintManager) gives the parent degree of freedom no equation
and carries its residual and stiffness to the children. Here it is built on
the table of dependent entries (assembly/reduction.py), which
constraints/linear_constraints.py owns.

Reference: FEBio's test suite, its stored steps, iterations and solution
norm (FEBio 4.13.0 at e4df3f8), on FEBio's quasi-Newton path:

    mi04   x of three nodes follows x of a fourth, on one hex8
    mi05   z of one node is minus x of another
    mi37   mi04 with two of the coefficients on a load curve

FEBio's 10 steps and its 31, 50 and 49 iterations were observed equal on CPU
and on a GPU, with the norm to 4e-12. The suite is the only reference: the
mechanism itself is checked without FEBio in tests/test_reduction.py.
"""

import ast
import copy
import os
import pathlib
import re
import unittest
from unittest import mock

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import FEBIO_4_13
from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.constraints.linear_constraints import LinearConstraints
from febio_warp.discretization.fields import DEPENDENT, FREE
from febio_warp.io import read_feb
from febio_warp.model.model import Record
from febio_warp.sensitivity.adjoint import adjoint_solve

# A checkout of https://github.com/febiosoftware/TestSuite; see test_febio_suite.py.
SUITE = os.environ.get("FEBIO_TEST_SUITE")


def stored_values():
    """{problem: (steps, iterations, norm)} from the suite's own file."""
    text = (pathlib.Path(SUITE) / "code" / "linuxGoldStandards.py").read_text()
    out = {}
    for match in re.finditer(r"'(\w+)':\s*(\[[^\]]*\])", text):
        row = ast.literal_eval(match.group(2))
        try:
            out[match.group(1)] = (int(row[1]), int(row[2]), float(row[6]))
        except (ValueError, IndexError):
            continue
    return out


def suite_model(name):
    return read_feb(pathlib.Path(SUITE) / "Verify" / f"{name}.feb")


def constraints_of(model):
    return [r for r in model.boundary if r.type == "linear constraint"]


def rows(model):
    return [e for e in inspect_model(model).entries if e.febio_name == "linear constraint"]


@unittest.skipUnless(SUITE, "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite")
class SuiteProblems(unittest.TestCase):
    def solved(self, name):
        model = suite_model(name)
        self.assertTrue(inspect_model(model).runnable)
        system = build_system(model, device=DEVICE, **FEBIO_4_13)
        results, states = run(system, keep_states=True)
        return model, system, results, states

    def test_steps_iterations_and_norm(self):
        stored = stored_values()
        for name in ("mi04", "mi05", "mi37"):
            with self.subTest(problem=name):
                _, system, results, states = self.solved(name)
                steps, iterations, febio_norm = stored[name]
                # FEBio's norm is over its equations, which the parents do
                # not have: the free components.
                norm = float(np.linalg.norm(states[-1].u.numpy()[system.fields.bc == FREE]))
                self.assertEqual(len(results.states) - 1, steps)
                # A quasi-Newton path: two iterations of slack, as for the
                # suite problems of test_febio_suite.py that take updates.
                self.assertLessEqual(abs(sum(s.iterations for s in results.states[1:]) - iterations), 2)
                self.assertLess(abs(norm - febio_norm) / febio_norm, 1e-6)

    def test_parents_follow_their_children(self):
        """mi04: x of nodes 5, 6 and 7 is x of node 8 at every state. mi05:
        z of node 10 is minus x of node 12. Written, not solved: round-off."""
        model, system, results, states = self.solved("mi04")
        term = next(t for t in system.terms if isinstance(t, LinearConstraints))
        index = model.mesh.node_index(np.array([5, 6, 7, 8]))
        for state, result in zip(states[1:], results.states[1:]):
            self.assertLess(term.violation(state), 1e-14)
            ux = result.displacement[index, 0]
            np.testing.assert_allclose(ux[:3], ux[3], rtol=0, atol=1e-14)
        self.assertGreater(abs(results.states[-1].displacement[index[3], 0]), 1e-3)
        # One component of each parent has no equation; the others keep theirs.
        self.assertEqual(int((system.fields.bc == DEPENDENT).sum()), 3)
        model, system, results, _ = self.solved("mi05")
        a, b = model.mesh.node_index(np.array([10, 12]))
        last = results.states[-1].displacement
        self.assertAlmostEqual(last[a, 2], -last[b, 0], delta=1e-14)
        self.assertGreater(abs(last[a, 2]), 1e-3)

    def test_a_coefficient_on_a_load_curve(self):
        """mi37: two parents follow node 8 with the value of load curve 2 at
        each time, the third with 1."""
        model, _, results, _ = self.solved("mi37")
        index = model.mesh.node_index(np.array([5, 6, 7, 8]))
        curve = model.load_controller(2)
        moved = 0.0
        for result in results.states[1:]:
            ux = result.displacement[index, 0]
            factor = float(curve.value(result.time))
            np.testing.assert_allclose(ux[:2], factor * ux[3], rtol=0, atol=1e-13)
            self.assertAlmostEqual(ux[2], ux[3], delta=1e-14)
            moved = max(moved, abs(factor - 1.0) * abs(ux[3]))
        self.assertGreater(moved, 1e-4)  # the curve does make a difference

    def test_coverage_and_what_is_refused(self):
        model = suite_model("mi04")
        self.assertEqual([e.status for e in rows(model)], ["implemented"] * 3)
        self.assertIn("by elimination", rows(model)[0].note)

        def refused(change, reason):
            changed = copy.deepcopy(model)
            change(constraints_of(changed))
            notes = [e.note for e in rows(changed) if e.status == "not yet supported"]
            self.assertTrue(any(reason in note for note in notes), msg=f"{reason!r} not in {notes}")

        # An offset is read since December 4, 2026 (tests/test_suture_ring.py runs one on a load curve).
        offset = copy.deepcopy(model)
        constraints_of(offset)[0].set("offset", 0.1)
        self.assertEqual(rows(offset)[0].status, "implemented")
        self.assertIn("with an offset of 0.1", rows(offset)[0].note)
        refused(lambda c: c[0].child("child_dof").set("dof", "u"), "degree(s) of freedom u")
        # A child that is the parent of another constraint: an error in FEBio.
        refused(lambda c: c[0].child("child_dof").set("node", 6), "parent of another")

        # FEBio accepts a child at a parent's node in another component; the table does not.
        def other_component(c):
            c[0].child("child_dof").set("node", 6)
            c[0].child("child_dof").set("dof", "y")

        refused(other_component, "another component")
        refused(lambda c: c[1].set("node", 5), "the same parent")
        # A rigid body with unknowns owns the system's one table of dependent entries.
        with mock.patch("febio_warp.constraints.rigid_parts.rigid_unknowns", lambda model: {"lid": object()}):
            notes = [e.note for e in rows(model) if e.status == "not yet supported"]
            self.assertEqual(len(notes), 3)
            self.assertIn("rigid body with unknowns", notes[0])
        refused(lambda c: c[0].children.append(Record("knee", value=1)), "setting(s) not read: knee")

    def test_gradients_are_refused(self):
        """The adjoint does not yet spread its solution to the dependent entries."""
        _, system, _, states = self.solved("mi05")
        with self.assertRaises(NotImplementedError):
            adjoint_solve(system, states[-1], np.zeros((system.n, 3)))


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
