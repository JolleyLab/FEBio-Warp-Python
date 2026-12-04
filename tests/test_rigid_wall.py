# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The rigid wall, FEBio's `rigid_wall` constraint (constraints/rigid_wall.py).

What is covered:

    suite       `co10` and `tu03` of FEBio's test suite (a block and a tube
                pressed on a wall, static) in the quick tier, `co08` (a wall
                that moves by its `offset`) and `dy03` (a ball falling on a
                wall, dynamic, 40 time steps) in the comprehensive tier: FEBio's time
                steps and iterations and the norm of its solution, with
                FEBio's strategy. `dy03` is the one with a curved surface,
                which holds the rule for the nodal area
    area        the area a facet gives each of its nodes, for a skewed quad4
                and a tri3, against the cross products written out
    force       the gap, the force and the two stiffness blocks of every
                surface node against the formulas written out, for a plane
                whose vector is not a unit vector, with an `offset` and a
                `penalty` on load curves
    tangent     the exact blocks against central differences of the residual
    gradient    the adjoint gradient of a displacement with respect to the
                `penalty` and the material, against central differences
    refusals    augmented Lagrangian, a surface that is not there, a setting
                that is not read

The small cases are made from `bk_body_force` of references/small_problems
(two hex8) by adding a surface and the constraint; they are not compared
with FEBio, the suite inputs are.

Tolerances. Suite: steps and iterations are FEBio's on CPU and on a Tesla
P100 (December 2, 2026); the norm was observed 3.2e-13 (`co10`), 2.2e-12
(`tu03`), 3.7e-09 and 3.8e-10 (`co08`, which FEBio converges to dtol 1e-3
over 105 iterations), 1.0e-11 and 1.2e-11 (`dy03`), compared at 1e-10, 1e-10,
1e-7 and 1e-9, and at 1e-6 where a count is not FEBio's. Counts are given
the slack of tests/test_febio_suite.py for runs with quasi-Newton updates.
Area, force and blocks: products of a few numbers of order 1, at 1e-13.
Tangent: central differences with a step of 1e-6 on a piecewise linear
force, at 1e-8 of the largest block. Gradient: as tests/test_rigid_refusals.py,
central differences with a relative step of 1e-4, compared at 1e-6.
"""

import copy
import os
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import FEBIO_4_13
from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.constraints import rigid_wall
from febio_warp.discretization.fields import FREE
from febio_warp.io import read_feb
from febio_warp.model import Record
from febio_warp.model.model import Surface
from febio_warp.sensitivity.check import check_parameter_gradients

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems" / "inputs"
SUITE = os.environ.get("FEBIO_TEST_SUITE")

CLOSED_FORM = 1e-13
TANGENT = 1e-8
GRADIENT = 1e-6
# problem: tolerance on the norm where the path is FEBio's.
SUITE_QUICK = {"co10": 1e-10, "tu03": 1e-10}
SUITE_FULL = {"co08": 1e-7, "dy03": 1e-9}
ITERATION_SLACK = 2
OTHER_PATH = 1e-6


def block_on_a_wall(plane=(-1.0, 0.0, 0.0), reach=0.02, penalty=40.0, offset=None, laugon="PENALTY"):
    """`bk_body_force` with a wall against its face x = 1: the plane
    a . x = d with d = a . X + reach at the first node of the face, so that
    for a vector along -x the face has the gap `reach` times the length of
    the vector when nothing has moved."""
    model = read_feb(CASES / "bk_body_force.feb")
    X = model.mesh.nodes
    face = np.flatnonzero(np.isclose(X[:, 0], X[:, 0].max()))
    # The two quad4 facets of the face, ordered so that the nodes go round.
    facets = []
    for element in model.mesh.blocks[0].connectivity:
        on = [int(i) for i in element if i in face]
        y, z = X[on, 1], X[on, 2]
        order = np.argsort(np.arctan2(z - z.mean(), y - y.mean()))
        facets.append(np.array(on, dtype=np.int32)[order])
    model.mesh.surfaces["wall"] = Surface("wall", ["quad4"] * len(facets), facets, np.arange(1, len(facets) + 1))
    a = np.asarray(plane, dtype=np.float64)
    d = float(a @ X[face[0]] + reach)
    children = [
        Record("laugon", {}, laugon),
        Record("tolerance", {}, 0.01),
        Record("penalty", {}, penalty),
        Record("offset", {} if offset is None else {"lc": str(offset)}, 0.0 if offset is None else 0.01),
        Record("plane", {}, np.array([*a, d])),
    ]
    constraint = Record("constraint", {"name": "wall", "surface": "wall", "type": "rigid_wall"}, None, children)
    model.other_sections.append(Record("Constraints", {}, None, [constraint]))
    return model, face


def wall_of(system):
    return next(t for t in system.all_terms if isinstance(t, rigid_wall.RigidWall))


@unittest.skipUnless(SUITE, "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite")
class SuiteTests(unittest.TestCase):
    def compare(self, cases):
        from test_febio_suite import stored_values

        stored = stored_values()
        for name, tolerance in cases.items():
            with self.subTest(problem=name):
                model = read_feb(pathlib.Path(SUITE) / "Verify" / f"{name}.feb")
                report = inspect_model(model)
                self.assertTrue(report.runnable, report.table())
                self.assertIn("a plane, penalty form", report.table())
                system = build_system(model, device=DEVICE, **FEBIO_4_13)
                results, states = run(system, keep_states=True)
                steps, iterations, norm = stored[name]
                mine = sum(s.iterations for s in results.states[1:])
                self.assertEqual(len(results.states) - 1, steps)
                self.assertLessEqual(abs(mine - iterations), ITERATION_SLACK)
                found = float(np.linalg.norm(states[-1].u.numpy()[system.fields.bc == FREE]))
                same_path = mine == iterations and not DEVICE.startswith("cuda")
                self.assertLess(abs(found - norm) / norm, tolerance if same_path else max(tolerance, OTHER_PATH))

    def test_static_walls(self):
        self.compare(SUITE_QUICK)

    @comprehensive_tier(
        "a wall that moves and a ball that falls on a wall (dynamic); about 60 s on CPU, 12 s on a Tesla P100 with cuDSS"
    )
    def test_moving_wall_and_dynamic_impact(self):
        self.compare(SUITE_FULL)


class AreaTests(unittest.TestCase):
    def test_nodal_area_of_a_skewed_quad_and_a_triangle(self):
        """FE_QUAD4NI: node m gets |dX/dr x dX/ds| at the node, which is a
        quarter of the cross product of its two edges. FE_TRI3NI: a third
        of the area each."""
        X = np.array(
            [[0.0, 0.0, 0.0], [2.0, 0.0, 0.1], [2.5, 1.5, 0.0], [0.0, 1.0, 0.3], [4.0, 0.0, 0.0], [3.0, 2.0, 1.0]]
        )
        quad, tri = np.array([0, 1, 2, 3]), np.array([1, 4, 5])
        nodes, area = rigid_wall.nodal_areas(X, Surface("s", ["quad4", "tri3"], [quad, tri], np.array([1, 2])))
        np.testing.assert_array_equal(nodes, [0, 1, 2, 3, 4, 5])
        expected = np.zeros(6)
        for m in range(4):
            here, after, before = X[quad[m]], X[quad[(m + 1) % 4]], X[quad[(m - 1) % 4]]
            expected[quad[m]] += 0.25 * np.linalg.norm(np.cross(after - here, before - here))
        expected[tri] += np.linalg.norm(np.cross(X[4] - X[1], X[5] - X[1])) / 6.0
        np.testing.assert_allclose(area, expected, rtol=CLOSED_FORM)
        # A Gauss rule would give the four nodes of this quad other shares.
        self.assertGreater(np.ptp(area[[0, 2, 3]]), 0.1)


class ForceTests(unittest.TestCase):
    def setUp(self):
        # A vector that is not a unit vector, an offset on load curve 1
        # (linear from 0 to 1 over the run) and a penalty with a value.
        self.a = np.array([-1.5, 0.0, 0.3])
        self.model, self.face = block_on_a_wall(plane=self.a, offset=1)
        self.system = build_system(self.model, device=DEVICE)
        self.wall = wall_of(self.system)

    def state(self, time=0.5, seed=3):
        state = self.system.state()
        state.time = time
        rng = np.random.default_rng(seed)
        state.u.assign(0.05 * rng.standard_normal((self.system.n, 3)))
        return state

    def expected(self, state):
        record = next(c for s in self.model.other_sections if s.tag == "Constraints" for c in s.children)
        d = float(np.asarray(record.get("plane"))[3])
        offset = 0.01 * self.model.load_controller(1).value(state.time)
        entries = self.system.fields.entries_of("displacement", self.wall.nodes)
        x = self.model.mesh.nodes[self.wall.nodes] + state.u.numpy()[entries]
        norm = np.linalg.norm(self.a)
        gap = offset - (x @ self.a - d) * norm
        return entries, gap, self.a / norm, self.wall.area.numpy(), 40.0

    def test_gap_force_and_blocks(self):
        state = self.state()
        entries, gap, n, area, eps = self.expected(state)
        self.assertTrue((gap > 0).any() and (gap < 0).any())  # nodes on both sides
        self.system.update(state)
        R = wp.zeros(self.system.n, dtype=wp.vec3d, device=DEVICE)
        self.wall.residual(state, None, R)
        force = np.zeros((self.system.n, 3))
        force[entries] = (area * eps * np.maximum(gap, 0.0))[:, None] * n
        np.testing.assert_allclose(R.numpy(), force, atol=CLOSED_FORM)
        np.testing.assert_allclose(self.wall.gap.numpy(), gap, atol=CLOSED_FORM)
        # FEBio's block, and the derivative, which has the squared length
        # of the plane's vector as a factor (held by the next test).
        for exact, factor in ((False, 1.0), (True, float(self.a @ self.a))):
            self.wall.linearize(state, None, exact)
            blocks = (area * eps * factor * (gap >= 0))[:, None, None] * np.outer(n, n)
            np.testing.assert_allclose(self.wall.vals.numpy(), blocks, atol=CLOSED_FORM)
            np.testing.assert_array_equal(self.wall.rows.numpy(), entries)
            np.testing.assert_array_equal(self.wall.cols.numpy(), entries)

    def test_exact_blocks_are_the_derivative_of_the_force(self):
        state = self.state()
        self.system.update(state)
        self.wall.linearize(state, None, True)
        blocks = self.wall.vals.numpy().copy()
        entries = self.wall.entries.numpy()
        u0 = state.u.numpy().copy()
        h = 1e-6

        def force(u):
            state.u.assign(u)
            R = wp.zeros(self.system.n, dtype=wp.vec3d, device=DEVICE)
            self.wall.residual(state, None, R)
            return R.numpy()

        for k, e in enumerate(entries):
            for c in range(3):
                du = np.zeros_like(u0)
                du[e, c] = h
                column = -(force(u0 + du) - force(u0 - du))[e] / (2 * h)
                np.testing.assert_allclose(column, blocks[k][:, c], atol=TANGENT * abs(blocks).max())

    def test_the_wall_follows_its_offset(self):
        """With a vector of length 1.5 along -x, every node of the face has
        the gap 0.02 x 1.5 at rest (FEBio's projection uses the vector as
        given), and the offset adds 0.01 by the end of the run."""
        model, _ = block_on_a_wall(plane=(-1.5, 0.0, 0.0), offset=1)
        system = build_system(model, device=DEVICE)
        wall = wall_of(system)
        state = system.state()
        for time, offset in ((0.0, 0.0), (1.0, 0.01)):
            state.time = time
            system.update(state)
            wall.residual(state, None, wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE))
            np.testing.assert_allclose(wall.gap.numpy(), offset + 0.02 * 1.5, rtol=1e-12)


class RunTests(unittest.TestCase):
    def test_the_wall_holds_the_block(self):
        """The wall stands 0.02 inside the face x = 1 of the block. With a
        stiff wall no node of the face ends behind it, and the nodes the
        other loads do not pull away end on it."""
        model, face = block_on_a_wall(penalty=1e6)
        report = inspect_model(model)
        self.assertTrue(report.runnable, report.table())
        ux = run(build_system(model, device=DEVICE)).states[-1].displacement[face, 0]
        self.assertLess(ux.max(), -0.02 + 1e-5)
        self.assertGreaterEqual(int(np.isclose(ux, -0.02, atol=1e-5).sum()), 2)

    def test_gradient_with_respect_to_the_penalty(self):
        model, face = block_on_a_wall()
        system = build_system(model, device=DEVICE)
        self.assertIn("wall.penalty", system.parameters())
        entry = int(system.fields.entries_of("displacement", face[:1])[0])

        def output(u):
            dJ = np.zeros_like(u)
            dJ[entry, 0] = 1.0
            return float(u[entry, 0]), dJ

        rows = check_parameter_gradients(system, output, rel_step=1e-4)
        self.assertEqual({r.parameter for r in rows}, {"wall.penalty", "Part1.material", "weight.force"})
        for row in rows:
            self.assertGreater(abs(row.finite_difference), 1e-6)
            self.assertLess(row.relative_error, GRADIENT)


class RefusalTests(unittest.TestCase):
    def refused(self, model, text):
        report = inspect_model(model)
        self.assertFalse(report.runnable)
        self.assertIn(text, report.table())

    def test_what_is_refused(self):
        self.refused(block_on_a_wall(laugon="AUGLAG")[0], "augmented Lagrangian")
        model, _ = block_on_a_wall()
        gone = copy.deepcopy(model)
        del gone.mesh.surfaces["wall"]
        self.refused(gone, "surface 'wall' not found")
        odd = copy.deepcopy(model)
        odd.other_sections[-1].children[0].children.append(Record("two_pass", {}, 1))
        self.refused(odd, "setting(s) not read: two_pass")
        flat = copy.deepcopy(model)
        flat.other_sections[-1].children[0].child("plane").value = np.zeros(4)
        self.refused(flat, "the plane is not four numbers with a normal")


if __name__ == "__main__":
    unittest.main()
