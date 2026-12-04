# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""penta6 solids: FEBio's six-node wedge on the dedicated kernel
(elements/brick_domain.py with the tables of elements/brick8.py).

FEBio counterpart: FEElasticSolidDomain on FEPenta6G6. Shape functions
N = (1 -+ t) / 2 times (1 - r - s, r, s) (FEPenta6); six points at
(1/6, 1/6), (2/3, 1/6), (1/6, 2/3) and t = -+1/sqrt(3), weight 1/6.

Here: the tables; one element with neo-Hookean against the closed form of
its stress and of its nodal forces; the tangent against central differences
of the residual; the mass; gradients. Against FEBio on `bk_penta6_block`
(static, under a nodal force and a body force) and `bk_penta6_dynamic` (the
same in a dynamic step with mass damping) of references/small_problems.
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.assembly.system import State
from febio_warp.elements import brick8
from febio_warp.elements.brick_domain import BrickDomain
from febio_warp.io import read_feb
from febio_warp.solvers.linear.warp_linear import dense

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
E_MODULUS, POISSON, DENSITY = 1.0, 0.3, 2.0  # of the inputs
NODES_RST = np.array([(0, 0, -1), (1, 0, -1), (0, 1, -1), (0, 0, 1), (1, 0, 1), (0, 1, 1)], dtype=float)


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def one_wedge(nodes=None):
    """The static input cut down to one element on six nodes of its own: a
    right prism over the triangle (0,0), (1,0), (0,1), of height 1, unless
    `nodes` gives other positions. Nothing is constrained."""
    _, model = load("bk_penta6_block")
    X = (
        np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1)], dtype=float)
        if nodes is None
        else nodes
    )
    model.mesh.nodes[:6] = X
    block = model.mesh.blocks[0]
    block.connectivity = np.arange(6, dtype=np.int32)[None]
    block.ids = block.ids[:1]
    model.boundary.clear()
    model.loads.clear()
    return model


def neo_hookean_stress(F):
    """FEBio's neo-Hookean: sigma = mu / J (b - 1) + lambda ln J / J 1."""
    mu = E_MODULUS / (2 * (1 + POISSON))
    lam = E_MODULUS * POISSON / ((1 + POISSON) * (1 - 2 * POISSON))
    J = np.linalg.det(F)
    return mu / J * (F @ F.T - np.eye(3)) + lam * np.log(J) / J * np.eye(3)


class TableTests(unittest.TestCase):
    def test_points_and_weights_are_those_of_FEPenta6G6(self):
        a, b, c = 1 / 6, 2 / 3, 1 / np.sqrt(3)
        expected = [(a, a, -c), (b, a, -c), (a, b, -c), (a, a, c), (b, a, c), (a, b, c)]
        np.testing.assert_allclose(brick8.PENTA6_GAUSS_POINTS, expected, atol=1e-15)
        np.testing.assert_allclose(brick8.PENTA6_GAUSS_WEIGHTS, 1 / 6)
        # The weights sum to the volume of the reference wedge, 1.
        self.assertAlmostEqual(brick8.PENTA6_GAUSS_WEIGHTS.sum(), 1.0, places=15)

    def test_shape_functions(self):
        # One at their own node and zero at the others (FEPenta6::shape_fnc).
        np.testing.assert_allclose(brick8.penta6_shape_values(NODES_RST), np.eye(6), atol=1e-15)
        N = brick8.penta6_shape_values()
        dN = brick8.penta6_shape_derivatives()
        np.testing.assert_allclose(N.sum(axis=1), 1.0, atol=1e-15)
        np.testing.assert_allclose(dN.sum(axis=1), 0.0, atol=1e-15)
        # The derivatives against central differences of the values.
        h = 1e-6
        for k in range(3):
            step = np.zeros(3)
            step[k] = h
            fd = (
                brick8.penta6_shape_values(brick8.PENTA6_GAUSS_POINTS + step)
                - brick8.penta6_shape_values(brick8.PENTA6_GAUSS_POINTS - step)
            ) / (2 * h)
            np.testing.assert_allclose(dN[:, :, k], fd, atol=1e-9)
        # They reproduce a linear field: the coordinates of the points.
        np.testing.assert_allclose(N @ NODES_RST, brick8.PENTA6_GAUSS_POINTS, atol=1e-15)

    def test_mass_of_one_element(self):
        """The six-point rule integrates the products N_a N_b of a right
        prism exactly: the total is density times volume, and the mass of a
        node pair is the triangle's (1/12, or 1/24 off the diagonal) times
        the line's (1/3, or 1/6) times density times twice the area times
        the height... checked through the totals and the symmetry."""
        X = np.array([(0, 0, 0), (2, 0, 0), (0, 1, 0), (0, 0, 3), (2, 0, 3), (0, 1, 3)], dtype=float)[None]
        mass = brick8.consistent_mass(X, DENSITY, "penta6")[0]
        volume = 0.5 * 2 * 1 * 3
        np.testing.assert_allclose(mass.sum(), DENSITY * volume, rtol=1e-14)
        np.testing.assert_allclose(mass, mass.T, atol=1e-16)
        np.testing.assert_allclose(mass.sum(axis=1), DENSITY * volume / 6, rtol=1e-14)
        # Triangle (2 1 1; 1 2 1; 1 1 2) A / 12 times line (2 1; 1 2) h / 6.
        triangle = (np.ones((3, 3)) + np.eye(3)) / 12.0
        line = np.array([[2.0, 1.0], [1.0, 2.0]]) * 3.0 / 6.0
        np.testing.assert_allclose(mass, DENSITY * np.kron(line, triangle), rtol=1e-13)


class OneElementTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.X = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1)], dtype=float)
        self.X += 0.1 * rng.uniform(-1, 1, size=(6, 3))  # not a right prism
        self.model = one_wedge(self.X)
        self.system = build_system(self.model, device=DEVICE)
        self.term = self.system.terms[0]

    def at(self, u_nodes):
        u = np.zeros((self.system.n, 3))
        u[self.system.fields.entries_of("displacement", np.arange(6))] = u_nodes
        state = State(0.0, wp.array(u, dtype=wp.vec3d, device=DEVICE))
        self.system.update(state)
        return state

    def test_it_is_the_wedge_kernel(self):
        self.assertIsInstance(self.term, BrickDomain)
        self.assertEqual((self.term.element, self.term.nodes, self.term.points), ("penta6", 6, 6))
        self.assertEqual(self.term.block_count, 36)

    def test_stress_of_a_homogeneous_deformation(self):
        """u = (F - 1) X for a general F: the same Cauchy stress at the six
        points, FEBio's neo-Hookean, and nodal forces that are in balance
        and do the work of that stress: sum_a f_a (x) x_a = sigma v."""
        F = np.eye(3) + np.array([[0.10, 0.05, -0.03], [0.02, -0.08, 0.04], [-0.06, 0.03, 0.12]])
        state = self.at(self.X @ F.T - self.X)
        sigma = self.term.plot("stress")[0]
        expected = neo_hookean_stress(F)
        for q in range(6):
            np.testing.assert_allclose(sigma[q], expected, atol=1e-13)
        residual = wp.zeros(self.system.n, dtype=wp.vec3d, device=DEVICE)
        self.term.residual(state, None, residual)
        force = -residual.numpy()[self.system.fields.entries_of("displacement", np.arange(6))]
        np.testing.assert_allclose(force.sum(axis=0), 0.0, atol=1e-14)
        x = self.X @ F.T
        edges = self.X[[1, 2, 3]] - self.X[0]
        # Not a right prism: its volume from the rule, which is exact for it
        # only to the accuracy of the rule; the identity below holds with
        # the rule's own volume.
        volume = float(self.term.w.numpy()[0].sum())
        self.assertAlmostEqual(volume / np.linalg.det(F), abs(np.linalg.det(edges)) / 2, delta=0.05)
        np.testing.assert_allclose(np.einsum("ai,aj->ij", force, x), expected * volume, atol=1e-13)

    def test_tangent_is_minus_the_derivative_of_the_residual(self):
        rng = np.random.default_rng(1)
        u = 0.05 * rng.normal(size=(6, 3))
        state = self.at(u)
        self.system.tangent(state, exact=True)
        K = dense(self.system.matrix())
        entries = self.system.fields.entries_of("displacement", np.arange(6))
        h = 1e-6
        for a in range(6):
            for c in range(3):
                du = np.zeros((6, 3))
                du[a, c] = h
                Rp = self.system.residual(self.at(u + du)).numpy().reshape(-1)
                Rm = self.system.residual(self.at(u - du)).numpy().reshape(-1)
                np.testing.assert_allclose(K[:, 3 * entries[a] + c], -(Rp - Rm) / (2 * h), atol=1e-7 * abs(K).max())
        self.assertGreater(abs(K).max(), 1e-2)
        np.testing.assert_allclose(K, K.T, atol=1e-12 * abs(K).max())

    def test_inverted_element_is_reported(self):
        from febio_warp.materials.status import NEGATIVE_JACOBIAN

        u = np.zeros((6, 3))
        u[3:, 2] = -1.5  # the top face pushed through the bottom one
        u_all = np.zeros((self.system.n, 3))
        u_all[self.system.fields.entries_of("displacement", np.arange(6))] = u
        self.assertEqual(
            self.term.update(State(0.0, wp.array(u_all, dtype=wp.vec3d, device=DEVICE))), NEGATIVE_JACOBIAN
        )


class CoverageTests(unittest.TestCase):
    def test_penta6_with_a_coupled_material_is_supported(self):
        for case in ("bk_penta6_block", "bk_penta6_dynamic"):
            with self.subTest(case):
                report = inspect_model(load(case)[1])
                self.assertTrue(report.runnable, msg=report.table())
                self.assertIn("elastic-solid, penta6", [e.febio_name for e in report.entries])

    def test_penta6_with_an_uncoupled_material_is_the_three_field_solid(self):
        """As FEBio chooses (FESolidDomainFactory); tests/test_three_field.py."""
        _, model = load("bk_penta6_block")
        _, other = load("bk_hgo_three_field")
        model.materials[0] = other.materials[0]
        model.domains[0].material = other.materials[0].name
        report = inspect_model(model)
        self.assertTrue(report.runnable, msg=report.table())
        self.assertIn("three-field-solid, penta6", [e.febio_name for e in report.entries])


class FebioAgreementTests(unittest.TestCase):
    def compare(self, case, tolerance):
        ref, model = load(case)
        results = run(build_system(model, device=DEVICE))
        get = {"ux": lambda s: s.displacement, "vx": lambda s: s.velocity, "sx": lambda s: s.stress["Part1"]}
        for rec in ref["records"]:
            logged = np.array(rec["values"])
            mine = np.stack([get[rec["data"][0]](s) for s in results.states]).reshape(logged.shape)
            with self.subTest(case=case, record=rec["data"][0]):
                self.assertGreater(abs(logged).max(), 0.05)
                np.testing.assert_allclose(mine, logged, rtol=0, atol=tolerance * abs(logged).max())
        return results

    def test_block_under_a_nodal_force_and_a_body_force(self):
        """Displacement and stress of every node and element at every state
        against FEBio (4.13.0 at e4df3f8), to 1e-9 of the largest value
        (measured 2e-12 and 4e-12), in FEBio's 30 iterations. Every node
        above the base is free, so this holds the size of the internal
        force and, through the body force, the row sums of the mass."""
        results = self.compare("bk_penta6_block", 1e-9)
        self.assertEqual(sum(s.iterations for s in results.states), 30)

    @comprehensive_tier("100 dynamic steps of the penta6 block against FEBio; a few seconds")
    def test_dynamic_block_with_mass_damping(self):
        """The same in a dynamic step with the loads stepped on at time
        zero and mass damping: displacement, velocity and stress over 100
        steps, to 1e-7 of the largest value (measured 4e-9; FEBio converges
        each step to dtol 1e-7). The consistent mass of the wedges."""
        self.compare("bk_penta6_dynamic", 1e-7)


class GradientTests(unittest.TestCase):
    def test_adjoint_gradient_matches_finite_differences(self):
        """Every parameter of the system (the material parameters, the
        nodal force, the body force vector) on the static block, against
        central differences."""
        from febio_warp.sensitivity.check import check_parameter_gradients

        _, model = load("bk_penta6_block")
        model.steps[0].control.child("solver").set("dtol", 1e-11)
        system = build_system(model, device=DEVICE)
        node = system.fields.entries_of("displacement", model.mesh.node_index([27]))[0]

        def output(u):
            dJ = np.zeros_like(u)
            dJ[node, 0] = 1.0
            dJ[node, 2] = 1.0
            return float(u[node, 0] + u[node, 2]), dJ

        rows = check_parameter_gradients(system, output, rel_step=1e-4, entries=3)
        self.assertGreater(len(rows), 3)
        largest = max(abs(r.finite_difference) for r in rows)
        self.assertGreater(largest, 1e-2)
        for r in rows:
            self.assertLess(abs(r.adjoint - r.finite_difference), 1e-5 * largest, msg=f"{r.parameter}{r.index}")


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
