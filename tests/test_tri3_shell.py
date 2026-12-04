# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""tri3 shells: FEBio's three-node shell as the wedge of its two faces
(elements/brick_domain.py).

FEBio counterpart: FEElasticShellDomain on FEShellTri3G6, whose six points
are those of penta6. The position through the thickness is interpolated
between the back face and the front face of the element, which are the two
triangles of a six-node wedge.

Here: one element against the closed form of a homogeneous deformation and
against the penta6 solid on the same six nodes; the tangent; the shell
thickness output; the coverage report. Against FEBio on `sh_tri3_patch`
(static) and `sh_tri3_dynamic` (with mass damping) of
references/small_problems: a curved patch of 18 elements under a nodal
force and a body force.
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
from febio_warp.elements.brick_domain import BrickDomain
from febio_warp.io import read_feb
from febio_warp.solvers.linear.warp_linear import dense

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
E_MODULUS, POISSON, THICKNESS = 1.0, 0.3, 0.1  # of the inputs


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def one_triangle():
    """The static input cut down to one flat element in the plane z = 0:
    (0,0), (1,0), (0,1). Nothing is constrained and nothing is loaded."""
    _, model = load("sh_tri3_patch")
    model.mesh.nodes[:3] = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    block = model.mesh.blocks[0]
    block.connectivity = np.arange(3, dtype=np.int32)[None]
    block.ids = block.ids[:1]
    model.boundary.clear()
    model.loads.clear()
    return model


def neo_hookean_stress(F):
    mu = E_MODULUS / (2 * (1 + POISSON))
    lam = E_MODULUS * POISSON / ((1 + POISSON) * (1 - 2 * POISSON))
    J = np.linalg.det(F)
    return mu / J * (F @ F.T - np.eye(3)) + lam * np.log(J) / J * np.eye(3)


class OneElementTests(unittest.TestCase):
    def setUp(self):
        self.model = one_triangle()
        self.system = build_system(self.model, device=DEVICE)
        self.term = self.system.terms[0]
        fields = self.system.fields
        self.front = fields.entries_of("displacement", np.arange(3))
        self.back = fields.entries_of("shell displacement", np.arange(3))
        # The wedge of the two faces: the front face at the nodes, the back
        # face a thickness below it (the director of a flat element is its
        # normal times the thickness).
        X = self.model.mesh.nodes[:3]
        self.X_front, self.X_back = X, X - [0.0, 0.0, THICKNESS]

    def state_of(self, F):
        """Both faces moved by the homogeneous deformation F."""
        u = np.zeros((self.system.n, 3))
        u[self.front] = self.X_front @ F.T - self.X_front
        u[self.back] = self.X_back @ F.T - self.X_back
        state = State(0.0, wp.array(u, dtype=wp.vec3d, device=DEVICE))
        self.system.update(state)
        return state

    def test_it_is_the_wedge_kernel_as_a_shell(self):
        self.assertIsInstance(self.term, BrickDomain)
        self.assertEqual((self.term.febio_type, self.term.element_type), ("elastic-shell", "tri3"))
        self.assertEqual((self.term.nodes, self.term.points, self.term.block_count), (6, 6, 36))
        # Nodes 0..2 of the wedge are the back face, on the shell
        # displacement; 3..5 the front face, on the displacement.
        emap = self.term.emap.numpy()[0]
        np.testing.assert_array_equal(emap[:3], self.back)
        np.testing.assert_array_equal(emap[3:], self.front)
        np.testing.assert_allclose(self.term.X.numpy()[0], np.concatenate([self.X_back, self.X_front]), atol=1e-15)

    def test_stress_of_a_homogeneous_deformation(self):
        F = np.eye(3) + np.array([[0.08, 0.03, -0.02], [0.01, -0.05, 0.04], [-0.03, 0.02, 0.10]])
        state = self.state_of(F)
        sigma = self.term.plot("stress")[0]
        for q in range(6):
            np.testing.assert_allclose(sigma[q], neo_hookean_stress(F), atol=1e-13)
        # The volume of the element is its area times its thickness, times J.
        volume = float(self.term.w.numpy()[0].sum())
        self.assertAlmostEqual(volume, 0.5 * THICKNESS * np.linalg.det(F), places=14)
        residual = wp.zeros(self.system.n, dtype=wp.vec3d, device=DEVICE)
        self.term.residual(state, None, residual)
        force = -residual.numpy()
        np.testing.assert_allclose(force.sum(axis=0), 0.0, atol=1e-15)
        x = np.zeros((self.system.n, 3))
        x[self.front], x[self.back] = self.X_front @ F.T, self.X_back @ F.T
        np.testing.assert_allclose(np.einsum("ai,aj->ij", force, x), neo_hookean_stress(F) * volume, atol=1e-14)

    def test_tangent_is_minus_the_derivative_of_the_residual(self):
        rng = np.random.default_rng(0)
        u0 = 0.02 * rng.normal(size=(self.system.n, 3))
        touched = np.concatenate([self.front, self.back])

        def residual(u):
            state = State(0.0, wp.array(u, dtype=wp.vec3d, device=DEVICE))
            self.system.update(state)
            return state, self.system.residual(state).numpy().reshape(-1)

        state, _ = residual(u0)
        self.system.tangent(state, exact=True)
        K = dense(self.system.matrix())
        h = 1e-6
        for entry in touched:
            for c in range(3):
                du = np.zeros_like(u0)
                du[entry, c] = h
                column = -(residual(u0 + du)[1] - residual(u0 - du)[1]) / (2 * h)
                np.testing.assert_allclose(K[:, 3 * entry + c], column, atol=1e-7 * abs(K).max())
        self.assertGreater(abs(K).max(), 1e-3)

    def test_shell_thickness_is_the_length_of_the_current_director(self):
        stretch = np.diag([1.0, 1.0, 1.3])
        state = self.state_of(stretch)
        thickness = self.term.plot("shell thickness", state)
        self.assertEqual(thickness.shape, (1, 3))
        np.testing.assert_allclose(thickness, 1.3 * THICKNESS, rtol=1e-14)


class CoverageTests(unittest.TestCase):
    def test_tri3_shells_are_supported(self):
        for case in ("sh_tri3_patch", "sh_tri3_dynamic"):
            with self.subTest(case):
                report = inspect_model(load(case)[1])
                self.assertTrue(report.runnable, msg=report.table())
                self.assertIn("elastic-shell, tri3", [e.febio_name for e in report.entries])

    def test_another_shell_formulation_on_tri3_is_refused(self):
        _, model = load("sh_tri3_patch")
        model.domains[0].params.attrs["type"] = "elastic-shell-eas"
        self.assertFalse(inspect_model(model).runnable)


class FebioAgreementTests(unittest.TestCase):
    def compare(self, case, tolerance):
        ref, model = load(case)
        results = run(build_system(model, device=DEVICE))
        get = {"ux": lambda s: s.displacement, "vx": lambda s: s.velocity, "sx": lambda s: s.stress["Part1"]}
        for rec in ref["records"]:
            logged = np.array(rec["values"])
            mine = np.stack([get[rec["data"][0]](s) for s in results.states]).reshape(logged.shape)
            with self.subTest(case=case, record=rec["data"][0]):
                self.assertGreater(abs(logged).max(), 0.01)
                np.testing.assert_allclose(mine, logged, rtol=0, atol=tolerance * abs(logged).max())
        return results

    def test_curved_patch_under_a_nodal_force_and_a_body_force(self):
        """Displacement of every node and stress of every element at every
        state against FEBio (4.13.0 at e4df3f8), to 1e-9 of the largest
        value (measured 1e-12 and 9e-13), in FEBio's 41 iterations. The
        free edge moves by a third of the patch's size; every node off the
        clamped edge is free on both faces, so this holds the size of the
        internal force and, through the body force, the mass."""
        results = self.compare("sh_tri3_patch", 1e-9)
        self.assertEqual(sum(s.iterations for s in results.states), 41)
        # The state at time zero has the thickness of the input at the
        # three nodes of each element.
        thickness = results.states[0].shell_thickness["Part1"]
        self.assertEqual(thickness.shape, (18, 3))
        np.testing.assert_allclose(thickness, THICKNESS)

    @comprehensive_tier("100 dynamic steps of the tri3 patch against FEBio; a few seconds")
    def test_dynamic_patch_with_mass_damping(self):
        """The same in a dynamic step with the loads stepped on at time
        zero and mass damping: displacement, velocity and stress over 100
        steps, to 1e-6 of the largest value (measured 4e-8; FEBio converges
        each step to dtol 1e-7). The consistent mass of the shell
        elements, and FEBio's sign of the damping stiffness for a shell."""
        self.compare("sh_tri3_dynamic", 1e-6)


class GradientTests(unittest.TestCase):
    def test_adjoint_gradient_matches_finite_differences(self):
        from febio_warp.sensitivity.check import check_parameter_gradients

        _, model = load("sh_tri3_patch")
        model.steps[0].control.child("solver").set("dtol", 1e-11)
        system = build_system(model, device=DEVICE)
        node = system.fields.entries_of("displacement", model.mesh.node_index([16]))[0]

        def output(u):
            dJ = np.zeros_like(u)
            dJ[node, 2] = 1.0
            return float(u[node, 2]), dJ

        rows = check_parameter_gradients(system, output, rel_step=1e-4, entries=3)
        self.assertGreater(len(rows), 3)
        largest = max(abs(r.finite_difference) for r in rows)
        self.assertGreater(largest, 1e-2)
        for r in rows:
            self.assertLess(abs(r.adjoint - r.finite_difference), 1e-5 * largest, msg=f"{r.parameter}{r.index}")


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
