"""Solid domain on warp.fem (hex8, tet4), against the dedicated brick domain,
FEBio results, and the gradient checker."""

import os
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.io import read_feb

ROOT = os.path.join(os.path.dirname(__file__), "..")
SINGLE = os.path.join(ROOT, "references", "single_element")
SMALL = os.path.join(ROOT, "references", "small_meshes")

try:
    import warp as wp

    wp.config.quiet = True
    HAVE_WARP = True
except ImportError:
    HAVE_WARP = False


def febio_log(path, states, columns):
    with open(path) as f:
        rows = [line.split() for line in f if not line.startswith("*")]
    return np.array(rows, dtype=float)[:, 1:].reshape(states, -1, columns)


def build(folder, name, solids="dedicated"):
    from febio_warp.analysis.steps import build_system

    return build_system(read_feb(os.path.join(folder, name + ".feb")), device=DEVICE, solids=solids)


def compare_with_febio(test, folder, name, system, tol=1e-10):
    from febio_warp.analysis.steps import run

    results = run(system)
    n = len(results.states)
    u_ref = febio_log(os.path.join(folder, "febio", name + "_nodes.txt"), n, 3)
    s_ref = febio_log(os.path.join(folder, "febio", name + "_elements.txt"), n, 6)
    u = np.stack([s.displacement for s in results.states])
    s = np.stack([s.stress["Part1"] for s in results.states])
    test.assertLess(abs(u - u_ref).max() / abs(u_ref).max(), tol)
    test.assertLess(abs(s - s_ref).max() / abs(s_ref).max(), tol)


@unittest.skipUnless(HAVE_WARP, "Warp is not installed (pip install 'febio_warp[warp]')")
class FemSolidDomainTests(unittest.TestCase):
    def test_hex8_matches_the_dedicated_domain(self):
        """Two implementations of the same element: residual and tangent at a
        random state agree to rounding."""
        from febio_warp.assembly.system import State
        from febio_warp.elements.brick_domain import BrickDomain
        from febio_warp.elements.fem_domain import FemSolidDomain
        from febio_warp.solvers.linear.warp_linear import dense

        a = build(SMALL, "hex_block")
        b = build(SMALL, "hex_block", solids="warp.fem")
        self.assertIsInstance(a.terms[0], BrickDomain)
        self.assertIsInstance(b.terms[0], FemSolidDomain)
        u = 0.03 * np.random.default_rng(0).standard_normal((a.n, 3))
        out = []
        for system in (a, b):
            state = State(0.0, wp.array(u, dtype=wp.vec3d, device=DEVICE))
            system.update(state)
            R = system.residual(state).numpy()
            system.tangent(state)
            out.append((R, dense(system.matrix())))
        (Ra, Ka), (Rb, Kb) = out
        self.assertLess(abs(Ra - Rb).max() / abs(Ra).max(), 1e-12)
        self.assertLess(abs(Ka - Kb).max() / abs(Ka).max(), 1e-12)

    def test_internal_force_of_a_homogeneous_stretch_has_the_closed_form(self):
        """The size of the internal force, which the stored static cases do
        not show: in them every loaded component is prescribed, so the
        solution and the stresses are the same whatever factor multiplies
        the internal force of the part, and no reaction force is compared.

        A unit cube of six tet4, or of one hex8, stretched along z with no
        lateral strain. The stress is uniform, so the internal forces of the
        top nodes sum to the Cauchy stress sigma_zz times the area of the
        top face, 1. FEBio's neo-Hookean has sigma = mu / J (b - 1) +
        lambda ln J / J 1.

        tet4 gave 3/4 of this until November 30, 2026: the one-point rule
        warp.fem builds for a tetrahedron has 3/4 of the volume as its
        weight (FemSolidDomain, where the rule is now FEBio's FE_TET4G1,
        given explicitly). It showed against FEBio in the first dynamic
        tet4 case, where the internal force stands against the inertia
        (tests/test_tet4_mass.py)."""
        from febio_warp.assembly.system import State
        from febio_warp.elements.fem_domain import FemSolidDomain

        stretch = 1.2
        E, v = 1.0, 0.3  # of both inputs
        mu, lam = E / (2 * (1 + v)), E * v / ((1 + v) * (1 - 2 * v))
        sigma_zz = mu / stretch * (stretch**2 - 1) + lam * np.log(stretch) / stretch
        cube = np.array(
            [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], dtype=float
        )
        for folder, name in ((SMALL, "tet4_block"), (SINGLE, "hex8_neo_hookean")):
            with self.subTest(name):
                from febio_warp.analysis.steps import build_system

                model = read_feb(os.path.join(folder, name + ".feb"))
                model.mesh.nodes[:] = cube
                system = build_system(model, device=DEVICE, solids="warp.fem")
                self.assertIsInstance(system.terms[0], FemSolidDomain)
                u = cube * [0.0, 0.0, stretch - 1.0]
                state = State(1.0, wp.array(u, dtype=wp.vec3d, device=DEVICE))
                system.update(state)
                residual = wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE)
                system.terms[0].residual(state, None, residual)
                force = -residual.numpy()  # the residual is external less internal
                np.testing.assert_allclose(force[4:, 2].sum(), sigma_zz, rtol=1e-13)
                np.testing.assert_allclose(force.sum(axis=0), 0.0, atol=1e-14)
                # The stiffness is integrated by the same rule, so it has
                # the same factor; the rule gives the cube its volume.
                self.assertAlmostEqual(float(system.terms[0].element_volume().sum()), 1.0, places=13)

    def test_hex8_agrees_with_febio(self):
        for folder, name in ((SINGLE, "hex8_neo_hookean"), (SMALL, "hex_block")):
            with self.subTest(name):
                compare_with_febio(self, folder, name, build(folder, name, solids="warp.fem"))

    def test_tet4_agrees_with_febio(self):
        """tet4 through warp.fem, which was its only route until December
        2, 2026; the dedicated kernels beside it: tests/test_tet4_dedicated.py."""
        from febio_warp.elements.fem_domain import FemSolidDomain

        system = build(SMALL, "tet4_block", solids="warp.fem")
        self.assertIsInstance(system.terms[0], FemSolidDomain)
        self.assertEqual(system.terms[0].element_type, "tet4")
        compare_with_febio(self, SMALL, "tet4_block", system)

    def test_gradients_through_warp_fem(self):
        """The adjoint's reverse pass goes through warp.fem's integration."""
        from febio_warp.sensitivity.check import check_parameter_gradients

        system = build(SINGLE, "hex8_pressure", solids="warp.fem")
        top = system.fields.entries_of("displacement", [4, 5, 6, 7])

        def output(u):
            dJ_du = np.zeros_like(u)
            dJ_du[top, 2] = 0.25
            return u[top, 2].mean(), dJ_du

        rows = check_parameter_gradients(system, output)
        self.assertEqual(len(rows), 3)
        for r in rows:
            self.assertGreater(abs(r.finite_difference), 1e-2)
            self.assertLess(r.relative_error, 1e-6)


if __name__ == "__main__":
    unittest.main()
