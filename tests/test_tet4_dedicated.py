# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""tet4 solids on the dedicated kernels (elements/brick_domain.py with the
tet4 tables of elements/brick8.py), with warp.fem as the second route.

FEBio counterpart: FEElasticSolidDomain on FETet4G1, FEBio's default rule for
tet4 (FEBioXML/FEModelBuilder.cpp): shape functions (1 - r - s - t, r, s, t)
(FETet4, FECore/FESolidElementShape.cpp), one point at r = s = t = 1/4 with
weight 1/6 (FECore/FEElementTraits.cpp). The mass is integrated at the same
point (FEElasticSolidDomain::MassMatrix), so every entry of an element's mass
is density V / 16.

Here:

    tables      the point, the weight, the shape functions and their
                derivatives; FEBio's node order gives a positive volume
    one tet     stress and nodal forces of one element against the closed
                form (the deformation gradient of a tet4 is one constant)
    two routes  `solids="dedicated"` (the default) and `solids="warp.fem"`
                on a distorted mesh at a random state: residual, tangent,
                stress, relative volume and mass agree to round-off
    FEBio       the three stored tet4 references, on both routes, with
                FEBio's steps and iterations; `tangent_scale` on a tet4 part,
                which the dedicated route applies as FEBio does
    tangent     the assembled tangent against differences of the residual
                and against a tape, at the end of a tet4 run
    gradients   the adjoint gradient of a displacement with respect to the
                material parameters against central differences, both routes
    outputs     Lagrange strain of a tet4 part against the closed form

FEBio's counts below are from FEBio 4.13.0 at commit e4df3f8 (the pinned
build: source, GCC 11.5, no MKL, skyline solver, one thread), run on
December 2, 2026 on the inputs named; the stored references are from the
same build.
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import DEFAULTS, FEBIO, FEBIO_4_13
from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.assembly.coloring import check_tangent
from febio_warp.assembly.system import State
from febio_warp.elements import brick8
from febio_warp.elements.brick_domain import BrickDomain
from febio_warp.elements.fem_domain import FemSolidDomain
from febio_warp.io import read_feb
from febio_warp.loads import body_force
from febio_warp.sensitivity.check import check_parameter_gradients
from febio_warp.solvers.linear.warp_linear import dense

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
SMALL = ROOT / "references" / "small_meshes"
ROUTES = {"dedicated": BrickDomain, "warp.fem": FemSolidDomain}
E_MODULUS, POISSON = 1.0, 0.3  # neo-Hookean of the inputs


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def tet_volumes(X):
    """Signed volume of each tet of (E, 4, 3) positions: positive in FEBio's
    node order."""
    return np.linalg.det(X[:, 1:] - X[:, :1]) / 6.0


def distorted(model, amplitude=0.08, seed=5):
    """The model with every node moved by a random vector, so that no two
    elements are alike; the elements keep a positive volume."""
    model.mesh.nodes += amplitude * np.random.default_rng(seed).uniform(-1.0, 1.0, size=model.mesh.nodes.shape)
    volumes = tet_volumes(model.mesh.nodes[model.mesh.blocks[0].connectivity])
    assert volumes.min() > 0.03, volumes
    return model


def neo_hookean_stress(F):
    """FEBio's neo-Hookean: sigma = mu / J (b - 1) + lambda ln J / J 1."""
    mu = E_MODULUS / (2 * (1 + POISSON))
    lam = E_MODULUS * POISSON / ((1 + POISSON) * (1 - 2 * POISSON))
    J = np.linalg.det(F)
    return mu / J * (F @ F.T - np.eye(3)) + lam * np.log(J) / J * np.eye(3)


def deformation_gradients(X, x):
    """F of each tet from its node positions: x_i - x_0 = F (X_i - X_0)."""
    edges = lambda p: np.stack([p[:, k] - p[:, 0] for k in (1, 2, 3)], axis=2)
    return edges(x) @ np.linalg.inv(edges(X))


def scalar_mass(system):
    """The system's mass as (n, n) numbers: its 3x3 blocks are a number times
    the identity, so the x-x entries hold it."""
    state = system.state()
    system.update(state)
    system.tangent(state)  # places the blocks
    system.mass_matrix()  # leaves the mass in the block buffer
    n = system.n
    return dense(system.matrix()).reshape(n, 3, n, 3)[:, 0, :, 0]


def iterations_of(results):
    return [s.iterations for s in results.states[1:]]


class TableTests(unittest.TestCase):
    def test_the_rule_is_FETet4G1(self):
        np.testing.assert_array_equal(brick8.TET4_GAUSS_POINTS, [[0.25, 0.25, 0.25]])
        np.testing.assert_array_equal(brick8.TET4_GAUSS_WEIGHTS, [1.0 / 6.0])
        N, dN, weights = brick8.element_tables("tet4")
        self.assertEqual((N.shape, dN.shape, weights.shape), ((1, 4), (1, 4, 3), (1,)))
        # Every shape function is 1/4 at the centroid.
        np.testing.assert_array_equal(N, 0.25)

    def test_shape_functions_are_those_of_FETet4(self):
        """N = (1 - r - s - t, r, s, t): one at its own node and zero at the
        others, a partition of unity, with constant derivatives that are the
        differences of the values."""
        corners = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], dtype=float)
        np.testing.assert_array_equal(brick8.tet4_shape_values(corners), np.eye(4))
        points = np.random.default_rng(0).uniform(0.0, 0.25, size=(5, 3))
        N = brick8.tet4_shape_values(points)
        np.testing.assert_allclose(N.sum(axis=1), 1.0, rtol=1e-15)
        dN = brick8.tet4_shape_derivatives(points)
        self.assertEqual(dN.shape, (5, 4, 3))
        np.testing.assert_array_equal(dN[0], [(-1, -1, -1), (1, 0, 0), (0, 1, 0), (0, 0, 1)])
        np.testing.assert_array_equal(dN, np.repeat(dN[:1], 5, axis=0))
        for k in range(3):
            step = np.zeros(3)
            step[k] = 0.125
            np.testing.assert_allclose(
                (brick8.tet4_shape_values(points + step) - N) / 0.125, dN[:, :, k], rtol=0, atol=1e-14
            )

    def test_the_rule_gives_the_volume_in_febio_node_order(self):
        """det(J0) w is the element volume, positive for the elements of the
        stored inputs as FEBio numbers them."""
        model = read_feb(SMALL / "tet4_block.feb")
        X = model.mesh.nodes[model.mesh.blocks[0].connectivity]
        _, dN, weights = brick8.element_tables("tet4")
        J0 = np.einsum("eia,qib->eqab", X, dN)
        volume = (np.linalg.det(J0) * weights).sum(axis=1)
        self.assertGreater(volume.min(), 0.1)
        np.testing.assert_allclose(volume, tet_volumes(X), rtol=1e-14)

    def test_mass_is_density_volume_over_sixteen(self):
        """FEBio's mass of a tet4 at its one point, and not the textbook
        consistent mass (density V / 10 on the diagonal)."""
        X = distorted(read_feb(SMALL / "tet4_block.feb")).mesh.nodes
        X = X[read_feb(SMALL / "tet4_block.feb").mesh.blocks[0].connectivity]
        mass = brick8.consistent_mass(X, 2.0, "tet4")
        self.assertEqual(mass.shape, (len(X), 4, 4))
        np.testing.assert_allclose(mass, (2.0 * tet_volumes(X) / 16.0)[:, None, None] * np.ones((4, 4)), rtol=1e-14)


class OneTetTests(unittest.TestCase):
    """One element on the dedicated kernels against closed forms."""

    def setUp(self):
        model = distorted(read_feb(SMALL / "tet4_block.feb"))
        block = model.mesh.blocks[0]
        block.connectivity = block.connectivity[3:4]  # one of the six, not the first
        block.ids = block.ids[:1]
        model.boundary.clear()
        self.model = model
        self.system = build_system(model, device=DEVICE)
        self.term = self.system.terms[0]
        self.nodes = block.connectivity[0]

    def test_it_is_the_brick_domain_with_one_point(self):
        self.assertIsInstance(self.term, BrickDomain)
        self.assertEqual((self.term.element, self.term.element_type), ("tet4", "tet4"))
        self.assertEqual((self.term.nodes, self.term.points, self.term.count), (4, 1, 1))

    def test_stress_and_nodal_forces_have_the_closed_form(self):
        """sigma of FEBio's neo-Hookean at the one F of the element, and
        f_i = sigma grad N_i v with v the current volume: grad N_i is the
        i-th row of the inverse of [1 x_i] (N_i is linear and is 1 at node
        i and 0 at the others)."""
        rng = np.random.default_rng(2)
        u = np.zeros((self.system.n, 3))
        u[:] = 0.1 * rng.normal(size=u.shape)
        state = State(1.0, wp.array(u, dtype=wp.vec3d, device=DEVICE))
        self.system.update(state)
        entries = self.system.fields.entries_of("displacement", self.nodes)
        X = self.model.mesh.nodes[self.nodes][None]
        x = X + u[entries][None]
        F = deformation_gradients(X, x)[0]
        sigma = neo_hookean_stress(F)
        self.assertGreater(abs(sigma).max(), 0.01)
        np.testing.assert_allclose(self.term.plot("stress")[0, 0], sigma, rtol=0, atol=1e-13)
        np.testing.assert_allclose(self.term.plot("relative volume", state)[0, 0], np.linalg.det(F), rtol=1e-13)
        gradients = np.linalg.inv(np.hstack([np.ones((4, 1)), x[0]]))[1:].T  # (4, 3)
        force = (sigma @ gradients.T).T * tet_volumes(x)[0]
        residual = wp.zeros(self.system.n, dtype=wp.vec3d, device=DEVICE)
        self.term.residual(state, None, residual)
        np.testing.assert_allclose(-residual.numpy()[entries], force, rtol=0, atol=1e-14)
        np.testing.assert_allclose(residual.numpy().sum(axis=0), 0.0, atol=1e-15)

    def test_an_inverted_element_is_reported(self):
        """FEBio throws NegativeJacobian; the kernel writes a status, which
        the system raises as a SolveError (the step is then cut)."""
        from febio_warp.assembly.system import SolveError
        from febio_warp.materials.status import NEGATIVE_JACOBIAN

        entries = self.system.fields.entries_of("displacement", self.nodes)
        X = self.model.mesh.nodes[self.nodes]
        u = np.zeros((self.system.n, 3))
        # Node 3 through the face of the other three.
        normal = np.cross(X[1] - X[0], X[2] - X[0])
        u[entries[3]] = -2.0 * np.dot(X[3] - X[0], normal) / np.dot(normal, normal) * normal
        state = State(1.0, wp.array(u, dtype=wp.vec3d, device=DEVICE))
        self.assertEqual(self.term.update(state), NEGATIVE_JACOBIAN)
        with self.assertRaises(SolveError):
            self.system.update(state)


class SelectionTests(unittest.TestCase):
    def test_the_dedicated_kernels_are_the_default_and_febio_value(self):
        self.assertEqual((DEFAULTS["solids"], FEBIO["solids"]), ("dedicated", "dedicated"))
        model = read_feb(SMALL / "tet4_block.feb")
        self.assertIsInstance(build_system(model, device=DEVICE).terms[0], BrickDomain)
        for solids, kind in ROUTES.items():
            with self.subTest(solids=solids):
                system = build_system(read_feb(SMALL / "tet4_block.feb"), device=DEVICE, solids=solids)
                self.assertIsInstance(system.terms[0], kind)
                self.assertEqual(system.terms[0].element_type, "tet4")
                self.assertEqual(system.choices["solids"], solids)

    def test_the_coverage_report_accepts_tet4(self):
        for path in (SMALL / "tet4_block.feb", CASES / "inputs" / "bk_tet4_mass_damping.feb"):
            report = inspect_model(read_feb(path))
            self.assertTrue(report.runnable, msg=report.table())


class TwoRoutesTests(unittest.TestCase):
    """The dedicated kernels and warp.fem are two implementations of the same
    element with the same rule: at any state they give the same numbers, to
    the round-off of sums taken in another order (measured on CPU and on CUDA,
    of the largest entry: at most 1e-15 for the tangent, 4e-15 for the
    stress and 2e-16 for the mass)."""

    def systems(self, model_of):
        built = {}
        for solids, kind in ROUTES.items():
            built[solids] = build_system(model_of(), device=DEVICE, solids=solids)
            self.assertIsInstance(built[solids].terms[0], kind)
        return built

    def test_residual_tangent_stress_and_volume_on_a_distorted_mesh(self):
        systems = self.systems(lambda: distorted(read_feb(SMALL / "tet4_block.feb")))
        n = systems["dedicated"].n
        u = 0.05 * np.random.default_rng(1).standard_normal((n, 3))
        out = {}
        for solids, system in systems.items():
            state = State(1.0, wp.array(u, dtype=wp.vec3d, device=DEVICE))
            system.update(state)
            R = system.residual(state).numpy().copy()
            system.tangent(state, exact=True)
            K = dense(system.matrix())
            term = system.terms[0]
            J = term.plot("relative volume", state) if solids == "dedicated" else term.plot("relative volume")
            out[solids] = (R, K, np.array(term.plot("stress")), np.array(J))
        (Ra, Ka, sa, Ja), (Rb, Kb, sb, Jb) = out["dedicated"], out["warp.fem"]
        self.assertGreater(abs(Ra).max(), 1e-3)
        self.assertGreater(abs(Ja - 1.0).max(), 1e-2)  # the elements are strained, each differently
        self.assertGreater(np.ptp(Ja), 1e-2)
        np.testing.assert_allclose(Ra, Rb, rtol=0, atol=1e-13 * abs(Rb).max())
        np.testing.assert_allclose(Ka, Kb, rtol=0, atol=1e-13 * abs(Kb).max())
        np.testing.assert_allclose(sa, sb, rtol=0, atol=1e-13 * abs(sb).max())
        np.testing.assert_allclose(Ja, Jb, rtol=1e-13)
        # The tangent is symmetric (a hyperelastic solid, no follower load).
        np.testing.assert_allclose(Ka, Ka.T, rtol=0, atol=1e-13 * abs(Ka).max())

    def test_mass_and_the_row_sums_a_body_force_acts_through(self):
        def model_of():
            return distorted(read_feb(CASES / "inputs" / "bk_tet4_mass_damping.feb"))

        systems = self.systems(model_of)
        masses = {solids: scalar_mass(system) for solids, system in systems.items()}
        model = model_of()
        conn = model.mesh.blocks[0].connectivity
        volumes = tet_volumes(model.mesh.nodes[conn])
        density = 2.0  # of the input
        # Against an assembly written out here, element by element.
        expected = np.zeros_like(masses["dedicated"])
        for volume, e in zip(volumes, systems["dedicated"].fields.entries_of("displacement", conn)):
            expected[np.ix_(e, e)] += density * volume / 16.0
        for solids, M in masses.items():
            with self.subTest(solids=solids):
                np.testing.assert_allclose(M, expected, rtol=0, atol=1e-14 * abs(expected).max())
                np.testing.assert_allclose(M.sum(), density * volumes.sum(), rtol=1e-13)
                rows, sums = body_force.lumped_mass(systems[solids].terms[0])
                lumped = np.zeros(systems[solids].n)
                np.add.at(lumped, rows, sums)
                np.testing.assert_allclose(lumped, expected.sum(axis=1), rtol=1e-13)
        np.testing.assert_allclose(
            masses["dedicated"], masses["warp.fem"], rtol=0, atol=1e-14 * abs(masses["warp.fem"]).max()
        )


class FebioAgreementTests(unittest.TestCase):
    """The stored tet4 references on both routes, with FEBio's steps and
    iterations. Every input asks for full Newton (max_ups 0) and takes a few
    iterations per step, so the counts are compared exactly."""

    def compare_log(self, results, ref, part="Part1", tolerance=1e-9):
        get = {
            "ux": lambda s: s.displacement,
            "vx": lambda s: s.velocity,
            "sx": lambda s: np.asarray(s.stress[part]).reshape(-1, 6),
        }
        compared = 0
        for rec in ref["records"]:
            logged = np.array(rec["values"])
            mine = np.stack([get[rec["data"][0]](s) for s in results.states]).reshape(logged.shape)
            with self.subTest(record=rec["data"][0]):
                self.assertGreater(abs(logged).max(), 1e-3)
                np.testing.assert_allclose(mine, logged, rtol=0, atol=tolerance * abs(logged).max())
            compared += 1
        self.assertGreaterEqual(compared, 2)

    def test_block_with_a_prescribed_displacement(self):
        """references/small_meshes/tet4_block.feb: displacement and stress
        to 1e-10 of the largest value (FEBio converges to dtol 1e-8 with a
        quadratic last step), in FEBio's ten steps of three iterations."""
        for solids in ROUTES:
            with self.subTest(solids=solids):
                results = run(build_system(read_feb(SMALL / "tet4_block.feb"), device=DEVICE, solids=solids))
                self.assertEqual(iterations_of(results), [3] * 10)
                n = len(results.states)
                for name, columns, mine in (
                    ("nodes", 3, np.stack([s.displacement for s in results.states])),
                    ("elements", 6, np.stack([s.stress["Part1"] for s in results.states])),
                ):
                    with open(SMALL / "febio" / f"tet4_block_{name}.txt") as f:
                        rows = [line.split() for line in f if not line.startswith("*")]
                    logged = np.array(rows, dtype=float)[:, 1:].reshape(n, -1, columns)
                    np.testing.assert_allclose(mine, logged, rtol=0, atol=1e-10 * abs(logged).max())

    def test_block_under_pressure_on_its_tri3_faces(self):
        """bk_tet4_pressure: FEBio's 54 iterations, step by step."""
        for solids in ROUTES:
            with self.subTest(solids=solids):
                ref, model = load("bk_tet4_pressure")
                results = run(build_system(model, device=DEVICE, solids=solids))
                self.assertEqual(iterations_of(results), [4, 4, 5, 5, 5, 6, 6, 6, 6, 7])
                self.compare_log(results, ref)

    def dynamic_block(self, solids):
        """bk_tet4_mass_damping: inertia, mass damping and a body force all
        through the one-point mass. With the stiffness of mass damping of
        FEBio 4.13.0 (FEBIO_4_13), FEBio's 100 steps of six iterations; the
        tolerance is that of tests/test_tet4_mass.py."""
        ref, model = load("bk_tet4_mass_damping")
        results = run(build_system(model, device=DEVICE, **{**FEBIO_4_13, "solids": solids}))
        self.assertEqual(iterations_of(results), [6] * 100)
        self.compare_log(results, ref, tolerance=1e-8)

    def test_dynamic_block_with_damping_and_body_force(self):
        self.dynamic_block("dedicated")

    @comprehensive_tier("the dynamic tet4 block through warp.fem as well; about 10 s")
    def test_dynamic_block_through_warp_fem(self):
        self.dynamic_block("warp.fem")


def lee_sacks_block(tangent_scale):
    """references/small_meshes/tet4_block.feb with its material replaced by
    isotropic Lee-Sacks (c0 200, c1 2968.4, c2 0.2661, k 5000: the leaflet
    values of references/small_problems) and `tangent_scale`."""
    model = read_feb(SMALL / "tet4_block.feb")
    material = model.materials[0]
    material.type = "isotropic Lee-Sacks"
    material.params.attrs["type"] = material.type
    material.params.children = [c for c in material.params.children if c.tag == "density"]
    for tag, value in dict(c0=200, c1=2968.4, c2=0.2661, k=5000, tangent_scale=tangent_scale).items():
        material.params.set(tag, value)
    return model


class TangentScaleTests(unittest.TestCase):
    """FEBio's `tangent_scale` on a tet4 part: what the dedicated route adds
    for tet4. FEBio on the input of `lee_sacks_block` (the same build):

        tangent_scale 1      4 iterations in each of the 10 steps
        tangent_scale 1.25   11 11 10 10 9 9 9 8 8 8 (93)
        tangent_scale 2, 10  no convergence within max_refs in the first step
    """

    FEBIO_EXACT = [4] * 10
    FEBIO_SCALED = [11, 11, 10, 10, 9, 9, 9, 8, 8, 8]

    def test_the_dedicated_route_takes_febio_iterations_with_the_setting(self):
        """The counts within one per step: a count is a decision at a
        threshold, and with a tangent that is not the derivative the
        convergence is linear, so the last iteration of a step can fall on
        either side of it (measured: equal on CPU and on CUDA)."""
        system = build_system(lee_sacks_block(1.25), device=DEVICE)
        self.assertTrue(system.terms[0].apply_tangent_scale)
        self.assertEqual(system.terms[0].tangent_scale, 1.25)
        applied = run(system)
        counts = iterations_of(applied)
        self.assertEqual(len(counts), 10)
        self.assertLessEqual(max(abs(a - b) for a, b in zip(counts, self.FEBIO_SCALED)), 1)
        self.assertLessEqual(abs(sum(counts) - sum(self.FEBIO_SCALED)), 3)
        # Without it, and with the exact tangent asked for by name: the
        # iterations of the exact tangent, and the same state at the end.
        without = run(build_system(lee_sacks_block(1), device=DEVICE))
        exact = run(build_system(lee_sacks_block(1.25), device=DEVICE, material_tangent="exact"))
        self.assertEqual(iterations_of(without), self.FEBIO_EXACT)
        self.assertEqual(iterations_of(exact), self.FEBIO_EXACT)
        u = without.states[-1].displacement
        np.testing.assert_allclose(exact.states[-1].displacement, u, rtol=0, atol=1e-12 * abs(u).max())
        self.assertLess(abs(applied.states[-1].displacement - u).max(), 1e-6 * abs(u).max())

    def test_through_warp_fem_the_report_says_it_is_not_applied(self):
        system = build_system(lee_sacks_block(1.25), device=DEVICE, solids="warp.fem")
        (row,) = [e for e in system.report.entries if e.febio_name == "tangent_scale"]
        self.assertEqual(row.status, "no effect here")
        self.assertIn("tangent_scale 1.25 is not applied in this part", row.note)
        self.assertEqual(iterations_of(run(system)), self.FEBIO_EXACT)
        # The dedicated route has no such row.
        dedicated = build_system(lee_sacks_block(1.25), device=DEVICE)
        rows = [e for e in dedicated.report.entries if e.febio_name == "tangent_scale"]
        self.assertFalse([e for e in rows if e.status == "no effect here"])


class TangentTests(unittest.TestCase):
    def last_two(self, **options):
        _, model = load("bk_tet4_pressure")
        system = build_system(model, device=DEVICE, **options)
        _, states = run(system, keep_states=True)
        system.set_step(states[-1].step)
        return system, states[-1]

    def test_the_tangent_is_the_derivative_of_the_residual(self):
        """What tools/check_tangent.py runs, at the last state of
        bk_tet4_pressure (the solid and the follower pressure): against
        central differences to their truncation, and against reverse passes
        of a tape over the residual to round-off."""
        system, state = self.last_two()
        self.assertIsInstance(system.terms[0], BrickDomain)
        differences = check_tangent(system, state)
        self.assertGreater(differences.scale, 0.0)
        self.assertLess(differences.relative, 1e-7, msg=f"block {differences.block}")
        tape = check_tangent(system, state, method="tape")
        self.assertLess(tape.relative, 1e-12, msg=f"block {tape.block}")


class GradientTests(unittest.TestCase):
    def rows(self, solids, **options):
        _, model = load("bk_tet4_pressure")
        model.steps[0].control.child("solver").set("dtol", 1e-11)
        system = build_system(model, device=DEVICE, solids=solids)
        _, states = run(system, keep_states=True)
        u = states[-1].u.numpy()
        k = np.unravel_index(np.argmax(abs(u) * system.fields.free), u.shape)

        def output(u):
            dJ = np.zeros_like(u)
            dJ[k] = 1.0
            return float(u[k]), dJ

        return check_parameter_gradients(system, output, rel_step=1e-5, **options)

    def test_displacement_with_respect_to_the_material_parameters(self):
        """The adjoint gradient of the largest free displacement of the
        block under pressure, with respect to every material parameter (and
        the pressure), against central differences of the run (measured:
        within 3e-9 of the difference quotient, CPU and CUDA); and the same
        adjoint from both routes."""
        rows = {solids: self.rows(solids) for solids in ROUTES}
        for solids, checked in rows.items():
            with self.subTest(solids=solids):
                material = [r for r in checked if r.parameter.endswith("material")]
                self.assertGreaterEqual(len(material), 2)  # E and v at least
                self.assertIn("press.pressure", {r.parameter for r in checked})
                self.assertGreater(max(abs(r.finite_difference) for r in material), 1e-3)
                for r in checked:
                    scale = max(abs(r.finite_difference), 1e-9)
                    self.assertLess(
                        abs(r.adjoint - r.finite_difference) / scale, 1e-6, msg=f"{solids} {r.parameter}{r.index}"
                    )
        for a, b in zip(rows["dedicated"], rows["warp.fem"]):
            self.assertEqual((a.parameter, a.index), (b.parameter, b.index))
            self.assertAlmostEqual(a.adjoint, b.adjoint, delta=1e-9 * max(abs(b.adjoint), 1e-6))


class OutputTests(unittest.TestCase):
    def test_lagrange_strain_of_a_tet4_part_has_the_closed_form(self):
        """E = (F^T F - 1) / 2 at the one F of each element, FEBio's order
        xx, yy, zz, xy, yz, xz: an output a tet4 part has on the dedicated
        route (the strain kernel of the brick domain)."""
        model = read_feb(SMALL / "tet4_block.feb")
        results = run(build_system(model, device=DEVICE))
        state = results.states[-1]
        block = model.mesh.blocks[0]
        X = model.mesh.nodes[block.connectivity]
        F = deformation_gradients(X, X + state.displacement[block.connectivity])
        strain = 0.5 * (np.einsum("eki,ekj->eij", F, F) - np.eye(3))
        expected = np.stack([strain[:, i, j] for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))], axis=1)
        self.assertGreater(abs(expected).max(), 0.1)
        np.testing.assert_allclose(state.lagrange_strain[block.name], expected, rtol=0, atol=1e-13)


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
