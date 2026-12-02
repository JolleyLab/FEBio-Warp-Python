# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Mass of tet4 solids, on the dedicated kernels (the default) and through
warp.fem, and of hex8 through warp.fem (elements/fem_domain.py). The two
routes of tet4 side by side: tests/test_tet4_dedicated.py.

FEBio counterpart: FEElasticSolidDomain::MassMatrix, whose entry for a node
pair is density * sum over the integration points of H_a H_b J0 w. tet4 has
FEBio's default rule of one point (FE_TET4G1, FEBioXML/FEModelBuilder.cpp),
where H_a = 1/4 and J0 w is the element volume V. So every entry of an
element's mass is density V / 16: FEBio's mass, not the textbook consistent
mass of a linear tetrahedron (density V / 10 and density V / 20).

The closed forms are here. The comparison with FEBio is on
`bk_tet4_mass_damping` of references/small_problems: the six tet4 of
references/small_meshes/tet4_block.feb in a dynamic step with a nodal force
stepped on at time zero, a constant body force and mass damping, all three of
which act through this mass.
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.dynamics import new_dynamic_state, update_kinematics
from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.elements.brick_domain import BrickDomain
from febio_warp.elements.fem_domain import FemSolidDomain
from febio_warp.io import read_feb
from febio_warp.loads import body_force
from febio_warp.solvers.linear.warp_linear import dense

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
SMALL_MESHES = ROOT / "references" / "small_meshes"
CASE = "bk_tet4_mass_damping"
DENSITY = 2.0  # of the input


def load(case=CASE):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def record(ref, name):
    rec = next(r for r in ref["records"] if name in r["data"])
    return np.array(rec["values"])


def scalar_mass(system):
    """The system's mass as (n, n) numbers: its 3x3 blocks are a number times
    the identity, so the x-x entries hold it."""
    state = system.state()
    system.update(state)
    system.tangent(state)  # places the blocks
    system.mass_matrix()  # leaves the mass in the block buffer
    M = dense(system.matrix())  # without the constraints
    n = system.n
    M = M.reshape(n, 3, n, 3)
    for i in range(3):
        for j in range(3):
            np.testing.assert_allclose(M[:, i, :, j], M[:, 0, :, 0] if i == j else 0.0, rtol=0, atol=1e-15)
    return M[:, 0, :, 0]


def tet_volumes(model):
    X = model.mesh.nodes[model.mesh.blocks[0].connectivity]
    return np.einsum("ei,ei->e", X[:, 1] - X[:, 0], np.cross(X[:, 2] - X[:, 0], X[:, 3] - X[:, 0])) / 6.0


class OneTetTests(unittest.TestCase):
    """The closed form of one element."""

    def setUp(self):
        self.model = read_feb(CASES / "inputs" / f"{CASE}.feb")
        block = self.model.mesh.blocks[0]
        block.connectivity = block.connectivity[2:3]  # one of the six, not the first
        self.volume = float(tet_volumes(self.model)[0])
        self.system = build_system(self.model, device=DEVICE)
        self.term = self.system.terms[0]

    def test_every_entry_is_density_volume_over_sixteen(self):
        self.assertIsInstance(self.term, BrickDomain)
        self.assertGreater(self.volume, 0.1)
        m = self.term.mass_coefficients().reshape(1, 4, 4)
        np.testing.assert_allclose(m, DENSITY * self.volume / 16.0, rtol=1e-14)
        # The same from the domain on warp.fem.
        fem_term = build_system(self.model, device=DEVICE, solids="warp.fem").terms[0]
        self.assertIsInstance(fem_term, FemSolidDomain)
        m = fem_term.element_mass()
        self.assertEqual(m.shape, (1, 4, 4))
        np.testing.assert_allclose(m, DENSITY * self.volume / 16.0, rtol=1e-14)
        # Not the textbook consistent mass, whose diagonal is density V / 10.
        self.assertGreater(abs(m[0, 0, 0] - DENSITY * self.volume / 10.0), 0.3 * m[0, 0, 0])

    def test_row_sums_and_total(self):
        M = scalar_mass(self.system)
        nodes = self.model.mesh.blocks[0].connectivity[0]
        entries = self.system.fields.entries_of("displacement", nodes)
        np.testing.assert_allclose(M[np.ix_(entries, entries)], DENSITY * self.volume / 16.0, rtol=1e-14)
        np.testing.assert_allclose(M.sum(axis=1)[entries], DENSITY * self.volume / 4.0, rtol=1e-14)
        np.testing.assert_allclose(M.sum(), DENSITY * self.volume, rtol=1e-14)
        # Nothing on the nodes the element does not have.
        others = np.setdiff1d(np.arange(self.system.n), entries)
        self.assertEqual(abs(M[others]).max(), 0.0)


class AssembledMassTests(unittest.TestCase):
    def test_six_tets_sum_into_the_blocks_of_their_node_pairs(self):
        """Against an assembly written out here, element by element."""
        model = read_feb(CASES / "inputs" / f"{CASE}.feb")
        system = build_system(model, device=DEVICE)
        conn = model.mesh.blocks[0].connectivity
        entries = system.fields.entries_of("displacement", conn)
        expected = np.zeros((system.n, system.n))
        for volume, e in zip(tet_volumes(model), entries):
            expected[np.ix_(e, e)] += DENSITY * volume / 16.0
        M = scalar_mass(system)
        np.testing.assert_allclose(M, expected, rtol=0, atol=1e-15)
        np.testing.assert_allclose(M.sum(), DENSITY * tet_volumes(model).sum(), rtol=1e-14)
        # The row sums a body force acts through are those of this matrix.
        rows, sums = body_force.lumped_mass(system.terms[0])
        lumped = np.zeros(system.n)
        np.add.at(lumped, rows, sums)
        np.testing.assert_allclose(lumped, M.sum(axis=1), rtol=1e-14)

    def test_hex8_through_warp_fem_has_the_mass_of_the_dedicated_domain(self):
        """The same eight-point rule in both, so the same numbers; the
        blocks are per element in one and per node pair in the other."""
        masses = []
        for solids, kind in (("dedicated", BrickDomain), ("warp.fem", FemSolidDomain)):
            _, model = load("bk_mass_damping")
            model.mesh.nodes[7] += (0.1, -0.05, 0.2)  # away from the unit cube
            system = build_system(model, device=DEVICE, solids=solids)
            self.assertIsInstance(system.terms[0], kind)
            masses.append(scalar_mass(system))
        self.assertGreater(masses[0].sum(), 1.0)
        np.testing.assert_allclose(masses[1], masses[0], rtol=0, atol=1e-15)


class CoverageTests(unittest.TestCase):
    def test_a_dynamic_step_with_tet4_is_supported(self):
        model = read_feb(CASES / "inputs" / f"{CASE}.feb")
        report = inspect_model(model)
        self.assertTrue(report.runnable, msg=report.table())
        self.assertNotIn("mass of tet4", report.table())

    def test_a_body_force_on_tet4_is_supported(self):
        model = read_feb(SMALL_MESHES / "tet4_block.feb")
        load_record = next(r for r in read_feb(CASES / "inputs" / f"{CASE}.feb").loads if r.type == body_force.TYPE)
        status, note = body_force.inspect_load(load_record, model)
        self.assertEqual(status, "implemented", msg=note)


class FebioAgreementTests(unittest.TestCase):
    def test_dynamic_tet4_block_with_damping_and_body_force(self):
        """Displacement, velocity and stress of every node and element at
        every step, against FEBio (4.13.0 at commit e4df3f8; the reference
        names its build). FEBio converges each step to dtol 1e-7 in the
        displacement increment, with full Newton, so the two solutions
        differ by far less; the tolerance here is 1e-8 of the largest value
        of each record, and FEBio's log has 12 digits. The same number of
        steps as FEBio."""
        ref, model = load()
        results = run(build_system(model, device=DEVICE))
        u_ref = record(ref, "ux")
        v_ref = record(ref, "vx")
        s_ref = record(ref, "sx")
        self.assertEqual(len(results.states), len(u_ref))
        u = np.stack([s.displacement for s in results.states])
        v = np.stack([s.velocity for s in results.states])
        s = np.stack([s.stress["Part1"] for s in results.states]).reshape(s_ref.shape)
        # The block moves: the inertia matters in what is compared.
        self.assertGreater(abs(v_ref).max(), 1e-3)
        for name, ours, theirs in (("displacement", u, u_ref), ("velocity", v, v_ref), ("stress", s, s_ref)):
            with self.subTest(name):
                np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-8 * abs(theirs).max())


class TangentTests(unittest.TestCase):
    def test_exact_tangent_is_the_derivative_of_the_dynamic_residual(self):
        """Mass, damping and body force of tet4 included: the exact tangent
        of a dynamic step is minus the derivative of the residual with
        respect to the displacement at the end of the step, by central
        differences."""
        model = read_feb(CASES / "inputs" / f"{CASE}.feb")
        system = build_system(model, device=DEVICE)
        rng = np.random.default_rng(3)
        n = system.n
        state0 = system.state()
        for array in (state0.u, state0.v, state0.a):
            array.assign(0.01 * rng.normal(size=(n, 3)))
        u1 = state0.u.numpy() + 0.01 * rng.normal(size=(n, 3))

        def residual(u):
            state = new_dynamic_state(system, state0, 0.1)
            state.u.assign(u)
            update_kinematics(system, state, state0)
            system.update(state)
            return state, system.residual(state).numpy().copy()

        state, _ = residual(u1)
        system.tangent(state, exact=True)
        K = dense(system.matrix())
        h = 1e-6
        K_fd = np.zeros_like(K)
        for j in range(3 * n):
            du = np.zeros(3 * n)
            du[j] = h
            _, Rp = residual(u1 + du.reshape(n, 3))
            _, Rm = residual(u1 - du.reshape(n, 3))
            K_fd[:, j] = -(Rp - Rm).reshape(-1) / (2 * h)
        scale = abs(K_fd).max()
        self.assertGreater(scale, 0.0)
        np.testing.assert_allclose(K, K_fd, rtol=0, atol=1e-7 * scale)


class GradientTests(unittest.TestCase):
    def test_gradient_through_one_dynamic_step(self):
        """Adjoint gradients of a displacement after one dynamic step of the
        tet4 block, with respect to every parameter the system exposes (the
        material parameters, the nodal force, the body force vector, the C
        of mass damping), against central differences. As
        test_dynamics.GradientTests: the step starts from rest, and the mass
        of a solid is a constant of the system."""
        from febio_warp.sensitivity.check import check_parameter_gradients

        model = read_feb(CASES / "inputs" / f"{CASE}.feb")
        control = model.steps[0].control
        control.set("time_steps", 1)
        control.child("solver").set("dtol", 1e-11)
        system = build_system(model, device=DEVICE)
        node = system.fields.entries_of("displacement", model.mesh.node_index([7]))[0]

        def output(u):
            dJ = np.zeros_like(u)
            dJ[node, 0] = 1.0
            dJ[node, 2] = 1.0
            return float(u[node, 0] + u[node, 2]), dJ

        rows = check_parameter_gradients(system, output, rel_step=1e-4)
        self.assertGreater(len(rows), 3)
        self.assertGreater(max(abs(r.finite_difference) for r in rows), 0.0)
        for r in rows:
            scale = max(abs(r.finite_difference), 1e-12)
            self.assertLess(abs(r.adjoint - r.finite_difference) / scale, 1e-4, msg=f"{r.parameter}{r.index}")


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
