# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FEBio's beam, `linear-beam` (elements/beam_domain.py): the pieces.

FEBio counterpart: FEElasticBeamDomain and FEElasticBeamMaterial. Design
note: docs/design/beams.md.

Here: the element frame and the shape functions; strain measures, forces and
moments at one integration point against their closed forms; a rigid motion
of an element, which leaves it without strain or force; the stiffness
against central differences of the residual in the increment of an iterate;
FEBio's rule for the rotation vector of a node. The comparisons with FEBio
are on suite problems bt02, bt03 and bt05 (tests/test_febio_suite.py: steps,
iterations and solution norm) and on `bm_cantilever_3d` and `bm_spun_arm` of
references/small_problems (tests/test_beam_febio.py). For a dynamic step:
the mass, the inertial force of one element under a rigid translation and a
rigid spin, and FEBio's update of the angular velocity and acceleration.

The domain exposes no parameter, so there is no gradient check: the state of
a point depends on the iterates that led to it, and the term is marked as
not ready for the adjoint (docs/design/beams.md, section 6).
"""

import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from warp_febio.assembly.system import State
from warp_febio.elements import beam_domain
from warp_febio.elements.beam_domain import BeamDomain, element_frames, shape_functions

# density, E, G, A, A1, A2, I1, I2: all different, so that an exchange shows.
PARAMS = (1.3, 7.0, 2.5, 0.9, 0.6, 0.7, 0.11, 0.17)


def rotation(v):
    """exp of the skew matrix of v, on the host."""
    v = np.asarray(v, dtype=float)
    a = np.linalg.norm(v)
    if a == 0.0:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]) / a
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def one_element(nodes=2, seed=0):
    """A domain of one element, not along a coordinate axis, with its
    entries: displacement of node a at a, rotation at nodes + a."""
    rng = np.random.default_rng(seed)
    start = rng.normal(size=3)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    length = 1.7
    X = np.stack([start, start + length * axis] + ([start + 0.5 * length * axis] if nodes == 3 else []))
    entries = np.arange(2 * nodes)
    domain = BeamDomain(
        "beam", f"line{nodes}", X[None], entries[None, :nodes], entries[None, nodes:], PARAMS, 2 * nodes, DEVICE
    )
    return domain, X


def array(values):
    return wp.array(np.asarray(values, dtype=np.float64), dtype=wp.vec3d, device=DEVICE)


def apply(domain, u, du, final=True):
    """One increment `du` (entries, 3): displacements add, the points take
    the rotation increments, then the point data are updated."""
    n = len(u)
    free = array(np.ones((n, 3)))
    domain.incremental_update(array(du), 1.0, final, False, free, array(u), array(u))
    new = u + du
    domain.update(State(0.0, array(new)))
    return new


def residual_of(domain, u):
    out = wp.zeros(len(u), dtype=wp.vec3d, device=DEVICE)
    domain.residual(State(0.0, array(u)), None, out)
    return out.numpy().copy()


class ElementTests(unittest.TestCase):
    def test_shape_functions(self):
        for nodes in (2, 3):
            H, Hr = shape_functions(nodes)
            np.testing.assert_allclose(H.sum(axis=1), 1.0, atol=1e-15)
            np.testing.assert_allclose(Hr.sum(axis=1), 0.0, atol=1e-15)
            # They interpolate a linear function of r exactly: with the node
            # coordinates -1, 1 (and 0 for the middle node of line3).
            r_nodes = np.array([-1.0, 1.0, 0.0][:nodes])
            r = np.array([-1.0, 1.0]) / np.sqrt(3.0)
            np.testing.assert_allclose(H @ r_nodes, r, atol=1e-15)
            np.testing.assert_allclose(Hr @ r_nodes, 1.0, atol=1e-15)

    def test_frame_is_febio_rule(self):
        """E3 along the element; E2 = E3 x (0, 1, 0) where E3 is within 60
        degrees of x, else E3 x (1, 0, 0); E1 = E2 x E3."""
        X = np.array(
            [
                [[0, 0, 0], [2, 0, 0]],  # along x
                [[0, 0, 0], [0, 0, 3]],  # along z (suite bt04)
                [[1, 1, 1], [2, 3, 2]],  # |E3 . x| = 0.41: the other rule
            ],
            dtype=float,
        )
        L0, Q = element_frames(X)
        np.testing.assert_allclose(L0, [2.0, 3.0, np.sqrt(6.0)])
        for q in Q:
            np.testing.assert_allclose(q.T @ q, np.eye(3), atol=1e-15)
            np.testing.assert_allclose(np.linalg.det(q), 1.0, atol=1e-15)
        # Along x: E2 = x cross y = z, E1 = z cross x = y. Columns E1, E2, E3.
        np.testing.assert_allclose(Q[0], np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]]), atol=1e-15)
        np.testing.assert_allclose(Q[1][:, 2], [0, 0, 1])
        np.testing.assert_allclose(Q[1][:, 1], [0, 1, 0])  # z x x = y
        E3 = X[2, 1] / np.sqrt(6.0) - X[2, 0] / np.sqrt(6.0)
        expected = np.cross(E3, [1.0, 0.0, 0.0])
        np.testing.assert_allclose(Q[2][:, 1], expected / np.linalg.norm(expected), atol=1e-15)

    def test_strains_forces_and_moments_at_one_point(self):
        """For a rotation R, a stretch G0 and a curvature k given at the
        points: Gamma = R^T G0 - E3, Kappa = R^T k, N and M by the section
        stiffnesses in the element frame, t = R N, m = R M."""
        for nodes in (2, 3):
            with self.subTest(nodes=nodes):
                domain, X = one_element(nodes)
                rng = np.random.default_rng(1)
                R = np.stack([rotation(rng.normal(size=3)) for _ in range(2)])[None]
                k = rng.normal(size=(1, 2, 3))
                domain.R.assign(R)
                domain.k.assign(k)
                u = 0.2 * rng.normal(size=(2 * nodes, 3))
                domain.update(State(0.0, array(u)))
                _, Hr = shape_functions(nodes)
                L0, Q = element_frames(X[None])
                Q, J = Q[0], 0.5 * L0[0]
                rho, E, G, A, A1, A2, I1, I2 = PARAMS
                for q in range(2):
                    G0 = (Hr[q] / J) @ (X + u[:nodes])
                    Gamma = R[0, q].T @ G0 - Q[:, 2]
                    Kappa = R[0, q].T @ k[0, q]
                    N = Q @ (np.array([G * A1, G * A2, E * A]) * (Q.T @ Gamma))
                    M = Q @ (np.array([E * I1, E * I2, G * (I1 + I2)]) * (Q.T @ Kappa))
                    np.testing.assert_allclose(domain.G0.numpy()[0, q], G0, atol=1e-14)
                    np.testing.assert_allclose(domain.Gamma.numpy()[0, q], Gamma, atol=1e-14)
                    np.testing.assert_allclose(domain.Kappa.numpy()[0, q], Kappa, atol=1e-14)
                    np.testing.assert_allclose(domain.t.numpy()[0, q], R[0, q] @ N, atol=1e-13)
                    np.testing.assert_allclose(domain.m.numpy()[0, q], R[0, q] @ M, atol=1e-13)

    def test_undeformed_element_has_no_strain(self):
        for nodes in (2, 3):
            domain, _ = one_element(nodes)
            domain.update(State(0.0, array(np.zeros((2 * nodes, 3)))))
            for name in ("Gamma", "Kappa", "t", "m"):
                np.testing.assert_allclose(getattr(domain, name).numpy(), 0.0, atol=1e-14)

    def test_rigid_motion_gives_no_strain_and_no_force(self):
        """Three rigid rotations about different axes, each with a
        translation, applied as increments: every node takes the rotation
        increment, and the displacement that turns the element about the
        origin. Strains, resultants and internal forces stay zero."""
        for nodes in (2, 3):
            with self.subTest(nodes=nodes):
                domain, X = one_element(nodes)
                u = np.zeros((2 * nodes, 3))
                turned = np.eye(3)
                for vector, shift in (
                    ([0.4, -0.2, 0.3], [0.1, 0.0, -0.2]),
                    ([-0.3, 0.5, 0.1], [0.0, 0.3, 0.1]),
                    ([0.2, 0.2, -0.6], [-0.2, 0.1, 0.0]),
                ):
                    dR = rotation(vector)
                    x = X + u[:nodes]
                    du = np.zeros_like(u)
                    du[:nodes] = x @ dR.T + shift - x
                    du[nodes:] = vector
                    u = apply(domain, u, du)
                    turned = dR @ turned
                np.testing.assert_allclose(domain.R.numpy()[0, 0], turned, atol=1e-14)
                for name in ("Gamma", "Kappa", "t", "m"):
                    np.testing.assert_allclose(getattr(domain, name).numpy(), 0.0, atol=1e-13)
                np.testing.assert_allclose(residual_of(domain, u), 0.0, atol=1e-13)

    def test_a_trial_increment_is_not_kept(self):
        """With `final` false the points show the increment and keep the
        state it was applied to (FEBio's line search tries several)."""
        domain, _ = one_element(2)
        u = np.zeros((4, 3))
        rng = np.random.default_rng(3)
        u = apply(domain, u, 0.2 * rng.normal(size=(4, 3)))
        kept = domain.Ri.numpy().copy(), domain.kn.numpy().copy()
        apply(domain, u, 0.3 * rng.normal(size=(4, 3)), final=False)
        np.testing.assert_array_equal(domain.Ri.numpy(), kept[0])
        np.testing.assert_array_equal(domain.kn.numpy(), kept[1])
        self.assertGreater(abs(domain.k.numpy() - kept[1]).max(), 1e-3)


class TangentTests(unittest.TestCase):
    def test_stiffness_is_the_derivative_of_the_residual_in_the_increment(self):
        """At a deformed state reached by two accepted increments, the
        stiffness against central differences of the residual in a further
        increment: displacements add, rotation increments turn the points.
        The stiffness is that of ElementStiffnessMatrix, which is not
        symmetric away from equilibrium."""
        for nodes in (2, 3):
            with self.subTest(nodes=nodes):
                domain, _ = one_element(nodes, seed=4)
                n = 2 * nodes
                rows = wp.zeros(domain.block_count, dtype=wp.int32, device=DEVICE)
                cols = wp.zeros(domain.block_count, dtype=wp.int32, device=DEVICE)
                vals = wp.zeros(domain.block_count, dtype=wp.mat33d, device=DEVICE)
                domain.bind_blocks(rows, cols, vals)
                rng = np.random.default_rng(5)
                u = np.zeros((n, 3))
                for _ in range(2):
                    u = apply(domain, u, 0.15 * rng.normal(size=(n, 3)))
                domain.linearize(State(0.0, array(u)), None, exact=True)
                K = np.zeros((n, 3, n, 3))
                np.add.at(K, (rows.numpy(), slice(None), cols.numpy()), vals.numpy())
                K = K.reshape(3 * n, 3 * n)
                self.assertGreater(abs(K - K.T).max(), 1e-3 * abs(K).max())
                h = 1e-6
                K_fd = np.zeros_like(K)
                for j in range(3 * n):
                    du = np.zeros(3 * n)
                    du[j] = h
                    column = []
                    for sign in (1.0, -1.0):
                        moved = apply(domain, u, sign * du.reshape(n, 3), final=False)
                        column.append(residual_of(domain, moved).reshape(-1))
                    K_fd[:, j] = -(column[0] - column[1]) / (2 * h)
                np.testing.assert_allclose(K, K_fd, rtol=0, atol=1e-7 * abs(K_fd).max())


class InertiaTests(unittest.TestCase):
    """The beam in a dynamic step (FEElasticBeamDomain::UpdateElement,
    ElementInertialForce, ElementMassMatrix)."""

    def test_translational_mass(self):
        """rho A integral of H_a H_b between displacement entries, nothing
        where a rotation entry is involved. Its total is the mass of the
        element, rho A L0; its row sums are what a rigid translation needs."""
        rho, A, length = PARAMS[0], PARAMS[3], 1.7
        for nodes in (2, 3):
            with self.subTest(nodes=nodes):
                domain, _ = one_element(nodes)
                mass = domain.mass_coefficients().reshape(2 * nodes, 2 * nodes)
                np.testing.assert_allclose(mass[:nodes, :nodes].sum(), rho * A * length, rtol=1e-14)
                np.testing.assert_array_equal(mass[nodes:], 0.0)
                np.testing.assert_array_equal(mass[:, nodes:], 0.0)
                np.testing.assert_allclose(mass, mass.T, atol=1e-16)
                if nodes == 2:
                    # Two Gauss points integrate the products of linear
                    # functions exactly: the textbook L / 6 (2 1; 1 2).
                    expected = rho * A * length / 6.0 * np.array([[2.0, 1.0], [1.0, 2.0]])
                    np.testing.assert_allclose(mass[:2, :2], expected, rtol=1e-14)

    def inertial_moments(self, domain, nodes, w, alpha, turned=None):
        """Nodal moments of the rotational inertia for one angular velocity
        and acceleration at every node."""
        n = 2 * nodes
        if turned is not None:
            domain.R.assign(np.tile(turned, (1, 2, 1, 1)))
        u = np.zeros((n, 3))
        v, a = np.zeros((n, 3)), np.zeros((n, 3))
        v[nodes:], a[nodes:] = w, alpha
        state = State(0.0, array(u), v=array(v), a=array(a), a_mass=array(a), dt=0.1)
        domain.update(state)
        with_inertia = wp.zeros(n, dtype=wp.vec3d, device=DEVICE)
        domain.residual(state, None, with_inertia)
        without = wp.zeros(n, dtype=wp.vec3d, device=DEVICE)
        domain.residual(State(0.0, array(u)), None, without)
        return with_inertia.numpy() - without.numpy()

    def test_rigid_spin_gives_the_rate_of_angular_momentum(self):
        """Every node with the same angular velocity w and acceleration
        alpha, the element turned by R: the nodal moments sum to
        -L0 (I alpha + w x I w) with I = R I0 R^T, each node taking its
        share by its shape function, and there is no force."""
        rho, I1, I2, length = PARAMS[0], PARAMS[6], PARAMS[7], 1.7
        for nodes in (2, 3):
            with self.subTest(nodes=nodes):
                domain, X = one_element(nodes)
                _, Q = element_frames(X[None])
                I0 = Q[0] @ np.diag([rho * I1, rho * I2, rho * (I1 + I2)]) @ Q[0].T
                turned = rotation([0.3, -0.5, 0.4])
                inertia = turned @ I0 @ turned.T
                w, alpha = np.array([0.7, -0.2, 0.5]), np.array([-0.4, 0.9, 0.1])
                moments = self.inertial_moments(domain, nodes, w, alpha, turned)
                expected = inertia @ alpha + np.cross(w, inertia @ w)
                np.testing.assert_allclose(moments[:nodes], 0.0, atol=1e-15)
                np.testing.assert_allclose(moments[nodes:].sum(axis=0), -length * expected, rtol=1e-13)
                H, _ = shape_functions(nodes)
                share = 0.5 * length * H.sum(axis=0)
                np.testing.assert_allclose(moments[nodes:], -share[:, None] * expected, rtol=1e-13, atol=1e-15)

    def test_spin_about_a_principal_axis_has_no_gyroscopic_moment(self):
        domain, X = one_element(2)
        _, Q = element_frames(X[None])
        axis = Q[0][:, 2]  # along the element
        moments = self.inertial_moments(domain, 2, 3.0 * axis, np.zeros(3))
        np.testing.assert_allclose(moments, 0.0, atol=1e-14)

    def test_initial_mass_blocks_are_the_material_inertia(self):
        """At rest, with 1 / (beta dt^2) and dt gamma set to 1 as FEBio does
        for the initial accelerations: I0 H_a H_b J w in the rotation
        blocks, and nothing else."""
        rho, I1, I2 = PARAMS[0], PARAMS[6], PARAMS[7]
        domain, X = one_element(2)
        rows = wp.zeros(domain.block_count, dtype=wp.int32, device=DEVICE)
        cols = wp.zeros(domain.block_count, dtype=wp.int32, device=DEVICE)
        vals = wp.zeros(domain.block_count, dtype=wp.mat33d, device=DEVICE)
        domain.bind_blocks(rows, cols, vals)
        domain.add_initial_mass_blocks()
        blocks = vals.numpy().reshape(4, 4, 3, 3)
        L0, Q = element_frames(X[None])
        I0 = Q[0] @ np.diag([rho * I1, rho * I2, rho * (I1 + I2)]) @ Q[0].T
        H, _ = shape_functions(2)
        for a in range(2):
            for b in range(2):
                np.testing.assert_allclose(blocks[2 + a, 2 + b], 0.5 * L0[0] * (H[:, a] @ H[:, b]) * I0, atol=1e-15)
        np.testing.assert_array_equal(blocks[:2], 0.0)
        np.testing.assert_array_equal(blocks[:, :2], 0.0)


class AngularKinematicsTests(unittest.TestCase):
    """FEBio's update of the angular velocity and acceleration of a beam
    node (FESolidSolver2::UpdateKinematics, "beam kinematics")."""

    def update(self, increment, u_n, v_n, a_n, dt=0.1, beta=0.25, gamma=0.5):
        from warp_febio.analysis.dynamics import _rotation_kinematics

        outputs = [wp.zeros(1, dtype=wp.vec3d, device=DEVICE) for _ in range(3)]
        wp.launch(
            _rotation_kinematics,
            dim=1,
            inputs=[
                wp.array([1], dtype=wp.int32, device=DEVICE),
                array([increment]),
                array([u_n]),
                array([v_n]),
                array([a_n]),
                dt,
                beta,
                gamma,
            ],
            outputs=outputs,
            device=DEVICE,
        )
        return outputs[0].numpy()[0], outputs[1].numpy()[0]

    def test_about_one_axis_it_is_newmark_on_the_angle(self):
        """Rotation about a fixed axis: the angle is a scalar unknown and
        the update is the one every displacement has."""
        dt, beta, gamma = 0.1, 0.25, 0.5
        theta_n, w_n, a_n, d_theta = 0.8, 1.3, -0.4, 0.17
        w, a = self.update([0, 0, d_theta], [0, 0, theta_n], [0, 0, w_n], [0, 0, a_n], dt, beta, gamma)
        a_expected = d_theta / (beta * dt * dt) - w_n / (beta * dt) + (1 - 0.5 / beta) * a_n
        w_expected = w_n + ((1 - gamma) * a_n + gamma * a_expected) * dt
        np.testing.assert_allclose(a, [0, 0, a_expected], atol=1e-12)
        np.testing.assert_allclose(w, [0, 0, w_expected], atol=1e-12)

    def test_no_increment_is_the_start_of_a_time_step(self):
        """With no turn yet: FEBio's first guess of PrepStep, in the
        material frame of the node and back."""
        dt, beta, gamma = 0.05, 0.3, 0.6
        rng = np.random.default_rng(7)
        u_n, w_n, a_n = rng.normal(size=3), rng.normal(size=3), rng.normal(size=3)
        w, a = self.update([0, 0, 0], u_n, w_n, a_n, dt, beta, gamma)
        Q = rotation(u_n)
        W, A = Q.T @ w_n, Q.T @ a_n
        A_new = A * (1 - 0.5 / beta) - W / (beta * dt)
        W_new = W + (A * (1 - gamma) + A_new * gamma) * dt
        np.testing.assert_allclose(a, Q @ A_new, atol=1e-12)
        np.testing.assert_allclose(w, Q @ W_new, atol=1e-12)

    def test_the_frame_turns_with_the_increment(self):
        """The new quantities are in the frame of the node after the turn:
        material values by the formulas, turned by exp(r) Q_n."""
        dt, beta, gamma = 0.1, 0.25, 0.5
        rng = np.random.default_rng(8)
        u_n, w_n, a_n, r = rng.normal(size=3), rng.normal(size=3), rng.normal(size=3), 0.3 * rng.normal(size=3)
        w, a = self.update(r, u_n, w_n, a_n, dt, beta, gamma)
        Qn = rotation(u_n)
        W, A, Rm = Qn.T @ w_n, Qn.T @ a_n, Qn.T @ r
        A_new = (Rm - W * dt) / (beta * dt * dt) + (1 - 0.5 / beta) * A
        W_new = Rm * gamma / (beta * dt) + (1 - gamma / beta) * W + dt * (1 - 0.5 * gamma / beta) * A
        Q = rotation(r) @ Qn
        np.testing.assert_allclose(a, Q @ A_new, atol=1e-11)
        np.testing.assert_allclose(w, Q @ W_new, atol=1e-11)


@wp.kernel
def _compose(a: wp.array(dtype=wp.vec3d), b: wp.array(dtype=wp.vec3d), out: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    out[i] = beam_domain.compose_rotation_vectors(a[i], b[i])


class NodalRotationTests(unittest.TestCase):
    def compose(self, a, b):
        out = wp.zeros(len(a), dtype=wp.vec3d, device=DEVICE)
        wp.launch(_compose, dim=len(a), inputs=[array(a), array(b)], outputs=[out], device=DEVICE)
        return out.numpy()

    def test_small_rotations_compose_as_rotations(self):
        rng = np.random.default_rng(6)
        a, b = 0.4 * rng.normal(size=(5, 3)), 0.4 * rng.normal(size=(5, 3))
        for vector, x, y in zip(self.compose(a, b), a, b):
            np.testing.assert_allclose(rotation(vector), rotation(x) @ rotation(y), atol=1e-14)

    def test_about_one_axis_the_angles_add(self):
        np.testing.assert_allclose(self.compose([[0, 0, 0.7]], [[0, 0, 1.9]]), [[0, 0, 2.6]], atol=1e-14)
        np.testing.assert_allclose(self.compose([[0, 0, 0.0]], [[0.3, 0, 0]]), [[0.3, 0, 0]], atol=1e-15)

    def test_beyond_two_pi_febio_value_is_the_angle_less_four_pi(self):
        """FEBio's quaternion round trip: a total of theta between 2 pi and
        4 pi comes out as theta - 4 pi (seen in the plot file of suite
        problem bt02, where a node at 6.272 turns by 1.254 more and is at
        -3.786 a time step later)."""
        out = self.compose([[0, 0, 1.25422]], [[0, 0, 6.27211]])
        np.testing.assert_allclose(out, [[0, 0, 7.52633 - 4 * np.pi]], atol=1e-12)


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
