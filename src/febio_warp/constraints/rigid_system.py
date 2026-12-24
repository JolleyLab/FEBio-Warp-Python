# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Rigid bodies with unknowns: the update of the bodies, their nodes and their loads.

docs/design/rigid_bodies.md, sections 4 and 5.

FEBio counterpart
    FERigidBody, FERigidSystem and FERigidSolverNew: a rigid body has up to
    six equations, its nodes have none and follow it, and what is assembled
    on its nodes is carried to its equations.
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FERigidSolver.cpp
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FERigidBody.cpp
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FERigidForce.cpp

Same as FEBio (source at e4df3f8)
    unknowns    two entries per body in the field table, after those of the
                nodes: the translation of the center of mass, and the
                rotation vector (discretization/fields.py, RigidBodyEntries)
    update      FERigidSolverNew::UpdateIncrements and UpdateRigidBodies.
                The translation adds. The rotation increments of a time step
                are composed as rotations through the Cayley transform: with
                q(v) the rotation of angle 2 atan(|v| / 2) about v, the
                total increment Ui of the time step becomes the Cayley
                vector of q(ui) q(Ui), on the components with an equation,
                and the orientation is Q = q(ui) q(Ui) Q_p, with Q_p that of
                the last converged state. This is done at every trial of the
                line search, from the accepted Ui and the trial ui
    rotations   in a step that prescribes a rotation component, all three
    all known   are known (FEBio's m_bpofr; a mix with open ones is an error
                there and refused in the reading) and Q is the rotation of
                the vector of the prescribed values, with zero for a fixed
                component, whatever the rotation was before
    the entry   `rigid rotation` holds the rotation vector of Q
                (FERigidBody::m_Ut[3..5], from quatd::GetRotationVector: the
                angle is in [0, 2 pi]), or the prescribed values where all
                three are known
    nodes       x = r + Q (X - r0) for every node of a body, with r0 the
                center of mass in the reference configuration and r its
                current position (FERigidSystem::UpdateMesh); the nodal
                displacement is x - X
    nodes tied  a "rigid" boundary condition declared in a step
    in a step   (FERigidNodeSet::Activate, Deactivate; `tie_nodes`): its
                nodes follow the body while the step runs, with X - r0
                replaced by m_ra - r0 = R^T (x - r) taken where the step
                starts, and are free before and after. They are dependent
                entries of the table throughout, with own = 1 and zero
                matrices in the steps in which they are free
                (Reduction.set_own), and DEPENDENT in the field table only
                in the step of the condition
    elimination the stiffness and the residual of the nodes go to the body
                through the arm z = x - r: column matrices [I, -Z], row
                matrices [I; Z] with Z f = z x f
                (FERigidSolver::RigidStiffnessSolid, FEResidualVector::
                Assemble), at alpha_f = 1. FEBio's tangent leaves out the
                change of the arm with the rotation, and so does this one
    loads       `rigid_force` and `rigid_moment` on the equation of one
                component (FERigidBodyForce::LoadVector, FERigidBodyMoment::
                LoadVector). load_type LOAD: the value times its load curve,
                plus, with `relative`, the reaction of the body on that
                component when the load was activated. load_type TARGET: a
                line over the analysis step from that reaction to the value,
                which is how the published clip procedure releases its clip.
                load_type FOLLOW (a force only; FEBio stops on a follower
                moment): the force along its axis turned by the current
                rotation of the body, on its three translations, with no
                stiffness, as in FEBio
    reaction    FERigidBody::m_Fr and m_Mr: minus what the terms assemble on
                the nodes of a body, as a force and as a moment about its
                center, at the last residual. A nodal load is not counted
                (FEBio assembles it by another path), nor the loads and the
                inertia of the body itself. So on a component that is held
                it is the force that holds it, and on an open one in
                equilibrium it is the load applied to it
    rigid parts no stiffness, no internal force and no element mass
                (FERigidSolidDomain); the part is in the term list as
                geometry (constraints/rigid.py), and carries a body force to
                the body through its nodes (FERigidSolidDomain::BodyForce)
    dynamics    FERigidSolverNew::InertialForces, UpdateRigidBodies and
                FERigidSolver::RigidMassMatrix. Translation: Newmark on the
                center of mass, the inertial force -m (alpha_m a +
                (1 - alpha_m) a_p) and the mass m alpha_m / (beta dt^2).
                Rotation: with q = Q Q_p^-1 the rotation of the time step
                and vq its Cayley vector,
                    w  = q [gamma / (beta dt) vq - w_p
                            + (2 - gamma / beta) (w_p + al_p dt / 2)]
                    al = q [vq / (beta dt^2) - w_p / (beta dt)
                            + (1 - 1 / (2 beta)) al_p]
                the angular momentum h = J w with J = R J0 R^T, its rate
                dh = w x h + J al, the inertial moment
                -(alpha_m dh + (1 - alpha_m) dh_p), and the mass block
                    alpha_m ([(gamma W + I / dt) J - gamma H] / (beta dt) T
                             - DH)
                with W, H, DH the skew matrices of w, h, dh and
                T = I + skew(vq) / 2 + vq vq^T / 4. Not symmetric.
                FEBio forms the stiffness of a time step before its first
                residual (FENewtonSolver::QNInit), when h and dh are still
                those of the last state: followed, since the iterations
                depend on it. And where the input asks for a symmetric
                stiffness (`symmetric_stiffness`, the default), FEBio with
                MKL Pardiso keeps the lower triangle of this block and the
                solve sees it mirrored: followed in Newton's tangent, for
                the same reason
    initial     FESolidSolver2::InitAccelerations: the bodies are in the
    accelerations mass matrix, with m on the translations and, on the
                rotations, the block above at time zero, J / (beta dt^2)
                at rest, with dt the first step size (FEBio sets
                1 / (beta dt^2) to 1 for the translations only). The nodes
                of a body take the acceleration of its center of mass
    initial     `initial_rigid_velocity` and `initial_rigid_angular_velocity`
    velocities  (FERigidBodyVelocity, FERigidBodyAngularVelocity): the body
                starts with v, w and h = J0 w, set before the initial
                accelerations as FEBio activates them (FEModel::Activate)

Different, and why
    The bodies are few, so their kinematics are computed on the host, in
    NumPy, from the handful of numbers of their entries; the nodes, which
    are many, are placed and their arms formed by kernels on the device.

Reserved, not implemented
    connectors other than the `rigid lock` and the `rigid revolute joint`
    (constraints/rigid_lock.py, rigid_revolute.py: terms of their own on the
    entries of two bodies), clamped shell nodes, a parent body, and the
    interpolation of the row arm with alpha_f below 1. The body state is
    held by this term, committed with the time step, and carried in the
    restart record (`restart_data`).

Gradients
    None: `adjoint_ready` is False, and a system with dependent entries is
    refused by the adjoint (docs/design/rigid_bodies.md, section 8).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import warp as wp

from ..assembly.reduction import Reduction
from ..assembly.system import BlockTangent, State, Term
from ..discretization.fields import FIXED
from ..materials.status import OK

vec3d = wp.vec3d
mat33d = wp.mat33d

# -- quaternions as FEBio's quatd has them: (x, y, z, w), unit ---------------

IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])


def quat_of_angle(angle: float, v: np.ndarray) -> np.ndarray:
    """quatd(angle, v): the rotation by `angle` about the direction of v
    (the identity for a zero vector)."""
    length = float(np.linalg.norm(v))
    if length == 0.0:
        return IDENTITY.copy()
    return np.array([*(np.sin(0.5 * angle) * np.asarray(v) / length), np.cos(0.5 * angle)])


def quat_of_vector(v: np.ndarray) -> np.ndarray:
    """quatd(vec3d): the rotation of the rotation vector v (axis times angle)."""
    return quat_of_angle(float(np.linalg.norm(v)), v)


def quat_of_cayley(v: np.ndarray) -> np.ndarray:
    """The rotation of angle 2 atan(|v| / 2) about v: FEBio's Cayley
    transform of a rotation increment (FERigidSolverNew)."""
    return quat_of_angle(2.0 * np.arctan(0.5 * float(np.linalg.norm(v))), v)


def quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a b: the rotation b followed by the rotation a. Normalized
    (quatd::MakeUnit)."""
    av, bv = a[:3], b[:3]
    q = np.array([*(a[3] * bv + b[3] * av + np.cross(av, bv)), a[3] * b[3] - av @ bv])
    return q / np.linalg.norm(q)


def quat_angle(q: np.ndarray) -> float:
    """quatd::GetAngle: 2 atan2(|(x, y, z)|, w), in [0, 2 pi]."""
    return 2.0 * float(np.arctan2(np.linalg.norm(q[:3]), q[3]))


def quat_axis(q: np.ndarray) -> np.ndarray:
    """quatd::GetVector: the unit vector along (x, y, z), or zero."""
    length = float(np.linalg.norm(q[:3]))
    return q[:3] / length if length > 0.0 else np.zeros(3)


def rotation_vector(q: np.ndarray) -> np.ndarray:
    """quatd::GetRotationVector: the axis times the angle."""
    return quat_axis(q) * quat_angle(q)


def cayley_vector(q: np.ndarray) -> np.ndarray:
    """The axis times 2 tan(angle / 2): the inverse of `quat_of_cayley`."""
    return quat_axis(q) * (2.0 * np.tan(0.5 * quat_angle(q)))


def rotation_matrix(q: np.ndarray) -> np.ndarray:
    """quatd::RotationMatrix of a unit quaternion."""
    x, y, z, w = q
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ]
    )


# -- kernels over the nodes of the bodies ------------------------------------


@wp.kernel
def _place_nodes(
    node_entry: wp.array(dtype=wp.int32),
    node_body: wp.array(dtype=wp.int32),
    active: wp.array(dtype=wp.int32),
    X: wp.array(dtype=vec3d),
    arm0: wp.array(dtype=vec3d),
    position: wp.array(dtype=vec3d),
    rotation: wp.array(dtype=mat33d),
    u: wp.array(dtype=vec3d),
):
    """u = r + Q (X - r0) - X at every node of a body (FERigidSystem::UpdateMesh;
    for a node tied in a step, X - r0 is m_ra - r0, its place in the body).
    A node that does not follow its body in this step is left alone."""
    k = wp.tid()
    if active[k] == 0:
        return
    b = node_body[k]
    u[node_entry[k]] = position[b] + rotation[b] * arm0[k] - X[k]


@wp.kernel
def _arms(
    node_entry: wp.array(dtype=wp.int32),
    node_body: wp.array(dtype=wp.int32),
    active: wp.array(dtype=wp.int32),
    X: wp.array(dtype=vec3d),
    center: wp.array(dtype=vec3d),
    body_entry: wp.array(dtype=wp.int32),
    u: wp.array(dtype=vec3d),
    T: wp.array(dtype=mat33d),
    A: wp.array(dtype=mat33d),
):
    """The matrices of the two links of every node, to the translation and
    to the rotation of its body, from the current arm z = x - r
    (FERigidSolver::RigidStiffnessSolid): a node moves by dr + dtheta x z,
    and a force f on it is the force f and the moment z x f on the body.
    Zero for a node that does not follow its body in this step."""
    k = wp.tid()
    if active[k] == 0:
        zero = wp.mat33d(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        T[2 * k] = zero
        A[2 * k] = zero
        T[2 * k + 1] = zero
        A[2 * k + 1] = zero
        return
    b = node_body[k]
    z = X[k] + u[node_entry[k]] - (center[b] + u[body_entry[b]])
    Z = wp.skew(z)
    identity = wp.identity(n=3, dtype=wp.float64)
    T[2 * k] = identity
    A[2 * k] = identity
    T[2 * k + 1] = -Z
    A[2 * k + 1] = Z


@wp.kernel
def _subtract(x: wp.array(dtype=vec3d), y: wp.array(dtype=vec3d)):
    i = wp.tid()
    y[i] = y[i] - x[i]


@wp.kernel
def _add_at(
    entries: wp.array(dtype=wp.int32),
    values: wp.array(dtype=vec3d),
    out: wp.array(dtype=vec3d),
):
    k = wp.tid()
    wp.atomic_add(out, entries[k], values[k])


@dataclass
class _Newmark:
    """beta and gamma alone, where the rotational update of a static step
    needs them."""

    beta: float
    gamma: float


class RigidSystem(Term):
    """Every rigid body with unknowns of a model, as one Term.

    Args:
        model: The Model, for the load curves.
        fields: The field table, with the entries of the bodies
            (`FieldTable.bodies`).
        device: The Warp device.

    The term owns the dependent entries of the system (`reduction`), which
    `build_system` hands to the System.
    """

    name = "rigid bodies"
    internal = False
    element_type = "rigid"
    #: The orientation of a body is kept here and committed with the time
    #: step, not in the State, and the adjoint does not follow the update.
    adjoint_ready = False

    def __init__(self, model, fields, device):
        self.model = model
        self.fields = fields
        self.device = device
        self.bodies = bodies = fields.bodies
        self.n = fields.count
        count = len(bodies)
        # The entries of the bodies are the last ones of the table, in the
        # order displacement, rotation, per body.
        self.first = bodies[0].displacement
        assert [b.displacement for b in bodies] == [self.first + 2 * k for k in range(count)]
        assert self.first + 2 * count == fields.count
        mesh = model.mesh
        nodes = np.concatenate([b.nodes for b in bodies])
        node_entry = np.concatenate([b.node_entries for b in bodies]).astype(np.int32)
        node_body = np.concatenate([np.full(len(b.nodes), k) for k, b in enumerate(bodies)]).astype(np.int32)
        centers = np.array([b.center for b in bodies])
        as_device = lambda a, dtype: wp.array(a, dtype=dtype, device=device)
        self.node_entry = as_device(node_entry, wp.int32)
        self.node_body = as_device(node_body, wp.int32)
        self.X = as_device(mesh.nodes[nodes], vec3d)
        self.arm0 = as_device(mesh.nodes[nodes] - centers[node_body], vec3d)
        self.center = as_device(centers, vec3d)
        self.body_entry = as_device(np.array([b.displacement for b in bodies], dtype=np.int32), wp.int32)
        self._centers = centers
        # Nodes that a "rigid" boundary condition declared in a step ties to
        # a body (FERigidNodeSet as a step component) follow it in that step
        # only: (steps, nodes) bool, or None where every node follows its
        # body in every step (`tie_nodes`).
        self._acting = None
        if any(b.acting is not None for b in bodies):
            steps = len(model.steps)
            self._acting = np.concatenate(
                [np.ones((steps, len(b.nodes)), dtype=bool) if b.acting is None else b.acting for b in bodies], axis=1
            )
        self._X = mesh.nodes[nodes].astype(np.float64)
        self._node_entry, self._node_body = node_entry, node_body
        self.active = as_device(np.ones(len(nodes), dtype=np.int32), wp.int32)
        # Dependent entries: every node of a body follows the two entries of
        # the body in all three components, while it follows the body.
        k = np.arange(len(nodes))
        masters = np.stack([node_body * 2 + self.first, node_body * 2 + self.first + 1], axis=1).ravel()
        free_in_some_step = None
        if self._acting is not None:
            free_in_some_step = np.repeat((~self._acting.all(axis=0))[:, None], 3, axis=1).astype(np.float64)
        self.reduction = Reduction(
            fields.count,
            node_entry,
            np.zeros((len(nodes), 3)),
            np.repeat(k, 2),
            masters,
            device,
            own_in_some_step=free_in_some_step,
        )
        # The orientation at the last converged state (m_qp), the one of the
        # iterate (m_qt), and the rotation increment of the time step, as
        # FEBio's solution vector holds it (the Cayley vector, Ui).
        self.Qp = np.tile(IDENTITY, (count, 1))
        self.Q = self.Qp.copy()
        self.Ui = np.zeros((count, 3))
        self._position = wp.zeros(count, dtype=vec3d, device=device)
        self._rotation = wp.zeros(count, dtype=mat33d, device=device)
        # Two blocks per body: (translation, translation), which holds the
        # mass through the mass of the system, and (rotation, rotation).
        self.block_count = 2 * count
        self._block_rows = as_device(self.first + np.arange(2 * count, dtype=np.int32), wp.int32)
        self.mass = np.array([b.unknown.mass for b in bodies])
        self.inertia = np.array([b.unknown.inertia for b in bodies])
        # Angular velocity, angular acceleration, angular momentum and its
        # rate (m_wt, m_alt, m_ht, m_dht), spatial frame: at the last
        # converged state and at the iterate.
        zeros = lambda: np.zeros((count, 3))
        self.wp_, self.alp, self.hp, self.dhp = zeros(), zeros(), zeros(), zeros()
        self.w, self.al, self.h, self.dh = zeros(), zeros(), zeros(), zeros()
        # Translation of the center (m_rp, m_vt, m_at and the values of the
        # last converged state), updated by Newmark in every step, static
        # ones included (FERigidSolverNew::UpdateRigidBodies): what a
        # dynamic step after a static one starts from.
        self.rp, self.vp, self.ap = zeros(), zeros(), zeros()
        self.vt, self.at = zeros(), zeros()
        self._rt = zeros()
        self._vq = zeros()
        self._start_from_initial_conditions()
        self._moved = False  # an update of the bodies was made in this time step
        # The reaction force and torque of each body (m_Fr, m_Mr), rows as
        # the entries: at the last converged state, and at the last
        # residual. Taken only where a load reads it.
        from ..model.activity import step_spans

        self._spans = step_spans(model)
        self._loads = [load for b in bodies for load in b.unknown.loads]
        self._uses_reaction = any(load.uses_reaction for load in self._loads)
        self.reaction = np.zeros((2 * count, 3))
        self._reaction_trial = np.zeros((2 * count, 3))
        self._load_step = None  # the analysis step whose loads were last activated
        self.system = None  # set by build_system: for the time integration of the step
        if self._acting is not None:
            self._set_acting()

    # -- nodes tied in a step --------------------------------------------------

    def _set_acting(self) -> np.ndarray:
        """Make the nodes that follow a body those of the current analysis
        step: the flags of the kernels, and the components of the dependent
        entries that are unknowns of their own (all three of a node that is
        free in this step). Returns the (nodes,) bool array of the step."""
        on = self._acting[self.fields.step]
        self.active.assign(on.astype(np.int32))
        self.reduction.set_own(np.repeat((~on)[:, None], 3, axis=1).astype(np.float64))
        return on

    def tie_nodes(self, state: State) -> None:
        """FERigidNodeSet::Activate and Deactivate at `state`, for the
        analysis step the field table is in: the nodes a "rigid" boundary
        condition of the step ties follow their body from here, each from
        the place it has now in the frame of the body,
        m_ra - r0 = R^T (x - r), and those of a condition that has ended are
        free, with the displacement they have.

        Called where an analysis step starts, with the bodies as the step
        before left them (the orientation of the last converged state). A
        run that starts or continues calls it through `set_restart_data`,
        with the state it starts from: a tied node follows its body there,
        so the same place comes out. Nothing to do for a system without such
        a condition."""
        if self._acting is None:
            return
        on = self._set_acting()
        taken = on & ~self._acting.all(axis=0)
        if taken.any():
            u = state.u.numpy()
            b = self._node_body[taken]
            x = self._X[taken] + u[self._node_entry[taken]]
            r = self._centers[b] + u[self.first + 2 * b]
            R = np.array([rotation_matrix(q) for q in self.Qp])[b]
            arm0 = self.arm0.numpy().copy()
            arm0[taken] = np.einsum("kji,kj->ki", R, x - r)
            self.arm0.assign(arm0)
        self._launch_arms(state.u)

    def _launch_arms(self, u: wp.array) -> None:
        wp.launch(
            _arms,
            dim=len(self.node_entry),
            inputs=[self.node_entry, self.node_body, self.active, self.X, self.center, self.body_entry, u],
            outputs=[self.reduction.T, self.reduction.A],
            device=self.device,
        )

    # -- the state of the bodies ---------------------------------------------

    def _start_from_initial_conditions(self) -> None:
        """The velocities of the bodies at time zero, from their initial
        conditions (FERigidBodyVelocity::Activate: m_vp = m_vt = v;
        FERigidBodyAngularVelocity::Activate: m_wp = m_wt = w and
        m_hp = m_ht = J0 w, with J0 the inertia of the reference
        orientation). FEBio activates them before the initial accelerations
        are solved for (FEModel::Activate). The force of that solve
        (FESolidSolver2::ExternalForces) holds the inertial forces of the
        bodies, which set the rate of the angular momentum,
        m_dht = w x h + J al with al zero then: a body that spins about an
        axis that is not a principal one starts with that rate, in the mass
        matrix of the solve and as the rate of the last state of the first
        time step."""
        v0 = np.array([b.unknown.velocity for b in self.bodies], dtype=np.float64).reshape(-1, 3)
        w0 = np.array([b.unknown.angular_velocity for b in self.bodies], dtype=np.float64).reshape(-1, 3)
        self.vp, self.vt = v0.copy(), v0.copy()
        self.wp_, self.w = w0.copy(), w0.copy()
        self.hp = np.einsum("kij,kj->ki", self.inertia, w0)
        self.h = self.hp.copy()
        self.dhp = np.cross(w0, self.hp)
        self.dh = self.dhp.copy()

    def _at_time_zero(self, state: State):
        """The time integration of a dynamic first step at time zero, where
        FEBio solves for the initial accelerations, or None."""
        ti = self.system.time_integration if self.system is not None else None
        return ti if ti is not None and state.v is not None and state.dt == 0.0 and state.time == 0.0 else None

    def positions(self, u: wp.array) -> np.ndarray:
        """(bodies, 3) current position of the center of mass of every body."""
        return self._centers + self._entries(u)[0::2]

    def _entries(self, array: wp.array) -> np.ndarray:
        """(2 bodies, 3) host copy of the entries of the bodies."""
        return array[self.first : self.first + 2 * len(self.bodies)].numpy().copy()

    def _write_entries(self, array: wp.array, values: np.ndarray) -> None:
        host = wp.array(values, dtype=vec3d, device=self.device)
        wp.copy(array, host, dest_offset=self.first, count=len(values))

    # -- Term ----------------------------------------------------------------

    def _take_reaction(self, state: State, assembled: wp.array) -> None:
        """The reaction force and torque of every body at this residual
        (FERigidBody::m_Fr, m_Mr): minus what the terms assemble on the
        nodes of the body, as a force and as a moment about its center
        (FEResidualVector::Assemble, which FEBio's domains, surface loads
        and contact interfaces go through). Not counted, as in FEBio: a
        nodal load, which is assembled component by component
        (FERigidSolver::AssembleResidual), and the loads and the inertia of
        the body itself.

        Args:
            state: The state of the residual.
            assembled: What the terms before this one have added to the
                residual: the rigid system is the last term of a system.
        """
        from ..loads.nodal_load import NodalLoad

        R = wp.clone(assembled)
        nodal = [t for t in self.system.terms if isinstance(t, NodalLoad)]
        if nodal:
            own = wp.zeros_like(R)
            for term in nodal:
                term.residual(state, None, own)
            wp.launch(_subtract, dim=self.n, inputs=[own], outputs=[R], device=self.device)
        if self._dynamic(state) is not None and state.a_mass is not None:
            # The inertial force of the elements, and mass damping.
            self.system._dynamic_residual(state, R)
        before = self._entries(
            R
        ).copy()  # nothing of the bodies' own is in it yet (a copy: on the host the array is a view)
        self.reduction.carry_residual(R)
        self._reaction_trial = -(self._entries(R) - before)

    def begin_time_step(self) -> None:
        if self._uses_reaction and self._load_step != self.fields.step:
            # A step starts: its loads are activated, and those that read
            # the reaction take the one of the last converged state
            # (FERigidBodyForce::Activate; zero at the start of a run).
            for k, body in enumerate(self.bodies):
                for load in body.unknown.loads:
                    starts = load.steps is None and self._load_step is None
                    starts = starts or (load.steps is not None and load.steps[0] == self.fields.step)
                    if starts and load.uses_reaction:
                        load.reference = float(self.reaction[2 * k + load.component // 3, load.component % 3])
            self._load_step = self.fields.step
        self.Q = self.Qp.copy()
        self.Ui[:] = 0.0
        self.w, self.al, self.h, self.dh = self.wp_.copy(), self.alp.copy(), self.hp.copy(), self.dhp.copy()
        self.vt, self.at = self.vp.copy(), self.ap.copy()
        self._moved = False

    def commit(self, trial_history: Any) -> None:
        self.Qp = self.Q.copy()
        self.reaction = self._reaction_trial.copy()
        self.wp_, self.alp, self.hp, self.dhp = self.w.copy(), self.al.copy(), self.h.copy(), self.dh.copy()
        self.rp, self.vp, self.ap = self._rt.copy(), self.vt.copy(), self.at.copy()

    def rollback(self) -> None:
        self.Q = self.Qp.copy()

    def restart_data(self) -> dict | None:
        return {
            "Q": self.Qp.copy(),
            "r": self.rp.copy(),
            "v": self.vp.copy(),
            "a": self.ap.copy(),
            "w": self.wp_.copy(),
            "al": self.alp.copy(),
            "h": self.hp.copy(),
            "dh": self.dhp.copy(),
            "reaction": self.reaction.copy(),
            "references": np.array([load.reference for load in self._loads]),
            "load_step": np.array([-1 if self._load_step is None else self._load_step]),
        }

    def set_restart_data(self, data: dict | None, state: State) -> None:
        count = len(self.bodies)
        self.Qp = np.tile(IDENTITY, (count, 1)) if data is None else np.array(data["Q"], dtype=np.float64)
        self.Q = self.Qp.copy()
        get = lambda key: np.zeros((count, 3)) if data is None else np.array(data[key], dtype=np.float64)
        self.wp_, self.alp, self.hp, self.dhp = get("w"), get("al"), get("h"), get("dh")
        # A state file written before the translation was kept has none.
        held = lambda key: get(key) if data is None or key in data else np.zeros((count, 3))
        self.rp, self.vp, self.ap = held("r"), held("v"), held("a")
        self.vt, self.at = self.vp.copy(), self.ap.copy()
        self.reaction = np.zeros((2 * count, 3)) if data is None else np.array(data["reaction"], dtype=np.float64)
        self._reaction_trial = self.reaction.copy()
        references = np.zeros(len(self._loads)) if data is None else np.array(data["references"])
        for load, reference in zip(self._loads, references):
            load.reference = float(reference)
        step = -1 if data is None else int(np.array(data["load_step"]).ravel()[0])
        self._load_step = None if step < 0 else step
        if data is None:
            # The start of a run: the initial conditions of the bodies, and
            # the velocity of the center on the translation entries, which
            # the Newmark update of the system carries.
            self._start_from_initial_conditions()
            if state.v is not None and self.vp.any():
                v = self._entries(state.v)
                v[0::2] = self.vp
                self._write_entries(state.v, v)
        if data is None and state.a is not None:
            # The start of a run: the angular acceleration of each body is
            # what the initial accelerations gave its rotation entry
            # (FESolidSolver2::InitAccelerations, m_alt = m_alp = a0), zero
            # where no load acts at time zero.
            self.alp = self._entries(state.a)[1::2].copy()
        # The nodes a condition of the step ties, from the state of the start.
        self.tie_nodes(state)

    def equilibrated(self, state: State, at_rest: bool) -> None:
        """The bodies at the static equilibrium `state` that `equilibrate`
        found, which is no time step: the centers are where it put them,
        and with `at_rest` (it was found from a State of a dynamic step)
        nothing moves: no velocity, spin, momentum or rate of any."""
        self._rt = self._entries(state.u)[0::2].copy()
        self.rp = self._rt.copy()
        if at_rest:
            for name in ("vp", "ap", "wp_", "alp", "hp", "dhp"):
                setattr(self, name, np.zeros((len(self.bodies), 3)))

    def _symmetric_storage(self) -> bool:
        """True if the solver of the current step keeps a symmetric matrix:
        `symmetric_stiffness` of the input, symmetric unless it says
        otherwise (FESolver: m_msymm = REAL_SYMMETRIC)."""
        solver = self.model.steps[self.fields.step].control.child("solver")
        value = "symmetric" if solver is None else str(solver.get("symmetric_stiffness", "symmetric"))
        return value.strip().lower() in ("symmetric", "1")

    def _dynamic(self, state: State):
        """The time integration of the step if it is dynamic, or None."""
        ti = self.system.time_integration if self.system is not None else None
        return ti if ti is not None and state.v is not None and state.dt > 0.0 else None

    def _rotational_kinematics(self, state: State, ti, static: bool = False) -> None:
        """FERigidSolverNew::UpdateRigidBodies (and PrepStep, where the body
        has not turned): angular velocity and acceleration from the rotation
        of the time step, then the angular momentum and its rate as
        InertialForces takes them. In a static step InertialForces is not
        called and the rate is UpdateRigidBodies' own,
        (h - h_p) / (gamma dt) + dh_p (1 - 1 / gamma)."""
        dt, beta, gamma = state.dt, ti.beta, ti.gamma
        a = 1.0 / (beta * dt)
        b = a / dt
        c = 1.0 - 0.5 / beta
        for k in range(len(self.bodies)):
            q = quat_multiply(self.Q[k], self.Qp[k] * np.array([-1.0, -1.0, -1.0, 1.0]))
            vq = cayley_vector(q)
            turn = rotation_matrix(q)
            self._vq[k] = vq
            self.w[k] = turn @ (
                vq * (a * gamma) - self.wp_[k] + (self.wp_[k] + self.alp[k] * dt / 2.0) * (2.0 - gamma / beta)
            )
            self.al[k] = turn @ (vq * b - self.wp_[k] * a + self.alp[k] * c)
            R = rotation_matrix(self.Q[k])
            J = R @ self.inertia[k] @ R.T
            self.h[k] = J @ self.w[k]
            if static:
                self.dh[k] = (self.h[k] - self.hp[k]) / (gamma * dt) + self.dhp[k] * (1.0 - 1.0 / gamma)
            else:
                self.dh[k] = np.cross(self.w[k], self.h[k]) + J @ self.al[k]

    def _rotational_mass(self, state: State, ti) -> np.ndarray:
        """(bodies, 3, 3): FERigidSolver::RigidMassMatrix, the rotation block."""
        dt, beta, gamma = state.dt, ti.beta, ti.gamma
        skew = lambda v: np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
        out = np.zeros((len(self.bodies), 3, 3))
        for k in range(len(self.bodies)):
            R = rotation_matrix(self.Q[k])
            J = R @ self.inertia[k] @ R.T
            vq = self._vq[k]
            T = np.eye(3) + 0.5 * skew(vq) + 0.25 * np.outer(vq, vq)
            # Before the first update of a time step FEBio's body still
            # holds the angular momentum and its rate of the last state.
            h, dh = (self.h[k], self.dh[k]) if self._moved else (self.hp[k], self.dhp[k])
            K = (((skew(self.w[k]) * gamma + np.eye(3) / dt) @ J - skew(h) * gamma) / (beta * dt)) @ T - skew(dh)
            out[k] = ti.alpha_m * K
        return out

    def linearize(self, state: State, history: Any, exact: bool = False) -> BlockTangent:
        """The blocks of the bodies: zero on the translations, where the
        system adds the mass, and the rotational mass block in a dynamic
        step."""
        blocks = np.zeros((self.block_count, 3, 3))
        ti = self._dynamic(state)
        if ti is not None:
            K = self._rotational_mass(state, ti)
            if not exact and self._symmetric_storage():
                # FEBio with MKL Pardiso stores a symmetric matrix as its
                # lower triangle (CompactSymmMatrix::Assemble), so of this
                # block, which is not symmetric, the solve sees the lower
                # triangle mirrored (rigid_bodies.md, section 13 (R12)).
                K = np.array([np.tril(k) + np.tril(k, -1).T for k in K])
            blocks[1::2] = K
        wp.copy(self.rows, self._block_rows)
        wp.copy(self.cols, self._block_rows)
        self.vals.assign(blocks)
        return BlockTangent(self.n, self.rows, self.cols, self.vals)

    def add_initial_mass_blocks(self) -> None:
        """The rotation blocks of the mass matrix of the initial
        accelerations (System.mass_matrix): RigidMassMatrix at time zero,
        with alpha_m 1 and no turn (T = I),
        ((gamma W + I / dt) J - gamma H) / (beta dt) - DH with dt the first
        step size: J / (beta dt^2) at rest, and with W, H and DH of the
        initial angular velocity where the input gives one. Where the stiffness is
        symmetric FEBio with Pardiso keeps the lower triangle, as in the steps."""
        ti = self.system.time_integration
        dt = float(self.model.steps[0].control.get("step_size", 1.0))
        skew = lambda v: np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
        blocks = self.vals.numpy()
        for k in range(len(self.bodies)):
            R = rotation_matrix(self.Q[k])
            J = R @ self.inertia[k] @ R.T
            K = ((skew(self.w[k]) * ti.gamma + np.eye(3) / dt) @ J - skew(self.h[k]) * ti.gamma) / (
                ti.beta * dt
            ) - skew(self.dh[k])
            if self._symmetric_storage():
                K = np.tril(K) + np.tril(K, -1).T
            blocks[2 * k + 1] += K
        self.vals.assign(blocks)

    def take_initial_accelerations(self, state: State) -> None:
        """FESolidSolver2::InitAccelerations: a node of a body starts with
        the acceleration of the center of mass. The angular acceleration of
        each body is what was solved for on its rotation entry; it stays in
        `state.a` there and is taken when the run starts
        (`set_restart_data`)."""
        a = state.a.numpy()
        on = self.active.numpy() != 0  # all, but the nodes a later step ties
        a[self._node_entry[on]] = a[self.body_entry.numpy()[self._node_body[on]]]
        state.a.assign(a)
        state.a_mass.assign(a)

    def incremental_update(self, du, s, final, first, free, u_start, u) -> None:
        """FERigidSolverNew::UpdateRigidBodies at a trial increment `s du`
        on top of the increments accepted in this time step, and, with
        `final`, UpdateIncrements for the increment taken. `u` comes in with
        the increment added on every entry; the rotation entries and the
        nodes of the bodies are written here."""
        entries = self._entries(u)
        increments = self._entries(du)
        free_entries = self._entries(free)
        bc = self.fields.bc
        for k, body in enumerate(self.bodies):
            if body.unknown.rotations_known(self.fields.step):
                # All three known: the rotation of the prescribed values,
                # zero for a fixed component.
                vector = np.where(bc[body.rotation] == FIXED, 0.0, entries[2 * k + 1])
                self.Q[k] = quat_of_vector(vector)
                entries[2 * k + 1] = vector
                continue
            on = free_entries[2 * k + 1]
            q = quat_multiply(quat_of_cayley(float(s) * increments[2 * k + 1] * on), quat_of_cayley(self.Ui[k]))
            self.Q[k] = quat_multiply(q, self.Qp[k])
            entries[2 * k + 1] = rotation_vector(self.Q[k])
            if final:
                # Written on the components with an equation only.
                self.Ui[k] = np.where(on != 0.0, cayley_vector(q), self.Ui[k])
        self._moved = True
        self._write_entries(u, entries)
        self._position.assign(self._centers + entries[0::2])
        self._rotation.assign(np.array([rotation_matrix(q) for q in self.Q]))
        wp.launch(
            _place_nodes,
            dim=len(self.node_entry),
            inputs=[self.node_entry, self.node_body, self.active, self.X, self.arm0, self._position, self._rotation],
            outputs=[u],
            device=self.device,
        )

    def write_total_increment(self, Ui: wp.array) -> None:
        """The rotation entries of the total increment of the time step, as
        FEBio's solution vector holds them: the composed Cayley vector, not
        the sum of the increments. Called by the Newton loop after an
        increment is taken; its convergence norms count this."""
        entries = self._entries(Ui)
        for k, body in enumerate(self.bodies):
            if not body.unknown.rotations_known(self.fields.step):
                entries[2 * k + 1] = self.Ui[k]
        self._write_entries(Ui, entries)

    def update(self, state: State) -> int:
        """The arms of the nodes at this state, for the elimination."""
        self._launch_arms(state.u)
        ti = self._dynamic(state)
        if ti is not None:
            self._rotational_kinematics(state, ti)
            self._translational_kinematics(state, ti.beta, ti.gamma)
        elif state.dt > 0.0 and self._in_dynamic_run():
            beta, gamma = self._static_parameters()
            self._rotational_kinematics(state, _Newmark(beta, gamma), static=True)
            self._translational_kinematics(state, beta, gamma)
            if state.v is not None:
                # FEBio's body holds these, where the nodes hold the
                # predictor of the static step (analysis/dynamics.py,
                # static_predictor): the body entries take the body's.
                v, a = self._entries(state.v), self._entries(state.a)
                v[0::2], a[0::2] = self.vt, self.at
                self._write_entries(state.v, v)
                self._write_entries(state.a, a)
        return OK

    def _in_dynamic_run(self) -> bool:
        """True if a step of the run is dynamic: only then do the body
        velocities of a static step reach anything."""
        from ..analysis.dynamics import TimeIntegration

        return any(TimeIntegration.from_control(s.control) is not None for s in self.model.steps)

    def _static_parameters(self) -> tuple:
        """beta and gamma of a static step: the solver's own parameters
        (FESolidSolver2::InitStep copies m_beta, m_gamma into the time
        info; Init applies the rules of `rhoi` to a dynamic step only)."""
        solver = self.model.steps[self.fields.step].control.child("solver")
        beta = float(solver.get("beta", 0.25)) if solver is not None else 0.25
        gamma = float(solver.get("gamma", 0.5)) if solver is not None else 0.5
        return beta, gamma

    def _translational_kinematics(self, state: State, beta: float, gamma: float) -> None:
        """FERigidSolverNew::UpdateRigidBodies, the translation: m_at and
        m_vt from the displacement of the center in the time step."""
        dt = state.dt
        a, b, c = 1.0 / (beta * dt), 1.0 / (beta * dt * dt), 1.0 - 0.5 / beta
        self._rt = self._entries(state.u)[0::2]
        self.at = (self._rt - self.rp) * b - self.vp * a + self.ap * c
        self.vt = self.vp + (self.ap * (1.0 - gamma) + self.at * gamma) * dt

    def enter_dynamic(self, state: State) -> None:
        """A dynamic step after a static one: the body entries of the zero
        velocity and acceleration the step starts from take what the static
        step left on the bodies (the nodes start from zero, their
        predictor's values in a run that began static). FEBio solves no
        initial acceleration there (FESolidSolver2::Init)."""
        v, a = self._entries(state.v), self._entries(state.a)
        v[0::2], a[0::2] = self.vp, self.ap
        self._write_entries(state.v, v)
        self._write_entries(state.a, a)

    def residual(self, state: State, history: Any, out: wp.array) -> None:
        """The rigid loads on one component of a body (FERigidBodyForce::
        LoadVector, FERigidBodyMoment::LoadVector), and in a dynamic step
        the inertial moment. Where a load reads the reaction of a body, the
        reaction at this residual is taken first (`_take_reaction`)."""
        if self._uses_reaction:
            self._take_reaction(state, out)
        values = np.zeros((2 * len(self.bodies), 3))
        span = self._spans[self.fields.step]
        for k, body in enumerate(self.bodies):
            for load in body.unknown.loads:
                if load.steps is not None and self.fields.step not in load.steps:
                    continue
                factor = (
                    1.0
                    if load.load_controller is None
                    else self.model.load_controller(load.load_controller).value(state.time)
                )
                value = load.value * factor
                if load.kind == "FOLLOW":
                    # The force along its axis in the body's frame, turned
                    # by the current rotation, on all three translations
                    # (FERigidBodyForce::LoadVector, FORCE_FOLLOW). FEBio
                    # adds no stiffness for it, and neither does this.
                    f = np.zeros(3)
                    f[load.component] = value
                    values[2 * k] += rotation_matrix(self.Q[k]) @ f
                    continue
                if load.kind == "TARGET":
                    # A line over the analysis step from the reaction at
                    # activation to the value.
                    w = (state.time - span.start) / (span.end - span.start)
                    value = load.reference * (1.0 - w) + value * w
                elif load.relative:
                    value += load.reference
                values[2 * k + load.component // 3, load.component % 3] += value
        ti = self._dynamic(state) or self._at_time_zero(state)
        if ti is not None:
            # The inertial moment (InertialForces; at time zero part of the
            # force of the initial accelerations, nonzero for a body given an
            # angular velocity). The inertial force of the translation is
            # that of the mass of the system.
            for k in range(len(self.bodies)):
                values[2 * k + 1] -= ti.alpha_m * self.dh[k] + (1.0 - ti.alpha_m) * self.dhp[k]
        if not values.any():
            return
        entries = wp.array(self.first + np.arange(len(values), dtype=np.int32), dtype=wp.int32, device=self.device)
        wp.launch(
            _add_at,
            dim=len(values),
            inputs=[entries, wp.array(values, dtype=vec3d, device=self.device)],
            outputs=[out],
            device=self.device,
        )

    def mass_coefficients(self) -> np.ndarray:
        """The mass of each body on its translation block, and zero on the
        rotation block, whose inertia is not a number times the identity."""
        return np.stack([self.mass, np.zeros(len(self.bodies))], axis=1).reshape(-1)
