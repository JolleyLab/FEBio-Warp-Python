# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Rigid bodies with unknowns: the update of the bodies, their nodes and their loads.

TEMPLATE (Handoff K, thread K1, December 2026). Structure for discussion, not
final. docs/design/rigid_bodies.md, sections 4 and 5.

FEBio counterpart
    FERigidBody, FERigidSystem and FERigidSolverNew: a rigid body has up to
    six equations, its nodes have none and follow it, and what is assembled
    on its nodes is carried to its equations.
    https://github.com/febiosoftware/FEBio/blob/develop/FEBioMech/FERigidSolver.cpp
    https://github.com/febiosoftware/FEBio/blob/develop/FEBioMech/FERigidBody.cpp
    https://github.com/febiosoftware/FEBio/blob/develop/FEBioMech/FERigidForce.cpp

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
                component, whatever the rotation was before (question 14 of
                docs/design/open_questions.md)
    the entry   `rigid rotation` holds the rotation vector of Q
                (FERigidBody::m_Ut[3..5], from quatd::GetRotationVector: the
                angle is in [0, 2 pi]), or the prescribed values where all
                three are known
    nodes       x = r + Q (X - r0) for every node of a body, with r0 the
                center of mass in the reference configuration and r its
                current position (FERigidSystem::UpdateMesh); the nodal
                displacement is x - X
    elimination the stiffness and the residual of the nodes go to the body
                through the arm z = x - r: column matrices [I, -Z], row
                matrices [I; Z] with Z f = z x f
                (FERigidSolver::RigidStiffnessSolid, FEResidualVector::
                Assemble), at alpha_f = 1. FEBio's tangent leaves out the
                change of the arm with the rotation, and so does this one
    loads       `rigid_force` and `rigid_moment` with load_type LOAD: the
                value times its load curve on the equation of one component
                (FERigidBodyForce::LoadVector, FERigidBodyMoment::LoadVector)
    rigid parts no stiffness, no internal force and no element mass
                (FERigidSolidDomain); the part is in the term list as
                geometry (constraints/rigid.py)

Different, and why
    The bodies are few, so their kinematics are computed on the host, in
    NumPy, from the handful of numbers of their entries; the nodes, which
    are many, are placed and their arms formed by kernels on the device.

Reserved, not implemented
    Mass and inertia (a dynamic step with such a body is refused), initial
    conditions, the load types FOLLOW and TARGET and `relative` loads,
    connectors, clamped shell nodes, a parent body, the interpolation of the
    row arm with alpha_f below 1, and the body state in the State (it is
    held by this term and committed with the time step, as the beam domain
    holds its rotations).

Gradients
    None: `adjoint_ready` is False, and a system with dependent entries is
    refused by the adjoint (docs/design/rigid_bodies.md, section 8).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp

from ..assembly.reduction import Reduction
from ..assembly.system import State, Term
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
    X: wp.array(dtype=vec3d),
    arm0: wp.array(dtype=vec3d),
    position: wp.array(dtype=vec3d),
    rotation: wp.array(dtype=mat33d),
    u: wp.array(dtype=vec3d),
):
    """u = r + Q (X - r0) - X at every node of a body (FERigidSystem::UpdateMesh)."""
    k = wp.tid()
    b = node_body[k]
    u[node_entry[k]] = position[b] + rotation[b] * arm0[k] - X[k]


@wp.kernel
def _arms(
    node_entry: wp.array(dtype=wp.int32),
    node_body: wp.array(dtype=wp.int32),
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
    and a force f on it is the force f and the moment z x f on the body."""
    k = wp.tid()
    b = node_body[k]
    z = X[k] + u[node_entry[k]] - (center[b] + u[body_entry[b]])
    Z = wp.skew(z)
    identity = wp.identity(n=3, dtype=wp.float64)
    T[2 * k] = identity
    A[2 * k] = identity
    T[2 * k + 1] = -Z
    A[2 * k + 1] = Z


@wp.kernel
def _add_at(
    entries: wp.array(dtype=wp.int32),
    values: wp.array(dtype=vec3d),
    out: wp.array(dtype=vec3d),
):
    k = wp.tid()
    wp.atomic_add(out, entries[k], values[k])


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
    block_count = 0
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
        # Dependent entries: every node of a body follows the two entries of
        # the body in all three components.
        k = np.arange(len(nodes))
        masters = np.stack([node_body * 2 + self.first, node_body * 2 + self.first + 1], axis=1).ravel()
        self.reduction = Reduction(
            fields.count, node_entry, np.zeros((len(nodes), 3)), np.repeat(k, 2), masters, device
        )
        # The orientation at the last converged state (m_qp), the one of the
        # iterate (m_qt), and the rotation increment of the time step, as
        # FEBio's solution vector holds it (the Cayley vector, Ui).
        self.Qp = np.tile(IDENTITY, (count, 1))
        self.Q = self.Qp.copy()
        self.Ui = np.zeros((count, 3))
        self._position = wp.zeros(count, dtype=vec3d, device=device)
        self._rotation = wp.zeros(count, dtype=mat33d, device=device)

    # -- the state of the bodies ---------------------------------------------

    def positions(self, u: wp.array) -> np.ndarray:
        """(bodies, 3) current position of the center of mass of every body."""
        return self._centers + self._entries(u)[0::2]

    def _entries(self, array: wp.array) -> np.ndarray:
        """(2 bodies, 3) host copy of the entries of the bodies."""
        return array[self.first : self.first + 2 * len(self.bodies)].numpy()

    def _write_entries(self, array: wp.array, values: np.ndarray) -> None:
        host = wp.array(values, dtype=vec3d, device=self.device)
        wp.copy(array, host, dest_offset=self.first, count=len(values))

    # -- Term ----------------------------------------------------------------

    def begin_time_step(self) -> None:
        self.Q = self.Qp.copy()
        self.Ui[:] = 0.0

    def commit(self, trial_history: Any) -> None:
        self.Qp = self.Q.copy()

    def rollback(self) -> None:
        self.Q = self.Qp.copy()

    def restart_data(self) -> dict | None:
        return {"Q": self.Qp.copy()}

    def set_restart_data(self, data: dict | None, state: State) -> None:
        count = len(self.bodies)
        self.Qp = np.tile(IDENTITY, (count, 1)) if data is None else np.array(data["Q"], dtype=np.float64)
        self.Q = self.Qp.copy()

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
        self._write_entries(u, entries)
        self._position.assign(self._centers + entries[0::2])
        self._rotation.assign(np.array([rotation_matrix(q) for q in self.Q]))
        wp.launch(
            _place_nodes,
            dim=len(self.node_entry),
            inputs=[self.node_entry, self.node_body, self.X, self.arm0, self._position, self._rotation],
            outputs=[u],
            device=self.device,
        )

    def update(self, state: State) -> int:
        """The arms of the nodes at this state, for the elimination."""
        wp.launch(
            _arms,
            dim=len(self.node_entry),
            inputs=[self.node_entry, self.node_body, self.X, self.center, self.body_entry, state.u],
            outputs=[self.reduction.T, self.reduction.A],
            device=self.device,
        )
        return OK

    def residual(self, state: State, history: Any, out: wp.array) -> None:
        """The rigid loads: a value times its load curve on one component of
        a body (load_type LOAD)."""
        values = np.zeros((2 * len(self.bodies), 3))
        for k, body in enumerate(self.bodies):
            for load in body.unknown.loads:
                if load.steps is not None and self.fields.step not in load.steps:
                    continue
                factor = (
                    1.0
                    if load.load_controller is None
                    else self.model.load_controller(load.load_controller).value(state.time)
                )
                values[2 * k + load.component // 3, load.component % 3] += load.value * factor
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
        return np.zeros(0)  # no blocks
