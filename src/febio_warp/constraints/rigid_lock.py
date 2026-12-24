# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The `rigid lock` connector: two rigid bodies held as they were at time zero.

docs/design/rigid_bodies.md, section 14.

FEBio counterpart
    FERigidLock (FEBioMech/FERigidLock.cpp, source at e4df3f8), with
    `laugon` PENALTY or AUGLAG.
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FERigidLock.cpp

Same as FEBio
    reference   the joint origin q0 and the joint basis e0, e1, e2 (from
                first_axis and second_axis, FERigidLock::Init) are taken in
                the reference configuration: qa0 = q0 - ra0 and
                qb0 = q0 - rb0 with ra0, rb0 the centers of mass at time
                zero, and both bodies carry the same basis. A lock that
                starts in a later step holds the bodies to their relation at
                time zero, not to the one they have when it starts
                (rigid_bodies.md R10: follow FEBio)
    gap         with Q the orientation of a body (from time zero) and r its
                center, za = Qa qa0, zb = Qb qb0, ea_i = Qa e_i,
                eb_i = Qb e_i:
                    c   = rb + zb - ra - za
                    ksi = 1/2 sum_i ea_i x eb_i
    force       F = L + eps c and M = U + ups ksi, with eps, ups the force
                and moment penalties and L, U the multipliers (zero in
                penalty form). On body A the force F and the moment
                za x F + M, on body B their opposites about its own arm:
                -F and -(zb x F) - M (FERigidLock::LoadVector). They are
                subtracted from the reaction of each body (m_Fr, m_Mr), which
                a `rigid_force` or `rigid_moment` of load_type TARGET reads
                when its step starts
    tangent     the 12 x 12 matrix of FERigidLock::StiffnessMatrix, as it is
                written there: not the derivative of the force (the arms of
                its columns are those at time t, and the rotation terms are
                FEBio's), and not symmetric. FEBio assembles a matrix of an
                element into a symmetric matrix as its lower triangle (MKL
                Pardiso, the baseline: CompactSymmMatrix::Assemble keeps
                the entries with row >= column; the skyline solver keeps
                the upper), so where the step asks for a symmetric
                stiffness the solve sees the lower triangle of this one
                mirrored, in the order of the equations;
                its columns on a prescribed component go whole to the
                right-hand side (FELinearSystem::Assemble). Both followed
    AUGLAG      after a converged iteration (FERigidLock::Augment): the
                trial multipliers L + eps c and U + ups ksi; converged when
                the relative change of their norms is below `tolerance` and
                |c|, |ksi| below `gaptol`, `angtol` (a tolerance of zero is
                not checked), not before `minaug` augmentations and always
                at `maxaug`; if not converged the multipliers are replaced.
                With auto_penalty, a gap above gaptol multiplies eps by
                max(|c| / gaptol, 100), and an angle above angtol ups by
                max(|ksi| / angtol, 100), for the rest of the run
    multipliers L, U and the penalties are kept from one time step to the
                next. When a time step is cut FEBio keeps the raised
                penalties, as here, but its dump restores the multipliers,
                which are kept here (restart.md D2, open)

Different, and why
    Nothing in what is built. Refused: LAGMULT (Lagrange multipliers, nine
    equations of their own), and a lock in a step with alpha_f below 1,
    where FEBio interpolates the kinematics between the last state and the
    iterate.

Gradients
    None: the rigid system is not followed by the adjoint
    (`adjoint_ready` is False there and here).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp

from ..assembly.system import BlockTangent, State, Term
from .rigid_parts import RigidLock
from .rigid_system import rotation_matrix

vec3d = wp.vec3d
mat33d = wp.mat33d


def _skew(v: np.ndarray) -> np.ndarray:
    """mat3da(v): the matrix of v x ."""
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


@wp.kernel
def _add_at(entries: wp.array(dtype=wp.int32), values: wp.array(dtype=vec3d), out: wp.array(dtype=vec3d)):
    k = wp.tid()
    wp.atomic_add(out, entries[k], values[k])


class RigidLockTerm(Term):
    """One `rigid lock` between two bodies of the rigid system.

    Args:
        lock: The connector as read (constraints/rigid_parts.py, RigidLock).
        rigid: The RigidSystem whose bodies it joins: their orientation,
            their centers and their entries.

    Placed after the rigid system in the term list, so that the reaction of
    the bodies is taken before the lock subtracts its force from it.
    """

    name = "rigid lock"
    internal = False
    element_type = "rigid"
    adjoint_ready = False
    #: Sixteen 3 x 3 blocks: the translation and rotation entries of the two
    #: bodies, each against each.
    block_count = 16

    def __init__(self, lock: RigidLock, rigid, device):
        self.lock = lock
        self.rigid = rigid
        self.device = device
        names = [b.material for b in rigid.bodies]
        self.a, self.b = names.index(lock.body_a), names.index(lock.body_b)
        centers = rigid._centers
        self.qa0 = lock.origin - centers[self.a]
        self.qb0 = lock.origin - centers[self.b]
        self.e0 = lock.axes
        # The entries of the four 3-vectors the lock acts on, in the order of
        # FEBio's 12 x 12 matrix: A translation, A rotation, B translation,
        # B rotation.
        first = rigid.first
        self.entries = np.array(
            [first + 2 * self.a, first + 2 * self.a + 1, first + 2 * self.b, first + 2 * self.b + 1], dtype=np.int32
        )
        self._entries_device = wp.array(self.entries, dtype=wp.int32, device=device)
        self._block_rows = wp.array(np.repeat(self.entries, 4), dtype=wp.int32, device=device)
        self._block_cols = wp.array(np.tile(self.entries, 4), dtype=wp.int32, device=device)
        self.eps = lock.force_penalty
        self.ups = lock.moment_penalty
        self.L = np.zeros(3)
        self.U = np.zeros(3)
        self._committed = (self.L.copy(), self.U.copy(), self.eps, self.ups)
        #: What each augmentation found: (naug, force change, gap, moment
        #: change, angle, converged), as FEBio logs it.
        self.augment_log = []

    # -- kinematics ----------------------------------------------------------

    def _kinematics(self, state: State) -> tuple:
        """(ra, za, ea, rb, zb, eb) at the iterate: centers, arms, and the
        joint basis carried by each body (rows)."""
        positions = self.rigid.positions(state.u)
        Qa = rotation_matrix(self.rigid.Q[self.a])
        Qb = rotation_matrix(self.rigid.Q[self.b])
        ra, rb = positions[self.a], positions[self.b]
        za, zb = Qa @ self.qa0, Qb @ self.qb0
        ea, eb = self.e0 @ Qa.T, self.e0 @ Qb.T
        return ra, za, ea, rb, zb, eb

    def _gap(self, kin, state: State) -> tuple:
        """(c, ksi): the gap of the joint origins and the angle vector. The
        lock: ksi = 1/2 sum_i ea_i x eb_i."""
        ra, za, ea, rb, zb, eb = kin
        c = rb + zb - ra - za
        ksi = 0.5 * np.cross(ea, eb).sum(axis=0)
        return c, ksi

    def _rotation_blocks(self, kin, state: State) -> tuple:
        """(Wba, Wab) of the rotation rows of the stiffness. The lock:
        1/2 sum_i skew(eb_i) skew(ea_i^t) and 1/2 sum_i skew(ea_i)
        skew(eb_i^t), with the axes at time t those of the iterate at
        alpha_f 1."""
        ra, za, ea, rb, zb, eb = kin
        Wba = 0.5 * sum(_skew(eb[j]) @ _skew(ea[j]) for j in range(3))
        Wab = 0.5 * sum(_skew(ea[j]) @ _skew(eb[j]) for j in range(3))
        return Wba, Wab

    def _forces(self, state: State) -> tuple:
        """(fa, fb, F, kinematics): the load vector of each body, as six
        numbers (FERigidLock::LoadVector)."""
        kin = self._kinematics(state)
        ra, za, ea, rb, zb, eb = kin
        c, ksi = self._gap(kin, state)
        F = self.L + c * self.eps
        M = self.U + ksi * self.ups
        fa = np.concatenate([F, np.cross(za, F) + M])
        fb = np.concatenate([-F, -np.cross(zb, F) - M])
        return fa, fb, F, kin

    # -- Term ----------------------------------------------------------------

    def residual(self, state: State, history: Any, out: wp.array) -> None:
        fa, fb, _, _ = self._forces(state)
        values = np.array([fa[:3], fa[3:], fb[:3], fb[3:]])
        wp.launch(
            _add_at,
            dim=4,
            inputs=[self._entries_device, wp.array(values, dtype=vec3d, device=self.device)],
            outputs=[out],
            device=self.device,
        )
        rigid = self.rigid
        if rigid._uses_reaction:
            # m_Fr -= fa, m_Mr -= ...: the reaction of each body counts the
            # lock (the rigid system took the rest of it just before).
            rows = [2 * self.a, 2 * self.a + 1, 2 * self.b, 2 * self.b + 1]
            rigid._reaction_trial[rows] -= values

    def stiffness(self, state: State) -> np.ndarray:
        """(12, 12) the matrix FEBio assembles: -alpha times the ke of
        FERigidLock::StiffnessMatrix, at alpha = 1."""
        kin = self._kinematics(state)
        ra, za, ea, rb, zb, eb = kin
        c, ksi = self._gap(kin, state)
        eps, ups = self.eps, self.ups
        F = self.L + c * eps
        I = np.eye(3)
        Za, Zb = _skew(za), _skew(zb)
        # At alpha = 1 the arms and axes at time t are those of the iterate.
        Zat, Zbt = Za, Zb
        Fh = _skew(F)
        Wba, Wab = self._rotation_blocks(kin, state)
        ke = np.block(
            [
                [-eps * I, eps * Zat, eps * I, -eps * Zbt],
                [-eps * Za, eps * Za @ Zat + Fh @ Zat + Wba * ups, eps * Za, -eps * Za @ Zbt - Wab * ups],
                [eps * I, -eps * Zat, -eps * I, eps * Zbt],
                [eps * Zb, -eps * Zb @ Zat - Wba * ups, -eps * Zb, eps * Zb @ Zbt - Fh @ Zbt + Wab * ups],
            ]
        )
        return -ke

    def linearize(self, state: State, history: Any, exact: bool = False) -> BlockTangent:
        K = self.stiffness(state)
        if not exact and self.rigid._symmetric_storage():
            # The lower triangle mirrored (MKL Pardiso), among the components with an
            # equation, in the order of the equations (entry, component);
            # the columns of the other components stay whole, for the
            # right-hand side.
            order = (3 * np.repeat(self.entries, 3) + np.tile(np.arange(3), 4)).astype(np.int64)
            system = self.rigid.system
            free = system.free.numpy()[self.entries].reshape(-1) != 0.0
            upper = (order[:, None] < order[None, :]) & free[:, None] & free[None, :]
            K = np.where(upper, K.T, K)
        blocks = K.reshape(4, 3, 4, 3).transpose(0, 2, 1, 3).reshape(16, 3, 3)
        wp.copy(self.rows, self._block_rows)
        wp.copy(self.cols, self._block_cols)
        self.vals.assign(blocks)
        return BlockTangent(self.rigid.n, self.rows, self.cols, self.vals)

    def augment(self, state: State, naug: int) -> bool:
        """FERigidLock::Augment."""
        lock = self.lock
        if lock.laugon != 1:
            return True
        c, ksi = self._gap(self._kinematics(state), state)
        normF0 = float(np.linalg.norm(self.L))
        Lm = self.L + c * self.eps
        normF1 = float(np.linalg.norm(Lm))
        normM0 = float(np.linalg.norm(self.U))
        Um = self.U + ksi * self.ups
        normM1 = float(np.linalg.norm(Um))
        gap, angle = float(np.linalg.norm(c)), float(np.linalg.norm(ksi))
        pctn = abs((normF1 - normF0) / normF1) if abs(normF1) > 1e-10 else 0.0
        qctn = abs((normM1 - normM0) / normM1) if abs(normM1) > 1e-10 else 0.0
        converged = True
        if lock.tolerance and (pctn >= lock.tolerance or qctn >= lock.tolerance):
            converged = False
        if lock.gaptol and gap >= lock.gaptol:
            converged = False
        if lock.angtol and angle >= lock.angtol:
            converged = False
        if naug < lock.minaug:
            converged = False
        if naug >= lock.maxaug:
            converged = True
        if not converged:
            self.L, self.U = Lm, Um
        if lock.auto_penalty:
            if lock.gaptol and gap > lock.gaptol:
                self.eps = max(gap / lock.gaptol, 100.0) * self.eps
            if lock.angtol and angle > lock.angtol:
                self.ups = max(angle / lock.angtol, 100.0) * self.ups
        self.augment_log.append((naug, pctn, gap, qctn, angle, converged))
        return converged

    def commit(self, trial_history: Any) -> None:
        self._committed = (self.L.copy(), self.U.copy(), self.eps, self.ups)

    def restart_data(self) -> dict | None:
        L, U, eps, ups = self._committed
        return {"L": L.copy(), "U": U.copy(), "penalties": np.array([eps, ups])}

    def set_restart_data(self, data: dict | None, state: State) -> None:
        if data is None:
            self.L, self.U = np.zeros(3), np.zeros(3)
            self.eps, self.ups = self.lock.force_penalty, self.lock.moment_penalty
        else:
            self.L = np.array(data["L"], dtype=np.float64)
            self.U = np.array(data["U"], dtype=np.float64)
            self.eps, self.ups = (float(x) for x in np.array(data["penalties"]).ravel())
        self._committed = (self.L.copy(), self.U.copy(), self.eps, self.ups)
