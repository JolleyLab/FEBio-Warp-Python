# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The `rigid revolute joint` connector: two rigid bodies on a common axis.

Handoff T, piece T4 (December 2026): the joints that turn the arms of the
clip of the open mitral dilation input. docs/design/rigid_bodies.md,
section 15.

FEBio counterpart
    FERigidRevoluteJoint (FEBioMech/FERigidRevoluteJoint.cpp, the same at
    4.13.0 and at develop a2a2bdac), with `laugon` PENALTY or AUGLAG.
    https://github.com/febiosoftware/FEBio/blob/develop/FEBioMech/FERigidRevoluteJoint.cpp

Same as FEBio
    It is the `rigid lock` (constraints/rigid_lock.py) with another angle
    vector and other rotation blocks of its matrix; the gap of the joint
    origins, the forces on the bodies, the reaction, the 12 x 12 matrix
    around them, the augmentations and auto_penalty are those of the lock,
    line for line (FERigidRevoluteJoint::LoadVector, StiffnessMatrix,
    Augment). The basis e0, e1, e2 comes from rotation_axis and
    transverse_axis (FERigidRevoluteJoint::Init); e0 is the axis.
    angle       with ea_0, eb_0 the axis carried by each body:
                  without prescribed_rotation   ksi = 1/2 ea_0 x eb_0
                  with it                       q = Qb Qa^-1, the rotation of
                      B relative to A; a the rotation by theta(t) about ea_0,
                      with theta(t) = `rotation` times its load curve at the
                      time of the iterate (radians); r = a q^-1;
                      ksi = r.GetVector() r.GetAngle() (axis times angle,
                      the angle in [0, 2 pi] as quatd::GetAngle has it)
    blocks      without prescribed_rotation Wba = 1/2 skew(eb_0) skew(ea_0)
                and Wab = 1/2 skew(ea_0) skew(eb_0); with it, at alpha_f 1,
                Wba = A and Wab = R, the rotation matrices of a and r
                (FEBio's A (I tr Qa - Qa) / 2 with Qa = I)

Different, and why
    Nothing in what is built. Refused when read (rigid_parts.py): a
    prescribed `moment` (m_Mp), `force_damping`, `moment_damping`,
    `torsion_stiffness`, LAGMULT; and, through the bodies, alpha_f < 1.

Gradients
    None, as for the lock.
"""

from __future__ import annotations

import numpy as np

from ..assembly.system import State
from .rigid_lock import RigidLockTerm, _skew
from .rigid_parts import RigidRevoluteJoint
from .rigid_system import quat_angle, quat_axis, quat_multiply, quat_of_angle, rotation_matrix

_CONJUGATE = np.array([-1.0, -1.0, -1.0, 1.0])


class RigidRevoluteJointTerm(RigidLockTerm):
    """One `rigid revolute joint` between two bodies of the rigid system.

    Args:
        joint: The connector as read (constraints/rigid_parts.py,
            RigidRevoluteJoint).
        rigid: The RigidSystem whose bodies it joins.
    """

    name = "rigid revolute joint"

    def __init__(self, joint: RigidRevoluteJoint, rigid, device):
        super().__init__(joint, rigid, device)

    def angle(self, time: float) -> float:
        """theta(t): `rotation` times its load curve."""
        joint = self.lock
        if joint.rotation_lc is None:
            return joint.rotation
        return joint.rotation * self.rigid.model.load_controller(joint.rotation_lc).value(time)

    def _quaternions(self, kin, state: State) -> tuple:
        """(a, r): the prescribed rotation about the axis of A, and what is
        left of it after the rotation of B relative to A."""
        ea = kin[2]
        q = quat_multiply(self.rigid.Q[self.b], self.rigid.Q[self.a] * _CONJUGATE)
        a = quat_of_angle(self.angle(state.time), ea[0])
        r = quat_multiply(a, q * _CONJUGATE)
        return a, r

    def _gap(self, kin, state: State) -> tuple:
        ra, za, ea, rb, zb, eb = kin
        c = rb + zb - ra - za
        if self.lock.prescribed_rotation:
            _, r = self._quaternions(kin, state)
            ksi = quat_axis(r) * quat_angle(r)
        else:
            ksi = 0.5 * np.cross(ea[0], eb[0])
        return c, ksi

    def _rotation_blocks(self, kin, state: State) -> tuple:
        ra, za, ea, rb, zb, eb = kin
        if self.lock.prescribed_rotation:
            a, r = self._quaternions(kin, state)
            return rotation_matrix(a), rotation_matrix(r)
        return 0.5 * _skew(eb[0]) @ _skew(ea[0]), 0.5 * _skew(ea[0]) @ _skew(eb[0])
