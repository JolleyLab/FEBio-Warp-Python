# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Rigid body and rigid connector outputs: FEBio's plot variables `rigid
position` ... `rigid torque` and its log records `rigid_body_data` and
`rigid_connector_data`.

Handoff AG, stage 1 (pieces 1d to 1f), December 6, 2026. Design note:
docs/design/output.md, section 3.7.

FEBio counterpart
    FEPlotRigid* (FEBioMech/FEBioMechPlot.cpp): one vector per rigid part
    (FEPlotDomainData, FMT_REGION), the value of the body of the part's
    material. FELogRigidBody* and FELogRigidConnector*
    (FEBioMech/FEBioMechData.cpp), read by ObjectDataRecord (items: rigid
    material IDs) and NLConstraintDataRecord (items: places among the
    nonlinear constraints, from 1).
    https://github.com/febiosoftware/FEBio/blob/develop/FEBioMech/FEBioMechPlot.cpp
    https://github.com/febiosoftware/FEBio/blob/develop/FEBioMech/FEBioMechData.cpp

Same as FEBio (read at develop a2a2bdac)
    position    FERigidBody::m_rt, the center of mass. FEBio's `rigid
                position` is this too, not a displacement
    rotation    m_qt as a quaternion (x, y, z, w); `rigid angular position`
                and `rigid rotation vector` are both its rotation vector
                (quatd::GetRotationVector, angle in [0, 2 pi]); the log's
                thx, thy, thz the same; R11 ... R33 its rotation matrix
    Euler       m_euler: quatd::GetEuler of m_qt (roll X, pitch Y, yaw Z),
                unwrapped against the angles before (FERigidBody::
                SetRotation), with FEBio's handling of gimbal lock
    velocity,   m_vt, m_at, m_wt, m_alt. FEBio updates them by the Newmark
    acceleration rule from the motion of the time step in every step, a
                static one too (beta 1/4, gamma 1/2 there), and for a body
                the input moves as for one with unknowns
                (FERigidSolverNew::UpdateRigidBodies)
    force,      m_Fr, m_Mr: the reaction of the body (constraints/
    torque      rigid_system.py, `_take_reaction`)
    connector   m_F and m_M of a `rigid lock` or `rigid revolute joint`
                (L + c eps and U + ksi ups at the state: FERigidLock::Update,
                FERigidRevoluteJoint::Update); RCx ... the relative
                translation rb + zb - ra - za and RCthx ... the rotation
                vector of Qb Qa^-1, each projected on the joint basis
                carried by body A (RelativeTranslation and RelativeRotation
                with their default, global false). A connector that has not
                acted yet logs zeros (FERigidLock::Reset); one whose step has
                ended keeps its last values
Different, and why
    The Euler angles are unwrapped once per output state; FEBio unwraps at
    every update of the rotation, iterations included. The two differ only
    where a body turns by more than pi in a time step.
Gradients
    None: outputs of the rigid system, which the adjoint refuses.
"""

from __future__ import annotations

import numpy as np

# The quaternion helpers of constraints/rigid_system.py are imported where
# they are used: the registry and the coverage report import this module
# and do not need Warp.

_CONJUGATE = np.array([-1.0, -1.0, -1.0, 1.0])

#: The keys of one body's values in StateResult.rigid[material].
BODY_KEYS = (
    "position",
    "quaternion",
    "rotation vector",
    "Euler angle",
    "velocity",
    "acceleration",
    "angular velocity",
    "angular acceleration",
    "force",
    "torque",
)


def euler_angles(q: np.ndarray, previous: np.ndarray) -> np.ndarray:
    """FERigidBody::SetRotation: quatd::GetEuler of q, unwrapped against the
    angles `previous`."""
    x, y, z, w = q
    X = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    t2 = min(1.0, max(-1.0, 2.0 * (w * y - z * x)))
    Y = np.arcsin(t2)
    if abs(t2) > 1.0 - 1e-14:
        # quatd::GetEuler at gimbal lock: all of the rotation in X.
        X = 2.0 * np.arctan2(x, w)
        X = X - 2.0 * np.pi if X > np.pi else (X + 2.0 * np.pi if X <= -np.pi else X)
        Z = 0.0
    else:
        Z = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    e0 = previous
    if abs(np.sin(Y)) > 1.0 - 1e-14:
        # SetRotation keeps the previous yaw at gimbal lock.
        Z = e0[2]
        X += Z if Y > 0 else -Z

    def unwrap(a, ref):
        return a + 2.0 * np.pi * np.floor((ref - a) / (2.0 * np.pi) + 0.5)

    e1 = np.array([unwrap(X, e0[0]), unwrap(Y, e0[1]), unwrap(Z, e0[2])])
    e2 = np.array([unwrap(X + np.pi, e0[0]), unwrap(np.pi - Y, e0[1]), unwrap(Z + np.pi, e0[2])])
    return e1 if (e1 - e0) @ (e1 - e0) <= (e2 - e0) @ (e2 - e0) else e2


class RigidOutputs:
    """What FEBio's rigid bodies and connectors hold, kept from one output
    state to the next on the host: the Newmark update of the velocities of
    a body where the run does not carry them, and the Euler angles, which
    FEBio unwraps against the last ones.

    One per System, made by `collect` on its first call.
    """

    def __init__(self, system):
        from ..constraints.rigid_parts import (
            _block_material,
            mass_properties,
            rigid_materials,
            rigid_motions,
            rigid_unknowns,
            volume_centroid,
        )

        model = system.model
        self.system = system
        self.rigid = getattr(system, "rigid", None)
        self.unknown = {} if self.rigid is None else {b.material: k for k, b in enumerate(self.rigid.bodies)}
        motions, _ = rigid_motions(model)
        unknowns = rigid_unknowns(model)
        self.motions = {name: m for name, m in motions.items() if name not in unknowns}
        self.materials = [name for name in rigid_materials(model) if name in self.unknown or name in self.motions]
        self.center = {}
        for name in self.materials:
            if name in self.unknown:
                self.center[name] = np.asarray(self.rigid.bodies[self.unknown[name]].center, dtype=np.float64)
                continue
            declared = model.material(name).value("center_of_mass")
            try:
                self.center[name] = mass_properties(
                    model, name, None if declared is None else np.asarray(declared, dtype=np.float64).ravel()
                )[1]
            except ValueError:
                self.center[name] = volume_centroid(model, name)
        # The nodes of a body the input moves, for its reaction.
        self.nodes = {}
        for name in self.motions:
            nodes = [np.unique(b.connectivity) for b in model.mesh.blocks if _block_material(model, b) == name]
            self.nodes[name] = np.unique(np.concatenate(nodes)) if nodes else np.zeros(0, np.int64)
        self.last = None  # {material: values} of the last output state
        self.connector_last = None

    # -- bodies --------------------------------------------------------------

    def _pose(self, name: str, state, step: int) -> tuple:
        """(position, quaternion) of a body at `state`."""
        from ..constraints.rigid_system import quat_of_vector

        if name in self.unknown:
            k = self.unknown[name]
            return self.rigid.positions(state.u)[k], self.rigid.Q[k].copy()
        motion = self.motions[name]
        model = self.system.model
        q = motion.components(model, self.motions, step, state.time)
        return self.center[name] + q[:3], quat_of_vector(q[3:])

    def _newmark(self, r: np.ndarray, Q: np.ndarray, before: dict, dt: float, dynamic: bool) -> dict:
        """FERigidSolverNew::UpdateRigidBodies from the motion of the time
        step that ends at this state."""
        from ..constraints.rigid_system import cayley_vector, quat_multiply, rotation_matrix

        ti = self.system.time_integration
        beta, gamma = (ti.beta, ti.gamma) if ti is not None and dynamic else (0.25, 0.5)
        if dt <= 0.0:
            return {k: before[k] for k in ("velocity", "acceleration", "angular velocity", "angular acceleration")}
        a, b, c = 1.0 / (beta * dt), 1.0 / (beta * dt * dt), 1.0 - 0.5 / beta
        rp, vp, ap = before["position"], before["velocity"], before["acceleration"]
        at = (r - rp) * b - vp * a + ap * c
        vt = vp + (ap * (1.0 - gamma) + at * gamma) * dt
        q = quat_multiply(Q, before["quaternion"] * _CONJUGATE)
        vq = cayley_vector(q)
        turn = rotation_matrix(q)
        wp_, alp = before["angular velocity"], before["angular acceleration"]
        wt = turn @ (vq * (a * gamma) - wp_ + (wp_ + alp * dt / 2.0) * (2.0 - gamma / beta))
        alt = turn @ (vq * b - wp_ * a + alp * c)
        return {"velocity": vt, "acceleration": at, "angular velocity": wt, "angular acceleration": alt}

    def bodies(self, state, internal: np.ndarray | None) -> dict:
        """{material: {key of BODY_KEYS: value}} at a converged state.

        Args:
            state: The converged State.
            internal: (entries, 3) minus what the terms assemble on every
                entry at this state (the array `collect` forms for the
                nodal reactions, with the contact terms FEBio assembles
                through FEResidualVector), for the reaction of a body the
                input moves; None to leave it zero.
        """
        from ..constraints.rigid_system import IDENTITY, rotation_vector

        system = self.system
        step = system.fields.step
        out = {}
        for name in self.materials:
            r, Q = self._pose(name, state, step)
            before = None if self.last is None else self.last.get(name)
            if before is None:
                before = {
                    "position": r.copy(),
                    "quaternion": IDENTITY.copy(),
                    "Euler angle": np.zeros(3),
                    **{k: np.zeros(3) for k in BODY_KEYS[4:8]},
                }
            values = {"position": r, "quaternion": Q, "rotation vector": rotation_vector(Q)}
            values["Euler angle"] = euler_angles(Q, before["Euler angle"])
            k = self.unknown.get(name)
            ti = system.time_integration
            if k is not None and ti is not None and state.v is not None and state.dt > 0.0:
                # A dynamic step with a body that has unknowns: what the
                # rigid system carries (its translation entry, w and al).
                entry = self.rigid.bodies[k].displacement
                values["velocity"] = state.v[entry : entry + 1].numpy()[0].copy()
                values["acceleration"] = state.a[entry : entry + 1].numpy()[0].copy()
                values["angular velocity"] = self.rigid.w[k].copy()
                values["angular acceleration"] = self.rigid.al[k].copy()
            elif self.last is None:
                values.update({key: np.zeros(3) for key in BODY_KEYS[4:8]})
            else:
                values.update(self._newmark(r, Q, before, float(state.dt), state.v is not None))
            if k is not None:
                values["force"] = self.rigid.reaction[2 * k].copy()
                values["torque"] = self.rigid.reaction[2 * k + 1].copy()
            elif internal is not None and len(self.nodes[name]):
                # m_Fr, m_Mr of a body the input moves: minus what is
                # assembled on its nodes, and its moment about the center.
                entries = system.fields.entries_of("displacement")[self.nodes[name]]
                f = -internal[entries]
                x = system.model.mesh.nodes[self.nodes[name]] + state.u.numpy()[entries]
                values["force"] = f.sum(axis=0)
                values["torque"] = np.cross(x - r, f).sum(axis=0)
            else:
                values["force"], values["torque"] = np.zeros(3), np.zeros(3)
            out[name] = values
        self.last = out
        return out

    # -- connectors ----------------------------------------------------------

    def connectors(self, state) -> list:
        """[{"force", "moment", "translation", "rotation"}] for every rigid
        connector, in FEBio's order of nonlinear constraints (those of the
        model, then those of each step)."""
        from ..constraints.rigid_lock import RigidLockTerm
        from ..constraints.rigid_system import quat_multiply, rotation_vector

        # All connectors, those of other steps too (System.all_terms).
        terms = [t for t in self.system.all_terms if isinstance(t, RigidLockTerm)]
        step = self.system.fields.step
        if self.connector_last is None:
            self.connector_last = [{"force": np.zeros(3), "moment": np.zeros(3)} for _ in terms]
        out = []
        for term, last in zip(terms, self.connector_last):
            kin = term._kinematics(state)
            ra, za, ea, rb, zb, eb = kin
            q = quat_multiply(self.rigid.Q[term.b], self.rigid.Q[term.a] * _CONJUGATE)
            values = {
                # RelativeTranslation and RelativeRotation are evaluated from
                # the bodies whenever they are logged, whether or not the
                # connector acts (seen in FEBio develop: a lock of step 4
                # logs them from step 1 on).
                "translation": ea @ (rb + zb - ra - za),
                "rotation": ea @ rotation_vector(q),
            }
            if term.steps is not None and step not in term.steps:
                # m_F, m_M are updated only while the connector acts: zero
                # before (Reset), the last values after.
                values["force"], values["moment"] = last["force"], last["moment"]
            else:
                c, ksi = term._gap(kin, state)
                values["force"], values["moment"] = term.L + c * term.eps, term.U + ksi * term.ups
            out.append(values)
        self.connector_last = out
        return out


def connector_records(model) -> list:
    """The `rigid_connector` entries in FEBio's order of nonlinear
    constraints: those of the model's Rigid section, then those of each
    step's, in file order (the order build_system makes their terms in)."""
    from ..constraints.rigid_parts import rigid_records

    out = [r for r in rigid_records(model) if r.tag == "rigid_connector"]
    for step in model.steps:
        out += [c for r in step.other if r.tag == "Rigid" for c in r.children if c.tag == "rigid_connector"]
    return out


def wanted(model) -> bool:
    """True if the output asks for anything of a rigid body or connector: a
    plot variable FEPlotRigid*, or a `rigid_body_data` or
    `rigid_connector_data` record. Nothing is computed otherwise (a body
    whose center this code does not compute stays out of the way)."""
    from .registry import PLOT_VARIABLES, plot_requests

    for name, _ in plot_requests(model):
        variable = PLOT_VARIABLES.get(name)
        if variable is not None and variable.febio_class.startswith("FEPlotRigid"):
            return True
    if model.output is None:
        return False
    return any(
        child.tag in ("rigid_body_data", "rigid_connector_data")
        for logfile in model.output.all("logfile")
        for child in logfile.children
    )


def needs_reaction(model) -> bool:
    """True if the output asks for the reaction of a rigid body: the plot
    variables `rigid force` and `rigid torque`, or the log names Fx ... Mz
    of a `rigid_body_data` record."""
    from .registry import plot_requests

    if any(name in ("rigid force", "rigid torque") for name, _ in plot_requests(model)):
        return True
    if model.output is None:
        return False
    for logfile in model.output.all("logfile"):
        for child in logfile.children:
            if child.tag == "rigid_body_data":
                names = {n.strip() for n in str(child.attrs.get("data", "")).split(";")}
                if names & {"Fx", "Fy", "Fz", "Mx", "My", "Mz"}:
                    return True
    return False


def collect(system, state, out, internal: np.ndarray | None) -> None:
    """Fill `out.rigid` and `out.connectors` (a StateResult) at a converged
    state, where the model has rigid bodies."""
    keeper = getattr(system, "_rigid_outputs", None)
    if keeper is None:
        keeper = system._rigid_outputs = RigidOutputs(system)
    if not keeper.materials:
        return
    out.rigid = keeper.bodies(state, internal)
    if keeper.rigid is not None:
        out.connectors = keeper.connectors(state)


# ---------------------------------------------------------------------------
# plot variables and log names


def plot_values(key: str):
    """Producer of a rigid plot variable: {part name: (1, 3)} for every part
    whose material is a rigid body (FMT_REGION), as FEPlotRigid*::Save,
    which returns false for a part of another material."""

    def values(model, state):
        rigid = getattr(state, "rigid", None)
        if not rigid:
            return None
        from ..constraints.rigid_parts import _block_material

        out = {}
        for block in model.mesh.blocks:
            material = _block_material(model, block)
            if material in rigid:
                out[block.name] = np.asarray(rigid[material][key], dtype=np.float64).reshape(1, 3)
        return out

    return values


def _component(key: str, i: int):
    return lambda body: body[key][i]


def _matrix(i: int, j: int):
    def value(body):
        from ..constraints.rigid_system import rotation_matrix

        return rotation_matrix(body["quaternion"])[i, j]

    return value


#: rigid_body_data: FEBio's log name -> value of one body's dict.
RIGID_BODY_DATA = {}
for _names, _key in (
    (("x", "y", "z"), "position"),
    (("vx", "vy", "vz"), "velocity"),
    (("ax", "ay", "az"), "acceleration"),
    (("thx", "thy", "thz"), "rotation vector"),
    (("omx", "omy", "omz"), "angular velocity"),
    (("alx", "aly", "alz"), "angular acceleration"),
    (("qx", "qy", "qz", "qw"), "quaternion"),
    (("EulerX", "EulerY", "EulerZ"), "Euler angle"),
    (("Fx", "Fy", "Fz"), "force"),
    (("Mx", "My", "Mz"), "torque"),
):
    for _i, _name in enumerate(_names):
        RIGID_BODY_DATA[_name] = _component(_key, _i)
for _i in range(3):
    for _j in range(3):
        RIGID_BODY_DATA[f"R{_i + 1}{_j + 1}"] = _matrix(_i, _j)

#: rigid_connector_data: FEBio's log name -> value of one connector's dict.
RIGID_CONNECTOR_DATA = {}
for _names, _key in (
    (("RCFx", "RCFy", "RCFz"), "force"),
    (("RCMx", "RCMy", "RCMz"), "moment"),
    (("RCx", "RCy", "RCz"), "translation"),
    (("RCthx", "RCthy", "RCthz"), "rotation"),
):
    for _i, _name in enumerate(_names):
        RIGID_CONNECTOR_DATA[_name] = _component(_key, _i)
