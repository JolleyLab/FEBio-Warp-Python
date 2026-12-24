"""Rigid bodies whose motion the input gives, kept as geometry: what the model says about them.

No Warp here, so the field table can use it; the term is in rigid.py.

FEBio counterpart
    A part whose material is "rigid body" (FERigidMaterial) is one rigid
    body: its nodes have no unknowns of their own and follow the six
    unknowns of the body (FERigidSystem, FERigidSolver). A "rigid_fixed"
    entry of the Rigid section (FERigidFixedBCNew) fixes the chosen ones of
    those six.
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FERigidMaterial.cpp
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FERigidBC.cpp

What is read here
    A rigid body none of whose six components is an unknown. It needs no
    unknowns, no mass and no rigid solver: its part is geometry that other
    terms may query (a contact target), and its nodes stay in the field
    table so that the matrix pattern is untouched.

    Fixed in all six components: the nodes are fixed. This is how the
    image-derived target surfaces of the FEBio FINESSE inputs are written
    (FEBio model repository, project 137).

    Moved by the input (decision W1 of docs/design/valve_workflow.md):
    in every analysis step each of the six components is fixed
    ("rigid_fixed"), prescribed ("rigid_displacement" for x, y, z,
    "rigid_rotation" for Ru, Rv, Rw: value times load curve, plus the
    value at the start of the step with `relative`). The nodes are then
    prescribed, each to

        u(X, t) = d(t) + Q(t) (X - c) - (X - c)

    with d the three translations, Q the rotation of the rotation vector
    (Ru, Rv, Rw) (FERigidSolverNew::UpdateRigidBodies, the branch for a body
    whose rotations are all known), and c the center of mass: the
    `center_of_mass` of the material if given, otherwise the centroid of
    the part's volume (FERigidBody::UpdateCOM), computed here for tet4 and
    hex8 parts. A body that a connector joins has unknowns instead, even
    where its motion is fully given (rigid_system.py).
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/RigidBC.cpp
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FERigidSolver.cpp
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FERigidRevoluteJoint.cpp

Same as FEBio
    A fixed translation keeps the value it has when its step starts. So do
    the rotations of a step in which none is prescribed. In a step that
    prescribes any rotation component, the rotation vector is made of the
    prescribed values alone and a fixed component of it is zero, whatever
    the body's rotation was before (FERigidSolverNew::UpdateRigidBodies,
    `m_bpofr`): a rotation prescribed in one step and fixed in the next,
    beside another that is then prescribed, returns to zero. FEBio's way
    to keep it is in the input: prescribe all three rotation components
    with `relative` (a value of zero for those to keep); each then starts
    from the body's rotation vector when the step starts, and the
    increments add to that vector component by component. `relative` on
    some prescribed rotations and not on all three components is an error
    in FEBio ("All or none rigid rotations must have relative flag set"),
    and is refused here. A
    component named by no condition in a step is an unknown in FEBio, and
    the body is refused here. `bk_rigid_lid_moved` runs each of these
    against FEBio.

    Which condition holds a component in which step is FEBio's order of
    activation, replayed in `rigid_motions`. Two consequences that are easy
    to miss: a `relative` condition of the model takes its reference once,
    at the start of the run, not at every step; and when a condition
    declared in a step ends, its component is open from then on, even if a
    `rigid_fixed` of the model names it (the body is then refused here).

A body with unknowns
    A body with a component that no condition holds in some step is not
    geometry: it is listed by `rigid_unknowns`, with the same replay of
    activation, and solved for by constraints/rigid_system.py
    (docs/design/rigid_bodies.md). `rigid_motions` still names it among the
    bodies that are not geometry. `rigid_force` (load_type LOAD, TARGET,
    FOLLOW) and `rigid_moment` (LOAD, TARGET) are read for it, and its
    initial velocities.

The `rigid lock`
    Read as a RigidLock (`rigid_locks`), with the steps of its declaration,
    and built by constraints/rigid_lock.py. The two bodies it joins are
    bodies with unknowns even where the input holds all six components of
    one: FEBio numbers a prescribed component and moves the lock's
    stiffness on it to the right-hand side. `laugon` LAGMULT is refused,
    and so are both bodies, as is the other body of a lock one of whose
    bodies is refused.

The `rigid revolute joint`
    Read as a RigidRevoluteJoint, a connector like the lock (also listed by
    `rigid_locks`), and built by constraints/rigid_revolute.py, with and
    without `prescribed_rotation`. Its two bodies are bodies with unknowns,
    as for the lock. Refused: a prescribed `moment`, damping, a torsion
    stiffness, LAGMULT. A prescribed rotation is enforced by a penalty, as
    in FEBio.

Nodes tied to a body (`rigid`, FERigidNodeSet)
    Declared in the model: the nodes are nodes of the body throughout
    (`tied_nodes`, `body_nodes`). Declared in a step (`step_ties`,
    StepTie): the nodes follow the body while
    that step runs, each from the place it has in the frame of the body
    when the step starts (FERigidNodeSet::Activate: m_ra = r0 + R^T (x - r)),
    and are free again when it ends, with the displacement they have
    (Deactivate). For a body kept as geometry the field table prescribes
    them in that step (`FieldTable.tied`, `FieldTable.tie`); for a body
    with unknowns they are dependent entries in that step
    (constraints/rigid_system.py, `tie_nodes`). Refused
    (`step_tie_problem`): nodes that belong to a rigid body otherwise,
    nodes that conditions of steps tie to two bodies or twice in one step,
    nodes a prescribed condition holds in that step, and shell nodes, as
    for a condition of the model.

Reserved, not implemented
    Rigid materials whose parts share nodes, which FEBio merges into one
    body (`merged_materials`; refused). Initial velocities on a body kept as geometry or declared in a
    step, rigid loads other than `rigid_force` and `rigid_moment`, connectors other
    than the `rigid lock` and the `rigid revolute joint` (decision W1), a rigid shell part that moves and shares
    nodes with a deformable shell (a clamped director), and dropping the nodes of
    a rigid body from the field table.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MATERIAL = "rigid body"
FIXED = "rigid_fixed"
DISPLACEMENT = "rigid_displacement"
ROTATION = "rigid_rotation"
REVOLUTE = "rigid revolute joint"
LOCK = "rigid lock"
FORCE = "rigid_force"
MOMENT = "rigid_moment"
# The `dof` of a rigid load -> index among the six components
# (FERigidBodyForce: "Rx", "Ry", "Rz"; FERigidBodyMoment: "Ru", "Rv", "Rw").
_LOAD_DOF = {FORCE: {"Rx": 0, "Ry": 1, "Rz": 2}, MOMENT: {"Ru": 3, "Rv": 4, "Rw": 5}}
TIED = "rigid"  # the boundary condition that ties a node set to a body
_COMPONENTS = ("Rx_dof", "Ry_dof", "Rz_dof", "Ru_dof", "Rv_dof", "Rw_dof")
# The `dof` of a prescribed rigid condition -> index among the six components.
_PRESCRIBED_DOF = {DISPLACEMENT: {"x": 0, "y": 1, "z": 2}, ROTATION: {"Ru": 3, "Rv": 4, "Rw": 5}}
# Element types whose volume centroid is computed here.
_CENTROID_TYPES = ("tet4", "hex8", "tri3", "quad4")


class RigidMotionError(ValueError):
    """A rigid body this code cannot move. The message says why."""


def rigid_materials(model) -> list:
    """Names of the materials of type "rigid body"."""
    return [m.name for m in model.materials if m.type == MATERIAL]


def rigid_records(model) -> list:
    """The entries of the Rigid section, in file order."""
    return [c for s in model.other_sections if s.tag == "Rigid" for c in s.children]


def fixed_rigid_materials(model) -> set:
    """Names of the rigid materials whose body is fixed in all six components
    in every step.

    A "rigid_fixed" entry names its body by the material name in `rb`
    (FEBio also accepts the material ID). Several entries for one body add up.
    """
    return {name for name, motion in rigid_motions(model)[0].items() if not motion.moves}


def is_fixed_rigid_part(model, block_name: str) -> bool:
    """True if the part's material is a rigid body fixed in all six components."""
    try:
        material = model.domain_of(block_name).material
    except KeyError:
        return False
    return material in fixed_rigid_materials(model)


def tied_node_records(model) -> list:
    """The boundary conditions of type "rigid" declared in the model
    (FERigidNodeSet): each makes the nodes of a node set nodes of the rigid
    body `rb`, which they then follow like the nodes of its own parts. Those
    declared in a step are in `step_tied_records`."""
    return [r for r in model.boundary if r.tag == "bc" and r.type == TIED]


def tied_nodes(model) -> dict:
    """Material name -> indices of the nodes tied to that rigid body by a
    "rigid" boundary condition of the model. Conditions whose body or node
    set is not found are left out (the coverage report names them)."""
    out: dict = {}
    for r in tied_node_records(model):
        name = _body_name(model, r.get("rb"))
        try:
            nodes = model.mesh.node_set_indices(r.attrs.get("node_set", ""))
        except KeyError:
            continue
        if name is not None:
            nodes = np.asarray(nodes, dtype=np.int32)
            out[name] = np.union1d(out[name], nodes).astype(np.int32) if name in out else np.unique(nodes)
    return out


@dataclass
class StepTie:
    """A "rigid" boundary condition declared in an analysis step: the nodes
    of a node set follow rigid body `material` while step `step` runs.

    FEBio counterpart: FERigidNodeSet as a step component. Activate, when
    the step starts, gives each node the body and keeps where the node is
    then in the frame of the body, m_ra = r0 + R^T (x - r), with r0, r and R
    the reference position, the position and the rotation of the body: a
    node taken in a later step keeps the offset it has, not its reference
    one. Deactivate, when the step ends, takes the body from the node, which
    is free again with the displacement it has.
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FERigidNodeSet.cpp
    """

    material: str
    step: int  # index of the analysis step that declares it
    nodes: np.ndarray  # (n,) node indices, each once
    name: str = ""


def step_tied_records(model) -> list:
    """(step index, record) for the boundary conditions of type "rigid" that
    a step declares, in the order of the steps."""
    return [(s, r) for s, step in enumerate(model.steps) for r in step.boundary if r.tag == "bc" and r.type == TIED]


def step_ties(model) -> list:
    """The StepTie of every "rigid" boundary condition declared in a step
    whose body and node set are found (the coverage report names the
    others, and what of these is not built: `step_tie_problem`)."""
    out = []
    for s, r in step_tied_records(model):
        name = _body_name(model, r.get("rb"))
        try:
            nodes = model.mesh.node_set_indices(r.attrs.get("node_set", ""))
        except KeyError:
            continue
        if name is not None:
            out.append(StepTie(name, s, np.unique(np.asarray(nodes, dtype=np.int32)), r.name or ""))
    return out


def step_tie_problem(model, step: int, record) -> str:
    """Why a "rigid" boundary condition declared in step `step` is not
    built, or "". Built: nodes that belong to no rigid body otherwise, that
    every step-declared condition ties to the same body, once per step, and
    that no prescribed condition holds while they are tied."""
    from ..model import activity as model_activity

    body = _body_name(model, record.get("rb"))
    try:
        nodes = np.unique(np.asarray(model.mesh.node_set_indices(record.attrs.get("node_set", "")), dtype=np.int32))
    except KeyError:
        return ""
    for material, of_body in rigid_part_nodes(model).items():
        shared = int(np.isin(nodes, of_body).sum())
        if shared:
            return (
                f"{shared} of its nodes are nodes of rigid body {material!r} already (FEBio gives them the body of "
                "this condition and none when its step ends; not built)"
            )
    for s, other in step_tied_records(model):
        if other is record:
            continue
        try:
            theirs = model.mesh.node_set_indices(other.attrs.get("node_set", ""))
        except KeyError:
            continue
        shared = int(np.isin(nodes, theirs).sum())
        if shared and _body_name(model, other.get("rb")) != body:
            return f"{shared} of its nodes are tied to another rigid body in step {model.steps[s].id}: not built"
        if shared and s == step:
            return f"{shared} of its nodes are tied twice in step {model.steps[s].id}: not built"
    kind = model_activity.build_activity(model).kind[step][nodes, :3]
    held = int((kind == model_activity.PRESCRIBED).any(axis=1).sum())
    if held:
        return f"{held} of its nodes are prescribed while the step runs: not built"
    return ""


def body_nodes(model, names) -> dict:
    """Material name -> indices of the nodes of each rigid body in `names`:
    those of its parts and those tied to it by a condition of the model. The
    nodes a condition declared in a step ties are in `step_ties`."""
    tied = tied_nodes(model)
    out = {}
    for name in names:
        nodes = [np.unique(b.connectivity) for b in model.mesh.blocks if _block_material(model, b) == name]
        if name in tied:
            nodes.append(tied[name])
        if nodes:
            out[name] = np.unique(np.concatenate(nodes)).astype(np.int32)
    return out


def _block_material(model, block) -> str | None:
    try:
        return model.domain_of(block.name).material
    except KeyError:
        return None


def fixed_rigid_nodes(model) -> np.ndarray:
    """Indices of the nodes that belong to fixed rigid bodies."""
    nodes = list(body_nodes(model, fixed_rigid_materials(model)).values())
    return np.unique(np.concatenate(nodes)).astype(np.int32) if nodes else np.zeros(0, np.int32)


def _body_name(model, rb) -> str | None:
    """Material name of the body a record names by name or by material ID."""
    names = rigid_materials(model)
    rb = str(rb)
    if rb in names:
        return rb
    by_id = {str(m.id): m.name for m in model.materials}
    name = by_id.get(rb.split(".", maxsplit=1)[0])
    return name if name in names else None


def step_rigid_records(model, step: int) -> list:
    """The Rigid entries that act in analysis step `step`: those of the model
    and those declared in the step (FEBio activates a step's own conditions
    with the step and deactivates them when it ends)."""
    own = [c for r in model.steps[step].other if r.tag == "Rigid" for c in r.children]
    return rigid_records(model) + own


@dataclass
class _Component:
    """How one of the six components of a body is set in one step."""

    kind: str  # "fixed" or "prescribed"
    value: float = 0.0
    load_controller: int | None = None
    relative: bool = False
    name: str = ""
    # prescribed with `relative`: the step at whose start the condition was
    # activated, where FEBio takes its reference (FERigidPrescribedBC::Activate).
    # 0 for a condition of the model as for one of the first step.
    reference_step: int = 0


@dataclass
class RigidLoad:
    """One `rigid_force` or `rigid_moment` on one component of a body
    (FERigidBodyForce, FERigidBodyMoment), with `load_type` LOAD or TARGET.

    LOAD      the value times its load curve; with `relative`, plus the
              reaction of the body on that component when the load was
              activated
    TARGET    a line over the analysis step, from the reaction of the body
              on that component when the load was activated to the value
              times its load curve: f0 (1 - w) + f1 w with
              w = (t - t0) / (t1 - t0)

    The reaction is FERigidBody::m_Fr or m_Mr (constraints/rigid_system.py,
    `reaction`). A load is activated when its step starts; a load of the
    model at time zero, where the reaction is zero.
    """

    material: str
    component: int  # 0 to 5: x, y, z, Ru, Rv, Rw
    value: float
    load_controller: int | None
    name: str = ""
    # Indices of the analysis steps in which the load acts; None for every
    # step (a load of the model).
    steps: tuple | None = None
    kind: str = "LOAD"  # or "FOLLOW" (a force) or "TARGET"
    relative: bool = False
    # The reaction taken at activation (FEBio's m_force0, m_value0): set by
    # the rigid system when the step of the load starts.
    reference: float = 0.0

    @property
    def uses_reaction(self) -> bool:
        return self.kind == "TARGET" or self.relative


@dataclass
class RigidUnknown:
    """A rigid body with a component the input leaves open in some step: a
    body with unknowns (docs/design/rigid_bodies.md).

    `steps[s][c]` says how component c (x, y, z, Ru, Rv, Rw) is set while
    analysis step s runs, as for a RigidMotion, with None for an open
    component, which is an unknown.
    """

    material: str
    center: np.ndarray  # (3,) the center of mass in the reference configuration
    steps: list
    ends: list
    loads: list = field(default_factory=list)  # RigidLoad
    # FERigidBody::m_mass and m_moi: the mass, and the inertia about `center`
    # in the reference orientation (`mass_properties`).
    mass: float = 0.0
    inertia: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))
    # `initial_rigid_velocity` and `initial_rigid_angular_velocity`
    # (FERigidBodyVelocity, FERigidBodyAngularVelocity): the velocity of the
    # center and the angular velocity at time zero, spatial frame.
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def rotations_known(self, step: int) -> bool:
        """True if a rotation component is prescribed in the step: then all
        three are known, and the rotation is that of the prescribed values
        (FEBio's m_bpofr; a mix with open components is refused)."""
        return any(how is not None and how.kind == "prescribed" for how in self.steps[step][3:])


@dataclass
class RigidLock:
    """A `rigid lock` connector (FERigidLock), in penalty or augmented
    Lagrangian form: it holds body_b to body_a as they were at time zero
    (constraints/rigid_lock.py; docs/design/rigid_bodies.md, section 14).

    The parameters are those of FERigidLock, with its defaults: `laugon`
    AUGLAG, the penalties 1, the tolerances 0 (not checked), minaug 0,
    maxaug 10, auto_penalty off.
    """

    name: str
    body_a: str
    body_b: str
    laugon: int  # 0 PENALTY, 1 AUGLAG
    tolerance: float
    gaptol: float
    angtol: float
    force_penalty: float
    moment_penalty: float
    origin: np.ndarray  # (3,) joint_origin
    axes: np.ndarray  # (3, 3) the joint basis as FERigidLock::Init makes it, rows e0, e1, e2
    minaug: int
    maxaug: int
    auto_penalty: bool
    # Indices of the analysis steps in which the lock acts; None for every
    # step (a lock of the model).
    steps: tuple | None = None


@dataclass
class RigidRevoluteJoint(RigidLock):
    """A `rigid revolute joint` connector (FERigidRevoluteJoint), in penalty
    or augmented Lagrangian form (constraints/rigid_revolute.py;
    docs/design/rigid_bodies.md, section 15). The fields of RigidLock, with
    `axes` made from rotation_axis and transverse_axis, and:

    With `prescribed_rotation`, the angle of body_b about the rotation axis
    carried by body_a is held at `rotation` times its load curve (radians);
    without it, the joint holds the axis only and the bodies turn freely
    about it. FEBio's defaults: laugon AUGLAG, rotation_axis (0, 0, 1),
    transverse_axis (1, 0, 0).
    """

    prescribed_rotation: bool = False
    rotation: float = 0.0
    rotation_lc: int | None = None


#: `laugon` of a connector: FEBio's enum names, or their numbers.
_LAUGON = {"PENALTY": 0, "AUGLAG": 1, "LAGMULT": 2}


def _curved(r, read=()) -> str:
    """The settings of a connector on a load curve that is not followed, or ''."""
    return ", ".join(c.tag for c in r.children if c.attrs.get("lc") and c.tag not in read)


def _read_lock(model, r) -> tuple:
    """(RigidLock, None) for a `rigid lock` that is read, or (None, reason)."""
    a, b = _body_name(model, r.get("body_a")), _body_name(model, r.get("body_b"))
    if a is None or b is None or a == b:
        return None, f"rigid lock {r.name or ''}: body_a and body_b must be two rigid bodies"
    if _curved(r):
        return None, f"rigid lock {r.name or ''}: a load curve on {_curved(r)} is not followed: give a constant"
    laugon = r.get("laugon", 1)
    laugon = _LAUGON.get(str(laugon).strip().upper(), None) if not isinstance(laugon, (int, float)) else int(laugon)
    if laugon not in (0, 1):
        return None, f"rigid lock {r.name or ''}: laugon LAGMULT (Lagrange multipliers) is not built"
    # FEBio's vec3d parameters default to zero, and vec3d::unit leaves a zero
    # vector as it is: without the axes the basis is zero and the lock holds
    # no rotation, as in FEBio.
    vector = lambda tag: np.zeros(3) if r.get(tag) is None else np.asarray(r.get(tag), dtype=np.float64).ravel()
    unit = lambda v: v / np.linalg.norm(v) if np.linalg.norm(v) != 0.0 else v
    origin, e0, e1 = vector("joint_origin"), vector("first_axis"), vector("second_axis")
    # FERigidLock::Init: e0 made a unit vector, e2 = e0 x e1, e1 = e2 x e0.
    e0 = unit(e0)
    e2 = unit(np.cross(e0, e1))
    e1 = unit(np.cross(e2, e0))
    lock = RigidLock(
        r.name or "",
        a,
        b,
        laugon,
        float(r.get("tolerance", 0.0)),
        float(r.get("gaptol", 0.0)),
        float(r.get("angtol", 0.0)),
        float(r.get("force_penalty", 1.0)),
        float(r.get("moment_penalty", 1.0)),
        origin,
        np.array([e0, e1, e2]),
        int(r.get("minaug", 0)),
        int(r.get("maxaug", 10)),
        bool(r.get("auto_penalty", 0)),
    )
    return lock, None


def _read_revolute(model, r) -> tuple:
    """(RigidRevoluteJoint, None) for a `rigid revolute joint` that is read,
    or (None, reason). The parameters FEBio has and that are not built here
    are refused where they would act: a prescribed moment, damping, the
    torsion stiffness, Lagrange multipliers."""
    label = f"rigid revolute joint {r.name or ''}"
    a, b = _body_name(model, r.get("body_a")), _body_name(model, r.get("body_b"))
    if a is None or b is None or a == b:
        return None, f"{label}: body_a and body_b must be two rigid bodies"
    curved = _curved(r, read=("rotation",))
    if curved:
        return None, f"{label}: a load curve on {curved} is not followed (that of rotation is): give a constant"
    laugon = r.get("laugon", 1)
    laugon = _LAUGON.get(str(laugon).strip().upper(), None) if not isinstance(laugon, (int, float)) else int(laugon)
    if laugon not in (0, 1):
        return None, f"{label}: laugon LAGMULT (Lagrange multipliers) is not built"

    def number(tag):
        c = r.child(tag)
        if c is None or c.value is None:
            return 0.0
        try:
            return float(c.value)
        except (TypeError, ValueError):
            return float("nan")  # not a number: not read, so refused below

    for tag, what in (
        ("moment", "a prescribed moment"),
        ("force_damping", "force damping"),
        ("moment_damping", "moment damping"),
        ("torsion_stiffness", "a torsion stiffness"),
    ):
        if number(tag) != 0.0:
            return None, f"{label}: {what} ({tag}) is not built"
    prescribed = bool(int(float(r.get("prescribed_rotation", 0))))
    rotation = r.child("rotation")
    value = number("rotation")
    if value != value:
        return None, f"{label}: the rotation is not a number"
    lc = rotation.attrs.get("lc") if rotation is not None else None
    vector = lambda tag, default: (
        np.asarray(default, dtype=np.float64)
        if r.get(tag) is None
        else np.asarray(r.get(tag), dtype=np.float64).ravel()
    )
    unit = lambda v: v / np.linalg.norm(v) if np.linalg.norm(v) != 0.0 else v
    origin = vector("joint_origin", (0.0, 0.0, 0.0))
    # FERigidRevoluteJoint::Init: e0 made a unit vector, e2 = unit(e0 x e1),
    # e1 = e2 x e0.
    e0 = unit(vector("rotation_axis", (0.0, 0.0, 1.0)))
    e1 = vector("transverse_axis", (1.0, 0.0, 0.0))
    e2 = unit(np.cross(e0, e1))
    e1 = np.cross(e2, e0)
    joint = RigidRevoluteJoint(
        r.name or "",
        a,
        b,
        laugon,
        float(r.get("tolerance", 0.0)),
        float(r.get("gaptol", 0.0)),
        float(r.get("angtol", 0.0)),
        float(r.get("force_penalty", 1.0)),
        float(r.get("moment_penalty", 1.0)),
        origin,
        np.array([e0, e1, e2]),
        int(r.get("minaug", 0)),
        int(r.get("maxaug", 10)),
        bool(r.get("auto_penalty", 0)),
        prescribed_rotation=prescribed,
        rotation=value,
        rotation_lc=int(lc) if lc else None,
    )
    return joint, None


# The rigid initial conditions FEBio registers (FEBioRigidSection).
_INITIAL = {"initial_rigid_velocity": "velocity", "initial_rigid_angular_velocity": "angular_velocity"}


def _read_load(model, r) -> tuple:
    """(RigidLoad, None) for a rigid load that is read, (None, body, reason)
    for one of a kind that is not built, (None, None, None) for one whose
    entries are not read at all."""
    name = _body_name(model, r.get("rb"))
    value = r.child("value")
    c = _LOAD_DOF[r.type].get(str(r.get("dof")))
    if name is None or c is None or value is None or not isinstance(value.value, (int, float)):
        return None, None, None
    # FEBio's enum: LOAD, FOLLOW, TARGET, by name or by number; LOAD if not given.
    given = str(r.get("load_type", "LOAD")).strip().upper()
    kind = {"0": "LOAD", "1": "FOLLOW", "2": "TARGET"}.get(given, given)
    if kind not in ("LOAD", "FOLLOW", "TARGET"):
        return None, name, f"{r.type} {r.name or ''}: load_type {kind} is not built"
    # FERigidBodyMoment::Init stops the run on a follower moment.
    if kind == "FOLLOW" and r.type == "rigid_moment":
        return None, name, f"{r.type} {r.name or ''}: Follower moments are not supported. (FEBio stops here)"
    # FEBio reads `relative` for LOAD only (FERigidBodyForce::Activate).
    relative = kind == "LOAD" and int(float(r.get("relative", 0))) != 0
    lc = value.attrs.get("lc")
    load = RigidLoad(name, c, float(value.value), int(lc) if lc else None, r.name or "", kind=kind, relative=relative)
    return load, None, None


@dataclass
class RigidMotion:
    """The motion of one rigid body that the input sets completely.

    `steps[s][c]` says how component c (x, y, z, Ru, Rv, Rw) is set while
    analysis step s runs; `ends[s]` is the end time of step s.
    """

    material: str
    center: np.ndarray | None  # (3,), or None when the body never turns
    steps: list
    ends: list
    moves: bool = False

    def components(self, model, motions: dict, step: int, time: float) -> np.ndarray:
        """(6,) translations and rotation vector at `time` of step `step`."""
        out = np.zeros(6)
        start = self.components(model, motions, step - 1, self.ends[step - 1]) if step > 0 else np.zeros(6)
        # FEBio: with any rotation prescribed, the rotation vector is the
        # prescribed values and its fixed components are zero.
        reset = any(how.kind == "prescribed" for how in self.steps[step][3:])
        for c, how in enumerate(self.steps[step]):
            if how.kind == "fixed":
                out[c] = 0.0 if (c >= 3 and reset) else start[c]
                continue
            f = 1.0 if how.load_controller is None else model.load_controller(how.load_controller).value(time)
            if how.kind == "prescribed":
                reference = 0.0
                if how.relative and how.reference_step > 0:
                    k = how.reference_step - 1
                    reference = start[c] if k == step - 1 else self.components(model, motions, k, self.ends[k])[c]
                out[c] = how.value * f + reference
        return out

    def displacement(self, model, motions: dict, step: int, time: float, X: np.ndarray) -> np.ndarray:
        """(n, 3) displacement of the points `X` (n, 3) of the body."""
        q = self.components(model, motions, step, time)
        u = np.broadcast_to(q[:3], X.shape).copy()
        angle = float(np.linalg.norm(q[3:]))
        if angle > 0.0:
            r = X - self.center
            u += r @ rotation_matrix(q[3:]).T - r
        return u


def rotation_matrix(vector: np.ndarray) -> np.ndarray:
    """Rotation by the rotation vector `vector` (axis times angle), as
    FEBio's quatd(vec3d) and quatd::RotateVector give it (Rodrigues)."""
    angle = float(np.linalg.norm(vector))
    if angle == 0.0:
        return np.eye(3)
    k = np.asarray(vector, dtype=np.float64) / angle
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def volume_centroid(model, material: str) -> np.ndarray:
    """Centroid of the volume of the parts of a rigid material.

    FEBio integrates the density over the elements (FERigidBody::UpdateCOM);
    with one density per body that is the volume centroid. tet4 exactly;
    hex8 with the 2x2x2 Gauss rule, as FEBio's element; tri3 and quad4
    shells as FERigidShellDomain (`_shell_quadrature`).
    """
    volume, moment = 0.0, np.zeros(3)
    for b in model.mesh.blocks:
        if model.domain_of(b.name).material != material:
            continue
        try:
            x, _, w = _quadrature(b, model.mesh.nodes, model)
        except RigidMotionError:
            raise RigidMotionError(
                f"rigid body {material!r} turns and has no center_of_mass; the centroid of a "
                f"{b.febio_type} part is not computed here"
            ) from None
        volume += w.sum()
        moment += np.einsum("eq,eqi->i", w, x)
    if volume <= 0.0:
        raise RigidMotionError(f"rigid body {material!r} has no volume")
    return moment / volume


#: In-plane points and weights of FEBio's rules for a shell, with the two
#: points through the thickness summed (their shape functions and the
#: Jacobian of a rigid shell do not depend on the thickness coordinate):
#: FE_SHELL_TRI3G6, three points of weight 1/6 at each of two levels, and
#: FE_SHELL_QUAD4G8, 2 x 2 points of weight 1 at each of two levels.
_SHELL_RULES = {
    "tri3": (np.array([[1 / 6, 1 / 6], [2 / 3, 1 / 6], [1 / 6, 2 / 3]]), np.full(3, 2 / 6)),
    "quad4": (np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) / np.sqrt(3.0), np.full(4, 2.0)),
}


def _shell_shape(kind: str, r: float, s: float) -> tuple:
    """(H (n,), dH/dr (n,), dH/ds (n,)) of a tri3 or quad4 shell at (r, s), FEBio's node order."""
    if kind == "tri3":
        return np.array([1 - r - s, r, s]), np.array([-1.0, 1.0, 0.0]), np.array([-1.0, 0.0, 1.0])
    a, b = np.array([-1.0, 1.0, 1.0, -1.0]), np.array([-1.0, -1.0, 1.0, 1.0])
    return 0.25 * (1 + a * r) * (1 + b * s), 0.25 * a * (1 + b * s), 0.25 * b * (1 + a * r)


def _shell_quadrature(block, X: np.ndarray, model):
    """The integration of a rigid shell part, as FERigidShellDomain has it.

    FERigidShellDomain::detJ0 is |dX/dr x dX/ds| times the thickness
    interpolated at the point, with no factor 1/2 for the thickness
    coordinate, and the rule's weights sum over two levels through the
    thickness: the mass of a part is twice its area times its thickness
    times the density. Followed as it is (docs/design/rigid_bodies.md,
    section 16). The positions are those of the midsurface (CalculateCOM
    and CalculateMOI interpolate the nodes, m_r0). A part with no thickness
    in the input has none (m_h0 0) and no mass.
    """
    from ..compiled import shell_thickness

    kind = block.febio_type
    x = X[block.connectivity]
    try:
        h = shell_thickness(model, block)
    except ValueError:
        h = np.zeros(block.connectivity.shape)
    points, weights = _SHELL_RULES[kind]
    H, w = [], []
    for (r, s), W in zip(points, weights, strict=True):
        Hq, Hr, Hs = _shell_shape(kind, r, s)
        J0 = np.linalg.norm(np.cross(np.einsum("n,eni->ei", Hr, x), np.einsum("n,eni->ei", Hs, x)), axis=1)
        H.append(Hq)
        w.append(W * J0 * (h @ Hq))
    H = np.array(H)
    return np.einsum("qn,eni->eqi", H, x), H, np.stack(w, axis=1)


def _quadrature(block, X: np.ndarray, model=None):
    """(positions (e, q, 3), shape functions (q, n), weights (e, q)) of the
    integration points of a tet4 or hex8 part in the reference
    configuration, by the rules FEBio gives these elements by default:
    one point for a tet4 (FE_TET4G1), 2 x 2 x 2 for a hex8 (FE_HEX8G8). A
    tri3 or quad4 part of a shell domain (`model` given) by
    `_shell_quadrature`."""
    if model is not None and model.domain_of(block.name).kind == "ShellDomain" and block.febio_type in _SHELL_RULES:
        return _shell_quadrature(block, X, model)
    x = X[block.connectivity]
    if block.febio_type == "tet4":
        H = np.full((1, 4), 0.25)
        volume = np.einsum("ei,ei->e", x[:, 1] - x[:, 0], np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 0])) / 6.0
        return x.mean(axis=1)[:, None, :], H, volume[:, None]
    if block.febio_type == "hex8":
        g = 1.0 / np.sqrt(3.0)
        signs = np.array(
            [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]],
            dtype=np.float64,
        )
        H, weights = [], []
        for point in signs * g:
            H.append(0.125 * np.prod(1.0 + signs * point, axis=1))
            dN = 0.125 * np.stack(
                [signs[:, a] * np.prod(np.delete(1.0 + signs * point, a, axis=1), axis=1) for a in range(3)], axis=1
            )
            weights.append(np.linalg.det(np.einsum("na,eni->eia", dN, x)))
        H = np.array(H)
        return np.einsum("qn,eni->eqi", H, x), H, np.stack(weights, axis=1)
    raise RigidMotionError(f"the mass of a rigid {block.febio_type} part is not computed here")


def mass_properties(model, material: str, center: np.ndarray | None = None) -> tuple:
    """Mass, center of mass and inertia of a rigid body, and the mass each
    node of its parts carries.

    FEBio counterpart: FERigidBody::UpdateMass, UpdateCOM and UpdateMOI with
    FERigidSolidDomain::CalculateMass, CalculateCOM and CalculateMOI. The
    density is integrated over the parts in the reference configuration;
    the inertia about the origin is the integral of
    density ((x . x) I - x x^T), with x interpolated to the integration
    point, and is moved to the center by the parallel axis theorem,
    m_moi = moi - m ((c . c) I - c c^T). FEBio uses the center of the body
    there, which is the `center_of_mass` of the material where the input
    gives one, whether or not that is the true center of mass.

    Args:
        model: The Model.
        material: Name of the rigid material.
        center: The center to use, or None for the center of mass.

    Returns:
        (mass, center, inertia (3, 3), nodes, nodal mass): the last two are
        the nodes of the parts and the integral of density times the shape
        function of each, which is how a body force acts on the body
        (FERigidSolidDomain::BodyForce).
    """
    density = float(model.material(material).params.get("density", 1.0))
    mass, moment, about_origin = 0.0, np.zeros(3), np.zeros((3, 3))
    nodal = np.zeros(len(model.mesh.nodes))
    for b in model.mesh.blocks:
        if _block_material(model, b) != material:
            continue
        x, H, w = _quadrature(b, model.mesh.nodes, model)
        w = density * w
        mass += w.sum()
        moment += np.einsum("eq,eqi->i", w, x)
        about_origin += np.einsum("eq,eq->", w, np.einsum("eqi,eqi->eq", x, x)) * np.eye(3) - np.einsum(
            "eq,eqi,eqj->ij", w, x, x
        )
        np.add.at(nodal, b.connectivity, np.einsum("eq,qn->en", w, H))
    if mass <= 0.0:
        raise RigidMotionError(f"rigid body {material!r} has no mass")
    c = moment / mass if center is None else np.asarray(center, dtype=np.float64)
    inertia = about_origin - mass * ((c @ c) * np.eye(3) - np.outer(c, c))
    nodes = np.flatnonzero(nodal != 0.0).astype(np.int32)
    return mass, c, 0.5 * (inertia + inertia.T), nodes, nodal[nodes]


def _axis_index(axis) -> int | None:
    """0, 1 or 2 if `axis` is along a coordinate axis in the positive sense."""
    a = np.asarray(axis, dtype=np.float64).ravel()
    if a.shape != (3,) or np.linalg.norm(a) == 0.0:
        return None
    a = a / np.linalg.norm(a)
    k = int(np.argmax(abs(a)))
    return k if a[k] > 1.0 - 1e-12 else None


def rigid_motions(model) -> tuple:
    """The rigid bodies the input moves, and the ones it does not settle.

    Returns:
        (motions, problems): `motions` maps the material name of every rigid
        body whose six components are set in every step to its RigidMotion
        (a body fixed throughout included, with `moves` False); `problems`
        maps the name of every other rigid body to the reason. A body with
        an open component is among the problems here, since it is not
        geometry; `rigid_unknowns` has those of them that can be given
        unknowns.
    """
    return _reading(model)[:2]


def merged_materials(model) -> dict:
    """Material name -> the other rigid materials FEBio would merge it with
    into one rigid body, for every rigid material that is merged with
    another; empty for a model in which every rigid material is a body of
    its own.

    FEBio counterpart: FERigidSystem::CreateObjects. It gives every node of
    a rigid part the body of its material, a later part overwriting an
    earlier one, and merges two materials whenever an element of one has a
    node that carries the other: so two rigid materials whose parts share a
    node are one body, and so on along a chain of shared nodes. Nodes tied
    to a body by the boundary condition `rigid` do not merge bodies
    (FERigidNodeSet sets the body of the node and nothing else).
    """
    names = rigid_materials(model)
    nodes = {}
    for b in model.mesh.blocks:
        name = _block_material(model, b)
        if name in names:
            nodes.setdefault(name, []).append(np.unique(b.connectivity))
    nodes = {name: np.unique(np.concatenate(parts)) for name, parts in nodes.items()}
    group = {name: name for name in nodes}

    def find(name):
        while group[name] != name:
            name = group[name]
        return name

    ordered = list(nodes)
    for i, a in enumerate(ordered):
        for b in ordered[i + 1 :]:
            if find(a) != find(b) and np.intersect1d(nodes[a], nodes[b]).size:
                group[find(b)] = find(a)
    members = {}
    for name in ordered:
        members.setdefault(find(name), []).append(name)
    return {name: [o for o in names_ if o != name] for names_ in members.values() if len(names_) > 1 for name in names_}


def rigid_unknowns(model) -> dict:
    """Material name -> RigidUnknown, for every rigid body with a component
    the input leaves open in some step that the rigid system can solve for
    (constraints/rigid_system.py). A body that is refused for another reason
    is not here, and `rigid_motions` has the reason."""
    return _reading(model)[2]


def rigid_locks(model) -> list:
    """The `rigid lock` connectors of the model (RigidLock), each between
    two bodies of `rigid_unknowns`, with the steps in which it acts."""
    return _reading(model)[3]


def _reading(model) -> tuple:
    """(motions, problems, unknowns, locks): see `rigid_motions`,
    `rigid_unknowns` and `rigid_locks`."""
    from ..model.activity import step_spans

    names = rigid_materials(model)
    if not names:
        return {}, {}, {}, []
    loads = {name: [] for name in names}
    ends = [span.end for span in step_spans(model)]
    plans = {name: [[None] * 6 for _ in ends] for name in names}
    problems: dict = {}

    def problem(name, text):
        problems.setdefault(name, text)

    # Rigid materials whose parts share a node are one rigid body in FEBio
    # (FERigidSystem::CreateObjects merges them, and the body takes the data
    # of its first material; a condition on any of them acts on that body).
    # Here a body is one material, so such materials are refused: read as
    # separate bodies, a shared node would follow two of them.
    for name, others in merged_materials(model).items():
        problem(
            name,
            f"its parts share nodes with rigid material(s) {', '.join(repr(o) for o in others)}: FEBio makes "
            "them one rigid body (FERigidSystem::CreateObjects), which is not built",
        )

    def read(records) -> list:
        """The records as (kind, body, ...) items, in file order."""
        items = []
        for r in records:
            if r.tag == "rigid_bc":
                name = _body_name(model, r.get("rb"))
                if name is None:
                    continue
                if r.type == FIXED:
                    items.append(
                        ("fixed", name, [c for c, tag in enumerate(_COMPONENTS) if r.get(tag, 0)], r.name or "")
                    )
                elif r.type in _PRESCRIBED_DOF:
                    c = _PRESCRIBED_DOF[r.type].get(str(r.get("dof")))
                    value = r.child("value")
                    if c is None or value is None or not isinstance(value.value, (int, float)):
                        problem(name, f"{r.type} {r.name or ''}: dof or value not read")
                        continue
                    lc = value.attrs.get("lc")
                    how = _Component(
                        "prescribed",
                        float(value.value),
                        int(lc) if lc else None,
                        bool(r.get("relative", 0)),
                        r.name or "",
                    )
                    items.append(("prescribed", name, c, how))
                else:
                    problem(name, f"rigid condition {r.type!r} is not read")
            elif r.tag == "rigid_connector" and r.type in (LOCK, REVOLUTE):
                lock, reason = (_read_lock if r.type == LOCK else _read_revolute)(model, r)
                if lock is None:
                    for name in (_body_name(model, r.get("body_a")), _body_name(model, r.get("body_b"))):
                        if name is not None:
                            problem(name, reason)
                    continue
                items.append(("lock", lock.body_a, lock))
            elif r.tag == "rigid_connector":
                for name in (_body_name(model, r.get("body_a")), _body_name(model, r.get("body_b"))):
                    if name is not None:
                        problem(name, f"connector {r.type!r} is not built")
            elif r.tag == "rigid_ic" and r.type in _INITIAL:
                name = _body_name(model, r.get("rb"))
                if name is None:
                    continue
                value = r.child("value")
                vector = None if value is None else np.asarray(value.value, dtype=np.float64).ravel()
                if vector is None or vector.shape != (3,):
                    problem(name, f"{r.type} {r.name or ''}: value not read")
                    continue
                items.append(("initial", name, _INITIAL[r.type], vector))
            elif r.tag == "rigid_load" and r.type in _LOAD_DOF:
                # A load on a component with no equation does nothing in
                # FEBio, so a load that is read is no problem for a body
                # kept as geometry either.
                load, body, reason = _read_load(model, r)
                if load is not None:
                    items.append(("load", load.material, load))
                elif body is not None:
                    problem(body, reason)
                else:
                    for name in names:
                        problem(name, f"Rigid entry <{r.tag}> is not read")
            else:
                for name in names:
                    problem(name, f"Rigid entry <{r.tag}> is not read")
        return items

    # FEBio's order of activation, replayed (RigidBC.cpp). The conditions of
    # the model are activated once, before the first step; those of a step
    # when it starts, and deactivated when it ends.
    #   rigid_fixed, Activate       fixes the components it names that are open
    #   rigid_fixed, Deactivate     opens those of its components that are fixed
    #   prescribed, Activate        takes its component, fixed or not, and with
    #                               `relative` takes its reference there and then
    #   prescribed, Deactivate      opens its component
    # So a component is open after a step-declared condition on it ends,
    # whatever a condition of the model says of it, and a `relative`
    # condition of the model is relative to the start of the run, not of
    # each step.
    state = {name: [None] * 6 for name in names}
    opened = {name: [""] * 6 for name in names}
    opened_at_start = {name: [""] * 6 for name in names}
    opened_before = {name: [[""] * 6 for _ in ends] for name in names}

    def activate(items, first_step):
        for kind, name, *rest in items:
            if kind == "fixed":
                for c in rest[0]:
                    if state[name][c] is None:
                        state[name][c] = _Component("fixed", name=rest[1])
            elif kind == "prescribed":
                c, how = rest
                how.reference_step = first_step
                state[name][c] = how

    def deactivate(items, step_id):
        for kind, name, *rest in items:
            if kind == "fixed":
                for c in rest[0]:
                    if state[name][c] is not None and state[name][c].kind == "fixed":
                        state[name][c] = None
                        opened[name][c] = f"open since rigid_fixed {rest[1]!r} of step {step_id} ended"
            elif kind == "prescribed":
                c, how = rest
                state[name][c] = None
                opened[name][c] = f"open since {how.name!r} of step {step_id} ended"

    locks = []
    initial = {name: {} for name in names}
    top = read(rigid_records(model))
    activate(top, 0)
    for kind, name, *rest in top:
        if kind == "load":
            loads[name].append(rest[0])
        elif kind == "initial":
            # FEModel::Activate, at the start of the run; a second one of
            # the same kind replaces the first, as FEBio activates both in
            # file order.
            initial[name][rest[0]] = rest[1]
        elif kind == "lock":
            locks.append(rest[0])
    for s in range(len(ends)):
        own = read([c for r in model.steps[s].other if r.tag == "Rigid" for c in r.children])
        activate(own, s)
        for kind, name, *rest in own:
            if kind == "load":
                rest[0].steps = (s,)
                loads[name].append(rest[0])
            elif kind == "initial":
                problem(name, f"an initial condition declared in step {model.steps[s].id} is not read")
            elif kind == "lock":
                # A connector declared in a step acts in that step only
                # (FEStepComponent: activated when the step starts,
                # deactivated when it ends).
                rest[0].steps = (s,)
                locks.append(rest[0])
        for name in names:
            plans[name][s] = list(state[name])
        deactivate(own, model.steps[s].id)
        for name in names:
            for c in range(6):
                if plans[name][s][c] is not None:
                    opened_before[name][s][c] = ""
                else:
                    opened_before[name][s][c] = opened_at_start[name][c]
            opened_at_start[name] = list(opened[name])

    # FEBio's check on the rotations of a step (FERigidSolver::InitTimeStep
    # of the rigid bodies): with any rotation prescribed, `relative` is set
    # on all three components or on none, a fixed one counting as not set.
    for name in names:
        for s, step in enumerate(plans[name]):
            relative = [how is not None and how.kind == "prescribed" and how.relative for how in step[3:]]
            if any(how is not None and how.kind == "prescribed" for how in step[3:]) and len(set(relative)) > 1:
                problem(
                    name,
                    f"step {model.steps[s].id}: `relative` is set on some rotation components and not on all three; "
                    "FEBio stops with an error on this",
                )

    # A body that a lock joins has unknowns, even where the input holds all
    # six of its components: FEBio gives a prescribed component an equation
    # number and moves the lock's stiffness on it to the right-hand side.
    locked = {name for lock in locks for name in (lock.body_a, lock.body_b)}
    motions: dict = {}
    unknowns: dict = {}
    for name in names:
        if name in problems:
            continue
        plan = plans[name]
        open_ = [(s, c) for s in range(len(ends)) for c in range(6) if plan[s][c] is None]
        if open_ or name in locked:
            unknown, reason = _unknown(model, name, plan, ends, loads[name])
            if unknown is not None:
                unknown.velocity = initial[name].get("velocity", unknown.velocity)
                unknown.angular_velocity = initial[name].get("angular_velocity", unknown.angular_velocity)
                unknowns[name] = unknown
            elif reason:
                problems[name] = reason
                continue
            if not open_:
                problems[name] = "a rigid connector joins it: a body with unknowns, not geometry"
                continue
            s, c = open_[0]
            why = opened_before[name][s][c]
            problems[name] = (
                f"component {_COMPONENTS[c][:2]} is neither fixed nor prescribed in step {model.steps[s].id}"
                + (f" ({why}; FEBio leaves it open whatever a condition of the model says)" if why else "")
                + ": the body would move under the loads"
            )
            continue
        if any(np.any(v != 0.0) for v in initial[name].values()):
            # FEBio gives the body the velocity, which its Newmark update
            # of a prescribed or fixed body starts from: the rigid velocity
            # outputs, not the motion. Not built for a body kept as geometry.
            problems[name] = "an initial velocity on a body the input fixes or moves is not read"
            continue
        turns = any(how.kind != "fixed" for step in plan for how in step[3:])
        moves = any(how.kind != "fixed" for step in plan for how in step)
        clamped = _clamped_shell_part(model, name)
        if moves and clamped:
            problems[name] = clamped
            continue
        center = None
        if turns:
            declared = model.material(name).value("center_of_mass")
            try:
                center = (
                    np.asarray(declared, dtype=np.float64).ravel()
                    if declared is not None
                    else volume_centroid(model, name)
                )
            except RigidMotionError as err:
                problems[name] = str(err)
                continue
        motions[name] = RigidMotion(name, center, plan, ends, moves)
    # A lock acts only between two bodies with unknowns: where one of them
    # is refused, so is the other, which the lock would leave to the loads.
    changed = True
    while changed:
        changed = False
        for lock in locks:
            pair = (lock.body_a, lock.body_b)
            if all(name in unknowns for name in pair) or not any(name in unknowns for name in pair):
                continue
            for name in pair:
                if name in unknowns:
                    del unknowns[name]
                    problems[name] = f"rigid lock {lock.name!r}: the body it joins this one to is refused"
            changed = True
    locks = [lock for lock in locks if lock.body_a in unknowns and lock.body_b in unknowns]
    return motions, problems, unknowns, locks


def _clamped_shell_part(model, name: str) -> str:
    """Why a rigid body that moves cannot be read for its shell parts, or "".

    A node of a rigid shell part has no shell unknowns (FERigidShellDomain
    adds the displacement only). Where it is also a node of a deformable
    shell, FEBio clamps the director of that shell to the body; that is not
    built here."""
    rigid = set(rigid_materials(model))
    deformable = set()
    for b in model.mesh.blocks:
        dom = model.domain_of(b.name)
        if dom.kind == "ShellDomain" and dom.material not in rigid:
            deformable.update(np.unique(b.connectivity).tolist())
    for b in model.mesh.blocks:
        dom = model.domain_of(b.name)
        if dom.kind == "ShellDomain" and _block_material(model, b) == name:
            if deformable.intersection(np.unique(b.connectivity).tolist()):
                return (
                    f"the rigid shell part {b.name!r} shares nodes with a deformable shell: the clamped "
                    "director of those nodes is not built"
                )
    return ""


def _unknown(model, name: str, plan: list, ends: list, loads: list) -> tuple:
    """(RigidUnknown, None) for a body with open components that the rigid
    system can solve for, or (None, reason). An empty reason leaves the
    message of `rigid_motions` (the body is not geometry) as it is."""
    for s, step in enumerate(plan):
        rotations = step[3:]
        if any(how is not None and how.kind == "prescribed" for how in rotations) and any(
            how is None for how in rotations
        ):
            return None, (
                f"step {model.steps[s].id}: a rotation component is prescribed and another is open; FEBio stops "
                'with "Rigid body rotations cannot mix prescribed and free components"'
            )
    clamped = _clamped_shell_part(model, name)
    if clamped:
        return None, clamped
    declared = model.material(name).value("center_of_mass")
    try:
        mass, center, inertia, _, _ = mass_properties(
            model, name, None if declared is None else np.asarray(declared, dtype=np.float64).ravel()
        )
    except RigidMotionError as err:
        return None, str(err)
    return RigidUnknown(name, center, plan, ends, loads, mass, inertia), None


def geometry_rigid_materials(model) -> set:
    """Names of the rigid materials kept as geometry: fixed, or moved by the input."""
    return set(rigid_motions(model)[0])


def moving_rigid_nodes(model) -> dict:
    """Material name -> indices of the nodes of each rigid body that the
    input moves (not the bodies fixed throughout): the nodes of its parts
    and those tied to it."""
    motions, _ = rigid_motions(model)
    return body_nodes(model, [name for name, motion in motions.items() if motion.moves])


def is_geometry_rigid_part(model, block_name: str) -> bool:
    """True if the part's material is a rigid body kept as geometry."""
    try:
        material = model.domain_of(block_name).material
    except KeyError:
        return False
    return material in geometry_rigid_materials(model)


def rotations_returned_to_zero(model) -> list:
    """(material, step id, components) for every step in which FEBio's rule
    takes a rotation the body has back to zero: the step prescribes a
    rotation, and a fixed rotation component was not zero when it started."""
    motions, _ = rigid_motions(model)
    out = []
    for name, motion in motions.items():
        for s in range(1, len(motion.steps)):
            step = motion.steps[s]
            if not any(how.kind == "prescribed" for how in step[3:]):
                continue
            start = motion.components(model, motions, s - 1, motion.ends[s - 1])
            lost = [_COMPONENTS[c][:2] for c in range(3, 6) if step[c].kind == "fixed" and start[c] != 0.0]
            if lost:
                out.append((name, model.steps[s].id, lost))
    return out


def rigid_part_nodes(model) -> dict:
    """Material name -> indices of the nodes of every rigid body (those of
    its parts and those tied to it), whether or not the body is read."""
    return body_nodes(model, rigid_materials(model))
