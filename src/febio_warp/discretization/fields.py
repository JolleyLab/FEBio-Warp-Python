"""Field table: the unknowns of a model, numbered by (node, variable).

docs/design/run_path.md, section 4.

FEBio counterpart
    DOFS and FEBioMech::GetVariableName register variables by name
    ("displacement", "shell displacement", "rotation", ...), and
    FESolver::InitEquations gives every free degree of freedom an equation
    number, fixed ones -1 and prescribed ones a coded negative number.
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FECore/DOFS.h
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEBioMech.cpp
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FECore/FESolver.cpp

Same as FEBio
    The variable names and the three states of a component (free, fixed,
    prescribed).

Different, and why
    An unknown here is an *entry*: one (node, variable) pair holding a
    3-vector. Every FEBioMech variable the first targets use is a 3-vector, so
    the solution is one `wp.array(dtype=vec3d)` over entries and the global
    matrix has 3x3 blocks throughout (warp.sparse stores fixed-size blocks,
    and the contact draft already assembles 3x3 blocks). Constrained
    components stay in the system and are masked, so the sparsity pattern
    depends on the mesh only.

Several steps
    The state of a component can change from one analysis step to the next
    (model/activity.py follows FEBio's order of activation). The table holds
    one `StepFields` per step, and `bc` and `prescribed` are those of the
    current step, which `set_step` changes. With one step there is one, and
    nothing else differs. docs/design/steps.md.

Variables that do not add
    "rotation" (beam nodes) composes within a time step; `UPDATE_RULE`
    gives the rule per variable.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..constraints import normal_displacement, prescribed_deformation
from ..constraints.prescribed import nodal_scale
from ..constraints.rigid_parts import (
    body_nodes,
    fixed_rigid_nodes,
    moving_rigid_nodes,
    rigid_materials,
    rigid_motions,
    rigid_unknowns,
    step_ties,
)
from ..model import activity as model_activity

# FEBio variable names, and the component tags FEBio uses for them in input
# files (x_dof, sx_dof, <dof>z</dof>, ...).
VARIABLES = ("displacement", "shell displacement", "rotation")
COMPONENT = {
    "x": ("displacement", 0),
    "y": ("displacement", 1),
    "z": ("displacement", 2),
    "sx": ("shell displacement", 0),
    "sy": ("shell displacement", 1),
    "sz": ("shell displacement", 2),
    # The rotation vector of a beam node (FEBio's u, v, w).
    "u": ("rotation", 0),
    "v": ("rotation", 1),
    "w": ("rotation", 2),
}
# How a solution increment is applied to each variable. The Newton loop looks
# the rule up instead of assuming addition; "rotation" composes through
# the exponential map, as FEElasticBeamDomain does.
#
# "rotation": the entry holds FEBio's nodal rotation vector. Within a time
# step its increments are composed as rotations, and the result is added to
# the value at the start of the time step (FESolidSolver2::UpdateIncrements;
# solvers/nonlinear/newton.py, `_compose_rotations`). The rotation of a beam
# cross section is not this vector: the beam domain keeps it at its
# integration points (elements/beam_domain.py).
UPDATE_RULE = {"displacement": "add", "shell displacement": "add", "rotation": "compose"}

FREE, FIXED, PRESCRIBED = 0, 1, 2
# A component that follows other unknowns: a node of a rigid body with
# unknowns, the parent of a linear constraint (assembly/reduction.py). Not
# solved for and not prescribed: the owner of the dependence writes its value.
DEPENDENT = 3

# Prescribed conditions read by this template. Which conditions the replay of
# activation reads, fixed and prescribed, is in model/activity.py.
_PRESCRIBED_BC = ("prescribed displacement", "prescribed shell displacement", "prescribed rotation")


@dataclass
class Prescribed:
    """One prescribed-displacement condition: components, scale and load curve.

    The scale is one number per entry, so that a condition can move every
    node by its own amount (constraints/prescribed.py). A constant in the
    input gives the same number at every entry.
    """

    entries: np.ndarray  # (n,) entry index
    component: int  # 0, 1 or 2
    scale: np.ndarray  # (n,) value at each entry, before the load curve
    load_controller: int | None  # FEBio load controller id, or None
    # Name of a parameter of the table (`FieldTable.parameters`) that
    # multiplies `scale`, or None. For a `normal displacement`, `scale` here
    # holds the components of the nodal normals and the parameter is FEBio's
    # `scale` of the condition, one number that gradients reach.
    parameter: str | None = None
    # FEBio's `relative`: the value a component has when the condition is
    # activated is added to its target (FEPrescribedNodeSet::Activate and
    # FEPrescribedSurface::Activate keep it in m_rval). `offset` holds it,
    # one number per entry, once `FieldTable.activate` has run for the step
    # that declares the condition (`declared`; None for the top level of
    # the input, activated at time zero, where it is zero).
    relative: bool = False
    declared: int | None = None
    offset: np.ndarray | None = None


@dataclass
class RigidPrescribed:
    """The nodes of one rigid body that the input moves (constraints/rigid_parts.py).

    All three displacement components of each node are prescribed, to the
    displacement the body's motion gives its reference position. Unlike
    `Prescribed` the value is not a scale times a load curve: a rotation is
    not linear in the angle.
    """

    entries: np.ndarray  # (n,) entry index
    reference: np.ndarray  # (n, 3) reference positions
    material: str  # the rigid body
    # For the nodes of a "rigid" boundary condition declared in a step
    # (`FieldTable.tied`): the index of that step, in which alone they
    # follow the body, and their own reference positions. `reference` is
    # then FEBio's m_ra, the place of each node in the reference frame of
    # the body, taken from where the node is when the step starts
    # (`FieldTable.tie`); until then it is the reference position.
    step: int | None = None
    X: np.ndarray | None = None


@dataclass
class RigidBodyEntries:
    """A rigid body with unknowns in the field table (constraints/rigid_system.py).

    FEBio counterpart: the six equations of an FERigidBody (m_LM), which
    follow those of the nodes. Here they are two entries after the node
    entries: `displacement` holds the translation of the center of mass
    (FEBio's Rx, Ry, Rz; m_Ut[0..2]) and `rotation` the rotation vector
    (Ru, Rv, Rw; m_Ut[3..5]). Each component is free, fixed or prescribed
    per analysis step like every other. The displacement entries of the
    nodes of the body are DEPENDENT: they follow the body.
    """

    material: str
    displacement: int  # entry index
    rotation: int  # entry index
    nodes: np.ndarray  # (n,) node indices: those of the parts and those tied to the body (see `acting`)
    node_entries: np.ndarray  # (n,) their displacement entries
    center: np.ndarray  # (3,) the center of mass in the reference configuration
    unknown: object = None  # the RigidUnknown of constraints/rigid_parts.py
    # With a "rigid" boundary condition declared in a step: (steps, n) bool,
    # True where a node follows the body while the step runs. The nodes of
    # the parts and those tied by a condition of the model do in every
    # step; those of a condition of a step in that step only, and they come
    # after the others in `nodes`. None: every node in every step.
    acting: np.ndarray | None = None

    def entries_in(self, step: int) -> np.ndarray:
        """The displacement entries of the nodes that follow the body in `step`."""
        return self.node_entries if self.acting is None else self.node_entries[self.acting[step]]


@dataclass
class StepFields:
    """The state of every component while one analysis step runs.

    FEBio counterpart: the kinds FENode holds after FEAnalysis::Activate of
    the step, from which FESolver::InitEquations numbers the equations.
    """

    bc: np.ndarray  # (count, 3) FREE, FIXED or PRESCRIBED
    prescribed: list = field(default_factory=list)  # Prescribed, those acting in the step
    # (count, 3) bool: components a fixed condition of the step sets to zero
    # when the step starts (FEFixedBC::Activate). It matters from the second
    # step on, where a component may have moved.
    zeroed: np.ndarray | None = None
    # (count, 3) bool: components constrained in the previous step and free
    # in this one. They keep their values and become unknowns.
    released: np.ndarray | None = None
    # The same step during its first time step, when it has components to
    # bring to zero: those are prescribed, with the value zero, for that one
    # time step. None otherwise. See FieldTable.set_step.
    first: StepFields | None = None


@dataclass
class FieldTable:
    """Which (node, variable) pairs exist, and the state of each component.

    `bc` and `prescribed` are those of the current analysis step (`step`),
    taken from `steps`; `set_step` moves to another.
    """

    variables: tuple
    entry: np.ndarray  # (N, n_variables) entry index, or -1
    count: int  # number of entries
    bc: np.ndarray  # (count, 3) FREE, FIXED or PRESCRIBED, in the current step
    prescribed: list = field(default_factory=list)
    steps: list = field(default_factory=list)  # StepFields, one per analysis step
    step: int = 0  # index of the current step
    # Rigid bodies the input moves: RigidPrescribed per body, and the motions
    # (material name -> RigidMotion). The same in every step.
    rigid: list = field(default_factory=list)
    rigid_motions: dict = field(default_factory=dict)
    # The nodes that a "rigid" boundary condition declared in a step ties to
    # a rigid body kept as geometry: RigidPrescribed per condition, each
    # acting in its step only (`rigid_acting`).
    tied: list = field(default_factory=list)
    # Rigid bodies with unknowns: RigidBodyEntries per body, in the order of
    # their entries, which follow those of the nodes.
    bodies: list = field(default_factory=list)
    # Factors of prescribed conditions that are parameters (`Prescribed.parameter`):
    # name -> array of one number. A host array when the table is built; the
    # System replaces each by a device array with a gradient
    # (`System.parameters`), which is then what `prescribed_values` reads.
    parameters: dict = field(default_factory=dict)

    def parameter_value(self, name: str) -> float:
        return float(self.parameters[name].numpy()[0])

    def activate(self, step: int, u: np.ndarray) -> None:
        """Called when analysis step `step` starts, with the (count, 3)
        displacement it starts from: a condition with `relative` that the
        step declares takes the displacement of its components as its
        offset (FEPrescribedNodeSet::Activate, FEPrescribedSurface::Activate,
        called from FEAnalysis::Activate). A condition at the top level of
        the input is activated once, at time zero, where the displacement is
        zero, and keeps a zero offset."""
        for p in self.steps[step].prescribed:
            if p.relative and p.declared == step:
                p.offset = np.asarray(u, dtype=np.float64)[p.entries, p.component].copy()

    def rigid_acting(self) -> list:
        """The RigidPrescribed that act in the current step: the bodies the
        input moves, and the nodes a condition of the step ties to a body
        kept as geometry."""
        if not self.tied:
            return self.rigid
        return self.rigid + [t for t in self.tied if t.step == self.step]

    def tie(self, model, step: int, u: np.ndarray, at_step: int | None, at_time: float = 0.0) -> None:
        """FERigidNodeSet::Activate for the "rigid" conditions that analysis
        step `step` declares on bodies kept as geometry: each node keeps the
        place it has now in the frame of its body, m_ra = r0 + R^T (x - r),
        with x the position of the node, and r0, r and R the reference
        position, the position and the rotation of the body.

        Called where the step starts, with the body as the step before left
        it. A run that continues inside the step calls it with the state it
        continues from and the body at that time: the node follows the body
        there, so the same place comes out.

        Args:
            model: The Model, for the load curves of the motions.
            step: Index of the analysis step whose conditions are activated.
            u: (count, 3) the displacement now.
            at_step, at_time: The step and the time at which the motion of
                the body is taken; None for a body in its reference place.
        """
        from ..constraints.rigid_parts import rotation_matrix

        u = np.asarray(u, dtype=np.float64)
        for t in self.tied:
            if t.step != step:
                continue
            motion = self.rigid_motions[t.material]
            q = np.zeros(6) if at_step is None else motion.components(model, self.rigid_motions, at_step, at_time)
            x = t.X + u[t.entries]
            if motion.center is None or not np.any(q[3:] != 0.0):
                t.reference = x - q[:3]
            else:
                # Row vectors: (R^T v)^T = v^T R.
                t.reference = motion.center + (x - motion.center - q[:3]) @ rotation_matrix(q[3:])

    def offsets(self, step: int) -> dict:
        """The offsets the `relative` conditions of analysis step `step`
        hold, by their position among the prescribed conditions of the
        step: what a run that continues inside the step must put back
        (`set_offsets`), since `activate` is called only where a step
        starts."""
        return {
            k: p.offset.copy() for k, p in enumerate(self.steps[step].prescribed) if p.relative and p.offset is not None
        }

    def set_offsets(self, step: int, offsets: dict) -> None:
        """Put back what `offsets` gave for `step`. A `relative` condition
        without an entry returns to a zero offset."""
        for k, p in enumerate(self.steps[step].prescribed):
            if p.relative and p.offset is not None:
                kept = offsets.get(k)
                if kept is not None and np.shape(kept) != p.offset.shape:
                    raise ValueError(f"start: the offset of prescribed condition {k} does not fit the system")
                p.offset = np.zeros_like(p.offset) if kept is None else np.asarray(kept, dtype=np.float64).copy()

    def relative_in_a_step(self) -> bool:
        """True if a condition with `relative` is declared in a step after
        the first: its target then depends on the state the step starts
        from, which `run_gradient` follows through the offset."""
        return any(p.relative and p.declared for fields in self.steps for p in fields.prescribed)

    def tied_in_a_later_step(self) -> bool:
        """True if a "rigid" boundary condition declared in a step after the
        first ties nodes to a body kept as geometry: their targets then
        depend on the state the step starts from (`tie`), which the
        gradients through a run do not follow yet. (Tied to a body with
        unknowns they are dependent entries, which the adjoint refuses.)"""
        return any(t.step for t in self.tied)

    def prescribed_parameter_gradients(self, model, time: float, g: np.ndarray) -> dict:
        """Derivative of an output with respect to each parameter of the
        prescribed conditions of the current step, through their targets at
        `time`: sum over the components a condition holds of g times the
        derivative of the target, which is `scale` times the load curve.

        Args:
            model: The Model, for the load curves.
            time: The time of the state.
            g: (count, 3) derivative of the output with respect to the
                displacement of the state, with the free components solved
                for: at a prescribed component, the direct derivative less
                what the tangent passes from the free ones (the adjoint).

        Returns:
            name -> float, for every parameter of the table (zero for one
            whose condition does not act in the step).
        """
        out = dict.fromkeys(self.parameters, 0.0)
        for p in self.prescribed:
            if p.parameter is None:
                continue
            f = 1.0 if p.load_controller is None else model.load_controller(p.load_controller).value(time)
            out[p.parameter] += float(np.dot(g[p.entries, p.component], p.scale) * f)
        return out

    def set_step(self, step: int, first_time_step: bool = False) -> None:
        """Make `step` the current analysis step: `bc`, `free`, `prescribed`
        and `prescribed_values` are then those of that step.

        With first_time_step=True, and if a fixed condition of the step takes
        components that may have moved, those components are prescribed to
        zero instead of fixed. FEBio sets their value to zero when the step
        is activated (FEFixedBC::Activate) and the nodes move there in the
        first update of the first time step, so that time step sees them
        move from where they were: its velocity and acceleration (and
        through the mass those of their neighbors) include the move. A
        prescribed value of zero over the first time step gives the same
        converged state. The set of free components is the same either way.
        """
        fields = self.steps[step]
        if first_time_step and fields.first is not None:
            fields = fields.first
        self.bc = fields.bc
        self.prescribed = fields.prescribed
        self.step = step

    def rotation_mask(self) -> np.ndarray:
        """(count,) int: 1 at the entries of the variable `rotation`."""
        mask = np.zeros(self.count, dtype=np.int32)
        if "rotation" in self.variables:
            e = self.entry[:, self.variables.index("rotation")]
            mask[e[e >= 0]] = 1
        return mask

    def entries_of(self, variable: str, nodes=None) -> np.ndarray:
        """Entry index of `variable` at `nodes` (all nodes if None)."""
        col = self.entry[:, self.variables.index(variable)]
        return col if nodes is None else col[nodes]

    @property
    def free(self) -> np.ndarray:
        """(count, 3) float mask: 1 where a component is solved for."""
        return (self.bc == FREE).astype(np.float64)

    def prescribed_values(self, model, time: float) -> np.ndarray:
        """(count, 3) target value of every prescribed component at `time`.

        Load curves are evaluated on the host, as a handful of numbers per
        step; the result is written to the device once per step.
        """
        target = np.zeros((self.count, 3))
        for p in self.prescribed:
            f = 1.0 if p.load_controller is None else model.load_controller(p.load_controller).value(time)
            if p.parameter is not None:
                f *= self.parameter_value(p.parameter)
            target[p.entries, p.component] = p.scale * f
            if p.offset is not None:
                target[p.entries, p.component] += p.offset
        for body in self.rigid_acting():
            motion = self.rigid_motions[body.material]
            target[body.entries] = motion.displacement(model, self.rigid_motions, self.step, time, body.reference)
            if body.X is not None:
                # A node tied in a step: its place in the body is not its
                # reference position (FERigidSystem::UpdateMesh with m_ra).
                target[body.entries] += body.reference - body.X
        return target

    def rigid_first_increments(self, model, step_before: int, time_before: float, time: float) -> list:
        """What FEBio's first right-hand side of a time step takes as the
        increment of the nodes of each rigid body the input moves:
        [(entries, (n, 3) increment)].

        FEBio moves K times the prescribed increment to the right-hand side
        in the first iteration. For a rigid body the increment is that of
        its six components, each the new value less the old
        (FERigidPrescribedBC::InitTimeStep), and a node at z from the center
        of mass takes d + theta x z from it, linear in the rotation
        increment (FERigidSolver::RigidStiffnessSolid). The node itself
        then moves to where the rotation puts it (`prescribed_values`). The
        two differ at second order in the rotation increment; the converged
        state does not depend on it, the first iterate does, and with it
        whatever is decided at an iterate (a node that attaches to a sticky
        surface).

        Args:
            model: The Model.
            step_before: Index of the analysis step of the last converged state.
            time_before: Its time.
            time: The time being solved, in the current step.
        """
        from ..constraints.rigid_parts import rotation_matrix

        out = []
        for body in self.rigid_acting():
            motion = self.rigid_motions[body.material]
            before = motion.components(model, self.rigid_motions, step_before, time_before)
            delta = motion.components(model, self.rigid_motions, self.step, time) - before
            increment = np.broadcast_to(delta[:3], body.reference.shape).copy()
            if np.any(delta[3:] != 0.0):
                z = (body.reference - motion.center) @ rotation_matrix(before[3:]).T
                increment += np.cross(delta[3:], z)
            out.append((body.entries, increment))
        return out


#: The materials that make a line part a beam: FEBio's, and the fiber
#: section of this code (elements/fiber_beam_domain.py; not a FEBio type).
BEAM_MATERIALS = ("linear-beam", "superelastic beam")


def is_beam_material(model, dom) -> bool:
    """True if a line part has a beam material (FEBio's "linear-beam", or
    "superelastic beam" of this code), and so runs as FEElasticBeamDomain
    with a rotation at its nodes."""
    try:
        return model.material(dom.material).type in BEAM_MATERIALS
    except KeyError:
        return False


def isolated_nodes(model) -> np.ndarray:
    """Indices of the nodes that belong to no element block and to no
    discrete element (FEBio: FEMesh::RemoveIsolatedVertices)."""
    mesh = model.mesh
    used = np.zeros(len(mesh.nodes), dtype=bool)
    for block in mesh.blocks:
        used[np.unique(block.connectivity)] = True
    for r in mesh.other:
        if r.tag == "DiscreteSet":
            ids = [np.atleast_1d(c.value) for c in r.children if c.tag == "delem"]
            if ids:
                used[mesh.node_index(np.concatenate(ids).astype(np.int64))] = True
    return np.flatnonzero(~used).astype(np.int32)


def build_field_table(model) -> FieldTable:
    """Field table of a Model: displacement at every node, shell displacement
    at the nodes of shell parts, and the boundary conditions of the input."""
    mesh = model.mesh
    N = len(mesh.nodes)
    active = np.zeros((N, len(VARIABLES)), dtype=bool)
    active[:, 0] = True
    # The node of a rigid shell part gets no shell displacement
    # (FERigidShellDomain adds the displacement only): its displacement
    # entry is fixed, prescribed or dependent on a body below.
    rigid = set(rigid_materials(model))
    for block in mesh.blocks:
        dom = model.domain_of(block.name)
        if dom.kind == "ShellDomain" and dom.material not in rigid:
            active[np.unique(block.connectivity), 1] = True
        if dom.kind == "BeamDomain" and is_beam_material(model, dom):
            active[np.unique(block.connectivity), 2] = True
    entry = np.full(active.shape, -1, dtype=np.int32)
    entry[active] = np.arange(active.sum(), dtype=np.int32)
    count = int(active.sum())
    # Rigid bodies with unknowns: two entries each, after those of the nodes
    # (FERigidSolver::InitEquations numbers the bodies after the nodes).
    unknowns = rigid_unknowns(model)
    # "rigid" boundary conditions declared in a step (FERigidNodeSet as a
    # step component): their nodes follow the body in that step only.
    ties = step_ties(model)
    bodies = []
    for name, of_body in body_nodes(model, list(unknowns)).items():
        nodes, acting = of_body, None
        own = [t for t in ties if t.material == name]
        if own:
            taken = np.setdiff1d(np.unique(np.concatenate([t.nodes for t in own])), of_body)
            nodes = np.concatenate([of_body, taken]).astype(np.int32)
            acting = np.zeros((len(model.steps), len(nodes)), dtype=bool)
            acting[:, : len(of_body)] = True
            for t in own:
                acting[t.step, len(of_body) :] |= np.isin(taken, t.nodes)
        bodies.append(
            RigidBodyEntries(
                name, count, count + 1, nodes, entry[nodes, 0], unknowns[name].center, unknowns[name], acting=acting
            )
        )
        count += 2

    table = FieldTable(
        variables=VARIABLES,
        entry=entry,
        count=count,
        bc=np.full((count, 3), FREE, dtype=np.int32),
        bodies=bodies,
    )
    # Nodes that no element uses. FEBio excludes them from the analysis
    # (FEMesh::RemoveIsolatedVertices, called by FEModel::Init); here they
    # keep their entry, fixed, so that the matrix is not singular. Springs
    # are elements too (a discrete domain in FEBio).
    isolated = isolated_nodes(model)
    if len(isolated):
        table.bc[table.entries_of("displacement", isolated)] = FIXED
    rigid_nodes = fixed_rigid_nodes(model)
    if len(rigid_nodes):
        table.bc[table.entries_of("displacement", rigid_nodes)] = FIXED
    # The boundary conditions, step by step. Which condition holds which
    # component in which step is FEBio's order of activation, replayed once
    # in model/activity.py; here its result is laid on the entries. With one
    # step, the conditions of the model and those of the step act together.
    moved_entries = []
    moving = moving_rigid_nodes(model)
    if moving:
        table.rigid_motions = rigid_motions(model)[0]
        for name, nodes in moving.items():
            e = table.entries_of("displacement", nodes)
            table.rigid.append(RigidPrescribed(e, mesh.nodes[nodes].astype(np.float64), name))
            moved_entries.append(e)
    geometry = rigid_motions(model)[0] if ties else {}
    for t in ties:
        if t.material in geometry:
            table.rigid_motions = geometry
            X = mesh.nodes[t.nodes].astype(np.float64)
            e = table.entries_of("displacement", t.nodes)
            table.tied.append(RigidPrescribed(e, X.copy(), t.material, step=t.step, X=X))
    base = table.bc
    activity = model_activity.build_activity(model)
    for s in range(len(activity.spans)):
        table.steps.append(
            StepFields(
                bc=base.copy(),
                zeroed=_on_entries(table, activity.zeroed[s]),
                released=_on_entries(table, activity.released[s]),
            )
        )
        _on_entries(table, activity.kind[s] == model_activity.FIXED, table.steps[s].bc, FIXED)
        for index, a in enumerate(activity.records):
            r = a.record
            if a.named is None or s not in a.steps:
                continue
            if r.type == normal_displacement.TYPE:
                _add_normal_displacement(model, table, activity, s, index)
                continue
            if r.type == prescribed_deformation.TYPE:
                # u = scale (F X - X) on the three components of every node
                # of the set: one prescribed displacement per component, with
                # the load curve of `scale`.
                nodes, values = prescribed_deformation.condition_values(model, r)
                e = table.entries_of("displacement", nodes)
                scale = r.child("scale")
                lc = scale.attrs.get("lc") if scale is not None else None
                for comp in range(3):
                    # Less any component a later prescribed condition took over.
                    held = activity.holder[s][nodes, comp] == index
                    table.steps[s].bc[e[held], comp] = PRESCRIBED
                    table.steps[s].prescribed.append(
                        Prescribed(e[held], comp, values[held, comp].copy(), int(lc) if lc else None)
                    )
                continue
            if r.type not in _PRESCRIBED_BC:
                continue
            nodes = mesh.node_set_indices(r.attrs["node_set"])
            dof = r.get("dof")
            variable, comp = COMPONENT[dof]
            e = table.entries_of(variable, nodes)
            # The components this condition holds in the step: those it names,
            # less any a later prescribed condition took over.
            held = (e >= 0) & (activity.holder[s][nodes, model_activity.COMPONENTS.index(dof)] == index)
            scale = nodal_scale(model, r)[held]
            e = e[held]
            lc = r.child("value").attrs.get("lc")
            table.steps[s].bc[e, comp] = PRESCRIBED
            # FEBio's `relative` (FEPrescribedNodeSet::Activate): the value
            # each component has when the step that declares the condition
            # starts is added to its target (`FieldTable.activate`).
            relative = bool(int(r.get("relative", 0)))
            table.steps[s].prescribed.append(
                Prescribed(
                    e,
                    comp,
                    scale,
                    int(lc) if lc else None,
                    relative=relative,
                    declared=a.declared,
                    offset=np.zeros(len(e)) if relative else None,
                )
            )
        # The nodes of a rigid body the input moves, and those a condition of
        # this step ties to a body kept as geometry, follow the body, whatever
        # a nodal condition says of them (in FEBio a rigid node has no
        # unknowns of its own).
        for e in moved_entries + [t.entries for t in table.tied if t.step == s]:
            table.steps[s].bc[e] = PRESCRIBED
            table.steps[s].zeroed[e] = False
            table.steps[s].released[e] = False
            for p in table.steps[s].prescribed:
                keep = ~np.isin(p.entries, e)
                p.entries, p.scale = p.entries[keep], p.scale[keep]
                if p.offset is not None:
                    p.offset = p.offset[keep]
        for body in table.bodies:
            _lay_body(table, body, s)
        zeroed = table.steps[s].zeroed
        if s > 0 and zeroed.any():
            # The first time step of the step: see FieldTable.set_step.
            first = StepFields(bc=table.steps[s].bc.copy(), prescribed=list(table.steps[s].prescribed))
            first.bc[zeroed] = PRESCRIBED
            for comp in range(3):
                e = np.flatnonzero(zeroed[:, comp])
                if len(e):
                    first.prescribed.append(Prescribed(e, comp, np.zeros(len(e)), None))
            table.steps[s].first = first
    table.set_step(0)
    return table


def _lay_body(table: FieldTable, body: RigidBodyEntries, s: int) -> None:
    """Lay one rigid body with unknowns on step s: the state of its six
    components from the replay of FEBio's activation (rigid_parts), its
    prescribed components as prescribed conditions on its two entries, and
    its nodes as dependent entries, whatever a nodal condition says of them
    (in FEBio a rigid node has no equation of its own).

    `relative`: FEBio takes the value the component has when the condition
    is activated (FERigidPrescribedBC::Activate, m_ref), which is the value
    of the entry then; `FieldTable.activate` stores it for a condition
    declared in a step. A condition of the model is activated at time zero,
    where it is zero.
    """
    fields = table.steps[s]
    e = body.entries_in(s)
    fields.bc[e] = DEPENDENT
    fields.zeroed[e] = False
    fields.released[e] = False
    for p in fields.prescribed:
        keep = ~np.isin(p.entries, e)
        p.entries, p.scale = p.entries[keep], p.scale[keep]
        if p.offset is not None:
            p.offset = p.offset[keep]
    for c, how in enumerate(body.unknown.steps[s]):
        target = body.displacement if c < 3 else body.rotation
        if how is None:
            continue  # open: an unknown
        if how.kind == "fixed":
            fields.bc[target, c % 3] = FIXED
            continue
        fields.bc[target, c % 3] = PRESCRIBED
        declared = how.reference_step if how.relative and how.reference_step > 0 else None
        fields.prescribed.append(
            Prescribed(
                np.array([target], dtype=np.int32),
                c % 3,
                np.array([how.value]),
                how.load_controller,
                relative=how.relative and declared is not None,
                declared=declared,
                offset=np.zeros(1) if how.relative and declared is not None else None,
            )
        )


class _HostParameter:
    """One number with the `numpy` and `assign` of a device array: what a
    parameter of the table is until a System gives it a device array."""

    def __init__(self, value: float):
        self._value = np.array([float(value)])

    def numpy(self) -> np.ndarray:
        return self._value

    def assign(self, value) -> None:
        self._value = np.array(value, dtype=np.float64).reshape(1)


def _add_normal_displacement(model, table: FieldTable, activity, s: int, index: int) -> None:
    """Lay one `normal displacement` on step s: three prescribed
    displacements, one per component, whose value at a node is the component
    of its reference normal, times the `scale` of the condition (a parameter
    of the table) and its load curve (constraints/normal_displacement.py)."""
    a = activity.records[index]
    r = a.record
    nodes, normals = normal_displacement.condition_normals(model, r)
    entries = table.entries_of("displacement", nodes)
    scale = r.child("scale")
    lc = scale.attrs.get("lc")
    name = f"{r.name or r.attrs['surface']}.scale"
    known = table.parameters.setdefault(name, _HostParameter(scale.value))
    if known.numpy()[0] != float(scale.value):
        raise ValueError(f"two prescribed conditions are named {name!r}; give them names")
    relative = bool(int(r.get("relative", 0)))
    for comp in range(3):
        # The components this condition holds in the step: all three of
        # every node, less any a later prescribed condition took over.
        held = activity.holder[s][nodes, comp] == index
        e = entries[held]
        table.steps[s].bc[e, comp] = PRESCRIBED
        table.steps[s].prescribed.append(
            Prescribed(
                e,
                comp,
                normals[held, comp].copy(),
                int(lc) if lc else None,
                parameter=name,
                relative=relative,
                declared=a.declared,
                offset=np.zeros(len(e)) if relative else None,
            )
        )


def _on_entries(table: FieldTable, per_node: np.ndarray, bc: np.ndarray | None = None, value: int = 0):
    """Lay a (nodes, 6) boolean array of model/activity.py (x, y, z, sx, sy,
    sz at every node) on the entries: a (count, 3) boolean array. With `bc`,
    also write `value` there. A component of a variable a node does not have
    (the shell displacement away from shells) is dropped."""
    out = np.zeros((table.count, 3), dtype=bool)
    for v in range(len(table.variables)):
        e = table.entry[:, v]
        has = e >= 0
        out[e[has]] = per_node[has, 3 * v : 3 * v + 3]
    if bc is not None:
        bc[out] = value
    return out
