"""Activity by step: which records of a Model act in which analysis step.

Host side, no device code. Design note: docs/design/steps.md.

FEBio counterpart
    FEModel::Activate            top-level features, once, when the model is
                                 initialized
    FEAnalysis::Activate         a step's own features, when the step starts
    FEAnalysis::Deactivate       the same features, when the step ends
    FEFixedBC, FEPrescribedNodeSet (Activate, Deactivate)
                                 what each writes to the nodes
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FECore/FEModel.cpp
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FECore/FEAnalysis.cpp
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FECore/FEFixedBC.cpp
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FECore/FEPrescribedBC.cpp
    Read at commit e4df3f8.

Same as FEBio
    A feature declared at the top level of the file acts in every step. A
    feature declared inside a <step> acts while that step runs.

    The kind of each nodal component (open, fixed or prescribed) in a step is
    the result of a sequence, not of a set: FEBio's conditions write the kind
    when they are activated and when they are deactivated, without regard to
    other conditions on the same component.

        zero displacement, on       where the component is open: fixed, and
                                    the value is set to zero
        zero displacement, off      open
        prescribed displacement, on prescribed, whatever it was
        prescribed displacement, off open; the value stays where it is

    `normal displacement` (FEPrescribedNormalDisplacement, an
    FEPrescribedSurface) writes the same as a prescribed displacement, to the
    three displacement components of every node of its surface.
    `prescribed deformation` (FEBCPrescribedDeformation, an
    FEPrescribedNodeSet) writes the same as a prescribed displacement, to the
    three displacement components of every node of its node set.

    So a condition of a step is released when the step ends, and a component
    that a top-level condition fixes and a step's condition prescribes is
    open after that step. `kind_as_set` gives the other reading (a component
    is constrained while any acting condition names it) so that the two can
    be compared; the coverage report says where they differ.

    One sequence is refused: a prescribed condition that still acts on a
    component that the end of a step has opened. FEBio 4.13.0 ends in error
    there (`coverage_rows`; docs/design/steps.md, section 10).

Different, and why
    FEBio keeps these marks on the nodes and changes them as the run goes.
    Here they are computed once, for all steps, before anything is built, so
    that the system can hold one mask per step.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# The kind of a nodal component. The same numbers as FREE, FIXED and
# PRESCRIBED of discretization/fields.py (FEBio: DOF_OPEN, DOF_FIXED,
# DOF_PRESCRIBED).
OPEN, FIXED, PRESCRIBED = 0, 1, 2

# Components in the order of the last axis of `ActivityTable.kind`: the
# displacement, then the shell displacement (FEBio's x, y, z, sx, sy, sz).
COMPONENTS = ("x", "y", "z", "sx", "sy", "sz", "u", "v", "w")

# Conditions the replay understands, with the components each may name.
FIXED_CONDITIONS = {
    "zero displacement": ("x", "y", "z"),
    "zero shell displacement": ("sx", "sy", "sz"),
    # FEFixedRotation: the rotation vector of a beam node.
    "zero rotation": ("u", "v", "w"),
}
PRESCRIBED_CONDITIONS = {
    "prescribed displacement": ("x", "y", "z"),
    "prescribed shell displacement": ("sx", "sy", "sz"),
    # FEPrescribedRotation.
    "prescribed rotation": ("u", "v", "w"),
}
# Prescribed conditions on a surface that name the three displacement
# components of every node of it (constraints/normal_displacement.py).
SURFACE_CONDITIONS = ("normal displacement",)
# Prescribed conditions that have no `dof`: they name the three displacement
# components of every node of their node set
# (constraints/prescribed_deformation.py).
ALL_COMPONENT_CONDITIONS = ("prescribed deformation",)


def is_prescribed(record) -> bool:
    """True for a condition that makes components prescribed when it is
    activated (FEPrescribedNodeSet::Activate, FEPrescribedSurface::Activate)."""
    return (
        record.type in PRESCRIBED_CONDITIONS
        or record.type in SURFACE_CONDITIONS
        or record.type in ALL_COMPONENT_CONDITIONS
    )


@dataclass
class RecordActivity:
    """One record and the steps in which it acts.

    Args:
        record: The Record of the model.
        family: "boundary", "load", "contact" or "constraint"; for a section
            of a step that is not interpreted, its tag.
        declared: Index of the step that declares the record, or None for a
            record at the top level of the file.
        steps: Indices of the steps in which the record acts.
    """

    record: object
    family: str
    declared: int | None
    steps: tuple
    # (nodes, 6) boolean array of the components a boundary condition names;
    # None for any other record, and for a condition the replay does not read.
    named: np.ndarray | None = field(default=None, repr=False, compare=False)

    @property
    def label(self) -> str:
        r = self.record
        kind = r.type or r.tag
        return f"{r.name} ({kind})" if r.name else str(kind)


@dataclass
class StepSpan:
    """One step: its place in the run and its analysis type."""

    index: int
    id: int
    name: str
    analysis: str  # "STATIC" or "DYNAMIC"
    start: float
    end: float


@dataclass
class ActivityTable:
    """Which records act in which step, and the kind of every component.

    Args:
        spans: One StepSpan per step, in order.
        records: One RecordActivity per record, top-level records first.
        kind: (steps, nodes, 6) array of OPEN, FIXED or PRESCRIBED: the kind
            of each component of COMPONENTS while the step runs.
        holder: (steps, nodes, 6) array: index into `records` of the
            condition that set the kind, or -1 for an open component.
        zeroed: (steps, nodes, 6) boolean array: components a fixed condition
            of the step sets to zero when the step starts. FEBio does this in
            every step; it changes the solution only where the component has
            moved, which can happen from the second step on.
        released: (steps, nodes, 6) boolean array: components that were
            fixed or prescribed in the previous step and are open in this one.
    """

    spans: list = field(default_factory=list)
    records: list = field(default_factory=list)
    kind: np.ndarray | None = None
    holder: np.ndarray | None = None
    zeroed: np.ndarray | None = None
    released: np.ndarray | None = None

    def acting(self, step: int, family: str | None = None) -> list:
        """The records that act in a step, optionally of one family."""
        return [a for a in self.records if step in a.steps and (family is None or a.family == family)]

    def kind_as_set(self) -> np.ndarray:
        """The kinds if conditions were a set: a component is prescribed in a
        step if a prescribed condition acting in it names the component, else
        fixed if a fixed condition acting in it does, else open. For the
        comparison with `kind`, which follows FEBio's sequence."""
        out = np.full_like(self.kind, OPEN)
        for a in self.records:
            named = a.named
            if named is None:
                continue
            for s in a.steps:
                if is_prescribed(a.record):
                    out[s][named] = PRESCRIBED
                else:
                    out[s][named & (out[s] != PRESCRIBED)] = FIXED
        return out

    def describe(self) -> str:
        """The table as text, one block per step, for the coverage report."""
        lines = ["Steps"]
        for span in self.spans:
            s = span.index
            lines.append(
                f'  step {span.id} "{span.name}": {span.analysis}, time {span.start:g} to {span.end:g}'
                if span.name
                else f"  step {span.id}: {span.analysis}, time {span.start:g} to {span.end:g}"
            )
            for title, chosen in (
                ("declared in the model", [a for a in self.acting(s) if a.declared is None]),
                ("declared in this step", [a for a in self.acting(s) if a.declared == s]),
            ):
                if chosen:
                    lines.append(f"    acting, {title}: " + "; ".join(f"{a.family} {a.label}" for a in chosen))
            k = self.kind[s]
            lines.append(
                f"    constrained components: {int((k == FIXED).sum())} fixed, {int((k == PRESCRIBED).sum())} prescribed"
            )
            if s > 0 and self.released[s].any():
                lines.append(
                    f"    released when the step starts: {int(self.released[s].sum())} components, "
                    "which keep their values and become unknowns"
                )
            if s > 0 and self.zeroed[s].any():
                lines.append(
                    f"    set to zero when the step starts: {int(self.zeroed[s].sum())} components that a fixed "
                    "condition of this step takes (FEFixedBC::Activate)"
                )
        return "\n".join(lines)


def _named_components(model, record) -> np.ndarray | None:
    """(nodes, 6) boolean array of the components a condition names, or None
    if the replay does not understand the record (the coverage report says so
    for such a record)."""
    if record.tag != "bc":
        return None
    named = np.zeros((len(model.mesh.nodes), len(COMPONENTS)), dtype=bool)
    if record.type in SURFACE_CONDITIONS:
        surface = model.mesh.surfaces.get(record.attrs.get("surface", ""))
        if surface is None or not surface.facets:
            return None
        named[np.unique(np.concatenate(surface.facets)), :3] = True
        return named
    try:
        nodes = model.mesh.node_set_indices(record.attrs.get("node_set", ""))
    except KeyError:
        return None
    if record.type in FIXED_CONDITIONS:
        for tag in FIXED_CONDITIONS[record.type]:
            if record.get(tag + "_dof", 0):
                named[nodes, COMPONENTS.index(tag)] = True
        return named
    if record.type in ALL_COMPONENT_CONDITIONS:
        named[nodes, :3] = True
        return named
    if record.type in PRESCRIBED_CONDITIONS:
        dof = record.get("dof")
        if dof not in PRESCRIBED_CONDITIONS[record.type]:
            return None
        named[nodes, COMPONENTS.index(dof)] = True
        return named
    return None


def step_spans(model) -> list:
    """Start and end time of every step. FEBio: a step starts where the last
    one ended and lasts time_steps x step_size (FEAnalysis::Activate). The
    defaults are those the run path reads."""
    spans, start = [], 0.0
    for index, step in enumerate(model.steps):
        control = step.control
        end = start + int(control.get("time_steps", 10)) * float(control.get("step_size", 0.1))
        analysis = str(control.get("analysis", "STATIC")).upper()
        spans.append(StepSpan(index, step.id, step.name or "", analysis, start, end))
        start = end
    return spans


def record_activities(model) -> list:
    """One RecordActivity per record of the model, with the steps in which it
    acts: top-level records first (boundary conditions, loads, contact
    interfaces, the constraints of a top-level Constraints section), then
    step by step. The one place that says which record acts in which step;
    `build_activity` and the builders of loads and contact read it."""
    every = tuple(range(len(model.steps)))
    records = []
    for r in model.boundary:
        records.append(RecordActivity(r, "boundary", None, every))
    for r in model.loads:
        records.append(RecordActivity(r, "load", None, every))
    for r in model.contact:
        records.append(RecordActivity(r, "contact", None, every))
    for section in model.other_sections:
        if section.tag == "Constraints":
            for r in section.children:
                records.append(RecordActivity(r, "constraint", None, every))
    for s, step in enumerate(model.steps):
        for r in step.boundary:
            records.append(RecordActivity(r, "boundary", s, (s,)))
        for r in step.loads:
            records.append(RecordActivity(r, "load", s, (s,)))
        for r in step.contact:
            records.append(RecordActivity(r, "contact", s, (s,)))
        for r in step.other:
            records.append(RecordActivity(r, r.tag, s, (s,)))
            if r.tag == "Constraints":
                # The constraints of a step's Constraints section, one by
                # one, as those of the top-level section are listed above.
                # The section keeps its own row before them.
                for c in r.children:
                    records.append(RecordActivity(c, "constraint", s, (s,)))
    return records


def records_and_steps(model, family: str) -> list:
    """The records of one family ("load", "contact") with the analysis steps
    in which each acts: (record, None) for a record at the top level of the
    input, which acts in every step, and (record, steps) for one declared in
    a step. Top level first, then step by step."""
    return [(a.record, None if a.declared is None else a.steps) for a in record_activities(model) if a.family == family]


def build_activity(model) -> ActivityTable:
    """The activity table of a Model.

    Records are listed top-level first (boundary conditions, loads, contact
    interfaces, the constraints of a top-level Constraints section), then
    step by step. The kinds follow FEBio's order: the top-level conditions
    once, in the order of the file; then for each step its own conditions on,
    in the order of the file, and at its end off.
    """
    spans = step_spans(model)
    count = len(spans)
    records = record_activities(model)

    shape = (count, len(model.mesh.nodes), len(COMPONENTS))
    table = ActivityTable(
        spans=spans,
        records=records,
        kind=np.full(shape, OPEN, dtype=np.int8),
        holder=np.full(shape, -1, dtype=np.int32),
        zeroed=np.zeros(shape, dtype=bool),
        released=np.zeros(shape, dtype=bool),
    )
    for a in records:
        a.named = _named_components(model, a.record) if a.family == "boundary" else None

    kind = np.full(shape[1:], OPEN, dtype=np.int8)
    holder = np.full(shape[1:], -1, dtype=np.int32)

    def activate(index, zeroed=None):
        a = records[index]
        if a.named is None:
            return
        if a.record.type in FIXED_CONDITIONS:
            # FEFixedBC::Activate: only where the component is open.
            taken = a.named & (kind == OPEN)
            kind[taken] = FIXED
            holder[taken] = index
            if zeroed is not None:
                zeroed |= taken
        else:
            # FEPrescribedNodeSet::Activate: whatever the kind was.
            kind[a.named] = PRESCRIBED
            holder[a.named] = index

    def deactivate(index):
        a = records[index]
        if a.named is None:
            return
        # FEFixedBC::Deactivate and FEPrescribedNodeSet::Deactivate: open,
        # whatever else names the component.
        kind[a.named] = OPEN
        holder[a.named] = -1

    # FEModel::Activate, once: the top-level conditions.
    for index, a in enumerate(records):
        if a.declared is None:
            activate(index)
    previous = None
    for s in range(count):
        own = [index for index, a in enumerate(records) if a.declared == s]
        for index in own:
            activate(index, table.zeroed[s])
        table.kind[s] = kind
        table.holder[s] = holder
        if previous is not None:
            table.released[s] = (previous != OPEN) & (kind == OPEN)
        previous = kind.copy()
        for index in own:
            deactivate(index)
    return table


def coverage_rows(model, table: ActivityTable) -> list:
    """Rows for the coverage report about activity by step: what a model with
    several steps asks for beyond the steps themselves. Each row is
    (category, FEBio name, supported, where, note); `supported` False means
    the case is reserved (docs/design/steps.md, sections 7 and 9)."""
    rows = []
    for span in table.spans[1:]:
        s = span.index
        where = f"step {span.id}"
        if table.zeroed[s].any():
            names = sorted({table.records[i].label for i in np.unique(table.holder[s][table.zeroed[s]])})
            rows.append(
                (
                    "boundary condition",
                    "fixed from a later step",
                    True,
                    where,
                    f"{int(table.zeroed[s].sum())} components of {', '.join(names)} return to zero when the step "
                    "starts, as in FEBio (FEFixedBC::Activate); they are not held where they are",
                )
            )
        if span.analysis == "STATIC" and any(p.analysis == "DYNAMIC" for p in table.spans[:s]):
            rows.append(
                (
                    "analysis",
                    "STATIC after DYNAMIC",
                    True,
                    where,
                    "the nodes keep a velocity and an acceleration, which FEBio's predictor changes in every time "
                    "step (with the defaults the velocity changes sign); a mass damping load that acts in the step "
                    "pushes with the velocity the dynamic step left, as in FEBio (decision ST6)",
                )
            )
    # A component that an acting prescribed condition names and that is not
    # prescribed: a condition of a step on the same component was released
    # (or a fixed condition took the component after that). In FEBio the
    # component then has an equation while FEPrescribedNodeSet::Update still
    # writes the prescribed value to the node at every update
    # (FESolidSolver2::UpdateKinematics). FEBio 4.13.0 ends in error on both
    # inputs tried (a prescribed condition at the top level with a fixed or
    # a prescribed condition of step 1 on the same component, then a dynamic
    # step; with and without MKL), so there is no result to follow.
    orphaned = np.zeros(table.kind.shape, dtype=bool)
    for a in table.records:
        if a.named is not None and is_prescribed(a.record):
            for s in a.steps:
                orphaned[s] |= a.named & (table.kind[s] != PRESCRIBED)
    for span in table.spans:
        s = span.index
        if orphaned[s].any():
            rows.append(
                (
                    "boundary condition",
                    "prescribed condition under a released one",
                    False,
                    f"step {span.id}",
                    f"{int(orphaned[s].sum())} components are named by a prescribed condition that still acts, "
                    "and were opened when a condition of an earlier step on the same component ended. FEBio "
                    "4.13.0 ends in error on such an input; declare the prescribed condition in the steps "
                    "where it acts",
                )
            )
    differs = (table.kind != table.kind_as_set()) & ~orphaned
    for span in table.spans:
        s = span.index
        if differs[s].any():
            rows.append(
                (
                    "boundary condition",
                    "overlapping conditions",
                    True,
                    f"step {span.id}",
                    f"{int(differs[s].sum())} components are named by more than one condition and take the kind "
                    "FEBio's order of activation gives, which differs from the conditions taken as a set "
                    "(decision ST5)",
                )
            )
    return rows
