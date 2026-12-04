# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The linear constraint that is a boundary condition: a degree of freedom
that follows others, by elimination.

TEMPLATE (Handoff K, December 2026). Structure for discussion, not final.
Design note: docs/design/constraints.md, section 8.

FEBio counterpart
    FELinearConstraint (<bc type="linear constraint">, in Boundary) and
    FELinearConstraintManager. A parent degree of freedom is a linear
    function of child degrees of freedom,

        u_parent = offset + sum_k a_k u_child_k,

    and gets no equation: FELinearConstraint::Activate marks it fixed, and
    the manager carries what the elements assemble on it to the children
    (AssembleResidual: R_k += a_k R_parent; AssembleStiffness:
    a_k K a_l on both sides), adds their entries to the matrix profile, and
    writes the parent's value after every update of the solution (Update).
    https://github.com/febiosoftware/FEBio/blob/develop/FECore/FELinearConstraint.cpp
    https://github.com/febiosoftware/FEBio/blob/develop/FECore/FELinearConstraintManager.cpp
    Read at commit e4df3f8.

    This is not the constraint of the same name in the Constraints section
    (FELinearConstraintSet, constraints/linear_constraint_set.py), which is
    a force and keeps every degree of freedom.

Same as FEBio
    The parent has no equation; residual and stiffness go to the children
    with the coefficients; the parent's value is written after every
    update; a coefficient may follow a load curve, and is then read at the
    time being solved wherever FEBio reads it. With an offset of zero FEBio
    moves nothing of the parent's pending change to the first right-hand
    side of a time step (AssembleStiffness adds K m_up only for a nonzero
    offset): a parent whose coefficient has changed with its load curve
    takes its new value at the first update. So it does here. With an
    offset that is not zero at the time being solved (constant, or on a
    load curve, which FEBio reads wherever it reads the offset), m_up =
    offset + sum a_k u_k - u_p is taken from the state the time step starts
    from (PrepStep) and K m_up goes to the first right-hand side, as a
    prescribed increment does; the parent's value after every update is
    offset + sum a_k u_k.

How it is built
    On the shared table of dependent entries (assembly/reduction.py,
    docs/design/rigid_bodies.md, section 5.2), which the nodes of a rigid
    body with unknowns use too. Each parent is a dependent entry of which
    the constrained components follow and the others stay unknowns of their
    own; each (parent entry, child entry) pair is one link, whose 3 x 3
    matrix holds the coefficients at (parent component, child component).
    Rows and columns are carried by the same coefficients, so the matrix
    that carries a residual is the transpose. This term owns the table: it
    marks the parent components DEPENDENT, rewrites the matrices when a
    coefficient follows a load curve, and writes the parents through the
    hook of the Newton loop (`incremental_update`), by the table's own
    `spread`, with the offsets as its lift. It adds no force and no block;
    the first right-hand side of a time step gets the parents' own
    increment through `first_lift`.

Not implemented, and refused by the coverage report
    A parent that is the child of
    another constraint (refused by FEBio too), and, which FEBio accepts, a
    child at a node that is a parent in another component: the table rules
    by entry, FEBio by degree of freedom. A constraint declared in a step.
    A parent that another condition fixes or prescribes. Degrees of freedom
    other than the displacement and the shell displacement. A model that
    also has a rigid body with unknowns (one table per system).

Differentiation
    The table is constant in the displacement, so the reduced tangent is
    the derivative. The adjoint does not yet spread its solution to the
    dependent entries and refuses a system with a table
    (sensitivity/adjoint.py); `adjoint_ready` is False.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp

from ..assembly.reduction import Reduction, vec3d
from ..assembly.system import State, Term
from ..discretization.fields import DEPENDENT, FREE
from ..materials.status import OK

TYPE = "linear constraint"
#: FEBio's names of the degrees of freedom read, with the variable of the
#: field table and the component.
DOFS = {
    "x": ("displacement", 0),
    "y": ("displacement", 1),
    "z": ("displacement", 2),
    "sx": ("shell displacement", 0),
    "sy": ("shell displacement", 1),
    "sz": ("shell displacement", 2),
}
_SETTINGS = ("dof", "node", "offset", "child_dof")


def read(record, model) -> dict:
    """One record as {"parent": (node index, dof), "offset", "children":
    [(node index, dof, value, load curve id or None)]}. Raises KeyError or
    ValueError for a record that cannot be read."""
    index = lambda node_id: int(model.mesh.node_index(np.array([int(node_id)]))[0])
    if record.child("dof") is None or record.child("node") is None:
        raise ValueError("needs `dof` and `node` of the parent")
    children = []
    for child in record.children:
        if child.tag != "child_dof":
            continue
        value = child.child("value")
        if child.child("dof") is None or child.child("node") is None or value is None:
            raise ValueError("a child_dof needs `dof`, `node` and `value`")
        lc = value.attrs.get("lc")
        children.append((index(child.get("node")), str(child.get("dof")), float(value.value), int(lc) if lc else None))
    offset = record.child("offset")
    lc = offset.attrs.get("lc") if offset is not None else None
    return {
        "parent": (index(record.get("node")), str(record.get("dof"))),
        "offset": float(record.get("offset", 0.0)),
        "offset_lc": int(lc) if lc else None,
        "children": children,
    }


def records(model) -> list:
    """The linear constraint records of the top-level Boundary section."""
    return [r for r in model.boundary if r.tag == "bc" and r.type == TYPE]


def inspect_condition(record, model, in_step: bool = False):
    """Coverage of one record: (supported, note)."""
    if in_step:
        return False, "declared in a step: activation by step is not built for the elimination"
    from .rigid_parts import rigid_unknowns  # here: rigid_parts reads the model, as this module does

    if rigid_unknowns(model):
        return False, (
            "the model also has a rigid body with unknowns, whose nodes are dependent entries too: a system has "
            "one table of dependent entries, and the two are not merged"
        )
    unknown = [c.tag for c in record.children if c.tag not in _SETTINGS]
    if unknown:
        return False, f"setting(s) not read: {', '.join(unknown)}"
    try:
        mine = read(record, model)
        every = [read(r, model) for r in records(model)]
    except (KeyError, ValueError) as err:
        return False, str(err)
    dofs = [mine["parent"][1]] + [dof for _, dof, _, _ in mine["children"]]
    other = sorted({d for d in dofs if d not in DOFS})
    if other:
        return False, f"degree(s) of freedom {', '.join(other)}: only {', '.join(DOFS)} are read"
    if not mine["children"]:
        return False, "no child_dof"
    parent = mine["parent"]
    if sum(1 for c in every if c["parent"] == parent) > 1:
        return False, "two linear constraints have the same parent"
    if any(child[:2] == parent for child in mine["children"]):
        return False, "the parent is among its own children (an error in FEBio)"
    parents = {c["parent"] for c in every}
    if any(child[:2] in parents for child in mine["children"]):
        return False, "a child is the parent of another linear constraint (an error in FEBio)"
    # The table of dependent entries rules by entry: a master entry may not
    # be a dependent entry, in any component.
    key = lambda node, dof: (node, DOFS[dof][0]) if dof in DOFS else (node, dof)
    parent_entries = {key(*c["parent"]) for c in every}
    if any(key(node, dof) in parent_entries for node, dof, _, _ in mine["children"]):
        return False, (
            "a child is at a node that is the parent of a linear constraint in another component: FEBio accepts "
            "it, the table of dependent entries does not (assembly/reduction.py)"
        )
    for other_record in model.boundary:
        if other_record is record or other_record.type == TYPE or "node_set" not in other_record.attrs:
            continue
        try:
            nodes = model.mesh.node_set_indices(other_record.attrs["node_set"])
        except KeyError:
            continue
        if parent[0] in nodes and (other_record.get(parent[1] + "_dof", 0) or other_record.get("dof") == parent[1]):
            return False, f"the parent is also named by the condition {other_record.name!r}"
    curve = any(lc is not None for _, _, _, lc in mine["children"])
    offset = ""
    if mine["offset_lc"] is not None:
        offset = f", with an offset of {mine['offset']:g} on load curve {mine['offset_lc']}"
    elif mine["offset"] != 0.0:
        offset = f", with an offset of {mine['offset']:g}"
    return True, (
        f"by elimination: {parent[1]} of node {int(model.mesh.node_ids[parent[0]])} follows "
        f"{len(mine['children'])} degree(s) of freedom"
        + (", with a coefficient on a load curve" if curve else "")
        + offset
    )


class LinearConstraints(Term):
    """Every linear constraint boundary condition of a model, as the owner
    of the system's table of dependent entries.

    Args:
        model: The Model.
        fields: The field table. The parent components are marked DEPENDENT
            in every step.
        device: The Warp device.

    After the System is made: `system.set_reduction(term.reduction)`.
    """

    name = "linear constraints"
    internal = False
    block_count = 0
    element_type = "constraint"
    adjoint_ready = False

    def __init__(self, model, fields, device):
        self.model = model
        self.device = device
        constraints = [read(r, model) for r in records(model)]
        entry_of = lambda node, dof: (int(fields.entries_of(DOFS[dof][0])[node]), DOFS[dof][1])
        dependent, own, link_of = [], [], {}
        # One row per coefficient: (link, parent component, child component, value, load curve).
        self._coefficients = []
        # One row per offset: (position of the dependent entry, component, value, load curve).
        self._offsets = []
        for c in constraints:
            parent_entry, parent_comp = entry_of(*c["parent"])
            if parent_entry < 0:
                raise ValueError(f"a linear constraint names {c['parent'][1]} of a node that has no such variable")
            if parent_entry not in dependent:
                dependent.append(parent_entry)
                own.append([1.0, 1.0, 1.0])
            position = dependent.index(parent_entry)
            own[position][parent_comp] = 0.0
            if c["offset"] != 0.0 or c["offset_lc"] is not None:
                self._offsets.append((position, parent_comp, c["offset"], c["offset_lc"]))
            for node, dof, value, lc in c["children"]:
                child_entry, child_comp = entry_of(node, dof)
                if child_entry < 0:
                    raise ValueError(f"a linear constraint names {dof} of a node that has no such variable")
                link = link_of.setdefault((position, child_entry), len(link_of))
                self._coefficients.append((link, parent_comp, child_comp, value, lc))
        self.count = len(constraints)
        links = sorted(link_of, key=link_of.get)
        self.reduction = Reduction(
            fields.count,
            dependent,
            np.array(own).reshape(len(dependent), 3),
            [position for position, _ in links],
            [child_entry for _, child_entry in links],
            device,
        )
        # FELinearConstraint::Activate: the parent gets no equation.
        dependent = np.asarray(dependent, dtype=np.int64)
        follows = np.array(own).reshape(len(dependent), 3) == 0.0
        for step in fields.steps:
            if (step.bc[dependent][follows] != FREE).any():
                raise ValueError("the parent of a linear constraint is fixed or prescribed by another condition")
            step.bc[dependent] = np.where(follows, DEPENDENT, step.bc[dependent])
        self._time_dependent = any(lc is not None for *_, lc in self._coefficients)
        self._written_for = None
        self._write(0.0)
        self._time = 0.0
        self.offset = wp.zeros(len(dependent), dtype=vec3d, device=device) if self._offsets else None

    def _offset_values(self, time: float) -> np.ndarray:
        """The offsets at `time`, one row per dependent entry, zero on the
        components it keeps."""
        values = np.zeros((self.reduction.count, 3))
        for position, comp, value, lc in self._offsets:
            values[position, comp] += value * (1.0 if lc is None else float(self.model.load_controller(lc).value(time)))
        return values

    def _write(self, time: float) -> None:
        """The matrices of the links with the coefficients at `time`: T has
        a_k at (parent component, child component), and the residual is
        carried by its transpose."""
        if self._written_for is not None and (not self._time_dependent or self._written_for == time):
            return
        T = np.zeros((self.reduction.links, 3, 3))
        for link, parent_comp, child_comp, value, lc in self._coefficients:
            factor = 1.0 if lc is None else float(self.model.load_controller(lc).value(time))
            T[link, parent_comp, child_comp] += value * factor
        self.reduction.set_matrices(T)
        self._written_for = time

    # -- Term ----------------------------------------------------------------

    def update(self, state: State) -> int:
        # A coefficient on a load curve is that of the time being solved, in
        # the first residual of a time step too (the manager reads the
        # current value wherever it assembles).
        self._write(state.time)
        if self.offset is not None and self._time != state.time:
            self.offset.assign(self._offset_values(state.time))
        self._time = state.time
        return OK

    def first_lift(self, u, time: float):
        """FELinearConstraintManager::PrepStep and AssembleStiffness: for a
        constraint whose offset is not zero at `time`, the increment its
        parent has to make from `u`, the state the time step starts from,
        m_up = offset + sum a_k u_k - u_p, as a lift of the table (one row per
        dependent entry); FEBio moves K m_up to the first right-hand side.
        None if no offset is nonzero at `time`, as FEBio skips it then."""
        if not self._offsets:
            return None
        self._write(time)
        offsets = self._offset_values(time)
        if not offsets.any():
            return None
        x = wp.clone(u)
        self.reduction.spread(x)  # sum a_k u_k at the parents, other components kept
        dependent = self.reduction.dependent.numpy()
        lift = (x.numpy()[dependent] - u.numpy()[dependent]) + offsets
        # Only the components of the constraints with a nonzero offset.
        nonzero = np.zeros_like(offsets, dtype=bool)
        for position, comp, _value, _lc in self._offsets:
            nonzero[position, comp] |= offsets[position, comp] != 0.0
        return wp.array(np.where(nonzero, lift, 0.0), dtype=vec3d, device=self.device)

    def residual(self, state: State, history: Any, out) -> None:
        """Nothing: the constraint is in the table, not a force."""

    def incremental_update(self, du, s, final, first, free, u_start, u) -> None:
        """FELinearConstraintManager::Update, after every update of the
        solution: each parent takes the value its children give it. The
        table's `spread` is that sum, with the other components of the
        parent's entry kept."""
        self.reduction.spread(u, self.offset)

    # -- beyond Term ---------------------------------------------------------

    def carry_reaction(self, internal: wp.array) -> None:
        """The internal force as FEBio's nodal reaction sees it (log data
        Rx, Ry, Rz; analysis/steps.py, `collect`). FEBio assembles element
        forces through FEResidualVector::Assemble, which hands them to
        FELinearConstraintManager::AssembleResidual: what lands on a parent
        is added to its children with the coefficients, and nothing stays on
        the parent, which has no equation (FELinearConstraint::Activate fixes
        it). FESolidSolver2::Residual then takes the reaction as minus that
        vector (m_Fr), so a parent reports zero in the components it follows
        and a child reports its share of the parent's force (read at
        e4df3f8). `internal` holds minus the internal force by entry; the
        same carry and the parents' constrained components set to zero."""
        self.reduction.carry_residual(internal)
        self.reduction.keep_own(internal)

    def violation(self, state: State) -> float:
        """The largest |u_parent - sum a_k u_child| at `state`: zero to round-off."""
        u = state.u.numpy()
        T = self.reduction.T.numpy()
        dependent = self.reduction.dependent.numpy()
        own = self.reduction.own.numpy()
        value = np.zeros((len(dependent), 3))
        position = {int(e): k for k, e in enumerate(dependent)}
        for link, (i, m) in enumerate(zip(self.reduction.link_dependent.numpy(), self.reduction.link_master.numpy())):
            value[position[int(i)]] += T[link] @ u[int(m)]
        if self._offsets:
            value += self._offset_values(state.time)
        return float(abs((u[dependent] - value) * (1.0 - own)).max())
