# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The undeformed positions of the nodes as one parameter of a system.

Design note: docs/design/sensitivity.md, section 9.

FEBio counterpart: none. FEBio has no derivative of a solution.

What it is
    A term reads the undeformed nodes in many ways: the length and the frame
    of a beam, the shape functions of a solid, the weights of a contact. Each
    keeps its own copy, made when the system is built. `NodePositions` is one
    array with a row per node, and a term that follows it computes what it
    has from the nodes again at every update, with kernels, so that a tape
    passes a gradient to the node. A node shared by two parts is one row.

    It is asked for (`System.follow_node_positions`) and changes nothing
    otherwise. The parameter is `node_position`; its rows are the nodes of
    the terms that follow it, `NodePositions.nodes` their mesh indices.

What is refused
    A term that reads the nodes and does not follow the array would leave its
    part out of the gradient without a word. So a term says what it does
    (`Term.node_positions`): "follows", or "not read". One that says nothing
    is refused, wherever its nodes are. The boundary conditions are allowed
    by type for the same reason: the value of a `normal displacement` or a
    `prescribed deformation` is computed from the nodes when the field table
    is built. A value given per node is the input's, and held.

For gradients only
    The mesh, the output and whatever else a run reads keep the nodes of the
    input. A run at other positions is a run of an input with those nodes, so
    `run` and `equilibrate` refuse an array that was changed.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from ..model.activity import build_activity

#: The key of the array in `System.parameters`.
KEY = "node_position"
#: Boundary conditions whose values do not come from the node positions.
CONDITIONS = (
    "zero displacement",
    "zero rotation",
    "prescribed displacement",
    "prescribed rotation",
)
NOT_BUILT = "gradients with respect to the undeformed node positions are not built"


def _refuse_unless_followed(system) -> None:
    """Raise for anything in the system that may read the nodes and does not
    follow the array."""
    if any(ti is not None for ti in system.step_time_integration or [system.time_integration]):
        raise NotImplementedError(f"{NOT_BUILT} for a run with a dynamic step")
    if system.all_damping_loads or system.reduction is not None:
        raise NotImplementedError(f"{NOT_BUILT} with mass damping, a rigid body with unknowns or a linear constraint")
    fields = system.fields
    if fields.rigid or fields.tied or fields.bodies:
        raise NotImplementedError(f"{NOT_BUILT} with a rigid body")
    for term in system.all_terms:
        if term.node_positions is None:
            raise NotImplementedError(
                f"{term.name!r}: {NOT_BUILT} for a model with this term ({type(term).__name__}): it may read them, and "
                "its part would be left out of the gradient"
            )
        why = term.node_positions_refusal()
        if why:
            raise NotImplementedError(f"{term.name!r}: {NOT_BUILT} for {why}")
    for activity in build_activity(system.model).records:
        record = activity.record
        if activity.family == "boundary" and record.type not in CONDITIONS:
            raise NotImplementedError(f"{record.name or record.type!r}: {NOT_BUILT} with a {record.type!r} condition")
        if activity.family not in ("boundary", "load"):
            raise NotImplementedError(f"{record.name or record.type!r}: {NOT_BUILT} with a {activity.family}")


class NodePositions:
    """The array and the terms that follow it.

    Args:
        system: A system from `build_system`.
    """

    def __init__(self, system):
        _refuse_unless_followed(system)
        self.system = system
        self.terms = [term for term in system.all_terms if term.node_positions == "follows"]
        if not self.terms:
            raise ValueError("no part of this model follows the node positions (the `invariant-beam` does)")
        node_of = np.full(system.n, -1, dtype=np.int64)
        entries = system.fields.entries_of("displacement")
        node_of[entries[entries >= 0]] = np.flatnonzero(entries >= 0)
        connectivity = [node_of[term.node_entries()] for term in self.terms]
        #: (m,) mesh indices of the nodes, in the order of the rows.
        self.nodes = np.unique(np.concatenate([c.reshape(-1) for c in connectivity]))
        X = np.asarray(system.model.mesh.nodes, dtype=np.float64)[self.nodes]
        #: (m, 3) the positions of the input.
        self.built = X
        #: (m,) the length of the shortest element at each node, the scale of
        #: a difference step: a coordinate has none of its own.
        self.length = np.full(len(X), np.inf)
        self.array = wp.array(X, dtype=wp.vec3d, device=system.device, requires_grad=True)
        for term, conn in zip(self.terms, connectivity, strict=True):
            rows = np.searchsorted(self.nodes, conn)
            size = np.linalg.norm(X[rows[:, 1]] - X[rows[:, 0]], axis=1)
            for k in range(rows.shape[1]):
                np.minimum.at(self.length, rows[:, k], size)
            term.follow_node_positions(self.array, rows)

    def moved(self) -> bool:
        return not np.array_equal(self.array.numpy(), self.built)

    def direct(self, dJ_dX) -> np.ndarray:
        """`dJ_dX` with the shape of the array, from that or from 0. No other
        value is spread over the nodes."""
        value = np.asarray(dJ_dX, dtype=np.float64)
        if value.ndim == 0 and value == 0.0:
            return np.zeros_like(self.built)
        if value.shape != self.built.shape:
            raise ValueError(f"dJ_dX has shape {value.shape}: it is 0 or an array of shape {self.built.shape}")
        return value

    def step(self, direction, rel_step: float) -> float:
        """The step h of a difference along `direction`, X + h dX: no node
        moves by more than `rel_step` times its shortest element."""
        size = np.abs(np.asarray(direction, dtype=np.float64)).max(axis=1)
        some = size > 0.0
        return rel_step * float((self.length[some] / size[some]).min())

    def check(self) -> None:
        """Before a gradient: the array is that of the input, and the system
        still has nothing that does not follow it."""
        if self.moved():
            raise ValueError(f"{KEY} was changed: build the system from an input with those nodes")
        _refuse_unless_followed(self.system)


def refuse_moved(system, what: str) -> None:
    """Refuse a solve where the array is not that of the input."""
    positions = system.node_positions
    if positions is not None and positions.moved():
        raise ValueError(
            f"{what}: {KEY} was changed. The array is for gradients; the mesh and the output keep the nodes of the "
            "input. Build the system from an input with those nodes"
        )


def refuse_followed(system, what: str) -> None:
    """Refuse a gradient function that does not handle the parameter."""
    if system.node_positions is not None:
        raise NotImplementedError(
            f"{what}: {NOT_BUILT} here. Use sensitivity.adjoint.parameter_gradient or "
            "sensitivity.forward.parameter_sensitivity, or a system without follow_node_positions"
        )
