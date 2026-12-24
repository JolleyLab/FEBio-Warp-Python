# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Initial conditions: the `Initial` section, `velocity` and `shell velocity`.

FEBio counterpart
    FEInitialVelocity ("velocity") and FEInitialShellVelocity ("shell
    velocity"), both FENodalIC (FEBioMech/FEInitialVelocity.cpp,
    FECore/FEInitialCondition.cpp). When the model is activated, before the
    solver initializes, FENodalIC::Activate writes `value` into the velocity
    degrees of freedom (vx, vy, vz; for a shell velocity svx, svy, svz) of
    every node of the node set. The first time step's PrepStep reads them as
    the velocity it starts from (FESolidSolver2::PrepStep, m_vp), and they
    are what the output shows at time zero.
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEInitialVelocity.cpp

Same as FEBio
    The value is written to the velocity of the State at time zero, at the
    entries of the variable `displacement` (velocity) or `shell
    displacement` (shell velocity) of each node of the set; the conditions
    are applied in file order, so a later one wins on a shared node. The
    initial accelerations of a dynamic step at time zero are solved as
    before, from the loads alone: the velocity does not enter them (FEBio's
    material points have no velocity before their first update, so a mass
    damping load adds nothing to InitAccelerations either; compared with
    FEBio on a damped case). A node that a fixed condition holds takes the
    velocity too, and its velocity then evolves under the time integration
    as FEBio's does (compared on the column with the condition on every
    node, a run not stored as a reference).

Here, not in FEBio
    Nothing. A node of the set without the variable (a shell velocity on a
    solid node) is skipped; FEBio writes a degree of freedom that no
    equation uses.

Gradient
    None with respect to the initial velocity: it is data of the State at
    time zero, which the reverse sweep over the steps takes as given. The
    gradients with respect to the parameters of a run that starts with it
    are those of any dynamic run (tests/test_initial_conditions.py).

Refused
    `prestrain` (FEInitialPreStrain): when activated it makes the
    deformation gradient of every point of a prestrain part its prestrain
    (or multiplies the correction by it, `init` 0) and, with `reset` 1, the
    current positions the reference configuration of the whole mesh. That
    change of reference during a run is not built. At the top level, where
    F is the identity, it would set the prestrain of every such point to
    the identity, discarding the input's.
    A value that is not three numbers (a map or a math expression); an
    initial condition in a model whose first step is static (no velocity is
    kept in a static step here, and FEBio carries it through with its
    predictor); on a node of a rigid body; an `Initial` section inside a
    step (reported by the coverage report with the step); the other FEBio
    initial conditions (FEInitialDOF and those of other modules).
"""

from __future__ import annotations

import numpy as np

from ..constraints.rigid_parts import rigid_materials
from ..coverage import IMPLEMENTED, NOT_SUPPORTED

#: FEBio type -> the variable whose velocity it sets.
VARIABLES = {"velocity": "displacement", "shell velocity": "shell displacement"}
PRESTRAIN = "prestrain"


def records(model) -> list:
    """The <ic> records of the top-level Initial section(s), in file order."""
    return [c for s in model.other_sections if s.tag == "Initial" for c in s.children]


def inspect_condition(record, model):
    """Coverage of one initial condition: (status, note)."""
    if record.type == PRESTRAIN:
        return NOT_SUPPORTED, (
            "FEInitialPreStrain takes the deformation gradient of every point as its prestrain and, with reset, "
            "makes the current positions the reference of the mesh; that change of reference is not built"
        )
    if record.type not in VARIABLES:
        return NOT_SUPPORTED, ""
    other = [c.tag for c in record.children if c.tag != "value"]
    if other:
        return NOT_SUPPORTED, f"setting(s) not read: {', '.join(other)}"
    value = record.child("value")
    if value is not None and (value.attrs.get("type") not in (None, "vector") or np.size(value.value) != 3):
        return NOT_SUPPORTED, "a value that is not a vector of three numbers (a map or a math expression)"
    first = model.steps[0].control.get("analysis", "STATIC") if model.steps else "STATIC"
    if str(first).upper() != "DYNAMIC":
        # FEBio keeps the velocity through a static step and its predictor
        # moves it (docs/design/steps.md, section 13); here a static first
        # step starts without a velocity.
        return NOT_SUPPORTED, "the first step is not dynamic: a velocity through a static first step is not built"
    try:
        nodes = model.mesh.node_set_indices(record.attrs.get("node_set", ""))
    except (KeyError, ValueError) as err:
        return NOT_SUPPORTED, f"node set {record.attrs.get('node_set')!r} not resolved ({err})"
    rigid = set(rigid_materials(model))
    if rigid:
        on_rigid = set()
        for block in model.mesh.blocks:
            domain = next((d for d in model.domains if d.name == block.name), None)
            if domain is not None and domain.material in rigid:
                on_rigid.update(np.unique(block.connectivity).tolist())
        if on_rigid & set(np.asarray(nodes).tolist()):
            return NOT_SUPPORTED, "nodes of a rigid body"
    return IMPLEMENTED, f"{len(nodes)} nodes"


def apply(system, state) -> None:
    """Write the initial velocities into `state.v` (FENodalIC::Activate)."""
    conditions = [r for r in records(system.model) if r.type in VARIABLES]
    if not conditions:
        return
    if state.v is None:
        raise ValueError("an initial velocity needs a dynamic run (State.v)")
    v = state.v.numpy()
    for record in conditions:
        nodes = system.model.mesh.node_set_indices(record.attrs["node_set"])
        entries = system.fields.entries_of(VARIABLES[record.type], nodes)
        entries = entries[entries >= 0]
        v[entries] = np.asarray(record.get("value", np.zeros(3)), dtype=np.float64)
    state.v.assign(v)
