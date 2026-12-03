# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Derivatives of the residual from few evaluations, by grouping what does
not overlap.

TEMPLATE (reach and coloring, December 2026). Structure for discussion, not
final. Design note: docs/design/sensitivity.md, section 12.

FEBio counterpart: none. FEBio has a diagnostic that compares an element
stiffness with a difference of its internal force (the tangent diagnostic of
FEBioTest, by our reading), element by element.

The idea
    A residual is a sum of local pieces: perturbing one unknown, or one
    parameter of one element, changes it at a few entries only. Two
    perturbations that change no entry in common can be made in one
    evaluation, and the change at the entries of each is its own column.
    This is the coloring of a sparse Jacobian (Curtis, Powell and Reid, "On
    the estimation of sparse Jacobian matrices", J. Inst. Math. Appl. 13,
    1974). What it needs is the reach of each perturbation: the entries it
    can change.

    For a parameter the term states its reach (`Term.parameter_entries`),
    and the forward sensitivities group directions with it
    (sensitivity/forward.py, `share`). For an unknown the reach is known
    without any statement: it is the column of the assembled tangent's
    pattern. So the derivative of the residual with respect to every
    unknown, -dR/du on the pattern of K, takes a number of evaluations that
    depends on how many entries an entry couples to and not on the size of
    the model: `tangent_by_differences`, and `check_tangent`, which compares
    it with the tangent the terms assemble.

What the check shows
    That K (with exact=True) is the derivative of the residual, block by
    block, on a mesh of any size (decision S2 of the note asks this of every
    term). A coupling the terms did not put into the pattern is not
    silently missed: its part of the difference lands in a block of the
    same group, where it shows as a difference.

Held fixed
    Nothing is held by this code: the residual is evaluated as `update`
    gives it at each perturbed state. A term that makes choices in `update`
    (contact pairs) is differenced at fixed choices only as far as a step
    of size h does not change them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp

from ..analysis.dynamics import _kinematics, interpolate
from .system import State, System

vec3d = wp.vec3d


def disjoint_groups(reaches, n: int) -> list:
    """Put items into groups whose members reach no entry in common.

    A greedy pass in the order given: an item joins the first group in
    which nothing reaches any of its entries, or starts a new one. It is
    not the smallest number of groups; for the patterns of a mesh it is
    within a small factor of it.

    Args:
        reaches: For each item, an integer array of the entries it reaches,
            or None for an item that is left out (its reach is not known,
            or it reaches nothing).
        n: The number of entries.

    Returns:
        A list of groups, each a list of item indices. Items with an empty
        reach or None are in no group.
    """
    groups, used = [], []
    for j, reach in enumerate(reaches):
        if reach is None or len(reach) == 0:
            continue
        # The first group none of whose items reaches these entries.
        place = next((g for g, taken in enumerate(used) if not taken[reach].any()), len(groups))
        if place == len(groups):
            groups.append([])
            used.append(np.zeros(n, dtype=bool))
        used[place][reach] = True
        groups[place].append(j)
    return groups


def _pattern(A):
    """Host (rows, cols, values) of the blocks of a BSR matrix."""
    n = A.nrow
    nnz = A.nnz_sync()
    offsets = A.offsets.numpy()[: n + 1]
    cols = A.columns.numpy()[:nnz].astype(np.int64)
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(offsets))
    return rows, cols, A.values.numpy()[:nnz].copy()


@dataclass
class TangentCheck:
    """What `check_tangent` found.

    `difference` and `scale` are the largest absolute difference between an
    assembled entry and its difference quotient, and the largest assembled
    entry, over the free components; `block` is the (row entry, column
    entry) of the block with that difference. `groups` is the number of
    groups of entries, `evaluations` the residual evaluations taken (six
    per group; with the tape, the reverse passes, three per group), and
    `one_at_a_time` what a difference per unknown would have taken.
    """

    difference: float
    scale: float
    block: tuple
    groups: int
    evaluations: int
    one_at_a_time: int

    @property
    def relative(self) -> float:
        return self.difference / max(self.scale, 1e-300)


def _is_dynamic(system: System, state: State) -> bool:
    """Whether `state` is of a dynamic step. A state of a static step that
    follows a dynamic one carries a velocity too (State.v_material), which
    no displacement changes, so it is checked as a static state."""
    return system.time_integration is not None and state.v is not None


def _residual_function(system: System, state: State, before: State | None):
    """u (host) -> R on the free components (host), at the time and step of
    `state`. For a state of a dynamic step, `before` is the state it was
    stepped from: velocity and acceleration follow u by FEBio's update."""
    n, device = system.n, system.device
    free = system.fields.free
    if _is_dynamic(system, state) and before is None:
        raise ValueError("a state of a dynamic step needs `before`, the state it was stepped from")
    zeros = lambda: wp.zeros(n, dtype=vec3d, device=device)

    def residual(u):
        trial = state.at(wp.array(u, dtype=vec3d, device=device))
        if _is_dynamic(system, state):
            ti = system.time_integration
            trial.v, trial.a, trial.a_mass = zeros(), zeros(), zeros()
            v_before = before.v if before.v is not None else zeros()
            a_before = before.a if before.a is not None else zeros()
            wp.launch(
                _kinematics,
                dim=n,
                inputs=[trial.u, before.u, v_before, a_before, state.dt, ti.beta, ti.gamma, ti.alpha_m],
                outputs=[trial.v, trial.a, trial.a_mass],
                device=device,
            )
            interpolate(system, trial, before)  # alpha_f below 1
        system.update(trial)
        return system.residual(trial).numpy() * free

    return residual


def tangent_by_differences(system: System, state: State, before: State | None = None, h: float = 1e-6, pattern=None):
    """-dR/du on the pattern of the tangent, by central differences of the
    residual with the entries grouped.

    Entries whose columns of the pattern share no row are moved together,
    one component at a time, so the count of evaluations is six per group
    whatever the size of the model.

    Args:
        system: The system, set to the analysis step of `state`.
        state: The State to differentiate at.
        before: For a state of a dynamic step, the state it was stepped
            from.
        h: The step, a displacement in the units of the model.
        pattern: (rows, cols) of the blocks to fill, host arrays; None for
            the pattern of `system.constrained_matrix()` after a tangent at
            `state`, the contact blocks of that state included.

    Returns:
        (rows, cols, blocks, groups): the blocks (count, 3, 3) on the free
        components, zero elsewhere, and the number of groups.
    """
    n = system.n
    free = system.fields.free
    if pattern is None:
        system.update(state)
        system.tangent(state, exact=True)
        rows, cols, _ = _pattern(system.constrained_matrix())
    else:
        rows, cols = (np.asarray(x, dtype=np.int64) for x in pattern)
    residual = _residual_function(system, state, before)
    active = free.any(axis=1)
    # The reach of an entry: the rows of its column of the pattern that
    # have a free component. An entry with no free component is not moved.
    order = np.argsort(cols, kind="stable")
    starts = np.searchsorted(cols[order], np.arange(n + 1))
    reaches = []
    for j in range(n):
        reach = rows[order[starts[j] : starts[j + 1]]]
        reaches.append(reach[active[reach]] if active[j] else None)
    groups = disjoint_groups(reaches, n)
    group_of = np.full(n, -1)
    for g, members in enumerate(groups):
        group_of[members] = g
    u = state.u.numpy()
    blocks = np.zeros((len(rows), 3, 3))
    for g, members in enumerate(groups):
        mine = np.flatnonzero(group_of[cols] == g)  # the blocks of this group's columns
        for c in range(3):
            du = np.zeros((n, 3))
            du[members, c] = h * free[members, c]
            D = -(residual(u + du) - residual(u - du)) / (2.0 * h)
            # Each row of the group's blocks belongs to one member only.
            blocks[mine, :, c] = D[rows[mine]] * free[cols[mine], c][:, None]
    system.update(state)  # the terms back at the state
    return rows, cols, blocks, len(groups)


def tangent_by_tape(system: System, state: State, before: State | None = None, pattern=None):
    """-dR/du on the pattern of the tangent, by reverse passes of a
    `wp.Tape` over the residual with the rows grouped.

    One reverse pass seeded at a residual component gives that row of
    dR/du. Rows whose rows of the pattern share no column are seeded
    together, one component at a time, and each takes its own columns from
    the result: three reverse passes per group, whatever the size of the
    model, after one recorded evaluation of the residual. There is no step
    to choose, and what `update` decides (the contact pairs of the state)
    is held, since the pass differentiates the kernels at the state and
    evaluates nothing elsewhere. The kernels are the forward ones, as in
    the adjoint (sensitivity/adjoint.py); a term whose residual kernels are
    not differentiable by Warp gives a wrong row here, which
    `check_tangent` with differences would show.

    Args:
        system: The system, set to the analysis step of `state`.
        state: The State to differentiate at.
        before: For a state of a dynamic step, the state it was stepped
            from.
        pattern: As for `tangent_by_differences`.

    Returns:
        (rows, cols, blocks, groups), as `tangent_by_differences`.
    """
    n, device = system.n, system.device
    free = system.fields.free
    if _is_dynamic(system, state) and before is None:
        raise ValueError("a state of a dynamic step needs `before`, the state it was stepped from")
    if pattern is None:
        system.update(state)
        system.tangent(state, exact=True)
        rows, cols, _ = _pattern(system.constrained_matrix())
    else:
        rows, cols = (np.asarray(x, dtype=np.int64) for x in pattern)
    active = free.any(axis=1)
    # The reach of a row: the columns of its row of the pattern that have a
    # free component.
    order = np.argsort(rows, kind="stable")
    starts = np.searchsorted(rows[order], np.arange(n + 1))
    reaches = []
    for i in range(n):
        reach = cols[order[starts[i] : starts[i + 1]]]
        reaches.append(reach[active[reach]] if active[i] else None)
    groups = disjoint_groups(reaches, n)
    group_of = np.full(n, -1)
    for g, members in enumerate(groups):
        group_of[members] = g

    zeros = lambda: wp.zeros(n, dtype=vec3d, device=device, requires_grad=True)
    trial = state.at(wp.clone(state.u, requires_grad=True))
    tape = wp.Tape()
    with tape:
        if _is_dynamic(system, state):
            ti = system.time_integration
            trial.v, trial.a, trial.a_mass = zeros(), zeros(), zeros()
            wp.launch(
                _kinematics,
                dim=n,
                inputs=[
                    trial.u,
                    before.u,
                    before.v if before.v is not None else zeros(),
                    before.a if before.a is not None else zeros(),
                    state.dt,
                    ti.beta,
                    ti.gamma,
                    ti.alpha_m,
                ],
                outputs=[trial.v, trial.a, trial.a_mass],
                device=device,
            )
            interpolate(system, trial, before)  # alpha_f below 1
        system.update(trial)
        R = system.residual(trial, requires_grad=True)
    blocks = np.zeros((len(rows), 3, 3))
    for g, members in enumerate(groups):
        mine = np.flatnonzero(group_of[rows] == g)  # the blocks of this group's rows
        for c in range(3):
            seed = np.zeros((n, 3))
            seed[members, c] = free[members, c]
            tape.backward(grads={R: wp.array(seed, dtype=vec3d, device=device)})
            # Each column of the group's blocks belongs to one member only.
            blocks[mine, c, :] = -trial.u.grad.numpy()[cols[mine]] * free[cols[mine]]
            tape.zero()
    system.update(state)  # the terms back at the state
    return rows, cols, blocks, len(groups)


def check_tangent(
    system: System,
    state: State,
    before: State | None = None,
    exact: bool = True,
    h: float = 1e-6,
    method: str = "differences",
) -> TangentCheck:
    """Compare the tangent the terms assemble at `state` with the derivative
    of the residual, block by block.

    Args:
        system: The system, set to the analysis step of `state`.
        state: The State to check at; it need not be converged.
        before: For a state of a dynamic step, the state it was stepped
            from.
        exact: True for the exact tangent, which must be the derivative.
            False compares the tangent Newton uses, which need not be: for
            a look at how far it is.
        h: The step of the differences, a displacement in the units of the
            model.
        method: "differences" (`tangent_by_differences`) or "tape"
            (`tangent_by_tape`: no step, the choices of `update` held).

    Returns:
        A TangentCheck. With "tape", `evaluations` counts reverse passes,
        three per group.
    """
    if method not in ("differences", "tape"):
        raise ValueError('method must be "differences" or "tape"')
    free = system.fields.free
    if _is_dynamic(system, state) and before is not None:
        # The velocity and acceleration of the state as the run computed
        # them, for the tangent's own update.
        state = _with_kinematics(system, state, before)
    system.update(state)
    system.tangent(state, exact=exact)
    rows, cols, assembled = _pattern(system.constrained_matrix())
    if method == "tape":
        _, _, differenced, groups = tangent_by_tape(system, state, before, (rows, cols))
    else:
        _, _, differenced, groups = tangent_by_differences(system, state, before, h, (rows, cols))
    # The free components only: constrained rows and columns of the matrix
    # hold the identity, not a derivative.
    on = free[rows][:, :, None] * free[cols][:, None, :]
    gap = abs(assembled - differenced) * on
    worst = int(np.argmax(gap.reshape(len(rows), -1).max(axis=1))) if len(rows) else 0
    return TangentCheck(
        difference=float(gap.max()) if len(rows) else 0.0,
        scale=float((abs(assembled) * on).max()) if len(rows) else 0.0,
        block=(int(rows[worst]), int(cols[worst])) if len(rows) else (0, 0),
        groups=groups,
        evaluations=(3 if method == "tape" else 6) * groups,
        one_at_a_time=2 * int(free.sum()),
    )


def _with_kinematics(system: System, state: State, before: State) -> State:
    n, device = system.n, system.device
    zeros = lambda: wp.zeros(n, dtype=vec3d, device=device)
    ti = system.time_integration
    out = state.at(state.u, v=zeros(), a=zeros(), a_mass=zeros())
    wp.launch(
        _kinematics,
        dim=n,
        inputs=[
            out.u,
            before.u,
            before.v if before.v is not None else zeros(),
            before.a if before.a is not None else zeros(),
            state.dt,
            ti.beta,
            ti.gamma,
            ti.alpha_m,
        ],
        outputs=[out.v, out.a, out.a_mass],
        device=device,
    )
    interpolate(system, out, before)  # alpha_f below 1
    return out
