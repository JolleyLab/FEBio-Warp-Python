# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Forward (tangent) sensitivities: du/dp for a set of parameter directions,
at a converged state and through the steps of a dynamic run.

Design note: docs/design/sensitivity.md, section 11.

FEBio counterpart: none. FEBio's optimization module (FEBioOpt) builds the
Jacobian of its Levenberg-Marquardt fit by finite differences of whole runs,
by our reading of its source.

The idea
    The adjoint (adjoint.py, over_steps.py) gives the derivative of one
    scalar output with respect to every parameter. This is the other
    direction: the derivative of every displacement with respect to one
    parameter direction dp. For many outputs and few parameters it is the
    cheap one. At a converged static state, R(u, p) = 0 with K = -dR/du:

        K du = dR/dp dp                       one column per direction

    and all the columns share one factorization of K: a direct method does
    the k substitutions in one call (`Factors.back_solve_many`).

    Through a dynamic run, step n solves R_n(u_n; s_{n-1}, p) = 0 with
    s = (u, v, a) and FEBio's update of v and a (analysis/dynamics.py,
    `_kinematics`). Its linearization is carried forward, from the first
    step to the last:

        K_n du_n = dR_n/dp dp - M dam0_n - C M dv0_n
        dv_n, da_n = the update of the step applied to (du_n, ds_{n-1})

    where dv0_n, da0_n and dam0_n are what the update gives for du_n = 0
    (the part of ds_{n-1} that reaches the velocity and the acceleration of
    step n), and K_n is the exact tangent of the step with the mass and the
    damping in it. The update is linear, and the inertial and damping forces
    are linear in v and a, so those terms are exact. This mirrors
    over_steps.py, which carries the same linearization backward.

How dR/dp dp is formed
    By a central difference of the residual in the direction, at the
    converged state: (R(u, p + h dp) - R(u, p - h dp)) / 2h. It is a
    difference of one residual evaluation, with nothing solved again, and
    not a difference of runs. Warp 1.19 differentiates kernels in reverse
    mode only (by our reading), and one reverse pass gives lambda . dR/dp
    for one lambda, not dR/dp dp for one dp. The difference is exact to
    round-off where the residual is linear in the parameter (a pressure, a
    modulus, an area) and of second order in h otherwise; `stencil=4` uses
    four evaluations and is of fourth order (sensitivity.md F1).
    Directions whose terms state that they act on no free entry in common
    (`Term.parameter_entries`: the rest lengths of chords with no free node
    in common) are moved together and share the evaluations (`share`).

Held fixed
    As in the reverse sweep (decision S3): the step sizes, the contact
    pairs of each converged state, the side of a corner each element is on.
    The difference of the residual is taken at fixed displacements, so the
    pairs are those of the state. A direction that moves a parameter across
    a corner of a law within h is differenced across it: use a smooth law,
    or a smaller `rel_step`. For the rest lengths of trusses and springs
    and the anchors of trusses this is looked for at every state, and warned
    of (`_Directions.warn_at_corner`). Not for the `slack_length` of a
    tension-only spring, a constant of its material that places the corner.

Materials with history (docs/design/nitinol.md, stage 3)
    A part whose material has history at its integration points adds the
    history q_n = Q_n(u_n; q_{n-1}, p) to what a step carries forward, and
    its residual reads q_{n-1} (over_steps.py has the same in reverse):

        K_n du_n = dR_n/dp dp + dR_n/dq_{n-1} dq_{n-1} + (as above)
        dq_n     = dQ_n/du_n du_n + dQ_n/dq_{n-1} dq_{n-1} + dQ_n/dp dp

    Both right-hand sides are differences along the direction, as dR/dp dp
    is: the residual at p + eps dp and q_{n-1} + eps dq_{n-1} with the
    displacements fixed, and after the solve the update at those and
    u_n + eps du_n. A State is evaluated from the history it holds, so the
    moved history is given to a copy of the State and nothing of the run is
    touched. A static step no longer forgets the steps before it: dq passes
    through it. Per step and direction this is one more evaluation of the
    update for each point of the stencil, on the parts with history.

    Not across a switch of a law. The differences are two-sided, and the
    partial derivatives of a law with branches (a superelastic law at a
    point that sits on a transformation surface: every point of a part that
    is holding still on a plateau) differ on the two sides, though the
    derivative along the run does not. A difference across such a switch
    is the mean of two branches and the column would be wrong, so each
    difference is checked against the value at the state itself, and a
    kink is refused (`_require_smooth`). The reverse sweep replays one
    branch on a tape and is right there (docs/design/nitinol.md, 5.5).

    First version: dq is kept on the host, (directions, points, state size)
    per part, and with a part with history the directions are differenced
    one at a time and over the whole residual (`share` and `local` are not
    used: a moved history reaches every entry of its part).

Limits of this template
    Those of the reverse sweep: no density as a
    parameter, sticky contact refused. Refused here and followed there: a
    condition with `relative` that a later step puts on components that were
    free before. Refused by both: the same with `rigid`, and a three-field
    solid with `laugon` 1. Outputs are displacements; an output
    that reads parameters directly has its direct part in `output_jacobian`,
    which differences the output along the direction and its column.
"""

from __future__ import annotations

import dataclasses
import itertools
import time
import warnings

import numpy as np
import warp as wp

from ..analysis.dynamics import _kinematics
from ..assembly.coloring import disjoint_groups
from ..assembly.node_positions import KEY, refuse_followed
from ..assembly.system import State, System
from ..discretization.fields import FREE
from ..elements.discrete_domain import DiscreteDomain
from ..elements.truss_domain import TrussDomain
from ..solvers.linear.cudss import refuse_gradient_without_pivoting
from ..solvers.linear.warp_linear import CudssFactors, factor
from .adjoint import (
    VELOCITY_READ,
    at_step_of_state,
    hold_corrections,
    leaves_corrections,
    refuse_current_weights,
    step_of,
)
from .over_steps import _check_history_passes, check_beginning, check_order

vec3d = wp.vec3d

#: Right-hand sides per call of a direct solve, at most. A cuDSS solver is
#: set up for this many columns (fewer directions: for that many), and a
#: call with fewer is padded with zeros.
BATCH = 256

#: Seconds spent in the two parts of a sensitivity, for measurements: forming
#: the columns dR/dp dp, and the tangent with its factorization and
#: substitutions. On a CUDA device each includes a wait for the device.
#: `residual_evaluations` counts the evaluations of the residual (or of the
#: terms of a direction) that the columns took.
STATS = {"seconds_columns": 0.0, "seconds_solve": 0.0, "residual_evaluations": 0}


def reset_stats() -> None:
    STATS["seconds_columns"], STATS["seconds_solve"], STATS["residual_evaluations"] = 0.0, 0.0, 0


def _timed(system: System, key: str, start: float) -> None:
    if system.device.is_cuda:
        wp.synchronize_device(system.device)
    STATS[key] += time.perf_counter() - start


#: A parameter value below this fraction of the largest of its array is
#: taken as zero when the step of a difference is chosen. Arrays do mix
#: magnitudes (a modulus of 1e5 beside a smoothing strain of 1e-2), so the
#: fraction is small.
NEGLIGIBLE = 1e-9

#: A slope of the force of a truss or spring that differs by more than this
#: part between the two ends of a difference is a corner of its law.
CORNER = 1e-2

#: Weights of the difference (offset in units of h, weight): the derivative
#: is sum(weight * R(p + offset h dp)) / h.
STENCILS = {
    2: ((1.0, 0.5), (-1.0, -0.5)),
    4: ((1.0, 8.0 / 12.0), (-1.0, -8.0 / 12.0), (2.0, -1.0 / 12.0), (-2.0, 1.0 / 12.0)),
}


@wp.kernel
def _add_to_row(
    x: wp.array(dtype=vec3d),
    alpha: wp.float64,
    free: wp.array(dtype=vec3d),
    j: int,
    out: wp.array2d(dtype=vec3d),
):
    """out[j] += alpha x on the free components."""
    i = wp.tid()
    out[j, i] = out[j, i] + alpha * wp.cw_mul(x[i], free[i])


@wp.kernel
def _add_shared(
    x: wp.array(dtype=vec3d),
    weight: wp.float64,
    scale: wp.array(dtype=wp.float64),
    member: wp.array(dtype=wp.int32),
    entry: wp.array(dtype=wp.int32),
    free: wp.array(dtype=vec3d),
    out: wp.array2d(dtype=vec3d),
):
    """One evaluation shared by several directions: out[member[i],
    entry[i]] += weight scale[i] x[entry[i]] on the free components, over
    the (direction, entry) pairs of a group. Each pair occurs once."""
    i = wp.tid()
    e = entry[i]
    j = member[i]
    out[j, e] = out[j, e] + (weight * scale[i]) * wp.cw_mul(x[e], free[e])


@wp.kernel
def _mask_rows(x: wp.array2d(dtype=vec3d), free: wp.array(dtype=vec3d)):
    j, i = wp.tid()
    x[j, i] = wp.cw_mul(x[j, i], free[i])


@wp.kernel
def _kinematics_rows(
    du: wp.array2d(dtype=vec3d),
    du_n: wp.array2d(dtype=vec3d),
    dv_n: wp.array2d(dtype=vec3d),
    da_n: wp.array2d(dtype=vec3d),
    with_du: wp.float64,
    dt: wp.float64,
    beta: wp.float64,
    gamma: wp.float64,
    alpha_m: wp.float64,
    dv: wp.array2d(dtype=vec3d),
    da: wp.array2d(dtype=vec3d),
    da_mass: wp.array2d(dtype=vec3d),
):
    """FEBio's update of velocity and acceleration (analysis/dynamics.py,
    `_kinematics`; FESolidSolver2::UpdateKinematics) applied to tangents,
    one row per direction. The update is linear, so its tangent is itself.
    with_du = 0 leaves du out: what the state before passes on by itself."""
    j, i = wp.tid()
    one = wp.float64(1.0)
    at = (
        (with_du * du[j, i] - du_n[j, i]) / (beta * dt * dt)
        - dv_n[j, i] / (beta * dt)
        + (one - wp.float64(0.5) / beta) * da_n[j, i]
    )
    da[j, i] = at
    dv[j, i] = dv_n[j, i] + ((one - gamma) * da_n[j, i] + gamma * at) * dt
    da_mass[j, i] = alpha_m * at + (one - alpha_m) * da_n[j, i]


@wp.kernel
def _subtract_scalar_blocks_rows(
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    coefficient: wp.array(dtype=wp.float64),
    scale: wp.float64,
    x: wp.array2d(dtype=vec3d),
    free: wp.array(dtype=vec3d),
    y: wp.array2d(dtype=vec3d),
):
    """y[j] -= scale M x[j] on the free components, for blocks that are a
    number times the identity (the mass; the mass a damping load acts on).
    The rows of assembly/system.py, `_apply_scalar_blocks`, for every
    direction in one launch."""
    j, k = wp.tid()
    c = coefficient[k]
    if c != wp.float64(0.0):
        wp.atomic_sub(y, j, rows[k], wp.cw_mul((scale * c) * x[j, cols[k]], free[rows[k]]))


# ---------------------------------------------------------------------------
# directions


def unit_directions(system: System, parameters=None, entries=None):
    """One direction per scalar of the parameter arrays named.

    Args:
        system: A system from `build_system`.
        parameters: Keys of `system.parameters()`, or None for all of them
            but the parameters of prescribed conditions (the `scale` of a
            `normal displacement`), which the forward sensitivities do not
            take: they act through the prescribed displacements and not
            through the residual. The adjoint has them.
        entries: How many scalars of each array to take (the first ones), or
            None for all.

    Returns:
        (directions, labels): a list of dicts {key: array of the parameter's
        shape, one at one scalar}, and a list of (key, index) in the same
        order.
    """
    known = system.parameters()
    if parameters is not None:
        unknown = [key for key in parameters if key not in known]
        if unknown:
            raise KeyError(f"not parameters of this system: {unknown}; it has {sorted(known)}")
    directions, labels = [], []
    for key, array in known.items():
        if parameters is not None and key not in parameters:
            continue
        if parameters is None and key in system.fields.parameters:
            continue
        shape = array.numpy().shape  # with the components of a vector type
        for index in list(np.ndindex(shape))[:entries]:
            one = np.zeros(shape)
            one[index] = 1.0
            directions.append({key: one})
            labels.append((key, index))
    return directions, labels


class _Directions:
    """The directions of one call, with what the difference of the residual
    needs: the base values of the arrays they move, a step per direction and
    the terms each one acts on."""

    def __init__(
        self, system: System, directions, rel_step: float, stencil: int, local: bool, steps=None, share: bool = True
    ):
        if stencil not in STENCILS:
            raise ValueError(f"stencil must be one of {sorted(STENCILS)}")
        self.system, self.stencil, self.local = system, STENCILS[stencil], local
        params = system.parameters()
        self.directions = [directions] if isinstance(directions, dict) else list(directions)
        if not self.directions:
            raise ValueError("no parameter direction was given")
        self.arrays, self.base, self.steps = {}, {}, []
        for d in self.directions:
            unknown = [key for key in d if key not in params]
            if unknown:
                raise KeyError(f"not parameters of this system: {unknown}; it has {sorted(params)}")
            scale, size, bound = 0.0, 0.0, np.inf
            for key, given in d.items():
                if key in system.fields.parameters and np.any(np.asarray(given) != 0.0):
                    # It moves the prescribed components, which the
                    # difference of the residual at fixed displacements
                    # does not see.
                    raise NotImplementedError(
                        f"{key!r} is a parameter of a prescribed condition: the forward sensitivities do not "
                        "take it; use the adjoint (parameter_gradient, run_gradient)"
                    )
                if key not in self.base:
                    self.arrays[key] = params[key]
                    self.base[key] = params[key].numpy().copy()
                dp = np.asarray(given, dtype=np.float64)
                if dp.shape != self.base[key].shape:
                    raise ValueError(f"direction for {key!r} has shape {dp.shape}, the array {self.base[key].shape}")
                moved = dp != 0.0
                if key == KEY and moved.any():
                    # A coordinate has no scale of its own: the step is
                    # bounded by the length of the elements (below).
                    if local:
                        raise NotImplementedError(f"{KEY!r}: no one term holds it, so `local` would leave it out")
                    bound = system.node_positions.step(dp, rel_step)
                elif moved.any():
                    # The step is relative to the values the direction
                    # moves. A value that is zero, or nothing beside the
                    # largest of its array (a coordinate that happens to be
                    # at the origin), is moved on the scale of the array.
                    whole = abs(self.base[key]).max()
                    here = abs(self.base[key][moved]).max()
                    scale = max(scale, here if here > NEGLIGIBLE * whole else whole)
                    size = max(size, abs(dp).max())
            if size == 0.0 and bound == np.inf:
                raise ValueError("a parameter direction is zero")
            step = rel_step * (scale if scale > 0.0 else 1.0) / size if size > 0.0 else np.inf
            self.steps.append(min(step, bound))
        if steps is not None:
            # Given by the caller: h of each direction, in units of it.
            if len(steps) != len(self.directions):
                raise ValueError(f"{len(steps)} steps were given for {len(self.directions)} directions")
            self.steps = [float(h) for h in steps]
        # Which term holds each array (by the names of System.parameters),
        # which terms' mass follows their parameters, and the damping loads.
        self.owner, own_key = {}, {}
        term_keys = system.restart_keys()
        for term in system.all_terms:
            qualified = getattr(term, "qualified_parameters", False)
            for key in term.parameters():
                name = key if qualified else f"{term_keys[id(term)]}.{key}"
                self.owner[name], own_key[name] = term, key
        # For sharing: the entries each direction acts on, where its term
        # states them (Term.parameter_entries). A direction over one array
        # with one row per element reaches the entries of the rows it moves.
        self.share = share
        self.reach = [None] * len(self.directions)
        self._groups = {}
        if share:
            entries = {}
            for j, d in enumerate(self.directions):
                if len(d) != 1:
                    continue
                ((key, dp),) = d.items()
                if key not in self.owner:
                    continue
                if key not in entries:
                    entries[key] = self.owner[key].parameter_entries(own_key[key])
                if entries[key] is None or len(entries[key]) != self.base[key].shape[0]:
                    continue
                dp = np.asarray(dp, dtype=np.float64)
                moved = np.flatnonzero(dp.reshape(dp.shape[0], -1).any(axis=1))
                self.reach[j] = np.unique(np.asarray(entries[key])[moved])
        self.mass_writers = {id(term) for term, _ in getattr(system, "_mass_writers", [])}
        self.corner_warned = False

    def __len__(self) -> int:
        return len(self.directions)

    def _set(self, j: int, offset: float) -> None:
        for key, dp in self.directions[j].items():
            self.arrays[key].assign(self.base[key] + offset * self.steps[j] * np.asarray(dp, dtype=np.float64))

    def _restore(self, j: int) -> None:
        for key in self.directions[j]:
            self.arrays[key].assign(self.base[key])

    def _length_changes(self, term) -> tuple:
        """(the most a difference along one direction changes the length
        minus the rest length of each element of `term`, {parameter key: the
        elements it moves}), with the axes of the last update. The changes
        of a direction add with their signs: an anchor moved along a chord
        whose rest length follows changes nothing, and one moved across the
        chord neither, to first order."""
        most, keys = np.zeros(term.count), {}
        widest, axis = max(offset for offset, _ in self.stencil), term.data["axis"].numpy()
        for d, h in zip(self.directions, self.steps):
            change = np.zeros(term.count)
            for key, dp in d.items():
                if self.owner.get(key) is not term or not key.endswith((".reference_position", ".rest_length")):
                    continue
                moved, part = np.asarray(dp, dtype=np.float64), np.zeros(term.count)
                if key.endswith(".reference_position"):
                    part += ((moved[:, 1] - moved[:, 0]) * axis).sum(axis=1)
                else:
                    of_a_set = isinstance(term, DiscreteDomain) and term.set_slices
                    start = term.set_slices[key[: -len(".rest_length")]][1] if of_a_set else 0
                    part[start : start + len(moved)] -= moved
                change += part
                keys[key] = keys.get(key, False) | (part != 0.0)
            most = np.maximum(most, widest * h * abs(change))
        return most, keys

    def warn_at_corner(self, state: State) -> None:
        """One warning per call if a difference at `state` takes a truss or
        a spring across a corner of its law: the slope of its force differs
        on the two sides, and the column would be a mean of both. Looked for
        along the rest lengths and anchors; not along a constant of the
        material that places the corner (the `slack_length` of a spring)."""
        if self.corner_warned:
            return
        system, owners = self.system, {id(self.owner.get(key)) for d in self.directions for key in d}
        for term in system.terms:
            if id(term) not in owners or not isinstance(term, (TrussDomain, DiscreteDomain)):
                continue
            # A law with history is looked at by `_require_smooth`.
            if getattr(term, "history", False) or term.law.febio_type.startswith("smooth"):
                continue
            term.update(state)
            most, keys = self._length_changes(term)
            if not most.any():
                continue
            base, slopes = term.rest_length.numpy().copy(), []
            for sign in (1.0, -1.0):
                term.rest_length.assign(base + sign * most)
                term.update(state)
                slopes.append(term.data["axial_tangent"].numpy().copy())
            term.rest_length.assign(base)
            term.update(state)
            free = system.fields.free.any(axis=1)[term.emap.numpy()].any(axis=1)
            across = free & (abs(slopes[0] - slopes[1]) > CORNER * np.maximum(abs(slopes[0]), abs(slopes[1])))
            if across.any():
                self.corner_warned = True
                names = " and ".join(repr(key) for key, moved in keys.items() if moved[across].any())
                warnings.warn(
                    f"forward sensitivities with respect to {names}: at the state of time {state.time:g} the "
                    f"difference takes {int(across.sum())} element(s) across a corner of their law (a tension-only "
                    "chord near its rest length), and other states may do the same. The column is a mean of the two "
                    "sides there, not the gradient of the run. Use a smaller rel_step (or `steps`), or the reverse "
                    "sweep (run_gradient; parameter_gradient for a static state)",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return

    def groups(self) -> tuple:
        """(alone, shared) for the current analysis step: the directions
        differenced one at a time, and groups of directions that reach no
        free entry in common, each a dict with its members, the change of
        each array per unit offset, and the (direction, entry, 1/h) triples
        on the device. An entry whose components are all constrained
        carries no sensitivity and does not count: chords that meet at a
        fixed papillary tip can share. A direction that reaches no free
        entry has a zero column and is in neither list."""
        system = self.system
        if system.step in self._groups:
            return self._groups[system.step]
        free = system.fields.free.any(axis=1)
        # A direction whose term states no reach is differenced alone. The
        # others are grouped by the free entries they reach
        # (assembly/coloring.py); one that reaches none is in no group.
        alone = [j for j, stated in enumerate(self.reach) if stated is None]
        reaches = [None if stated is None else stated[free[stated]] for stated in self.reach]
        shared = [
            {"members": members, "pairs": [(j, reaches[j]) for j in members]}
            for members in disjoint_groups(reaches, system.n)
        ]
        for group in shared:
            delta = {}
            for j in group["members"]:
                for key, dp in self.directions[j].items():
                    delta[key] = delta.get(key, 0.0) + self.steps[j] * np.asarray(dp, dtype=np.float64)
            group["delta"] = delta
            member = np.concatenate([np.full(len(reach), j) for j, reach in group["pairs"]])
            entry = np.concatenate([reach for _, reach in group["pairs"]])
            scale = np.concatenate([np.full(len(reach), 1.0 / self.steps[j]) for j, reach in group["pairs"]])
            dev = dict(device=system.device)
            group["member"] = wp.array(member, dtype=wp.int32, **dev)
            group["entry"] = wp.array(entry, dtype=wp.int32, **dev)
            group["scale"] = wp.array(scale, dtype=wp.float64, **dev)
        self._groups[system.step] = (alone, shared)
        return alone, shared

    def _local_call(self, keys, evaluate, local_evaluate, acting):
        """The evaluation for directions over the arrays `keys`: the whole
        vector, or with `local` the terms that hold those arrays."""
        if not (self.local and local_evaluate is not None):
            return evaluate
        owners = [self.owner[key] for key in keys if key in self.owner]
        terms = [t for t in {id(t): t for t in owners}.values() if id(t) in acting]
        # A key no term holds is the C of a damping load, which acts
        # through the mass, as a truss area does.
        with_mass = any(key not in self.owner for key in keys) or any(id(t) in self.mass_writers for t in owners)
        return lambda: local_evaluate(terms, with_mass)

    def derivative(self, evaluate, out: wp.array, local_evaluate=None) -> None:
        """out[j] += d/d(eps) evaluate() at p + eps dp_j, on the free
        components, for every direction j.

        evaluate() returns the vector differenced, with every term in it.
        local_evaluate(terms, with_mass), used with `local`, returns it with
        the terms given only, and the part that goes through the mass if
        with_mass.
        """
        system = self.system
        acting = {id(t) for t in system.terms}
        alone, shared = self.groups()
        for j in alone:
            call = self._local_call(self.directions[j], evaluate, local_evaluate, acting)
            h = self.steps[j]
            try:
                for offset, weight in self.stencil:
                    self._set(j, offset)
                    STATS["residual_evaluations"] += 1
                    wp.launch(
                        _add_to_row,
                        dim=system.n,
                        inputs=[call(), weight / h, system.free, j],
                        outputs=[out],
                        device=system.device,
                    )
            finally:
                self._restore(j)
        for group in shared:
            # Directions that reach no free entry in common: moved together,
            # and each takes the entries it reaches from the one evaluation.
            call = self._local_call(group["delta"], evaluate, local_evaluate, acting)
            try:
                for offset, weight in self.stencil:
                    for key, delta in group["delta"].items():
                        self.arrays[key].assign(self.base[key] + offset * delta)
                    STATS["residual_evaluations"] += 1
                    wp.launch(
                        _add_shared,
                        dim=group["entry"].shape[0],
                        inputs=[call(), weight, group["scale"], group["member"], group["entry"], system.free],
                        outputs=[out],
                        device=system.device,
                    )
            finally:
                for key in group["delta"]:
                    self.arrays[key].assign(self.base[key])


def _free_before(system: System, entries, component=slice(None)) -> bool:
    """True if any of these components was an unknown in a step before the
    current one, so that the place this step finds it in depends on the
    parameters. One that was fixed or prescribed all along is where the
    input put it."""
    return any((s.bc[entries][:, component] == FREE).any() for s in system.fields.steps[: system.step])


def _check_terms(system: System) -> None:
    """Refuse, by name and with the reason, a system with a part that the
    forward sensitivities do not follow."""
    if getattr(system, "reduction", None) is not None:
        raise NotImplementedError(
            "sensitivities through a system with dependent entries (a rigid body with unknowns, a linear "
            "constraint) are not built"
        )
    # The conditions of the current step whose targets depend on the state the
    # step starts from: the columns carried here do not include that path. A
    # step without one is not refused, nor is one whose condition finds its
    # components where the input put them.
    if any(
        p.relative and p.declared and _free_before(system, p.entries, p.component) for p in system.fields.prescribed
    ):
        raise NotImplementedError(
            "sensitivities through a prescribed condition with relative = 1 that is declared in a later step are not "
            "built (its offset is the state the step starts from): use sensitivity.over_steps.run_gradient, the "
            "reverse sweep, with every state of the run"
        )
    if any(t.step and t.step == system.step and _free_before(system, t.entries) for t in system.fields.tied):
        raise NotImplementedError(
            'sensitivities through a "rigid" boundary condition that is declared in a later step are not built (its '
            "nodes follow the body from where they are when the step starts), nor are gradients by the adjoint: "
            "declare the condition in the first step, or difference whole runs"
        )
    for term in system.terms:
        if getattr(term, "laugon", False) and hasattr(term, "Lk"):
            # elements/three_field_domain.py: as in the adjoint, the
            # multipliers depend on the solution of every augmentation before.
            raise NotImplementedError(
                f"{term.name!r}: sensitivities through the augmented Lagrangian of a three-field domain (laugon 1) are "
                "not built, nor are gradients by the adjoint: the multipliers depend on the solution of every "
                "augmentation before. Use laugon 0"
            )
        # As in the adjoint: a term whose history is not kept per state.
        if not getattr(term, "adjoint_ready", True):
            raise NotImplementedError(
                f"{term.name!r}: sensitivities through this term are not built "
                f"({getattr(term, 'adjoint_refusal', 'its history is not kept per state')})"
            )


def _residual_columns(system: System, state: State, dirs: _Directions, out: wp.array) -> None:
    """out[j] += dR/dp dp_j at `state`, on the free components."""

    def everything():
        system.update(state)
        return system.residual(state)

    def some(terms, with_mass):
        R = wp.zeros(system.n, dtype=vec3d, device=system.device)
        for term in terms:
            term.update(state)
            term.residual(state, None, R)
        if with_mass and system.time_integration is not None and state.a_mass is not None:
            system.refresh_mass()
            system._dynamic_residual(state, R)
        return R

    start = time.perf_counter()
    dirs.warn_at_corner(state)
    dirs.derivative(everything, out, some)
    _timed(system, "seconds_columns", start)


#: A difference is looked at again when the second difference of its two
#: nearest points is more than this part of the first (for a smooth
#: function with a slope the ratio is of the order of the step), in one part
#: with history and one kind of number at a time: a large force or a large
#: change elsewhere says nothing about it.
KINK = 1e-2
#: ... and more than the round-off of the numbers differenced, a multiple of
#: this (`_HistoryColumns._force_groups`, `_state_groups`).
ROUND_OFF = 64.0 * np.finfo(np.float64).eps
#: Looked at again at two and at four times the step. From each to the next
#: the second difference of a smooth function grows by 4 (a curvature with
#: no slope, as for an anchor moved out of the plane of a truss), and that of
#: round-off not at all. That of a kink within the step grows by 2 or more,
#: and a sum of kinks (the fibers of a section that switch together) by any
#: factor, so whatever is not clearly smooth or round-off is a kink.
SMOOTH_GROWTH = (3.4, 4.6)
ROUND_OFF_GROWTH = 1.5


def _require_smooth(evaluate, near: dict, base: np.ndarray, groups: list, what: str, state: State) -> None:
    """Refuse a central difference that straddles a kink.

    near: {1.0: f(+h), -1.0: f(-h)}. base: f(0). groups: (index, floor) of
    the numbers of f that are compared with each other, and what is
    round-off among them. Each number is then judged by its own growth: the
    largest of a group can be of a switch beyond the step, which would hide
    one within it. evaluate(offset): f at offset h, called only when the
    difference looks suspicious.
    """
    second = lambda points, k: abs(points[k] + points[-k] - 2.0 * base)
    bend, slope, wider = second(near, 1.0), abs(near[1.0] - near[-1.0]), None
    for index, floor in groups:
        odd = bend[index] > max(KINK * slope[index].max(initial=0.0), floor)
        if not odd.any():
            continue
        if wider is None:
            wider = {k: evaluate(k) for k in (2.0, -2.0, 4.0, -4.0)}
        bends = bend[index][odd], second(wider, 2.0)[index][odd], second(wider, 4.0)[index][odd]
        smooth = noise = True
        for less, more in itertools.pairwise(bends):
            smooth = smooth & (SMOOTH_GROWTH[0] * less < more) & (more < SMOOTH_GROWTH[1] * less)
            noise = noise & (more < ROUND_OFF_GROWTH * less)
        if not (smooth | noise).all():
            raise NotImplementedError(
                f"run_sensitivity: at the state of time {state.time:g} the {what} is not smooth along a parameter "
                "direction: a point of a material with history sits within the difference step of a switch of its law "
                "(one holding still on a transformation plateau, say), where the forward sweep's two-sided difference is "
                "wrong. The reverse sweep is right there: use sensitivity.over_steps.run_gradient"
            )


def _history_terms(system: System) -> list:
    return [term for term in system.all_terms if getattr(term, "history", False)]


class _HistoryColumns:
    """dq/dp dp of the parts with history, for every direction, and the
    differences that read and advance it (the module docstring)."""

    def __init__(self, system: System, dirs: _Directions, terms: list):
        self.system, self.dirs, self.terms = system, dirs, terms
        #: {term name: (directions, points, state size) on the host}; a
        #: part that has not acted yet is not in it (its history is virgin
        #: material, which depends on nothing).
        self.dq = {}

    def held(self, state: State) -> list:
        """The terms whose history `state` moved on."""
        return [term for term in self.terms if term.name in state.history]

    def _moved(self, state: State, held: list, j: int, eps: float, u=None) -> State:
        """`state` with the history it started from moved by eps dq_j, and
        at the displacements `u` if given."""
        history = dict(state.history)
        for term in held:
            start, end = state.history[term.name]
            if term.name in self.dq:
                values = start.numpy() + eps * self.dq[term.name][j]
                start = wp.array(values, dtype=start.dtype, device=self.system.device)
            history[term.name] = (start, end)
        return dataclasses.replace(state, u=state.u if u is None else u, history=history)

    def _force_groups(self, state: State, held: list) -> list:
        """For `_require_smooth`: the entries of each part with history,
        forces and moments apart. Only such a part has a kink here, and a
        reaction of another part must not hide it. The residual is zero at
        a converged state, so its round-off is that of the forces inside
        the part, at most that of |K| |x| with K the part's own stiffness
        and x the positions of its nodes, taken from their mean: a model far
        from the origin has no more round-off. The system is at `state`."""
        system = self.system
        system.tangent(state)
        turns = system.fields.rotation_mask() == 1
        x = state.u.numpy().copy()
        entry = system.fields.entries_of("displacement")
        x[entry[entry >= 0]] += system.model.mesh.nodes[entry >= 0]
        groups = []
        for term in held:
            rows, cols = term.rows.numpy(), term.cols.numpy()
            entries = np.unique(rows)
            here = x[cols] - x[entries[~turns[entries]]].mean(axis=0) * ~turns[cols, None]
            size = np.zeros_like(x)
            np.add.at(size, rows, np.einsum("bij,bj->bi", abs(term.vals.numpy()), abs(here)))
            for own in (entries[~turns[entries]], entries[turns[entries]]):
                groups.append((own, ROUND_OFF * size[own].max(initial=0.0)))
        return groups

    def _state_groups(self, ended: np.ndarray) -> list:
        """For `_require_smooth`: each number of the state of a point by
        itself, over the points of the part. A fraction is measured against
        a stress for its round-off alone."""
        least = ROUND_OFF * abs(ended).max()
        return [((slice(None), c), max(1e-9 * abs(ended[:, c]).max(), least)) for c in range(ended.shape[1])]

    def residual_columns(self, state: State, out: wp.array) -> None:
        """out[j] += (dR/dp dp_j + dR/dq dq_j) at `state`, on the free
        components: the residual along p + eps dp_j, q + eps dq_j."""
        system, dirs = self.system, self.dirs
        held = self.held(state)
        start = time.perf_counter()
        free = system.fields.free
        system.update(state)
        base = system.residual(state).numpy()
        groups = self._force_groups(state, held)
        base = base * free
        for j in range(len(dirs)):
            h = dirs.steps[j]

            def residual(offset, j=j, h=h):
                dirs._set(j, offset)
                moved = self._moved(state, held, j, offset * h)
                system.update(moved)
                STATS["residual_evaluations"] += 1
                return system.residual(moved)

            try:
                near = {}
                for offset, weight in dirs.stencil:
                    R = residual(offset)
                    if abs(offset) == 1.0:
                        near[offset] = R.numpy() * free
                    wp.launch(
                        _add_to_row,
                        dim=system.n,
                        inputs=[R, weight / h, system.free, j],
                        outputs=[out],
                        device=system.device,
                    )
                _require_smooth(
                    lambda offset: residual(offset).numpy() * free,
                    near,
                    base,
                    groups,
                    "residual",
                    state,
                )
            finally:
                # Also when the difference is refused: the parameters back.
                dirs._restore(j)
        _timed(system, "seconds_columns", start)

    def advance(self, state: State, dU: wp.array) -> None:
        """dq of the history `state` ended with, from that of the history it
        started from and the columns `dU` of its displacements: the update
        along u + eps du_j, p + eps dp_j, q + eps dq_j."""
        held = self.held(state)
        if not held:
            return
        system, dirs = self.system, self.dirs
        u, du = state.u.numpy(), dU.numpy()
        new = {term.name: [] for term in held}
        start = time.perf_counter()
        for j in range(len(dirs)):
            h = dirs.steps[j]

            def trial(offset, term, j=j, h=h):
                dirs._set(j, offset)
                at = wp.array(u + offset * h * du[j], dtype=vec3d, device=system.device)
                term.update(self._moved(state, held, j, offset * h, at))
                return term.trial.numpy().copy()  # on a CPU device numpy() is a view

            try:
                for term in held:
                    total, near = 0.0, {}
                    for offset, weight in dirs.stencil:
                        value = trial(offset, term)
                        total = total + (weight / h) * value
                        if abs(offset) == 1.0:
                            near[offset] = value
                    # Against the history the state ended with in the run.
                    ended = state.history[term.name][1].numpy()
                    _require_smooth(
                        lambda offset, term=term: trial(offset, term),
                        near,
                        ended,
                        self._state_groups(ended),
                        f"history of {term.name!r}",
                        state,
                    )
                    new[term.name].append(total)
            finally:
                # Also when the difference is refused: the parameters back.
                dirs._restore(j)
        for name, rows in new.items():
            self.dq[name] = np.array(rows)
        _timed(system, "seconds_columns", start)


def _gradient_factors(A, linear_solver: str, columns: int, what: str):
    """`factor(A, linear_solver, columns=columns)` for a sensitivity, with
    the solver at hand: cuDSS factors made with a pivoting other than AUTO
    are refused by the pivoting they were made with, not the one in force
    (cudss.refuse_gradient_without_pivoting with the solver); `what` names
    the solve in the message. The other methods have no pivoting of their
    own."""
    held = factor(A, linear_solver, columns=columns)
    if isinstance(held, CudssFactors):
        refuse_gradient_without_pivoting(what, held.solver)
    return held


def _solve_columns(system: System, state: State, B: wp.array, linear_solver: str, exact: bool, batch: int) -> wp.array:
    """X with K X = B for the exact tangent at `state`: one factorization,
    all the rows of B. Constrained components carry no sensitivity."""
    start = time.perf_counter()
    system.update(state)
    refuse_current_weights(system)
    system.tangent(state, exact=exact)
    A = system.constrained_matrix()
    X = _gradient_factors(A, linear_solver, min(B.shape[0], batch), "the sensitivity solve").back_solve_many(B)
    wp.launch(_mask_rows, dim=X.shape, inputs=[X, system.free], device=system.device)
    _timed(system, "seconds_solve", start)
    return X


@leaves_corrections
@at_step_of_state
def parameter_sensitivity(
    system: System,
    state: State,
    directions,
    linear_solver: str = "auto",
    exact: bool = True,
    rel_step: float = 1e-5,
    stencil: int = 2,
    batch: int = BATCH,
    local: bool = False,
    steps=None,
    share: bool = True,
) -> np.ndarray:
    """du/dp dp for each parameter direction, at a converged static state.

    The counterpart of `parameter_gradient` in the forward direction: one
    factorization of the exact tangent and one substitution per direction,
    done together where the linear solver takes a matrix right-hand side.

    Args:
        system: The system that was run. It is set to the analysis step of
            the State (`State.step`), and back to its own at the end.
        state: A converged State of a static step. One made by hand carries
            the index of its analysis step (`State.step`). One of a static
            step after a dynamic one is taken as any other, unless a mass
            damping load acts in it: that reads the velocity the dynamic
            step left, and is refused.
        directions: A list of dicts {key of `system.parameters()`: array of
            the parameter's shape}, each one direction dp; one dict for one
            direction. `unit_directions` makes one per scalar. With
            `node_position` (`System.follow_node_positions`) the result is
            still du alone: for an output that reads a current position
            x = X + u, the caller adds its direct part, dJ/dX dX.
        linear_solver: As for the forward run.
        exact: False uses the tangent Newton uses; for a test only.
        rel_step: Step of the difference of the residual, relative to the
            values the direction moves; for `node_position`, to the length
            of the shortest element at a node.
        stencil: 2 for the central difference, 4 for the fourth-order one.
        batch: Right-hand sides per call of the direct solve, at most.
        local: Difference only the terms that hold the arrays of a direction
            (and the mass, where it follows them), not the whole residual.
            Far cheaper for a parameter of a small part, and right when no
            other term reads the array: not for the area of a truss or the
            `section` of an invariant beam under a body force, which reads it.
        steps: The step h of each direction, p + h dp, in place of the one
            chosen from `rel_step`: for a parameter whose scale its value
            does not show.
        share: Difference the residual once for several directions where
            their terms state that they act on no free entry in common
            (`Term.parameter_entries`): the rest lengths of chords that
            share no free node. The columns are the same; False differences
            one direction at a time.

    Returns:
        A host array (n_directions, n_entries, 3).
    """
    # A pivoting other than AUTO is for the forward run only (cudss.PIVOT).
    refuse_gradient_without_pivoting("parameter_sensitivity")
    # A static step after a dynamic one keeps velocities too (State.v_material).
    carried = system.time_integration is None and state.v_material is not None
    if (state.v is not None and not carried) or (system.time_integration is not None and state.dt > 0.0):
        raise ValueError("parameter_sensitivity is for a static state; a dynamic run needs run_sensitivity")
    if carried and system.damping_loads:
        # Only a mass damping load reads them; as `step_refusals` for the adjoint.
        raise NotImplementedError(VELOCITY_READ)
    _check_terms(system)
    if system.node_positions is not None:
        system.node_positions.check()
    for term in system.terms:
        if getattr(term, "history", False):
            raise NotImplementedError(
                f"{term.name!r}: its material has history, so the sensitivity at one state is not that of the "
                "run; use run_sensitivity with every state of the run"
            )
    dirs = _Directions(system, directions, rel_step, stencil, local, steps, share)
    hold_corrections(system, state)
    B = wp.zeros((len(dirs), system.n), dtype=vec3d, device=system.device)
    _residual_columns(system, state, dirs, B)
    X = _solve_columns(system, state, B, linear_solver, exact, batch)
    return X.numpy()


@leaves_corrections
def run_sensitivity(
    system: System,
    states: list,
    directions,
    linear_solver: str = "auto",
    at=(-1,),
    rel_step: float = 1e-5,
    stencil: int = 2,
    batch: int = BATCH,
    local: bool = False,
    steps=None,
    share: bool = True,
    say=None,
    start_fixed: bool = False,
) -> dict:
    """du/dp dp for each parameter direction, through a dynamic run, or
    through any run of a model whose materials have history.

    The counterpart of `run_gradient` in the forward direction: a sweep from
    the first state to the last, with one factorization of the exact tangent
    of each step and one substitution per direction.

    Args:
        system: The system that was run.
        states: Every converged State of the run in order, the initial one
            included (`run(system, keep_states=True)`). For a run continued
            from a saved State: [start, *states], with `start_fixed`.
        directions: As for `parameter_sensitivity`.
        linear_solver: As for the forward run.
        at: Indices of the states whose sensitivities are returned; negative
            ones count from the end.
        rel_step: As for `parameter_sensitivity`.
        stencil: As for `parameter_sensitivity`.
        batch: As for `parameter_sensitivity`.
        local: As for `parameter_sensitivity`.
        steps: As for `parameter_sensitivity`.
        share: As for `parameter_sensitivity`.
        say: Optional callable for one line per step.
        start_fixed: As for `run_gradient`: count the first State as not
            depending on the parameters. The columns are then those of the
            run from that State on, not of the whole run, and with a single
            State they are zero. Required for a list that begins at a saved
            State the rest depends on (`start_matters`).

    Returns:
        A dict from each index of `at`, as given, to a host array
        (n_directions, n_entries, 3).

    Raises:
        NotImplementedError: With a term that has history, for States that
            span a restart or came from a file (`_check_history_passes`, as
            for `run_gradient`): sensitivities across a restart are not
            built.
        ValueError: For States that are not every converged State of the
            run, in order, each computed from the one before; for the
            States of a continued run without its
            start; and for a list that begins at a saved State without
            `start_fixed`.
    """
    # A pivoting other than AUTO is for the forward run only (cudss.PIVOT).
    refuse_gradient_without_pivoting("run_sensitivity")
    refuse_followed(system, "run_sensitivity")
    with_history = _history_terms(system)
    if all(s.v is None for s in states) and not with_history:
        raise ValueError(
            "run_sensitivity is for a run with a dynamic step; a static one needs only parameter_sensitivity at "
            "its last state"
        )
    if any(ti is not None and ti.alpha_f != 1.0 for ti in system.step_time_integration or [system.time_integration]):
        # With alpha_f below 1 the residual of a step reads the state before
        # it through the configuration of the domains as well
        # (analysis/dynamics.py, `interpolate`), which the columns carried
        # here do not include. The reverse sweep does (sensitivity/over_steps.py).
        raise NotImplementedError(
            "run_sensitivity is not built for a dynamic step with alpha_f below 1 (rhoi above 0); "
            "run_gradient, the reverse sweep, covers it"
        )
    if any(s.v_material is not None for s in states):
        raise NotImplementedError(
            "sensitivities through a static step that follows a dynamic one are not built: its state carries the "
            "velocity the dynamic step left (State.v_material), which a mass damping load reads"
        )
    n, device = system.n, system.device
    step_in_use = system.step
    count = len(states)
    wanted = {index % count: index for index in at}
    check_order(system, states, "run_sensitivity")
    # The history must pass from each State to the next, as in the reverse
    # sweep: a State that spans a restart or came from a file would start
    # the sweep, or its part after the restart, from virgin material (R12 of
    # docs/design/restart.md). Gradients across a restart are not built.
    _check_history_passes(system, states, with_history, "run_sensitivity")
    # What is not built is said before `start_fixed` is asked for, which would
    # not help there.
    for state in {s.step: s for s in states}.values():
        with step_of(system, state):
            _check_terms(system)
    from_rest = check_beginning(system, states, start_fixed, "run_sensitivity", 0 in wanted)
    dirs = _Directions(system, directions, rel_step, stencil, local, steps, share)
    history = _HistoryColumns(system, dirs, with_history) if with_history else None
    k = len(dirs)

    def residual_columns(state, B):
        # With a part with history: also what the history the step started
        # from passes to its residual.
        if history is not None and history.held(state):
            history.residual_columns(state, B)
        else:
            _residual_columns(system, state, dirs, B)

    zeros = lambda: wp.zeros((k, n), dtype=vec3d, device=device)
    zero_vector = lambda: wp.zeros(n, dtype=vec3d, device=device)
    out = {}

    # The state at time zero, if the list begins there (`begins_the_run`).
    # It is at rest; its acceleration is M a_0 = F(0, p) when a load acts at
    # time zero (FESolidSolver2::InitAccelerations), so
    # M da_0 = d(F - M a_0)/dp dp, the mass being differenced where it
    # follows a parameter (a truss area). A saved State is held fixed: its
    # columns are zero (`start_fixed`).
    first = states[0]
    system.set_step(first.step)
    _check_terms(system)
    hold_corrections(system, first)
    dU, dV, dA = zeros(), zeros(), zeros()
    if from_rest and first.a is not None:
        system.update(first)
        system.tangent(first)  # the block positions the mass goes through

        def unbalanced():
            F = zero_vector()
            for term in system.terms:
                if not term.internal:
                    term.update(first)
                    term.residual(first, None, F)
            system.refresh_mass()
            system.apply_mass(first.a, F, -1.0)
            return F

        B = zeros()
        dirs.derivative(unbalanced, B)
        system.update(first)
        system.tangent(first)
        wp.launch(_mask_rows, dim=B.shape, inputs=[B, system.free], device=device)
        # Not where no direction moves F: a run with no load at time zero
        # solves nothing with the mass either, which may then be singular.
        if B.numpy().any():
            M = system.mass_matrix()
            dA = _gradient_factors(M, linear_solver, min(k, batch), "the mass solve").back_solve_many(B)
            wp.launch(_mask_rows, dim=dA.shape, inputs=[dA, system.free], device=device)
    if 0 in wanted:
        out[wanted[0]] = dU.numpy()

    for index in range(1, count):
        state, before = states[index], states[index - 1]
        dt = state.dt
        # The analysis step of this state: its mask, terms, time integration.
        system.set_step(state.step)
        _check_terms(system)
        # And its prestrain corrections, for all that is evaluated at it.
        hold_corrections(system, state)
        ti = system.time_integration
        B = zeros()
        if state.v is None:
            # A state of a static step: R_n(u_n; q_{n-1}, p) = 0, with
            # nothing but the history read from the state before.
            residual_columns(state, B)
            dU = _solve_columns(system, state, B, linear_solver, True, batch)
            dV, dA = zeros(), zeros()
            if history is not None:
                history.advance(state, dU)
        else:
            if before.v is None:
                # After a static step the velocity and the acceleration
                # start at zero, which depends on nothing (enter_step).
                dV, dA = zeros(), zeros()
                v_before, a_before = zero_vector(), zero_vector()
            else:
                v_before, a_before = before.v, before.a
            # The step again: its velocity and acceleration from its
            # displacement and the state before, as the run computed them.
            trial = state.at(state.u, v=zero_vector(), a=zero_vector(), a_mass=zero_vector())
            wp.launch(
                _kinematics,
                dim=n,
                inputs=[trial.u, before.u, v_before, a_before, dt, ti.beta, ti.gamma, ti.alpha_m],
                outputs=[trial.v, trial.a, trial.a_mass],
                device=device,
            )
            # dR_n/dp dp: the terms, and the inertial and damping forces
            # where the mass or C follow the direction.
            residual_columns(trial, B)
            # What the state before passes to this step's velocity and
            # acceleration with du_n = 0, and through them to the residual:
            # R = ... - M a_mass - C M v (System._dynamic_residual).
            dV0, dA0, dAm0 = zeros(), zeros(), zeros()
            kinematics = dict(dim=(k, n), device=device)
            wp.launch(
                _kinematics_rows,
                inputs=[dU, dU, dV, dA, 0.0, dt, ti.beta, ti.gamma, ti.alpha_m],
                outputs=[dV0, dA0, dAm0],
                **kinematics,
            )
            system.update(trial)  # the mass and the load curve factors at this state
            total = system.block_count
            rows, cols = system.rows[:total], system.cols[:total]
            blocks = dict(dim=(k, total), outputs=[B], device=device)
            wp.launch(_subtract_scalar_blocks_rows, inputs=[rows, cols, system.mass, 1.0, dAm0, system.free], **blocks)
            for load in system.damping_loads:
                scale = float(load.C.numpy()[0]) * load.factor
                wp.launch(
                    _subtract_scalar_blocks_rows,
                    inputs=[rows, cols, load.coefficient, scale, dV0, system.free],
                    **blocks,
                )
            dU_new = _solve_columns(system, trial, B, linear_solver, True, batch)
            dV_new, dA_new, unused = zeros(), zeros(), dAm0
            wp.launch(
                _kinematics_rows,
                inputs=[dU_new, dU, dV, dA, 1.0, dt, ti.beta, ti.gamma, ti.alpha_m],
                outputs=[dV_new, dA_new, unused],
                **kinematics,
            )
            dU, dV, dA = dU_new, dV_new, dA_new
            if history is not None:
                history.advance(trial, dU)
        if index in wanted:
            out[wanted[index]] = dU.numpy()
        if say is not None:
            say(f"forward step {index}: time {state.time:.6g}, |du/dp| {np.linalg.norm(dU.numpy()):.3e}")
    system.set_step(step_in_use)
    system.update(states[-1])  # the terms and the mass back at the base parameters
    return out


def _columns_at(system: System, states: list, directions, at: int, linear_solver: str, options: dict) -> np.ndarray:
    """du/dp dp at one state of a run, (directions, entries, 3): through the
    steps if the run has a dynamic one or a material with history, at the
    state alone otherwise (`start_fixed` then says nothing: the state does
    not read where the run began)."""
    options = dict(options)
    start_fixed = options.pop("start_fixed", False)
    if any(s.v is not None for s in states) or _history_terms(system):
        return run_sensitivity(system, states, directions, linear_solver, at=(at,), start_fixed=start_fixed, **options)[
            at
        ]
    return parameter_sensitivity(system, states[at], directions, linear_solver, **options)


def displacement_jacobian(
    system: System,
    states: list,
    directions,
    entries=None,
    at: int = -1,
    linear_solver: str = "auto",
    **options,
) -> np.ndarray:
    """The Jacobian of the displacements of chosen entries, at one state of
    a run, with respect to chosen parameter directions.

    It is the Jacobian a Gauss-Newton or Levenberg-Marquardt fit of
    positions needs, and its singular values say which combinations of the
    parameters those positions determine. A static run is differentiated at
    the state alone, a run with a dynamic step through its steps.

    Args:
        system: The system that was run.
        states: The converged States of the run (`run(system,
            keep_states=True)`): all of them for a run with a dynamic step.
        directions: As for `parameter_sensitivity`; `unit_directions` gives
            one column per scalar parameter.
        entries: Indices of the entries of the field table whose
            displacements are the outputs (for nodes:
            `system.fields.entries_of(variable, nodes)`), or None for all.
        at: Index of the state the outputs are read at.
        linear_solver: As for the forward run.
        **options: `rel_step`, `stencil`, `batch`, `local`, `steps` and `share` of
            `parameter_sensitivity`; `start_fixed` of `run_sensitivity`,
            with which the result is not that of the whole run.

    Returns:
        A host array (3 * n_outputs, n_directions): row 3 e + c is component
        c of the e-th entry, column j the j-th direction.
    """
    dU = _columns_at(system, states, directions, at, linear_solver, options)
    if entries is not None:
        dU = dU[:, np.asarray(entries)]
    return dU.reshape(dU.shape[0], -1).T.copy()


@leaves_corrections
def output_jacobian(
    system: System,
    states: list,
    directions,
    output,
    at: int = -1,
    linear_solver: str = "auto",
    **options,
) -> np.ndarray:
    """The Jacobian of any outputs of one state of a run with respect to
    chosen parameter directions: chord tensions, a contact measure, a
    distance to a target.

    For outputs f(u, p), df = df/du du + df/dp dp, with du the forward
    column of the direction. Both parts are taken together as one central
    difference of the output along (du, dp), so an output that reads the
    parameters directly (the tension of a chord reads its area, modulus and
    rest length) has its direct part in the result, which the adjoint of a
    displacement seed alone does not give (adjoint.py, "Limits of this
    template"). The output is evaluated twice per direction (four times with
    `stencil=4`); nothing is solved again.

    With a part whose material has history the column du goes through the
    steps, and an output of the displacements is complete. An output that
    reads the stress or the history of such a part is not: the history the
    State started from is not moved when the output is differenced.

    Args:
        system: The system that was run.
        states: The converged States of the run (`run(system,
            keep_states=True)`): all of them for a run with a dynamic step
            or a material with history.
        directions: As for `parameter_sensitivity`.
        output: A callable of a State that returns the outputs as an array
            (Warp or NumPy, any shape). It may read the displacements of the
            State and the parameter arrays of the system; the velocity and
            acceleration it is given are those of the run, not moved.
        at: Index of the state the outputs are read at.
        linear_solver: As for the forward run.
        **options: `rel_step`, `stencil`, `batch`, `local`, `steps` and `share` of
            `parameter_sensitivity`; `rel_step`, `stencil` and `steps` are
            also those of the difference of the output; `start_fixed` of
            `run_sensitivity`, with which the result is not that of the
            whole run, and with a single State the direct part alone.

    Returns:
        A host array (n_outputs, n_directions), the outputs flattened.
    """
    refuse_followed(system, "output_jacobian")
    dU = _columns_at(system, states, directions, at, linear_solver, options)
    dirs = _Directions(
        system, directions, options.get("rel_step", 1e-5), options.get("stencil", 2), False, options.get("steps"), False
    )
    base = states[at]
    hold_corrections(system, base)  # an output of the stress reads them
    u = base.u.numpy()
    columns = []
    for j in range(len(dirs)):
        h = dirs.steps[j]
        column = 0.0
        try:
            for offset, weight in dirs.stencil:
                # The parameters and the displacements moved together along the
                # direction and its forward column.
                dirs._set(j, offset)
                moved = wp.array(u + offset * h * dU[j], dtype=vec3d, device=system.device)
                with step_of(system, base):
                    value = output(dataclasses.replace(base, u=moved))
                value = value.numpy() if isinstance(value, wp.array) else np.asarray(value, dtype=np.float64)
                column = column + (weight / h) * value.reshape(-1)
        finally:
            dirs._restore(j)
        columns.append(column)
    return np.array(columns).T.copy()
