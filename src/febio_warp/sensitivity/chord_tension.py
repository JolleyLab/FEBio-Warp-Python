# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The gradient of a chord tension at the end of a run, with respect to
every parameter.

Item G6 of docs/design/trusses_and_springs.md, section 13.

FEBio counterpart: none. FEBio has no adjoint and writes no axial force for
a truss.

The output
    J = sum over truss parts of sum_i w_i N_i, with N_i the axial force of
    truss i at the last state of the run (tension positive) and w_i weights
    given per part: the tension of one chord, the sum over a network.

Why a function of its own
    N depends on the displacements and, directly, on the truss parameters:
    the modulus, the area, the rest length and the reference positions of
    the ends. The adjoint of a solve or of a run gives the part through the
    displacements (sensitivity/adjoint.py, "Limits of this template"). Here
    the direct part is taken from one reverse pass of the truss kernel at
    the last state and added to it, so the result is the whole derivative.

What else the tension at the last state reads
    With alpha_f below 1 (`rhoi` above 0) a truss is evaluated at
    alpha_f u_n + (1 - alpha_f) u_{n-1} (State.domain_u), and the axial force
    of a run (StateResult.axial_force, FEBio's truss stress) is the one
    there. A law with history reads the history the time step started from.
    Both come from the State before, and what the same reverse pass gives
    them is handed to `run_gradient` as seeds of that State.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import warp as wp

from ..analysis.dynamics import interpolate
from ..assembly.system import State, System
from ..elements.truss_domain import TrussDomain
from .adjoint import parameter_gradient, step_of
from .over_steps import _history_terms, check_configuration, run_gradient


@wp.kernel
def _weighted_sum(
    values: wp.array(dtype=wp.float64),
    weights: wp.array(dtype=wp.float64),
    total: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    wp.atomic_add(total, 0, weights[i] * values[i])


def _weights(system: System, weights: dict) -> list:
    """[(truss term, device array of weights)] for the parts named."""
    terms = {t.name: t for t in system.all_terms if isinstance(t, TrussDomain)}
    unknown = sorted(set(weights) - set(terms))
    if unknown:
        raise KeyError(f"not truss parts of this system: {unknown}; it has {sorted(terms)}")
    out = []
    for name, w in weights.items():
        term = terms[name]
        full = np.broadcast_to(np.asarray(w, dtype=np.float64), (term.count,)).copy()
        out.append((term, wp.array(full, dtype=wp.float64, device=system.device)))
    return out


def chord_tension(system: System, state: State, weights: dict) -> float:
    """J = sum_i w_i N_i at `state`.

    Args:
        system: A system from `build_system`.
        state: A converged State.
        weights: {truss part name: one weight per truss, or one number}.
    """
    check_configuration(system, state)
    return sum(float(np.dot(w.numpy(), term.axial_force(state).numpy())) for term, w in _weights(system, weights))


def chord_tension_gradient(
    system: System, states: list, weights: dict, linear_solver: str = "auto", start_fixed: bool = False
):
    """J = sum_i w_i N_i at the last state of a run, and dJ/dp for every
    parameter array of the system.

    Args:
        system: The system that was run.
        states: The converged States of the run (`run(system,
            keep_states=True)`): all of them for a run with a dynamic step
            or a material with history, which is differentiated through its
            steps; the last one is enough for any other static run. For a
            dynamic run without history continued from a saved State:
            [start, *states], with `start_fixed`.
        weights: {truss part name: one weight per truss, or one number}.
        linear_solver: As for the forward run.
        start_fixed: As for `run_gradient`, for a run with a dynamic step
            continued from a saved State: that State counts as not depending
            on the parameters, so the result is not the gradient of the
            whole run. With a single State only the direct part is left,
            what the tension itself reads of the parameters.

    Returns:
        (J, gradients), the gradients keyed like `system.parameters()`. J is
        `chord_tension(system, states[-1], weights)`.

    Raises:
        NotImplementedError, ValueError: As for `run_gradient`, for a run it
            goes through; ValueError for one State with alpha_f below 1.
    """
    last = states[-1]
    terms = _weights(system, weights)
    check_configuration(system, last)
    if last.u_alpha is not None and len(states) < 2:
        raise ValueError(
            "chord_tension_gradient: with alpha_f below 1 the tension reads the State before the last one too: pass "
            "every converged state of the run, in order"
        )
    # A static run is differentiated at its last state, unless a material has history.
    # One State of a static step after a dynamic one reads no State before it,
    # though it keeps velocities. (With mass damping it does: refused.)
    alone = len(states) == 1 and last.v_material is not None
    through_the_run = (any(s.v is not None for s in states) and not alone) or bool(_history_terms(system))
    # The parts whose law has history: the array the last time step started
    # from, which the State before ended with.
    started = {term.name: last.history[term.name][0] for term, _ in terms if term.name in last.history}
    params = system.parameters()
    for array in params.values():
        array.grad.zero_()
    # The tension at the last state on a tape of its own: its derivative
    # with respect to the displacements seeds the adjoint, and its direct
    # derivative with respect to the truss parameters is added at the end.
    u = wp.clone(last.u, requires_grad=True)
    at_end = last.at(u)
    before = None
    J = wp.zeros(1, dtype=wp.float64, device=system.device, requires_grad=True)
    tape = wp.Tape()
    for start in started.values():
        start.grad.zero_()
    with step_of(system, last), tape:
        if last.u_alpha is not None:
            before = dataclasses.replace(states[-2], u=wp.clone(states[-2].u, requires_grad=True))
            at_end.v = last.v
            interpolate(system, at_end, before)
        for term, w in terms:
            N = term.axial_force(at_end)
            wp.launch(_weighted_sum, dim=term.count, inputs=[N, w], outputs=[J], device=system.device)
    tape.backward(J)
    dJ_du = {-1: u.grad.numpy().copy()}
    if before is not None:
        dJ_du[-2] = before.u.grad.numpy().copy()
    dJ_dq = {-2: {name: start.grad.numpy().copy() for name, start in started.items()}} if started else None
    direct = {key: array.grad.numpy().copy() for key, array in params.items()}
    tape.zero()
    if through_the_run:
        gradients = run_gradient(system, states, dJ_du, linear_solver, dJ_dq=dJ_dq, start_fixed=start_fixed)
    else:
        gradients, _ = parameter_gradient(system, last, dJ_du[-1], linear_solver)
    return float(J.numpy()[0]), {key: gradients[key] + direct[key] for key in params}
