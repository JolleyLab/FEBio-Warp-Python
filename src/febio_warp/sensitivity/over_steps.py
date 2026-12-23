# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Gradients of an output through the steps of a dynamic run.

Design note: docs/design/sensitivity.md, sections 2 and 7.

FEBio counterpart: none. FEBio has no adjoint.

The idea
    Step n of a dynamic run solves R_n(u_n; s_{n-1}, p) = 0 for the
    displacement u_n, where s_{n-1} = (u, v, a) of the step before and the
    velocity and acceleration of the step follow from u_n and s_{n-1} by
    FEBio's update (analysis/dynamics.py, `_kinematics`). For an output J of
    the stored states, one sweep from the last step to the first gives the
    derivative with respect to every parameter:

        g      = dJ/du_n as accumulated so far, with what v_n and a_n pass to u_n
        K_n^T lambda_n = g                       one transpose solve
        dJ/dp       += lambda_n . dR_n/dp        one reverse pass of the residual
        dJ/ds_{n-1} += lambda_n . dR_n/ds_{n-1}, and what v_n and a_n pass back

    K_n = -dR_n/du_n is the exact tangent of the step, with the mass and the
    damping in it and the contact tangent at the pairs of the converged
    state. The Newton iterations are not recorded.

How Warp is used
    One `wp.Tape` per step over the forward kernels: the kinematics update,
    every term's `update` and `residual`, and the inertial and damping
    forces. One reverse pass of it, seeded with lambda_n at the residual and
    with the accumulated sensitivities at v_n and a_n, gives the last two
    lines above at once.

Held fixed (decision S3 of the note)
    The step sizes, whatever chose them; the contact pairs of each converged
    state; the path of the line search. The gradient is that of the steps
    actually taken.

Several analysis steps (docs/design/steps.md)
    Each State carries the index of the analysis step it was solved in, and
    the sweep sets the system to that step (`System.set_step`) before it
    linearizes: the mask, the terms that act and the time integration are
    those of the step. Which step a state belongs to is an event of the
    input, held as found in the forward run, as contact pairs are.

    A state of a static step solves R_n(u_n; p) = 0 and reads nothing of the
    state before it, so the sweep passes nothing back from it, unless a
    material has history (below). A dynamic
    step that follows a static one starts with velocity and acceleration
    zero (analysis/steps.py, enter_step), which depend on nothing: their
    sensitivities end at the boundary, and that of the displacement passes
    through.

Materials with history (docs/design/nitinol.md, section 5)
    A part whose material has history at its integration points
    (materials/history.py) adds a second unknown to every step, static or
    dynamic: the history q_n it ends with, q_n = Q_n(u_n; q_{n-1}, p), and
    its residual reads q_{n-1}. With q_bar the sensitivity of J to the
    history in hand, the lines above become

        g      = (as above) + (dQ_n/du_n)^T q_bar_n
        K_n^T lambda_n = g
        dJ/dp       += lambda_n . dR_n/dp + q_bar_n . dQ_n/dp
        q_bar_{n-1}  = dJ/dq_{n-1} + (dR_n/dq_{n-1})^T lambda_n + (dQ_n/dq_{n-1})^T q_bar_n

    (Michaleris, Tortorelli and Vidal 1994). K_n already has the consistent
    tangent of the update in it. The tape of the step is run backward twice:
    first seeded with q_bar_n at the trial history the update wrote, which
    gives the three products with q_bar; then, after the solve, seeded with
    lambda_n at the residual. Each State holds the history its time step
    started from and ended with (`State.history`), and the array a step
    ended with is the array the next started from, which is where q_bar is
    read. A static step no longer ends the sweep: q_bar passes through it.
    With alpha_f below 1 the update is at alpha_f u_n + (1 - alpha_f) u_{n-1}
    (State.domain_u), so Q_n reads u_{n-1} as well and the first pass also
    gives (dQ_n/du_{n-1})^T q_bar_n, which is added to what the second pass
    gives the displacement before.

    What a term with history must offer: `history = True`; `trial`, the
    array its `update` writes; and the pair (start, end) under its name in
    the `history` of every State that converged with it.

Conditions with relative (docs/design/constraints.md, section 4)
    A `prescribed displacement` or `normal displacement` with relative = 1
    declared in analysis step s holds its components at o + f(t), where the
    offset o is their displacement at the state step s starts from, u_b
    (`FieldTable.activate`). Every state of step s reads u_b through o. The
    sweep keeps o_bar, the sum over the states of the step of dJ/du_n at the
    condition's components (the direct part and what the adjoint and the
    reverse passes give them, as for a parameter of the condition), and
    when it reaches u_b adds o_bar to u_bar there, at those components. A
    static run with such a condition is a run the sweep is for: its last
    state reads the ones where its steps started.

Where the States begin
    A list that begins with the State at time zero of the first step gives
    the derivative of the whole run. One that begins at a saved State gives
    it with that State held fixed: what the parameter did before the start is
    not in it. Where the rest of the run depends on the start
    (`start_matters`) that is a different number, so it is asked for by name,
    `start_fixed=True` (`check_beginning`, shared with the forward sweep).

Limits of this template
    The mass of a truss follows its area, and that of an invariant beam its
    `section` (density, A, I1, I2), and carries a gradient to it
    (`Term.write_mass`); the mass of the other domains is a constant of the
    system, and their density is no parameter. The C of a mass damping load
    does carry a gradient. Contact with the law of FEBio 4.13.0 is refused
    at a state with pairs, as for one solve.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from ..analysis.dynamics import _kinematics, interpolate
from ..assembly.node_positions import refuse_followed
from ..assembly.system import State, System
from ..solvers.linear.cudss import refuse_gradient_without_pivoting
from ..solvers.linear.warp_linear import solve
from .adjoint import (
    VELOCITY_READ,
    add_prescribed_parameter_gradients,
    adjoint_solve,
    current_weights_reason,
    hold_history,
    leaves_corrections,
    step_refusals,
    update_holding,
)

vec3d = wp.vec3d


def _seed(seeds, k, shape):
    """dJ/du of state k as a host array, or zeros. `seeds` is a dict by state
    index, or a callable of the index that may return None."""
    value = seeds(k) if callable(seeds) else seeds.get(k)
    return np.zeros(shape) if value is None else np.asarray(value, dtype=np.float64)


def _predictor_constants(system: System, step: int) -> tuple:
    """beta and gamma of FEBio's predictor in a static step (analysis/dynamics.py,
    `static_predictor`): the input's, or 1/4 and 1/2."""
    solver = system.model.steps[step].control.child("solver")
    beta = float(solver.get("beta", 0.25)) if solver is not None else 0.25
    gamma = float(solver.get("gamma", 0.5)) if solver is not None else 0.5
    return beta, gamma


def _history_terms(system: System) -> list:
    return [term for term in system.terms if getattr(term, "history", False)]


def _damped(system: System, step: int) -> bool:
    """Whether a mass damping load acts in the analysis step."""
    return any(d.steps is None or step in d.steps for d in system.all_damping_loads)


def first_step_left(start) -> int:
    """The place of the first analysis step a run from the State `start`
    solves a time step of: the one the State is in, unless it is its end.
    0 for a run from the beginning (None)."""
    if start is None:
        return 0
    end = start.restart.step_end
    return start.step + (end - start.time <= 1e-12 * max(1.0, abs(end)))


def run_refusals(system: System, start: State | None = None, solved: bool = False) -> list:
    """Why there is no gradient of an output at the end of a run of the
    system, from the State `start` if any, one reason each: those of the
    adjoint solve (adjoint.py, `step_refusals`) in the analysis steps that
    the gradient goes back through, and those of `run_gradient` itself.

    Of a static run whose materials have no history and that has no
    `relative` condition of a later step that is the last step alone
    (`parameter_gradient`). In any other run `run_gradient` goes back from
    the last step through each that reads the one before it: a dynamic step,
    every step where a material has history, and one with a `relative`
    condition of its own. The system is left in the step it was set to.

    solved: The run is over and the system at its last State. Then a contact
    law with the weights of FEBio 4.13.0 is asked for too, which is refused
    at a State with pairs (`refuse_current_weights`): at the last State for
    one adjoint solve, and in a sweep over steps wherever the law acts, since
    whether another State had pairs is not kept. Before the run it is left
    to the gradient functions."""
    in_use, count = system.step, len(system.model.steps)
    first, last = first_step_left(start), count - 1
    if first > last:
        return []
    per_step = system.step_time_integration or [system.time_integration] * count
    dynamic = [ti is not None for ti in per_step]
    history = any(getattr(term, "history", False) for term in system.all_terms)
    declared = lambda i: any(p.relative and p.declared == i for p in system.fields.steps[i].prescribed) and i > 0
    through = history or any(dynamic[first:]) or system.fields.relative_in_a_step()
    through = through or (start is not None and start.v is not None)
    why = []
    try:
        for i in range(last, first - 1, -1):
            system.set_step(i)
            why += [text for text in step_refusals(system, through) if text not in why]
            for term in system.terms if solved else ():
                if getattr(term, "tier", None) == "febio-4.13" and (through or term.pairs):
                    text = current_weights_reason(term)
                    text += " (said without a look at which States have pairs)" if through and not term.pairs else ""
                    why += [text] if text not in why else []
            between = any(dynamic[:i]) and any(dynamic[i + 1 :])  # passes a velocity back through a static step
            if not (through and (history or dynamic[i] or declared(i) or between)):
                break
        else:
            if start is not None and start.step == first and start.restart.completed > 0 and declared(first):
                why.append(
                    "the run starts inside a step with a relative condition; the state its offset was read at is not "
                    "among its states, so that path of the gradient cannot be followed"
                )
    finally:
        system.set_step(in_use)
    # run_gradient refuses a list with such a step anywhere in it, the start's included.
    velocity = any(not dynamic[i] and any(dynamic[:i]) and _damped(system, i) for i in range(first, count))
    velocity = velocity or (start is not None and start.v_material is not None and _damped(system, start.step))
    if through and velocity and VELOCITY_READ not in why:
        why.append(VELOCITY_READ)
    return why


def _across_a_restart(name: str, how: str, sweep: str) -> NotImplementedError:
    return NotImplementedError(
        f"{sweep}: the States {how}, and {name!r} has history. A continued run "
        "(run(system, start=state), from a kept State or one read from a file) restores the history by value, "
        "so the sweep cannot carry its derivative across the restart. Gradients across a "
        "restart are not built (docs/design/restart.md). Run the model again from its start without "
        "interruption, run(system, keep_states=True), and pass every State that run keeps."
    )


def begins_the_run(state: State) -> bool:
    """Whether `state` is the one a run begins with: time zero of the first
    analysis step, at zero displacement, as `run` made it.

    The one State whose acceleration is a function of the parameters by
    M a_0 = F(0, p): FEBio solves for initial accelerations only in a dynamic
    step at time exactly zero (FESolidSolver2::Init), and so does `run`
    (analysis/dynamics.py, `initial_state`). The acceleration of every other
    State came from a time step, and nothing in its values tells the two
    apart, so the step and the time it records decide.

    A State `equilibrate` solved again at time zero is at rest by its own
    solve and not by that equation. Its restart record says so, and so does a
    displacement that is not zero, which also tells it where the record does
    not (an older State file). A run begins at zero displacement whatever its
    conditions prescribe: they act from the first time step on."""
    equilibrated = state.restart is not None and state.restart.equilibrated
    return state.step == 0 and state.time == 0.0 and not equilibrated and not state.u.numpy().any()


def _time_integration(system: System, step: int):
    """The time integration of an analysis step, None for a static one
    (`System.step_time_integration` is None where every step has the same)."""
    return system.time_integration if system.step_time_integration is None else system.step_time_integration[step]


def check_configuration(system: System, state: State) -> None:
    """For an output that reads the stress of a State. Refuse a State in
    motion of a step with alpha_f below 1 that has lost the configuration its
    stress was evaluated at (one read from a file)."""
    ti = _time_integration(system, state.step)
    if ti is None or ti.alpha_f == 1.0 or state.u_alpha is not None or state.v is None or state.dt <= 0.0:
        return
    if state.v.numpy().any():  # at rest (`equilibrate`) the two configurations are one
        raise ValueError(
            "the stress or tension of a dynamic step with alpha_f below 1 is that of the configuration between its two "
            "ends (State.u_alpha), which this State does not have: take the State from run(system, keep_states=True)"
        )


def start_matters(system: System, start: State, steps=None) -> bool:
    """Whether what follows `start` in a run depends on it: whether the
    derivative of a run continued from it leaves something out.

    A static time step solves the equations of its own time and reads nothing
    of the State before it but these, so a start inside a static step is
    forgotten in the next time step, and every later step starts from what
    came after. The start matters where the first time step after it is
    dynamic; where a condition with `relative` that its step declares holds
    components at the displacement the step started from; and where the start
    has a velocity, which static steps hand on (`static_predictor`), and a
    dynamic step follows.

    Not here: the history of a material, which the sweeps refuse across any
    start (`_check_history_passes`), and what an interface or a beam carries
    in `start.restart.terms` and `rotation_total`, which the sweeps hold or
    refuse by the term. Nor the corrections of a prestrain constraint, which
    the sweeps hold at every State, whole run or continued.

    Args:
        system: The system.
        start: The State, with its restart record if `steps` is None.
        steps: The analysis step of each time step after the start; None: to
            the end of the model's steps, from the step of the start if its
            record says that step has not ended."""
    if steps is None:
        record = start.restart
        ended = record is not None and not record.step_end - start.time > record.step_end * 1e-12  # as `run` tests it
        steps = range(start.step + int(ended), len(system.model.steps))
    steps = list(steps)
    if not steps:
        return False
    if _time_integration(system, steps[0]) is not None:
        return True
    if any(p.relative and p.declared and p.declared == steps[0] for p in system.fields.steps[steps[0]].prescribed):
        return True
    return start.v is not None and any(_time_integration(system, step) is not None for step in steps)


def check_beginning(system: System, states: list, start_fixed: bool, sweep: str, reads_first: bool = False) -> bool:
    """Whether the sweep `sweep` over `states` has the initial accelerations
    M a_0 = F(0, p) in it, with the lists refused whose gradient would not be
    what the caller takes it for. Nothing is asked where what follows the
    first State does not depend on it (`start_matters`), unless the output
    reads that State itself (`reads_first`).

    The States a continued run keeps begin one time step after its start
    (`State.follows`), and without the start the sweep would lose that time
    step. The list is right if the State after the first was itself made by a
    run started from the first."""
    first = states[0]
    if begins_the_run(first):
        return not start_fixed
    if not reads_first and not start_matters(system, first, [s.step for s in states[1:]]):
        return False
    if first.follows is not None and (len(states) < 2 or states[1].follows != (first.step, first.time)):
        raise ValueError(
            f"{sweep}: the States begin one time step after the start of a continued run (time "
            f"{first.follows[1]:g}), so its first time step would be left out: pass [start, *states], with the "
            "State given to run(system, start=...) first"
        )
    if not start_fixed:
        raise ValueError(
            f"{sweep}: the States begin at a saved State (time {first.time:g}) and not at the beginning of the run, so "
            "the derivative leaves out what the parameter did before it. For the gradient of the whole run, pass every "
            "State of the whole run. start_fixed=True counts the saved State as not depending on the parameters: the "
            "result is the derivative of the run from there on, not the gradient of the whole run, and with a single "
            "State only the direct part is left, what the output itself reads of the parameters"
        )
    return False


#: How far a State may be from what the State before it gives, relative to
#: the terms of the update: far above round-off, far below a State that was
#: solved again after a change.
SAME_START = 1e-9


def check_order(system: System, states: list, sweep: str) -> None:
    """That the States are one run in order: the times increase, no State of
    a dynamic step is missing, and each State was computed from the one
    before it in the list.

    The last is asked of what a time step reads of the State before it. The
    velocity and acceleration of a dynamic step follow from its displacement
    and the State before by the Newmark update (`_kinematics`), and those of
    a static step after a dynamic one by its predictor (`static_predictor`);
    both are computed again and compared with the ones the State holds. The
    offsets of a `relative` condition are compared with the displacement they
    were read at, where the step that declares it starts. So a run continued
    from another State than the one in the list, of the same step and time
    (solved again by `equilibrate`), is found, and a State read from a file
    is as good as the one it was written from. A static step reads nothing
    else, and is not asked.

    Left out: rotations of beam nodes, whose velocity follows from the
    rotation of the time step (`_rotation_kinematics`), and a system with a
    rigid body with unknowns, whose nodes follow the body. The sweeps refuse
    both by the term."""
    follow = None if system.is_rotation is None else system.is_rotation.numpy() == 0
    for k in range(1, len(states)):
        before, state = states[k - 1], states[k]
        dt = state.dt
        if not state.time > before.time:
            raise ValueError(
                f"{sweep}: the times of the States do not increase (state {k - 1} at {before.time:g}, state {k} at "
                f"{state.time:g}): pass every converged state of the run once, in order"
            )
        if state.v is not None and abs((state.time - before.time) - dt) > 1e-9 * max(abs(dt), 1e-300):
            raise ValueError(f"{sweep} needs every converged state of the run, in order (a state was not kept)")
        gaps = []  # (difference, the size of what it is a difference of)
        largest = lambda *arrays: max((float(abs(x).max()) for x in arrays if x.size), default=0.0)
        if state.v is not None and system.reduction is None:
            static = state.v_material is not None
            if static:
                beta, gamma = _predictor_constants(system, state.step)
            else:
                ti = _time_integration(system, state.step)
                beta, gamma = ti.beta, ti.gamma
            u_n = before.u.numpy()
            u = u_n if static else state.u.numpy()
            v_n = np.zeros_like(u) if before.v is None else before.v.numpy()
            a_n = np.zeros_like(u) if before.a is None else before.a.numpy()
            a = (u - u_n) / (beta * dt * dt) - v_n / (beta * dt) + (1.0 - 0.5 / beta) * a_n
            v = v_n + ((1.0 - gamma) * a_n + gamma * a) * dt
            size = max(largest(u, u_n) / (beta * dt * dt), largest(v_n) / (beta * dt), largest(a_n))
            wrong = np.stack([a - state.a.numpy(), (v - state.v.numpy()) / dt])
            gaps.append((largest(wrong if follow is None else wrong[:, follow]), size))
        if state.step != before.step and state.restart is not None:
            for i, p in enumerate(system.fields.steps[state.step].prescribed):
                if p.relative and p.declared == state.step and i in state.restart.offsets:
                    at = before.u.numpy()
                    gaps.append((largest(state.restart.offsets[i] - at[p.entries, p.component]), largest(at)))
        if any(gap > SAME_START * size for gap, size in gaps):
            raise ValueError(
                f"{sweep}: state {k} (time {state.time:g}) was not computed from the State before it in the list: "
                "a run continued from another State of the same time (one equilibrate returned, say) needs that "
                "State before it, [start, *states]"
            )


def _check_history_passes(system: System, states: list, with_history: list, sweep: str = "run_gradient") -> None:
    """Refuse a list of States the history does not pass through.

    Shared by the reverse sweep (`run_gradient`, D9 of docs/design/restart.md) and the
    forward sweep (`forward.run_sensitivity`, R12 of docs/design/restart.md),
    which carry the history through the same States in the two directions;
    `sweep` is the name the messages give.

    The sweep carries the derivative of the history from the State that
    ended with an array to the State that started from it, so the history
    each State started from must be the very array the last State before it
    that holds history of the term ended with (a State of a step in which
    the term does not act holds none). Three ways it is not:

    - a State was left out: the arrays differ, and the values the State
      started from are none a State in between kept (ValueError);
    - the States span a restart: a continued run (`run(system, start=...)`)
      starts from history restored by value from the restart record
      (`RestartRecord.terms`, `set_restart_data`), a new array with the
      values the restart record of the State it continued from holds; a
      State read from a file (`read_state`) holds no history of its own and
      such a record (D9 of docs/design/restart.md; NotImplementedError);
    - the first State is not the state at time zero of step 0: a continued
      run, or a State read from a file, from which the sweep would start as
      from virgin material (NotImplementedError).

    Each is read the way it is keyed: `State.history` by the term's name,
    as the domains write it (`BrickDomain.commit`, `PointHistory.commit`),
    and the restart record by the term's key (`System.restart_keys`: the
    name, with " #2" and on for a repeat, R7 of docs/design/restart.md).
    Two terms with history of one name share one entry of `State.history`,
    the last one's, so neither sweep can follow them and the check refuses
    them (ValueError). The reader refuses two parts of one name, as FEBio
    does, so only a model built in code reaches this.

    Reads device arrays and the keys only where the identity fails."""
    if not with_history or not states:
        return
    names = [term.name for term in with_history]
    for name in names:
        if names.count(name) > 1:
            raise ValueError(
                f"{sweep}: two terms with history are named {name!r}, and a State keeps the history of a term by "
                "its name (State.history), so it holds only one of them: give the parts names of their own"
            )
    if not begins_the_run(states[0]):
        raise _across_a_restart(
            with_history[0].name, "do not start at time zero (a continued run, or a State read from a file)", sweep
        )
    for term in with_history:
        name, last = term.name, 0  # index of the State that last ended with history of the term
        for k in range(1, len(states)):
            pair = states[k].history.get(name)
            if pair is None:
                continue
            ended = states[last].history.get(name)
            if ended is not None and pair[0] is not ended[1]:
                started = pair[0].numpy()
                kept = [ended[1].numpy()]
                key = system.restart_keys()[id(term)]
                for s in states[last:k]:
                    record = (s.restart.terms.get(key) or {}) if s.restart is not None else {}
                    if record.get("committed") is not None:
                        kept.append(record["committed"])
                if any(np.array_equal(started, values) for values in kept):
                    raise _across_a_restart(name, f"span a restart (before state {k}, time {states[k].time:g})", sweep)
                raise ValueError(
                    f"{sweep} needs every converged state of the run, in order: the history of {name!r} "
                    "does not pass from one state to the next"
                )
            last = k


@leaves_corrections
def run_gradient(
    system: System,
    states: list,
    dJ_du,
    linear_solver: str = "auto",
    say=None,
    dJ_dq=None,
    start_fixed: bool = False,
):
    """dJ/dp for every parameter array of the system, through a dynamic run,
    through any run of a model whose materials have history, or through a
    run with a `relative` condition declared in a later step.

    Args:
        system: The system that was run.
        states: Every converged State of the run in order, the initial one
            included (`run(system, keep_states=True)`). For a run continued
            from a saved State: that State and then the States of the
            continued run, [start, *states], with `start_fixed`.
        dJ_du: The derivative of the output with respect to the displacements
            of the states it reads: a dict from the index of a state to an
            (n_entries, 3) host array, or a callable of the index (None where
            the output does not read the state). Negative indices count from
            the end in a dict.
        linear_solver: As for the forward run.
        say: Optional callable for one line per step.
        dJ_dq: For an output that reads the history of a material directly:
            a dict from the index of a state to {term name: (points, state
            size) host array}, the derivative with respect to the history
            that state ended with.
        start_fixed: Count the first State as not depending on the
            parameters. The result is then the derivative of the run from
            that State on and not the gradient of the whole run, which needs
            every State of it. With a single State nothing of the run is
            left: the result is zero, and a function that adds the direct
            part of its output (`chord_tension_gradient`) returns that part
            alone. Required for a list that begins at a saved State the rest
            depends on (`start_matters`). With a list that begins at time
            zero it holds the initial accelerations.

    Returns:
        A dict keyed like `system.parameters()`.

    Raises:
        NotImplementedError: With a term that has history, for States that
            span a restart or came from a file (`_check_history_passes`):
            gradients across a restart are not built.
        ValueError: For States that are not every converged State of the
            run, in order, each computed from the one before; for the States of a continued run without its
            start; and for a list that begins at a saved State without
            `start_fixed`.
    """
    # A pivoting other than AUTO is for the forward run only (cudss.PIVOT).
    refuse_gradient_without_pivoting("run_gradient")
    refuse_followed(system, "run_gradient")
    with_history = _history_terms(system)
    relative = system.fields.relative_in_a_step()
    if all(s.v is None for s in states) and not with_history and not relative:
        raise ValueError(
            "run_gradient is for a run with a dynamic step, history or a relative condition of a later step; "
            "any other static run needs only parameter_gradient at its last state"
        )
    # A static step after a dynamic one is followed (below), but for a mass
    # damping load acting in it, which reads the velocity the dynamic step left.
    for s in states:
        if s.v_material is not None and _damped(system, s.step):
            raise NotImplementedError(VELOCITY_READ)
    n, device = system.n, system.device
    step_in_use = system.step
    count = len(states)
    if isinstance(dJ_du, dict):
        dJ_du = {k % count: v for k, v in dJ_du.items()}
    dJ_dq = {k % count: v for k, v in (dJ_dq or {}).items()}
    check_order(system, states, "run_gradient")
    _check_history_passes(system, states, with_history)
    reads_first = bool(_seed(dJ_du, 0, (n, 3)).any())
    from_rest = check_beginning(system, states, start_fixed, "run_gradient", reads_first)
    params = system.parameters()
    for array in params.values():
        array.grad.zero_()
    totals = {key: np.zeros_like(array.numpy(), dtype=np.float64) for key, array in params.items()}
    # Parameters of prescribed conditions act through the targets, not the residual.
    prescribed = bool(system.fields.parameters)
    shape = (n, 3)
    grad_array = lambda host: wp.array(host, dtype=vec3d, device=device)
    clone = lambda array: wp.clone(array, requires_grad=True)
    zeros = lambda: wp.zeros(n, dtype=vec3d, device=device, requires_grad=True)

    def history_seed(k) -> dict:
        """dJ/dq of the history state k ended with, by term name."""
        return {name: np.asarray(v, dtype=np.float64).copy() for name, v in dJ_dq.get(k, {}).items()}

    def add_history(q_bar: dict, more: dict) -> dict:
        for name, value in more.items():
            q_bar[name] = q_bar[name] + value if name in q_bar else value
        return q_bar

    def first_pass(tape, trial, held, q_bar: dict, prev=None):
        """The reverse pass seeded with q_bar at the trial history of the
        terms in `held`. Returns (dQ/du)^T q_bar, what passes to the
        history before, and what reaches the displacement of `prev`, or
        (None, {}, None) where q_bar is zero; adds q_bar . dQ/dp to the
        totals. Leaves the tape zeroed for the second pass.

        `prev` is the state before on the tape of a dynamic step. With
        alpha_f below 1 the update of the history is at
        alpha_f u_n + (1 - alpha_f) u_{n-1} (State.domain_u), so q_bar
        reaches the displacement before as well."""
        seeds = {}
        for term in held:
            value = q_bar.get(term.name)
            if value is not None and value.any():
                seeds[term.trial] = wp.array(value, dtype=term.trial.dtype, device=device)
        if not seeds:
            return None, {}, None
        tape.backward(grads=seeds)
        to_before = None if prev is None else prev.u.grad.numpy().copy()
        return (*collect(tape, trial, held), to_before)

    def collect(tape, trial, held):
        """After a reverse pass of the tape of the step of `trial`: add the
        gradients of the parameters to the totals, return what reached the
        displacement of the step and the history the step started from, and
        zero the tape."""
        for key, array in params.items():
            totals[key] += array.grad.numpy()
        to_u = trial.u.grad.numpy().copy()
        to_q = {}
        for term in held:
            start = trial.history[term.name][0]
            to_q[term.name] = start.grad.numpy().copy()
            start.grad.zero_()
        tape.zero()
        return to_u, to_q

    # dJ/do of each condition with relative declared in a step after the
    # first (its offset o), by the condition's id, summed over the states of
    # the step it is declared in.
    offset_bar = {}

    def add_offsets(reached) -> None:
        """At a state of the current analysis step: what dJ/du_n gives the
        offsets of the step's conditions with relative."""
        for p in system.fields.prescribed:
            if p.relative and p.declared:
                more = reached[p.entries, p.component]
                offset_bar[id(p)] = offset_bar[id(p)] + more if id(p) in offset_bar else more.copy()

    def offsets_to_start(k, u_bar):
        """u_bar of the state before state k. If that is the state the step
        of state k started from, the offsets of the conditions the step
        declares were read there: what they gathered is added."""
        step = states[k].step
        if not relative or states[k - 1].step == step:
            return u_bar
        u_bar = u_bar.copy()  # not the caller's seed
        for p in system.fields.steps[step].prescribed:
            if p.relative and p.declared == step and id(p) in offset_bar:
                np.add.at(u_bar[:, p.component], p.entries, offset_bar.pop(id(p)))
        return u_bar

    # Sensitivities of J to the state in hand, as host arrays.
    u_bar = _seed(dJ_du, count - 1, shape)
    v_bar, a_bar = np.zeros(shape), np.zeros(shape)
    q_bar = history_seed(count - 1)  # to the history the state ended with, by term name
    for k in range(count - 1, 0, -1):
        state, before = states[k], states[k - 1]
        dt = state.dt
        # The analysis step of this state: its mask, terms, time integration.
        system.set_step(state.step)
        ti, free = system.time_integration, system.fields.free
        # The terms whose history this state moved on. The history of a
        # term that did not act in the step passes through unchanged.
        held = [term for term in with_history if term.name in state.history]
        live = any(q_bar[term.name].any() for term in held if term.name in q_bar)
        if state.v is None or ti is None:
            # A state of a static step: R_n(u_n; q_{n-1}, p) = 0, with
            # nothing but the history read from the state before. After a
            # dynamic step its velocity and acceleration are FEBio's
            # predictor of those of the state before (`static_predictor`),
            # which no force of the step reads: what later states pass to
            # them goes back through that linear map (below).
            passed = u_bar.copy()  # dJ/du_n with the free components solved for
            to_q = {}
            if (u_bar * free).any() or live:
                trial = state.at(clone(state.u))
                tape = wp.Tape()
                with tape:
                    update_holding(system, trial, state)
                    R = system.residual(trial, requires_grad=True)
                to_u, to_q, _ = first_pass(tape, trial, held, q_bar)
                if to_u is not None:
                    passed += to_u
                g = passed * free
                if g.any():
                    lam = adjoint_solve(system, state, g, linear_solver, through_history=True)
                    tape.backward(grads={R: lam})
                    to_u, more = collect(tape, trial, held)
                    passed += to_u
                    add_history(to_q, more)
            if prescribed:
                # Through the targets of the prescribed components of this state.
                add_prescribed_parameter_gradients(system, state.time, passed, totals)
            if relative:
                add_offsets(passed)
            u_bar = _seed(dJ_du, k - 1, shape)
            if state.v is not None and before.v is not None and (v_bar.any() or a_bar.any()):
                # a = (1 - 1/(2 beta)) a_n - v_n / (beta dt),
                # v = v_n + ((1 - gamma) a_n + gamma a) dt, with the static
                # step's own beta and gamma: the transpose.
                beta, gamma = _predictor_constants(system, state.step)
                c_aa = 1.0 - 0.5 / beta
                c_av = -1.0 / (beta * dt)
                v_bar, a_bar = (
                    a_bar * c_av + v_bar * (1.0 + gamma * dt * c_av),
                    a_bar * c_aa + v_bar * dt * ((1.0 - gamma) + gamma * c_aa),
                )
            else:
                v_bar, a_bar = np.zeros(shape), np.zeros(shape)
            q_bar = add_history({**q_bar, **to_q}, history_seed(k - 1))
            u_bar = offsets_to_start(k, u_bar)
            continue
        # What v_n and a_n pass to u_n (the kinematics update is linear in u_n):
        # da/du = 1 / (beta dt^2), dv/du = gamma / (beta dt).
        g = (u_bar + a_bar / (ti.beta * dt * dt) + v_bar * ti.gamma / (ti.beta * dt)) * free
        if not g.any() and not v_bar.any() and not a_bar.any() and not live:
            # Nothing after this step reads it: nothing to pass back, but for
            # an output that reads a prescribed component of this state.
            if prescribed and u_bar.any():
                add_prescribed_parameter_gradients(system, state.time, u_bar, totals)
            if relative:
                add_offsets(u_bar)
            u_bar = _seed(dJ_du, k - 1, shape)
            q_bar = add_history(q_bar, history_seed(k - 1))
            u_bar = offsets_to_start(k, u_bar)
            continue

        # The step again, on a tape: kinematics, update, residual. After a
        # static step, the velocity and acceleration before it are zero.
        after_static = before.v is None
        prev = State(
            before.time,
            clone(before.u),
            v=zeros() if after_static else clone(before.v),
            a=zeros() if after_static else clone(before.a),
        )
        trial = state.at(clone(state.u), v=zeros(), a=zeros(), a_mass=zeros())
        tape = wp.Tape()
        with tape:
            wp.launch(
                _kinematics,
                dim=n,
                inputs=[trial.u, prev.u, prev.v, prev.a, dt, ti.beta, ti.gamma, ti.alpha_m],
                outputs=[trial.v, trial.a, trial.a_mass],
                device=device,
            )
            # alpha_f below 1: the configuration the domains read, which
            # depends on this step's displacement and on the state before.
            interpolate(system, trial, prev)
            update_holding(system, trial, state)
            R = system.residual(trial, requires_grad=True)
        # With history: what the history of this step passes to its
        # displacements, before the solve. The update does not read the
        # velocity; it reads the displacement before only with alpha_f
        # below 1, and what reaches that is kept for `u_bar` below.
        from_q, to_q, from_q_before = first_pass(tape, trial, held, q_bar, prev)
        if from_q is not None:
            g = g + from_q * free
        lam = adjoint_solve(system, state, g, linear_solver, through_history=True)
        tape.backward(grads={R: lam, trial.v: grad_array(v_bar), trial.a: grad_array(a_bar)})
        prev_u, prev_v, prev_a = prev.u.grad.numpy().copy(), prev.v.grad.numpy().copy(), prev.a.grad.numpy().copy()
        if from_q_before is not None:
            prev_u += from_q_before
        to_u, more = collect(tape, trial, held)
        add_history(to_q, more)
        # dJ/du_n with the free components solved for: the direct part, and
        # what the reverse passes give the displacement of the step (lambda .
        # dR/du_n, what v_n and a_n pass to u_n, and what the history of the
        # step passes to it). Through the targets of the prescribed
        # components it reaches their parameters and the offsets of
        # conditions with relative.
        reached = u_bar + to_u + (from_q if from_q is not None else 0.0)
        if prescribed:
            add_prescribed_parameter_gradients(system, state.time, reached, totals)
        if relative:
            add_offsets(reached)
        u_bar = prev_u + _seed(dJ_du, k - 1, shape)
        if after_static:
            v_bar, a_bar = np.zeros(shape), np.zeros(shape)  # zeros that depend on nothing
        else:
            v_bar, a_bar = prev_v, prev_a
        q_bar = add_history({**q_bar, **to_q}, history_seed(k - 1))
        u_bar = offsets_to_start(k, u_bar)
        if say is not None:
            say(f"reverse step {k}: time {state.time:.6g}, |lambda| {np.linalg.norm(lam.numpy()):.3e}")

    # The state at time zero, if the list begins there (`begins_the_run`).
    # It is at rest; its acceleration is M a_0 = F(0, p) when a load acts at
    # time zero (FESolidSolver2::InitAccelerations), and that depends on the
    # parameters of the loads. A saved State is held fixed (`start_fixed`).
    first = states[0]
    system.set_step(first.step)
    free = system.fields.free
    if from_rest and first.a is not None and a_bar.any():
        # With the history and the prestrain corrections of the state at time
        # zero: the sweep left those of the State after it in the terms, and
        # a node held to an anchor it took later would pull here.
        update_holding(system, first)
        system.tangent(first)
        loads = [term for term in system.terms if not term.internal]
        tape = wp.Tape()
        with tape:
            F = wp.zeros(n, dtype=vec3d, device=device, requires_grad=True)
            for term in loads:
                term.update(first)
            hold_history(system, first)
            for term in loads:
                term.residual(first, None, F)
            # M a_0 = F: where the mass follows a parameter (a truss area),
            # a_0 depends on it through the mass too.
            system.refresh_mass()
            system.apply_mass(first.a, F, -1.0)
        # A run solves for a_0 only if F is not zero, but F = 0 can still
        # depend on a parameter (a load of value zero). Whether it does is
        # asked first, with a reverse pass from numbers without a pattern,
        # since the mass of a model that never needed the solve may be singular.
        moves = first.a.numpy().any()
        if not moves:
            tape.backward(grads={F: grad_array(np.random.default_rng(0).standard_normal(shape) * free)})
            moves = any(array.grad.numpy().any() for array in params.values())
            tape.zero()
        if moves:
            mu, _ = solve(system.mass_matrix(), grad_array(a_bar * free), linear_solver)  # the mass is symmetric
            system.mask(mu)
            tape.backward(grads={F: mu})
            for key, array in params.items():
                totals[key] += array.grad.numpy()
            tape.zero()
    for array in params.values():
        array.grad.zero_()
    system.set_step(step_in_use)
    # The terms with history back at the last state, where the run left them.
    if states[-1].restart is not None:
        hold_history(system, states[-1])
    if offset_bar:
        raise NotImplementedError(
            "run_gradient: the States start inside a step with a relative condition; the state its offset was "
            "read at is not among them, so that path of the gradient cannot be followed"
        )
    return totals
