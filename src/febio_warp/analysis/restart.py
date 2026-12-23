# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Starting from a given state: solving again after a parameter change.

TEMPLATE (restart draft, November 2026). Structure for discussion, not final.
Design note: docs/design/restart.md.

FEBio counterpart
    A restart (FEBioLib/FEBioRestart.cpp; the dump file of
    FEBioModel::DumpData) continues a run. That part is `run(system,
    start=state)` in analysis/steps.py, with the restart record `run` puts
    on every State it keeps.

Not in FEBio
    `equilibrate`: after a parameter array of the system was changed, the
    equilibrium of the changed model at the time of a converged state, found
    from that state. FEBio's restart continues the same model; its restart
    input changes controls and load curves, not a material or a geometry.
    Row A15 of docs/design/beyond_febio.md.
    `rest_measures`: how far a state of a dynamic step is from rest.

Path dependence
    `equilibrate` and a run from the start agree where the changed model has
    one equilibrium at that load. With sticky contact, members that go
    slack, surfaces that may or may not touch, or mass damping in a static
    step after a dynamic one, they can converge to different states
    (docs/design/restart.md, section 6).
"""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import warp as wp

from ..assembly.node_positions import refuse_moved
from ..assembly.system import SolveError, State, System
from ..output import rigid_data
from ..sensitivity.adjoint import hold_corrections, leaves_corrections
from ..solvers.nonlinear.newton import NewtonSettings, solve_step
from .steps import check_linear_solver, chosen_linear_solver, newton_strategy, roll_back

vec3d = wp.vec3d


def _norm(x: wp.array) -> float:
    return float(np.sqrt(wp.utils.array_inner(x, x)))


@leaves_corrections
def rest_measures(system: System, state: State) -> dict:
    """How far `state` is from static equilibrium of the system as it now
    is, and how fast it moves.

    Returns a dict with

        imbalance         the norm of the static residual (loads less internal
                          forces, on the free components, with what acts on
                          a node of a rigid body or of a linear constraint
                          carried to what it follows) over the norm of the
                          internal forces. For a converged static state
                          it is the convergence error, until a parameter is
                          changed; then it is the size of the change in
                          terms of force. In a static step after a dynamic
                          one, `mass damping` acts on the velocity kept
                          (`State.v_material`) as a load, as in FEBio
        motion            the norm of the inertial and mass damping forces
                          (likewise, those of a rigid body included) over
                          the norm of the internal forces: how far a state
                          of a dynamic step is from rest. 0 for a static
                          state. For a converged state of a dynamic step whose
                          parameters were not changed since, the same as
                          `imbalance`; with a rigid body only where alpha_m
                          is 1 (`rhoi` 0 has 2), since the rate of its
                          angular momentum one time step before is not kept
        internal_force    the norm of the internal forces
        max_velocity      the largest nodal velocity, 0 for a static state
        max_acceleration  the largest nodal acceleration, likewise

    The system is set to the step of the state and its terms are brought to
    the state, which is not changed. A prestrain constraint is read at the
    corrections of the state, where its record has them.
    """
    given = state
    if state.v is not None:
        # In a static step the rigid bodies write their velocities to the
        # state they are updated at: to a copy here.
        state = dataclasses.replace(state, v=wp.clone(state.v), a=wp.clone(state.a))
    zeros = lambda: wp.zeros(system.n, dtype=vec3d, device=system.device)
    system.set_step(state.step)
    _restore_terms(system, state, system.all_terms)
    hold_corrections(system, state)
    system.update(state)
    internal = zeros()
    time_integration = system.time_integration
    try:
        # The forces of a static step: no inertia, that of a body or of the
        # sections of a beam included.
        system.time_integration = None
        for term in system.terms:
            if term.internal:
                term.residual(state, None, internal)
        R = system.residual(state)
    finally:
        system.time_integration = time_integration
    system.mask(R)
    scale = _norm(internal)
    relative = lambda x: _norm(x) / scale if scale > 0.0 else _norm(x)
    motion = 0.0
    if time_integration is not None and state.a_mass is not None:
        if (rigid := getattr(system, "rigid", None)) is not None:
            # `update` took the state for the next time step of the bodies,
            # with no turn: the rate of the angular momentum is that of the
            # last converged state.
            rigid.dh = rigid.dhp.copy()
        moving = system.residual(state)
        system.mask(moving)
        motion = relative(wp.array(moving.numpy() - R.numpy(), dtype=vec3d, device=system.device))
    largest = lambda x: 0.0 if x is None else float(np.sqrt((x.numpy() ** 2).sum(axis=1).max()))
    return {
        "imbalance": relative(R),
        "motion": motion,
        "internal_force": scale,
        "max_velocity": largest(given.v),
        "max_acceleration": largest(given.a),
    }


def _damping_load(system: System, state: State, internal_force: float) -> float:
    """The norm of the load of `mass damping` that a static step after a
    dynamic one holds (System._static_damping_residual), on the free
    components, over that of the internal forces; 0 without one. The system
    is at `state` (`rest_measures`)."""
    if system.time_integration is not None or state.v_material is None or not system.damping_loads:
        return 0.0
    load = wp.zeros(system.n, dtype=vec3d, device=system.device)
    system._static_damping_residual(state, load)
    if system.reduction is not None:
        system.reduction.carry_residual(load)
    system.mask(load)
    return _norm(load) / internal_force if internal_force > 0.0 else _norm(load)


def _restore_terms(system: System, state: State, holders=None) -> None:
    if state.restart is not None:
        keys = system.restart_keys()
        for term in system.history_holders() if holders is None else holders:
            term.set_restart_data(state.restart.terms.get(keys[id(term)]), state)


def _restore_targets(system: System, state: State) -> None:
    """The places the prescribed components of the step are counted from, as
    `state` was solved with: the offsets of the `relative` conditions and the
    nodes a "rigid" condition ties to a body kept as geometry. The field
    table holds those of the run the system made last, if any. Needed only
    by what solves from a State (`run(start=)` does the same): the residual
    at given displacements does not read them. The motion of a body must be
    the one `state` was solved with: after a change of its load curve a tied
    node stays where it was."""
    fields = system.fields
    if state.restart is not None:
        fields.set_offsets(state.step, state.restart.offsets)
    elif any(p.relative and p.declared for p in fields.steps[state.step].prescribed):
        raise ValueError(
            "equilibrate: the step of the state has a prescribed condition with relative = 1, whose offset is in the "
            "restart record, and the State has none: take the State from run(system, keep_states=True) or read_state"
        )
    fields.tie(system.model, state.step, state.u.numpy(), state.step, state.time)


def _with_record(system: System, state: State, source: State) -> State:
    """Give `state` the restart record of `source`, with the history of the
    terms and the rigid outputs as they now are, so a run can continue from
    it."""
    if source.restart is not None:
        # By restart key, as `_restore_terms` reads it: by name, two
        # revolute joints gave one entry, with the second joint's history,
        # and a run continued from the result gave the first joint the
        # second's multipliers and the second none.
        keys = system.restart_keys()
        acting = [*system.terms, *getattr(system, "augmentations", ())]
        terms = {keys[id(t)]: d for t in acting if (d := t.restart_data()) is not None}
        state.restart = dataclasses.replace(source.restart, terms=terms, equilibrated=True)
        state.restart.rigid_outputs = rigid_data.record(system)
    return state


def equilibrate(
    system: System,
    state: State,
    method: str = "auto",
    linear_solver: str = "auto",
    rest_tol: float = 1e-3,
    max_time_steps: int = 200,
    balanced: float = 1e-12,
    log=None,
):
    """The equilibrium of the system as it now is, at the time of a converged
    `state`, found from that state. For solving again after a parameter
    array was changed (a rest length, an area, a material row, a load
    value), in place of a run from the start.

    Not a FEBio feature (docs/design/restart.md, section 4; row A15 of
    docs/design/beyond_febio.md). Where the changed model has one
    equilibrium the result is the end state of a run from the start, within
    the convergence tolerances; where it has several (sticky contact, slack
    members, surfaces that may or may not touch) the result is the one
    Newton reaches from `state`, which can be another.

    Args:
        system: The system, with its parameter arrays as they now are. The
            motion of a rigid body the input gives must not have changed.
        state: A converged State of this system: kept by `run`, from an
            earlier `equilibrate`, or read by `read_state` (io/state_file.py). It is not changed.
        method: "static": Newton on the static equations at the time of
            `state`, with the solver settings of its step. For a state of a
            dynamic step, inertia and mass damping are left out and the
            result is at rest (zero velocity and acceleration). A state of
            a static step after a dynamic one keeps its velocities, and
            `mass damping` acts on them as it did in that step: the result is
            that of the static step run again with the system as it now is,
            from the end of the dynamic step before the change. A
            parameter that acts in the dynamic step too would change that
            velocity, which is left out: a RuntimeWarning says so where the
            load counts (`damping_load` below, not below `rest_tol`),
            whatever was changed, if anything.
            "dynamic": for a state of a dynamic step. The step goes on from
            `state` in time steps of the size that led to it, with the loads
            following their load curves (which hold their last value past
            their last point with FEBio's default `extend`), until
            `imbalance` of `rest_measures` has fallen to `rest_tol` times
            its value at the start, which is the unbalanced force the
            parameter change made (or, with nothing changed, the motion of
            the state).
            "auto": "static" for a state of a static step, and for a state of
            a dynamic step that is at rest (`motion` of `rest_measures`
            below `rest_tol`); "dynamic" otherwise.
        linear_solver: As for `run`.
        rest_tol: The tolerance for "at rest". For "auto": on `motion` of
            the given state. For the end of "dynamic": the factor by which
            `imbalance` must have fallen. Not an absolute level there: with
            mass damping a small unbalanced force moves the model slowly
            for a long time, and on the open mitral closure a level of 1e-3
            of the internal forces was met after one time step, 98% of the
            way from the new equilibrium (findings/2026-11-30_equilibrate-stop-rule.md).
            And the `damping_load` below which there is no warning.
        max_time_steps: The most time steps "dynamic" takes.
        balanced: A state whose `imbalance` is below this is returned as it
            is, with no iteration: Newton's relative tests have nothing to
            measure against at a state that is already in balance.
        log: A function for messages, as for `run`.

    Returns:
        (state, info). The State has the restart record of `state`, so
        `run(system, start=...)` can continue from it; with "dynamic" its
        time is the time reached. `info` has the method taken, `iterations`
        (Newton iterations in all), `time_steps`, the rest measures
        `before` and `after`, and `damping_load`: the norm of the load that
        `mass damping` makes of the velocity a dynamic step left, over the
        norm of the internal forces, at the state returned; 0 for one that
        holds none.

    Raises:
        SolveError: If Newton fails, or "dynamic" is not at rest after
            `max_time_steps`.
    """
    if method not in ("auto", "static", "dynamic"):
        raise ValueError(f'method "{method}": one of "auto", "static", "dynamic"')
    check_linear_solver(system, linear_solver)  # before the system is touched
    refuse_moved(system, "equilibrate")
    say = log or (lambda *_: None)
    linear_solver = chosen_linear_solver(system, linear_solver, say)
    system.set_step(state.step)
    time_integration = system.time_integration
    dynamic_state = time_integration is not None and state.v is not None
    if method == "dynamic" and not dynamic_state:
        raise ValueError('method "dynamic": the state is of a static step')
    for term in system.terms:
        if getattr(term, "history", False):
            # The material remembers its path, so "the equilibrium at this
            # load" is not defined by the State alone: a solve from here
            # would be one more time step of the history, with a step size
            # the State does not give. Not built; refused and not guessed.
            raise NotImplementedError(
                f"equilibrate: {term.name!r} has a material with history ({term.material.febio_type}); solving "
                "again after a parameter change is not built for it. Run the steps again from a kept State "
                "(run(system, start=state))"
            )
    _restore_terms(system, state)
    _restore_targets(system, state)
    rigid_data.clear(system)
    if state.restart is not None:
        rigid_data.restore(system, state, state.restart.rigid_outputs)
    before = rest_measures(system, state)
    if method == "auto":
        method = "dynamic" if dynamic_state and before["motion"] > rest_tol else "static"
    info = {
        "method": method,
        "iterations": 0,
        "time_steps": 0,
        "before": before,
        "after": before,
        "damping_load": 0.0,
    }
    control = system.model.steps[state.step].control
    settings = NewtonSettings.from_record(control.child("solver"))
    settings.line_search = getattr(system, "line_search", "febio")
    strategy, linear_solver = newton_strategy(system, settings, linear_solver)
    zeros = lambda: wp.zeros(system.n, dtype=vec3d, device=system.device)

    if method == "static":
        # What a static step after a dynamic one holds of the motion: the
        # load of `mass damping`, and what the next time step starts from.
        names = ("rotation_total",) if dynamic_state else ("rotation_total", "v", "a", "v_material", "a_material")
        kept = {name: wp.clone(x) for name in names if (x := getattr(state, name)) is not None}
        say(
            f"equilibrate at time {state.time:.6g}: static, imbalance {before['imbalance']:.3e}, "
            f"motion {before['motion']:.3e}"
        )
        if before["imbalance"] < balanced:
            new = State(state.time, wp.clone(state.u), dt=state.dt, step=state.step, **kept)
        else:
            try:
                # Without time integration the system is that of a static
                # step: no mass in the residual or the tangent.
                system.time_integration = None
                start = State(state.time, state.u, step=state.step, **kept)
                new, info["iterations"] = solve_step(system, start, state.time, settings, linear_solver, say, strategy)
            except SolveError:
                roll_back(system)
                raise
            finally:
                system.time_integration = time_integration
            new.dt, new.step = state.dt, state.step
        # What a term keeps of the motion besides State.v and State.a (the
        # spin of a rigid body) goes to the restart record too.
        for term in system.terms:
            if hasattr(term, "equilibrated"):
                term.equilibrated(new, at_rest=dynamic_state)
        if dynamic_state:
            new.v, new.a, new.a_mass = zeros(), zeros(), zeros()
        rigid_data.place(system, new, at_rest=dynamic_state)
        info["after"] = rest_measures(system, new)
        # At the end of the solve: at the given `u` a large change of a
        # stiffness has internal forces of another size.
        load = info["damping_load"] = _damping_load(system, new, info["after"]["internal_force"])
        if load > 0.0 and load >= rest_tol:
            warnings.warn(
                "equilibrate: if a changed parameter also acts in the dynamic step before, this is a partial answer. The "
                "state is of a static step after a dynamic one, and mass damping acts in it as a load, from the velocity "
                f"the dynamic step left ({load:.2g} of the internal forces). The load is kept as it was, but a run with "
                "the changed parameter would end its dynamic step with another velocity, and so with another load. For "
                "that result, run again from the start of the dynamic step, or from the start",
                RuntimeWarning,
                stacklevel=2,
            )
        return _with_record(system, new, state), info

    dt = state.dt if state.dt > 0.0 else float(control.get("step_size", 0.1))
    say(f"equilibrate from time {state.time:.6g}: dynamic, dt {dt:g}, imbalance {before['imbalance']:.3e}")
    new = state
    target = rest_tol * before["imbalance"]
    if before["imbalance"] < balanced:
        return _with_record(
            system, State(**{f.name: getattr(state, f.name) for f in dataclasses.fields(State)}), state
        ), info
    for _ in range(max_time_steps):
        try:
            new, iterations = solve_step(system, new, new.time + dt, settings, linear_solver, say, strategy)
        except SolveError:
            roll_back(system)
            raise
        new.step = state.step
        rigid_data.advance(system, new)
        info["iterations"] += iterations
        info["time_steps"] += 1
        # The terms are at `new` after a converged step, and stay there.
        info["after"] = rest_measures(system, new)
        if info["after"]["imbalance"] < target:
            return _with_record(system, new, state), info
    raise SolveError(
        f"equilibrate: not at rest after {max_time_steps} time steps of {dt:g} (imbalance "
        f"{info['after']['imbalance']:.3e}, from {before['imbalance']:.3e}; rest_tol {rest_tol:g})"
    )
