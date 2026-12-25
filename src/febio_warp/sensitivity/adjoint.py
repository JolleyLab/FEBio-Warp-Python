"""Gradients of an output with respect to parameters, through equilibrium.

Design note: docs/design/sensitivity.md.

FEBio counterpart: none. This is the addition.

The idea
    A converged state satisfies R(u, p) = 0, with R = F_external - F_internal
    and K = -dR/du the tangent the Newton loop already forms. For an output
    J(u), implicit differentiation gives

        dJ/dp = lambda . dR/dp,        K^T lambda = dJ/du,

    so a gradient with respect to any number of parameters costs one extra
    linear solve with the transpose of the same matrix, plus one reverse pass
    of the residual. Nothing about the Newton iterations is recorded.

How Warp is used
    The reverse pass is a `wp.Tape` over the same `update` and `residual`
    kernels the forward solve launches. Each term's parameters live in device
    arrays (`Term.parameters()`), so the tape returns d(residual)/d(parameter)
    contracted with lambda for all of them at once. A term that has its
    derivative in closed form can supply it directly instead (the contact
    term of contact/enforcement.py has `residual_parameter_vjp`). The contact
    term of a run, contact/in_run.py, has its `kc` as a parameter array and
    goes through the tape; the C of a mass damping load is a parameter of
    the system itself (assembly/system.py).

Two ways to call it
    parameter_gradient   given dJ/du as an array, returns dJ/dp. For a check
                         or a hand-written output.
    solve_on_tape        registers the solve on a `wp.Tape` as one operation
                         whose reverse step is the adjoint. Kernels recorded
                         before it (parameters computed from design
                         variables) and after it (an output computed from the
                         solution) are differentiated by Warp as usual, so
                         `tape.backward(loss)` gives the whole chain.

Limits of this template
    Static equilibrium at the final state of a model whose history, if it
    has any, is held as the forward run found it (`hold_history`: the
    anchors of a tied or sticky interface).
    Outputs that read parameters or point data directly (a stress, say) need
    the explicit term dJ/dp, which is not wired here. Gradients through the
    steps of a dynamic run, also with contact, and through the history of
    a material are in over_steps.py (docs/design/sensitivity.md).

History held as found (decision S3, and section 14 of the note)
    A term that keeps something from one converged state to the next is
    brought, before it is linearized at a stored State, to the history that
    State was solved with. Built for the anchors of contact/anchored.py
    (sticky and tied interfaces), which a kept State carries in its restart
    record: `hold_history`. The anchors are then constants of the reverse
    pass: which facet a point is held to, and where on it. The gradient is
    that of the equilibrium with those anchors. It is not the derivative of
    the run where the run would have placed an anchor elsewhere for another
    value of the parameter, and with sticky contact, where an anchor is
    chosen at an iterate, the forward result itself depends on the path of
    the iteration.
"""

from __future__ import annotations

import contextlib
import functools

import numpy as np
import warp as wp
import warp.sparse

from ..assembly.node_positions import KEY, refuse_followed
from ..assembly.system import State, System
from ..contact.anchored import AnchoredPoints
from ..contact.edge_to_surface_sliding import EdgeToSurfaceSliding
from ..contact.pattern import carry_zero_blocks
from ..solvers.linear.cudss import refuse_gradient_without_pivoting
from ..solvers.linear.warp_linear import solve

#: Terms with history that a kept State carries in its restart record in a
#: form the adjoint puts back before it linearizes (`hold_history`). Their
#: own `adjoint_ready` stays False: it says that the term alone, without
#: the State's record, cannot be linearized at an earlier state. FEBio's
#: edge-to-surface sliding contact keeps the facet of each edge node, and
#: its record holds it: the pairing is held as the run found it.
HISTORY_HELD = (AnchoredPoints, EdgeToSurfaceSliding)

#: The refusal of a static step whose mass damping reads the velocity of a dynamic one before it.
VELOCITY_READ = (
    "gradients through a static step that follows a dynamic one with a mass damping load acting in it are not "
    "built: the load reads the velocity the dynamic step left (State.v_material)"
)


@contextlib.contextmanager
def step_of(system: System, state: State):
    """The system set to the analysis step `state` was solved in, and back to
    the caller's step at the end. A run leaves the system at its last step,
    whose mask, terms and time integration are not those of an earlier State.
    Nothing is touched where the step is already that of the State, so a time
    integration a caller has taken out (`equilibrium_gradient`) stays out."""
    step, time_integration = system.step, system.time_integration
    if step == state.step:
        yield
        return
    try:
        system.set_step(state.step)
        yield
    finally:
        system.set_step(step)
        system.time_integration = time_integration


def at_step_of_state(entry):
    """For an entry f(system, state, ...): called in `step_of`."""

    @functools.wraps(entry)
    def call(system: System, state: State, *args, **kwargs):
        with step_of(system, state):
            return entry(system, state, *args, **kwargs)

    return call


def _has_shell_offset(term) -> bool:
    offset = getattr(term, "shell_offset", None)
    return offset is not None and bool(np.any(offset.numpy() != 0.0))


def _term_refusal(term) -> str | None:
    """Why a term with `adjoint_ready` False has no gradient, or None for
    one whose history a State carries (HISTORY_HELD)."""
    if getattr(term, "adjoint_ready", True):
        return None
    if not isinstance(term, HISTORY_HELD):
        # A term may say why, and what to use instead (`adjoint_refusal`).
        why = getattr(term, "adjoint_refusal", "its history is not kept per state")
        return f"{term.name!r}: gradients through this term are not built ({why})"
    if _has_shell_offset(term):
        # A tied interface with `offset_shells`: the point is held half
        # a thickness from the facet along the facet's current normal,
        # and the stiffness, FEBio's, leaves out the turning of that
        # normal (contact/anchored.py, "Gradients"). There is no exact
        # tangent to solve the adjoint with.
        return (
            f"{term.name!r}: gradients through a tied interface with offset_shells are not built: its "
            "stiffness leaves out the turning of the facet normal, as FEBio's does, and the derivative is not built"
        )
    return None


def step_refusals(system: System, through_history: bool = False, state: State | None = None) -> list:
    """Why the adjoint cannot be solved in the analysis step the system is
    set to, one reason each; none means that it can. `adjoint_solve` raises
    the first, and the record of a run and the gradient sweep ask before
    there is a State (over_steps.py, `run_refusals`), so that the three
    cannot differ.

    Args:
        system: The system, set to the step (`System.set_step`).
        through_history: As for `adjoint_solve`.
        state: The state to solve at. Without it, what depends on it (a
            velocity left by a dynamic step) is judged by the steps of the
            model.
    """
    why = []
    if system.fields.relative_in_a_step() and not through_history:
        # The target of such a condition is the state its step starts from
        # plus its value: a dependence on an earlier state that the adjoint
        # of one state does not follow. The sweep over steps does
        # (over_steps.py, "Conditions with relative").
        why.append(
            "gradients through a prescribed condition with relative = 1 that is declared in a later step need "
            "the sweep over the run (its offset is the state the step starts from): use "
            "sensitivity.over_steps.run_gradient with every state of the run"
        )
    if system.fields.tied_in_a_later_step():
        # The place of such a node in its body is the state its step starts
        # from: the same dependence on an earlier state.
        why.append(
            'gradients through a "rigid" boundary condition that is declared in a later step are not built '
            "(its nodes follow the body from where they are when the step starts)"
        )
    if state is not None:
        carried = state.v_material is not None
    else:
        before = (system.step_time_integration or [])[: system.step]
        carried = system.time_integration is None and any(ti is not None for ti in before)
    if carried and system.damping_loads:
        # A static step after a dynamic one (analysis/dynamics.py,
        # `static_predictor`) with a mass damping load acting: its residual
        # reads a velocity that earlier states set, a dependence no sweep
        # follows yet. Without one the residual reads the displacement only.
        why.append(VELOCITY_READ)
    if getattr(system, "reduction", None) is not None:
        why.append(
            "gradients through a system with dependent entries (a rigid body with unknowns, a linear "
            "constraint) are not built: the adjoint solution is not spread to the dependent entries"
        )
    for term in system.terms:
        if isinstance(term, EdgeToSurfaceSliding) and term.fric_coeff > 0.0:
            why.append(
                f"{term.name!r}: gradients through friction on the edge-to-surface sliding contact (fric_coeff, "
                "FEBio-Warp only) are not built: the anchors and the stick or slip of each node are not followed"
            )
        if getattr(term, "laugon", False) and hasattr(term, "Lk"):
            # elements/three_field_domain.py: the multiplier Lk of each
            # element is the sum of the pressures of every augmentation
            # before, so it depends on the solution; the sweep holds it fixed.
            why.append(
                f"{term.name!r}: gradients through the augmented Lagrangian of a three-field domain (laugon 1) are "
                "not built: the multipliers depend on the solution of every augmentation before"
            )
        # The history of a material is carried by the sweep over steps
        # only; the anchors of an interface are held below (`hold_history`).
        if getattr(term, "history", False) and not through_history:
            why.append(
                f"{term.name!r}: its material has history, so the gradient at one state is not the gradient of "
                "the run; use sensitivity.over_steps.run_gradient with every state of the run"
            )
    ti = system.time_integration
    dynamic = ti is not None and (state is None or (state.v is not None and state.dt > 0.0))
    if dynamic and ti.alpha_f == 0.5 and any(getattr(term, "midpoint_correction", False) for term in system.terms):
        # FEBio's stress correction of the midpoint rule
        # (elements/brick_domain.py, `update_midpoint`). FEBio's tangent
        # leaves it out, and its derivative is not built here, so there
        # is no exact tangent to solve the adjoint with.
        why.append(
            "gradients through a dynamic step at alpha_f = 1/2 (rhoi = 1) are not built: the derivative of "
            "FEBio's energy-conserving stress correction is not in the tangent. rhoi below 1 has gradients"
        )
    why += [text for text in map(_term_refusal, system.terms) if text is not None]
    return why


def hold_corrections(system: System, state: State) -> None:
    """The prestrain constraints at the corrections `state` was solved with,
    where its restart record has them: they are geometry of the parts, which
    the residual, the tangent and an output of the stress read. For every
    function that evaluates the terms at a State it is given: the sweeps,
    reverse and forward, `stress_measure`, `rest_measures`.
    Not committed (constraints/prestrain.py, `hold`)."""
    constraints = getattr(system, "augmentations", ())
    if constraints and state.restart is not None:
        keys = system.restart_keys()
        for constraint in constraints:
            data = state.restart.terms.get(keys[id(constraint)])
            if data is not None:
                constraint.hold(data)


def leaves_corrections(reader):
    """Decorator of a function that holds the corrections of a State, whose
    first argument is the system: on the way out, an exception included, the
    prestrain constraints have the corrections they had on the way in. For
    the caller those are the ones the last run or `equilibrate` ended with;
    for a sweep that calls another such function, the ones it holds, which
    its reverse pass still reads."""

    @functools.wraps(reader)
    def wrapped(system, *args, **kwargs):
        found = [(c, c.in_place()) for c in getattr(system, "augmentations", ())]
        try:
            return reader(system, *args, **kwargs)
        finally:
            for constraint, corrections in found:
                constraint.put_back(corrections)

    return wrapped


def hold_history(system: System, state: State) -> None:
    """Bring every term with history to the history `state` was solved
    with, as the forward run found it (decision S3).

    A term with `adjoint_ready` False is refused unless it is one whose
    history a State carries (HISTORY_HELD). For those, `state` must be a
    State that `run(system, keep_states=True)` kept, or one that has its
    record (`equilibrate`, `read_state`), and is refused otherwise: the
    anchors are read from `state.restart.terms[key]`, by the term's key of
    `System.restart_keys`, and given to the term by the call a restart uses
    (`Term.set_restart_data`). The record is read and not
    changed. Also refused: a tied interface with `offset_shells`, whose
    stiffness is not the derivative of its force.

    The prestrain constraints go to the corrections of `state` too
    (`hold_corrections`).
    """
    hold_corrections(system, state)
    held = []
    for term in system.terms:
        if getattr(term, "adjoint_ready", True):
            continue
        why = _term_refusal(term)
        if why is not None:
            raise NotImplementedError(why)
        held.append(term)
    if not held:
        return
    if state.restart is None:
        # A State made by hand, or one a run did not keep: the anchors (or
        # the pairing) it was solved with are not known. The refusal every term with
        # history had before the anchors were read.
        raise NotImplementedError(
            f"{held[0].name!r}: gradients through this term are not built (its history is not kept per state) for a "
            "State without its restart record, which holds the anchors (the pairing of an edge-to-surface sliding contact): take the State from "
            "run(system, keep_states=True)"
        )
    keys = system.restart_keys()
    for term in held:
        term.set_restart_data(state.restart.terms.get(keys[id(term)]), state)


def update_holding(system: System, state: State, record: State | None = None) -> None:
    """`system.update(state)` with the history of `record` (default:
    `state` itself) before and after it. After it too, because the update
    of a term may choose anew (a sticky interface tests for attachment and
    release in every update): what is linearized is the state as it was
    solved, not a state one event further on."""
    source = state if record is None else record
    hold_history(system, source)
    system.update(state)
    hold_history(system, source)


def refuse_current_weights(system: System) -> None:
    """Refuse a contact law with the current weights of FEBio 4.13.0 where it
    has pairs at the state in hand: the weights are not differentiated."""
    for term in system.terms:
        if getattr(term, "tier", None) == "febio-4.13" and term.pairs:
            raise NotImplementedError(current_weights_reason(term))


def current_weights_reason(term) -> str:
    return (
        f'{term.name!r}: gradients through contact="febio-4.13" are not built: its weights of the current '
        'surface are not differentiated. contact="febio-dev" (the default) and contact="smooth" have one, but '
        "they are other laws, each with its own gradient; for the gradient of this one, difference whole runs"
    )


@leaves_corrections
@at_step_of_state
def adjoint_solve(
    system: System,
    state: State,
    dJ_du,
    linear_solver: str = "auto",
    exact: bool = True,
    through_history: bool = False,
) -> wp.array:
    """lambda from K^T lambda = dJ/du at a converged state.

    `through_history` is for the sweep over steps, which carries the
    sensitivity of the history of a material from step to step
    (over_steps.py). Without it a part whose material has history is
    refused: the adjoint of one state holds the history that state started
    from fixed, which is not the derivative of the run.

    The tangent is taken in its exact form: a tangent that Newton may
    approximate (FEBio's symmetrized pressure stiffness) would give a wrong
    gradient. Constrained components carry no sensitivity through
    equilibrium: their rows are identity and the right-hand side is masked.
    """
    # A pivoting other than AUTO is for the forward run only (cudss.PIVOT).
    refuse_gradient_without_pivoting("the adjoint solve")
    why = step_refusals(system, through_history, state)
    if why:
        raise NotImplementedError(why[0])
    ti = system.time_integration
    if ti is not None and ti.alpha_f != 1.0 and state.v is not None and state.dt > 0.0 and state.u_alpha is None:
        # A State that did not come from a time step of this run (read
        # from a file, or made by hand): the domains would be linearized
        # at the end of the step and not where the run evaluated them.
        raise ValueError(
            "a state of a dynamic step with alpha_f below 1 needs the configuration its domains were "
            "evaluated at (State.u_alpha): take the State from run(system, keep_states=True)"
        )
    # A term with state that an update changes is brought to the history
    # this State was solved with, or refused (`hold_history`).
    update_holding(system, state)
    refuse_current_weights(system)
    system.tangent(state, exact=exact)
    A = system.constrained_matrix()
    rhs = wp.array(np.asarray(dJ_du) * system.fields.free, dtype=wp.vec3d, device=system.device)
    lam, _ = solve(carry_zero_blocks([A], warp.sparse.bsr_transposed(A)), rhs, linear_solver)
    system.mask(lam)
    return lam


@leaves_corrections
@at_step_of_state
def accumulate_parameter_gradients(system: System, state: State, lam: wp.array, dJ_du=None) -> None:
    """Add lambda . dR/dp to the `.grad` of every parameter array.

    One reverse pass of the forward `update` and `residual` kernels. Adds to
    what is already in `.grad`, as a Warp reverse pass does, and leaves the
    gradients of the terms' work arrays at zero.

    A parameter of a prescribed condition (the `scale` of a `normal
    displacement`) is not read by the residual: it moves the prescribed
    components u_p, and through them the free ones. With R_f(u_f, u_p) = 0,

        dJ/du_p = (direct) dJ/du_p + lambda . dR/du_p,

    and the second part comes out of the same reverse pass as the gradient
    of the displacement. `dJ_du` is the direct part, the (n, 3) derivative
    the adjoint solve was given; without it only the second part is added.
    """
    params = system.parameters()
    prescribed = bool(system.fields.parameters)
    if prescribed:
        # The same state with a displacement the tape gives a gradient to.
        trial = state.at(wp.clone(state.u, requires_grad=True))
    else:
        trial = state
    inner = wp.Tape()
    with inner:
        update_holding(system, trial, state)
        R = system.residual(trial, requires_grad=True)
    inner.backward(grads={R: lam})
    totals = {key: wp.clone(array.grad) for key, array in params.items()}
    g = trial.u.grad.numpy().copy() if prescribed else None
    inner.zero()  # clears the work arrays, and the parameters with them
    for key, array in params.items():
        wp.copy(array.grad, totals[key])
    if prescribed:
        if dJ_du is not None:
            g += np.asarray(dJ_du, dtype=np.float64)
        add_prescribed_parameter_gradients(system, state.time, g)


def add_prescribed_parameter_gradients(system: System, time: float, g: np.ndarray, totals: dict | None = None) -> None:
    """Add the gradients of the parameters of the prescribed conditions
    (FieldTable.prescribed_parameter_gradients) to the `.grad` of their
    arrays, or to `totals` (name -> host array) if given."""
    for name, value in system.fields.prescribed_parameter_gradients(system.model, time, g).items():
        if totals is not None:
            totals[name] += value
        else:
            array = system.fields.parameters[name]
            array.grad.assign(array.grad.numpy() + value)


@leaves_corrections
@at_step_of_state
def parameter_gradient(
    system: System,
    state: State,
    dJ_du: np.ndarray,
    linear_solver: str = "auto",
    exact: bool = True,
    dJ_dX=None,
):
    """dJ/dp for every parameter array of the system, at a converged state.

    dJ_du: (n_entries, 3) derivative of the output with respect to the
    solution. Returns (gradients, lambda): a dict keyed like
    `system.parameters()`, and the adjoint solution on the host.
    exact=False uses the tangent Newton uses; it exists only so a test can
    show that the gradient is then wrong.

    The system is set to the analysis step of the State (`State.step`) and
    back: a State made by hand for a later step must carry its index.

    For a State of a static step. One of a dynamic step is refused: the
    tangent there is that of the time step, with the mass, which serves one
    step of the reverse sweep (`over_steps.run_gradient`). For a dynamic end
    state that is at rest, see `equilibrium_gradient`.

    dJ_dX: with the undeformed node positions as a parameter
    (`System.follow_node_positions`), and required then: the derivative of
    the output with respect to `node_position` at fixed displacements, (rows,
    3) or 0. An output that reads a current position x = X + u has the one
    dJ/dx in both dJ_du and dJ_dX; one of the displacements alone has 0. It
    is added to the gradient, which without it would be wrong and not say so.
    """
    if system.time_integration is not None and (state.v is not None or state.dt > 0.0):
        raise NotImplementedError(
            "parameter_gradient is for a state of a static step: at a dynamic one the tangent is that of the time step, "
            "with the mass. Use sensitivity.over_steps.run_gradient with every state of the run, or, for an end state "
            "at rest, sensitivity.adjoint.equilibrium_gradient"
        )
    positions = system.node_positions
    if (positions is None) != (dJ_dX is None):
        raise ValueError(
            "parameter_gradient: dJ_dX, the derivative of the output with respect to the undeformed node positions at "
            "fixed displacements (0 for an output of the displacements alone), "
            + ("is for a system with follow_node_positions" if positions is None else "must be given")
        )
    if positions is not None:
        positions.check()
        direct = positions.direct(dJ_dX)
    params = system.parameters()
    for array in params.values():
        array.grad.zero_()
    lam = adjoint_solve(system, state, dJ_du, linear_solver, exact)
    accumulate_parameter_gradients(system, state, lam, dJ_du)
    gradients = {key: array.grad.numpy().copy() for key, array in params.items()}
    if positions is not None:
        gradients[KEY] += direct
    for array in params.values():
        array.grad.zero_()
    return gradients, lam.numpy()


@leaves_corrections
@at_step_of_state
def equilibrium_gradient(system: System, state: State, dJ_du: np.ndarray, linear_solver: str = "auto"):
    """dJ/dp at a state of a dynamic step that is at rest, as the gradient
    of the static equilibrium there: one adjoint solve in place of a reverse
    sweep over the run (`over_steps.run_gradient`).

    `parameter_gradient` refuses such a State. The tangent of a dynamic
    step is that of the time step, K + alpha_m M / (beta dt^2) plus the mass
    damping part, which is the right matrix for one step of the reverse
    sweep and not for an equilibrium: used at the last state alone it gives
    a wrong gradient, however settled the state is. Here the
    system is taken without time integration and the state without velocity
    and acceleration, so the tangent is the static stiffness and the
    residual the static one.

    Valid where the run has come to rest at `state` (`rest_measures` of
    analysis/restart.py) at an equilibrium the parameters move smoothly; the
    static stiffness must not be singular there (a slack member that holds a
    node alone, a part that only inertia holds). Mass and mass damping have
    no gradient at an equilibrium, and get none.

    The anchors and multipliers of a tied or sticky interface are held at
    those of `state`, which must have its restart record (`hold_history`).
    With augmentation the gradient is therefore not that of an equilibrium
    augmented again.

    Returns (gradients, lambda), as `parameter_gradient`.
    """
    refuse_followed(system, "equilibrium_gradient")
    time_integration = system.time_integration
    try:
        system.time_integration = None
        # `v_material`: for the refusal of a static state that holds a mass
        # damping force from a dynamic step before. None at a dynamic one.
        # `restart`: the anchors and the corrections it was solved with.
        at_rest = State(state.time, state.u, step=state.step, v_material=state.v_material, restart=state.restart)
        return parameter_gradient(system, at_rest, dJ_du, linear_solver)
    finally:
        system.time_integration = time_integration


def _active_tape():
    # Warp 1.20.1 has no public way to ask whether a tape is recording.
    try:
        return wp._src.context.runtime.tape
    except AttributeError:
        return None


def solve_on_tape(system: System, tape: wp.Tape, linear_solver: str = "auto") -> State:
    """Run the model and put the solve on `tape` as one differentiable step.

    Returns the final State; its `u` has requires_grad. In the reverse pass
    of `tape`, whatever gradient has reached `u` is turned into gradients of
    the system's parameter arrays by one adjoint solve and one reverse pass
    of the residual. The Newton iterations are not recorded.

        tape = wp.Tape()
        with tape:
            wp.launch(design_to_pressure, ...)      # optional, upstream
        state = solve_on_tape(system, tape)
        with tape:
            wp.launch(output_kernel, inputs=[state.u], outputs=[loss])
        tape.backward(loss)                          # gradients everywhere

    Call it outside a `with tape:` block, so the forward iterations are not
    recorded. A model whose last step is dynamic is refused before it runs:
    `over_steps.run_gradient` differentiates such a run, and
    `equilibrium_gradient` its end state where that is at rest.
    """
    # A pivoting other than AUTO is for the forward run only (cudss.PIVOT).
    refuse_gradient_without_pivoting("solve_on_tape")
    refuse_followed(system, "solve_on_tape")
    from ..analysis.steps import run

    if _active_tape() is not None:
        raise RuntimeError("solve_on_tape must be called outside a `with tape:` block")
    dynamic = system.step_time_integration or [system.time_integration]
    if dynamic[-1] is not None:
        # The State put on the tape has the displacement only, so the reverse
        # pass would give the gradient of a static equilibrium there, which
        # is not that of a run still in motion.
        raise NotImplementedError(
            "solve_on_tape is for a run whose last step is static: a dynamic end state depends on the steps before it, "
            "which one adjoint solve does not follow. Use sensitivity.over_steps.run_gradient with every state of the "
            "run, or, for an end state at rest, sensitivity.adjoint.equilibrium_gradient"
        )
    _, states = run(system, linear_solver=linear_solver, keep_states=True)
    final = states[-1]
    # With the velocity a dynamic step left, where there is one: the adjoint
    # refuses a mass damping load that reads it, and must be able to see it.
    out = State(final.time, wp.clone(final.u, requires_grad=True), step=final.step, v_material=final.v_material)

    @leaves_corrections
    def reverse(system):
        hold_corrections(system, final)  # `out` has no record
        dJ_du = out.u.grad.numpy().copy()
        lam = adjoint_solve(system, out, dJ_du, linear_solver)
        accumulate_parameter_gradients(system, out, lam, dJ_du)

    tape.record_func(lambda: reverse(system), arrays=[out.u, *system.parameters().values()])
    return out
