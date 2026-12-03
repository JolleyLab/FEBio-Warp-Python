"""Gradients of an output with respect to parameters, through equilibrium.

TEMPLATE (run path draft, November 2026). Structure for discussion, not final.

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
    Static equilibrium at the final state of a path-independent model.
    Outputs that read parameters or point data directly (a stress, say) need
    the explicit term dJ/dp, which is not wired here. Gradients through the
    steps of a dynamic run, also with contact, and through the history of
    a material are in over_steps.py (docs/design/sensitivity.md).
"""

from __future__ import annotations

import numpy as np
import warp as wp
import warp.sparse

from ..assembly.system import State, System
from ..solvers.linear.warp_linear import solve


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
    if system.fields.relative_in_a_step():
        # The target of such a condition is the state its step starts from
        # plus its value: a dependence on an earlier state that neither the
        # adjoint of one state nor the sweep over steps follows yet.
        raise NotImplementedError(
            "gradients through a prescribed condition with relative = 1 that is declared in a later step are "
            "not built (its offset is the state the step starts from)"
        )
    if state.v_material is not None:
        # A static step after a dynamic one (analysis/dynamics.py,
        # `static_predictor`): the residual may read a velocity that
        # earlier states set, a dependence no sweep follows yet.
        raise NotImplementedError(
            "gradients through a static step that follows a dynamic one are not built: its state carries the velocity "
            "the dynamic step left (State.v_material), which a mass damping load reads"
        )
    if getattr(system, "reduction", None) is not None:
        raise NotImplementedError(
            "gradients through a system with dependent entries (a rigid body with unknowns, a linear "
            "constraint) are not built: the adjoint solution is not spread to the dependent entries"
        )
    for term in system.terms:
        # A term with state that an update changes (the attachments of sticky
        # contact) would be brought to this state with the history of
        # another: refused until the State carries that history.
        if not getattr(term, "adjoint_ready", True):
            raise NotImplementedError(
                f"{term.name!r}: gradients through this term are not built (its history is not kept per state)"
            )
        if getattr(term, "history", False) and not through_history:
            raise NotImplementedError(
                f"{term.name!r}: its material has history, so the gradient at one state is not the gradient of "
                "the run; use sensitivity.over_steps.run_gradient with every state of the run"
            )
    ti = system.time_integration
    if ti is not None and ti.alpha_f != 1.0 and state.v is not None and state.dt > 0.0:
        if state.u_alpha is None:
            # A State that did not come from a time step of this run (read
            # from a file, or made by hand): the domains would be linearized
            # at the end of the step and not where the run evaluated them.
            raise ValueError(
                "a state of a dynamic step with alpha_f below 1 needs the configuration its domains were "
                "evaluated at (State.u_alpha): take the State from run(system, keep_states=True)"
            )
        if ti.alpha_f == 0.5 and any(getattr(term, "midpoint_correction", False) for term in system.terms):
            # FEBio's stress correction of the midpoint rule
            # (elements/brick_domain.py, `update_midpoint`). FEBio's tangent
            # leaves it out, and its derivative is not built here, so there
            # is no exact tangent to solve the adjoint with.
            raise NotImplementedError(
                "gradients through a dynamic step at alpha_f = 1/2 (rhoi = 1) are not built: the derivative of "
                "FEBio's energy-conserving stress correction is not in the tangent. rhoi below 1 has gradients"
            )
    system.update(state)
    system.tangent(state, exact=exact)
    A = system.constrained_matrix()
    rhs = wp.array(np.asarray(dJ_du) * system.fields.free, dtype=wp.vec3d, device=system.device)
    lam, _ = solve(warp.sparse.bsr_transposed(A), rhs, linear_solver)
    system.mask(lam)
    return lam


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
        system.update(trial)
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


def parameter_gradient(
    system: System,
    state: State,
    dJ_du: np.ndarray,
    linear_solver: str = "auto",
    exact: bool = True,
):
    """dJ/dp for every parameter array of the system, at a converged state.

    dJ_du: (n_entries, 3) derivative of the output with respect to the
    solution. Returns (gradients, lambda): a dict keyed like
    `system.parameters()`, and the adjoint solution on the host.
    exact=False uses the tangent Newton uses; it exists only so a test can
    show that the gradient is then wrong.

    For a state of a static step. With a state of a dynamic step the tangent
    is that of the time step (with the mass), which serves one step of the
    reverse sweep; for the gradient at a dynamic end state that is at rest,
    see `equilibrium_gradient`.
    """
    params = system.parameters()
    for array in params.values():
        array.grad.zero_()
    lam = adjoint_solve(system, state, dJ_du, linear_solver, exact)
    accumulate_parameter_gradients(system, state, lam, dJ_du)
    gradients = {key: array.grad.numpy().copy() for key, array in params.items()}
    for array in params.values():
        array.grad.zero_()
    return gradients, lam.numpy()


def equilibrium_gradient(system: System, state: State, dJ_du: np.ndarray, linear_solver: str = "auto"):
    """dJ/dp at a state of a dynamic step that is at rest, as the gradient
    of the static equilibrium there: one adjoint solve in place of a reverse
    sweep over the run (`over_steps.run_gradient`).

    `parameter_gradient` linearizes the system as it is set. In a dynamic
    step its tangent is that of the time step, K + alpha_m M / (beta dt^2)
    plus the mass damping part, which is the right matrix for one step of
    the reverse sweep and not for an equilibrium: used at the last state
    alone it gives a wrong gradient, however settled the state is. Here the
    system is taken without time integration and the state without velocity
    and acceleration, so the tangent is the static stiffness and the
    residual the static one.

    Valid where the run has come to rest at `state` (`rest_measures` of
    analysis/restart.py) at an equilibrium the parameters move smoothly; the
    static stiffness must not be singular there (a slack member that holds a
    node alone, a part that only inertia holds). Mass and mass damping have
    no gradient at an equilibrium, and get none.

    Returns (gradients, lambda), as `parameter_gradient`.
    """
    system.set_step(state.step)
    time_integration = system.time_integration
    try:
        system.time_integration = None
        at_rest = State(state.time, state.u, step=state.step)
        return parameter_gradient(system, at_rest, dJ_du, linear_solver)
    finally:
        system.time_integration = time_integration


def _active_tape():
    # Warp 1.19 has no public way to ask whether a tape is recording.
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
    recorded.
    """
    from ..analysis.steps import run

    if _active_tape() is not None:
        raise RuntimeError("solve_on_tape must be called outside a `with tape:` block")
    _, states = run(system, linear_solver=linear_solver, keep_states=True)
    final = states[-1]
    out = State(final.time, wp.clone(final.u, requires_grad=True))

    def backward():
        dJ_du = out.u.grad.numpy().copy()
        lam = adjoint_solve(system, out, dJ_du, linear_solver)
        accumulate_parameter_gradients(system, out, lam, dJ_du)

    tape.record_func(backward, arrays=[out.u, *system.parameters().values()])
    return out
