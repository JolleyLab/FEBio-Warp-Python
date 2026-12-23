"""Finite-difference check of adjoint gradients, for any system.

Design note: docs/design/sensitivity.md, section 2.

Every term lists its differentiable parameter arrays (`Term.parameters()`).
This check walks all of them, so a new term is covered by the same call
with no change here: perturb each parameter, run the model again, and
compare the central difference with the adjoint gradient.

It runs the whole model twice per parameter, so it is for small cases. The
standing case is references/single_element/hex8_pressure.feb.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..analysis.restart import equilibrate
from ..analysis.steps import run
from ..assembly.node_positions import refuse_followed
from .adjoint import equilibrium_gradient, parameter_gradient
from .over_steps import run_gradient


@dataclass
class GradientRow:
    parameter: str  # key of System.parameters()
    index: tuple  # position within that array
    value: float
    adjoint: float
    finite_difference: float

    @property
    def relative_error(self) -> float:
        scale = max(abs(self.finite_difference), abs(self.adjoint), 1e-300)
        return abs(self.adjoint - self.finite_difference) / scale


def check_parameter_gradients(
    system, output, rel_step: float = 1e-5, linear_solver: str = "auto", parameters=None, entries=None
) -> list:
    """Adjoint against central differences for every parameter of `system`.

    output(u) -> (J, dJ_du), with u and dJ_du as (n_entries, 3) host arrays:
    a scalar output of the final state and its derivative. A static run is
    differentiated at its final state, a dynamic one through all its steps.
    The central differences run the model with the steps the automatic time
    stepper chooses, so a dynamic case for this check should have fixed
    steps.

    parameters: keys of System.parameters() to check, or None for all of
    them. entries: how many scalars of each parameter array to check (the
    first ones), or None for all. Each scalar costs two runs of the model,
    so a quick test checks a few and the comprehensive tier checks every one.
    Returns one GradientRow per scalar parameter checked.
    """

    refuse_followed(system, "check_parameter_gradients")

    def states():
        return run(system, linear_solver=linear_solver, keep_states=True)[1]

    def final(_=None):
        return states()[-1]

    kept = states()
    state = kept[-1]
    _, dJ_du = output(state.u.numpy())
    if any(s.v is not None for s in kept):
        # A run with a dynamic step: the reverse sweep over its time steps
        # (over_steps.py).
        gradients = run_gradient(system, kept, {-1: dJ_du}, linear_solver)
    else:
        gradients, _ = parameter_gradient(system, state, dJ_du, linear_solver)

    known = system.parameters()
    if parameters is not None:
        unknown = [key for key in parameters if key not in known]
        if unknown:
            raise KeyError(f"not parameters of this system: {unknown}; it has {sorted(known)}")
    rows = []
    for key, array in known.items():
        if parameters is not None and key not in parameters:
            continue
        base = array.numpy().copy()
        for index in list(np.ndindex(base.shape))[:entries]:
            h = rel_step * max(abs(base[index]), 1e-3)
            values = []
            for sign in (1.0, -1.0):
                trial = base.copy()
                trial[index] += sign * h
                array.assign(trial)
                values.append(output(final().u.numpy())[0])
            array.assign(base)
            rows.append(
                GradientRow(
                    key,
                    index,
                    float(base[index]),
                    float(gradients[key][index]),
                    (values[0] - values[1]) / (2 * h),
                )
            )
    return rows


def check_equilibrium_gradients(
    system, state, output, rel_step: float = 1e-5, linear_solver: str = "auto", parameters=None, entries=None
) -> list:
    """Adjoint against central differences of the equilibrium at one kept
    State, with its history held: for a model with anchors (a tied or
    sticky interface), where the differences of the whole run would also
    move where the anchors were placed.

    The adjoint is `parameter_gradient` at `state`, or, for a State of a
    dynamic step, `equilibrium_gradient`: the differences are of the static
    equilibrium, and the tangent of a time step has the mass and the damping
    in it. Such a State must be at rest (`rest_measures`), or the two are
    not at the same place. Each difference solves the static equations again
    from `state` with the parameter changed (`equilibrate`), which starts
    from the anchors of `state` and, away from an event, ends with them. The
    two then answer the same question:
    how the equilibrium with these anchors moves with the parameter
    (decision S3 of docs/design/sensitivity.md). `check_parameter_gradients`
    answers the other one, how the end of the run moves.

    Arguments and rows as `check_parameter_gradients`. The system is left
    with its base parameters and at `state`.
    """
    refuse_followed(system, "check_equilibrium_gradients")
    _, dJ_du = output(state.u.numpy())
    system.set_step(state.step)
    gradient = parameter_gradient if system.time_integration is None else equilibrium_gradient
    gradients, _ = gradient(system, state, dJ_du, linear_solver)
    known = system.parameters()
    if parameters is not None:
        unknown = [key for key in parameters if key not in known]
        if unknown:
            raise KeyError(f"not parameters of this system: {unknown}; it has {sorted(known)}")
    rows = []
    for key, array in known.items():
        if parameters is not None and key not in parameters:
            continue
        base = array.numpy().copy()
        for index in list(np.ndindex(base.shape))[:entries]:
            h = rel_step * max(abs(base[index]), 1e-3)
            values = []
            for sign in (1.0, -1.0):
                trial = base.copy()
                trial[index] += sign * h
                array.assign(trial)
                moved, _ = equilibrate(system, state, method="static", linear_solver=linear_solver)
                values.append(output(moved.u.numpy())[0])
            array.assign(base)
            rows.append(
                GradientRow(
                    key, index, float(base[index]), float(gradients[key][index]), (values[0] - values[1]) / (2 * h)
                )
            )
    equilibrate(system, state, method="static", linear_solver=linear_solver)  # the terms back at `state`
    return rows
