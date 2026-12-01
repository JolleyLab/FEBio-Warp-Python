# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A least-squares fit with the Jacobian of the forward sensitivities.

TEMPLATE (fits with a Jacobian, December 2026). Structure for discussion,
not final. Design note: docs/design/sensitivity.md, section 13.

FEBio counterpart: the Levenberg-Marquardt method of its optimization
module (FEBioOpt, `FELMOptimizeMethod`), which builds the Jacobian by
finite differences of whole runs, by our reading of its source. Here the
Jacobian is given by the caller, who has it from one forward sweep
(sensitivity/forward.py), so an iteration costs one run and one sweep
whatever the number of parameters.

The method
    For residuals r(x) with Jacobian J, the step d of Levenberg (1944) and
    Marquardt (1963) solves

        (J^T J + mu D) d = -J^T r,        D = diag(J^T J)

    and is taken if it lowers |r|^2; mu is then lowered, and raised
    otherwise. With mu = 0 it is the Gauss-Newton step. Where a column of J
    is zero (a parameter the outputs do not see at this point), D is given
    a small floor so that the system can be solved and that parameter
    stays where it is.

This is a plain implementation for a few to a few hundred unknowns with a
dense J^T J on the host. It is not a replacement for a library; it is here
so that the examples and tests need none.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class FitResult:
    """What `levenberg_marquardt` returns.

    `x` is the best point found and `misfit` half the sum of squares
    there; `evaluations` and `jacobians` count the calls made;
    `history` has one (misfit, evaluations so far) per accepted step, the
    start first; `converged` says which test ended the fit, or "" if the
    iteration limit did.
    """

    x: np.ndarray
    misfit: float
    evaluations: int
    jacobians: int
    history: list = field(default_factory=list)
    converged: str = ""


def levenberg_marquardt(
    evaluate,
    jacobian,
    x0,
    bounds=None,
    damping: float = 1e-3,
    max_iterations: int = 50,
    max_evaluations: int | None = None,
    misfit_tolerance: float = 1e-22,
    step_tolerance: float = 1e-12,
    log=None,
) -> FitResult:
    """Minimize half the sum of squares of residuals r(x).

    Args:
        evaluate: A callable of x that returns (r, handle): the residuals as
            an array of any shape, and whatever `jacobian` needs to
            differentiate at that point (the states of the run, say).
        jacobian: A callable of the handle that returns J, (residuals,
            unknowns), the derivative of the flattened residuals.
        x0: The start.
        bounds: (lower, upper), numbers or arrays, or None. A step is cut
            back to the bounds component by component.
        damping: The first mu; 0 for Gauss-Newton steps while they lower
            the misfit.
        max_iterations: Accepted steps at most.
        max_evaluations: Calls of `evaluate` at most, or None. Each refused
            step is a call, and near the floor of a noisy misfit many can
            be refused in a row: where a call is a long run, set this.
        misfit_tolerance: Stop when the misfit is below this fraction of
            the misfit at the start.
        step_tolerance: Stop when no component of an accepted step is
            larger than this.
        log: Optional callable for one line per accepted step.

    Returns:
        A FitResult.
    """
    x = np.array(x0, dtype=np.float64)
    count = {"evaluations": 0, "jacobians": 0}

    def residuals(point):
        count["evaluations"] += 1
        r, handle = evaluate(point)
        return np.asarray(r, dtype=np.float64).reshape(-1), handle

    r, handle = residuals(x)
    f = start = 0.5 * float(r @ r)
    history = [(f, 1)]
    mu, converged = float(damping), ""
    if start == 0.0:
        return FitResult(x, f, 1, 0, history, "misfit")
    for iteration in range(1, max_iterations + 1):
        J = np.asarray(jacobian(handle), dtype=np.float64)
        count["jacobians"] += 1
        g, H = J.T @ r, J.T @ J
        diagonal = np.diag(H).copy()
        # A parameter the residuals do not see here has a zero column: its
        # row and column of J^T J are zero and so is its entry of J^T r. A
        # number on its diagonal makes the system solvable and leaves the
        # parameter where it is.
        blind = diagonal <= 1e-14 * diagonal.max()
        held = np.diag(np.where(blind, max(diagonal.max(), 1e-300), 0.0))
        step = None
        while True:
            lifted = H + mu * np.diag(np.where(blind, 0.0, diagonal)) + held
            trial = x + np.linalg.solve(lifted, -g)
            if bounds is not None:
                trial = np.clip(trial, bounds[0], bounds[1])
            rt, ht = residuals(trial)
            ft = 0.5 * float(rt @ rt)
            if ft < f:
                step, x, r, handle, f = trial - x, trial, rt, ht, ft
                mu /= 3.0
                break
            mu = 4.0 * mu if mu > 0.0 else 1e-3
            if mu > 1e10 or (max_evaluations is not None and count["evaluations"] >= max_evaluations):
                break
        if step is None:
            spent = max_evaluations is not None and count["evaluations"] >= max_evaluations
            converged = "the evaluations allowed are spent" if spent else "no step lowers the misfit"
            break
        history.append((f, count["evaluations"]))
        if log is not None:
            log(f"step {iteration}: misfit {f / start:.3e} of the start, {count['evaluations']} evaluations")
        if f <= misfit_tolerance * start:
            converged = "misfit"
            break
        if abs(step).max() <= step_tolerance:
            converged = "step"
            break
        if max_evaluations is not None and count["evaluations"] >= max_evaluations:
            converged = "the evaluations allowed are spent"
            break
    return FitResult(x, f, count["evaluations"], count["jacobians"], history, converged)
