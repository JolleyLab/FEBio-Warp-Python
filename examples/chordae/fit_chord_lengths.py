# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Recover chord rest lengths from a target shape by a Levenberg-Marquardt
fit with the Jacobian of the forward sensitivities.

The problem is that of recover_chord_lengths.py, with the same model
(references/small_meshes/shell_patch_truss_chords.feb: nine quad4 shells
held by four truss chords), the same target (the model run with the rest
lengths changed by a few percent) and the same bounds. There the misfit is
minimized with its gradient, from one adjoint solve per evaluation. Here
the fit has the whole Jacobian of the nodal displacements with respect to
the four rest lengths, from one factorization and four substitutions at the
converged state (sensitivity/forward.py), and takes Levenberg-Marquardt
steps with it (sensitivity/fit.py).

FEBio's optimization module is Levenberg-Marquardt with a Jacobian from
finite differences of whole runs, by our reading of FEBioOpt: one more run
per parameter and iteration. `compare` counts the three ways on this
problem.

The target is the model's own result, so the fit can be exact and its
convergence is the best case. With a target from an image the misfit would
not reach zero, and whether lengths are identifiable on a real valve is not
examined here.

    uv run examples/chordae/fit_chord_lengths.py [device]
"""

import importlib.util
import pathlib
import sys

import numpy as np
import warp as wp

from warp_febio.analysis.steps import build_system, run
from warp_febio.io import read_feb
from warp_febio.sensitivity.fit import levenberg_marquardt
from warp_febio.sensitivity.forward import displacement_jacobian, unit_directions

ROOT = pathlib.Path(__file__).resolve().parents[2]
INPUT = ROOT / "references" / "small_meshes" / "shell_patch_truss_chords.feb"
# Relative change of the four rest lengths that defines the target, as in
# recover_chord_lengths.py.
CHANGE = np.array([0.03, -0.02, 0.05, -0.03])


def problem(device=None):
    """The system, its chords, the geometric lengths, and the residuals of a
    set of relative lengths with the states of that run."""
    wp.config.quiet = True
    system = build_system(read_feb(INPUT), device=device)
    chords = next(t for t in system.terms if getattr(t, "element_type", "") == "line2")
    geometric = chords.rest_length.numpy().copy()

    def solve(x):
        chords.rest_length.assign(geometric * x)
        return run(system, keep_states=True)[1]

    target_states = solve(1.0 + CHANGE)
    target = target_states[-1].u.numpy().copy()
    tension = chords.axial_force(target_states[-1]).numpy().copy()

    def evaluate(x):
        states = solve(x)
        return states[-1].u.numpy() - target, states

    return system, chords, geometric, evaluate, tension


def fit(device=None, damping=1e-3, log=None):
    """Returns (FitResult, error of the lengths, error of the tensions),
    the errors relative and the largest over the four chords."""
    system, chords, geometric, evaluate, tension = problem(device)
    key = f"{chords.name}.rest_length"
    directions, _ = unit_directions(system, [key])
    for direction, length in zip(directions, geometric):
        direction[key] *= length  # the unknowns are the lengths relative to the geometric ones

    def jacobian(states):
        return displacement_jacobian(system, states, directions)

    result = levenberg_marquardt(evaluate, jacobian, np.ones(4), bounds=(0.9, 1.1), damping=damping, log=log)
    _, states = evaluate(result.x)
    fitted = chords.axial_force(states[-1]).numpy()
    chords.rest_length.assign(geometric)
    return result, abs(result.x / (1.0 + CHANGE) - 1.0).max(), abs(fitted / tension - 1.0).max()


def compare(device=None, log=print):
    """The fit three ways, with what each took."""
    result, lengths, tensions = fit(device)
    log(
        f"Levenberg-Marquardt with the forward Jacobian: {result.evaluations} runs and {result.jacobians} Jacobians; "
        f"lengths to {lengths:.1e}, tensions to {tensions:.1e}"
    )
    for misfit, evaluations in result.history:
        log(f"  after {evaluations} runs: misfit {misfit / result.history[0][0]:.2e} of the start")

    # The gradient of the misfit from an adjoint solve, with L-BFGS-B.
    spec = importlib.util.spec_from_file_location(
        "recover", pathlib.Path(__file__).with_name("recover_chord_lengths.py")
    )
    recover = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(recover)
    true_lengths, fitted_lengths, _, _, evaluations = recover.recover(device, log=lambda *_: None)
    log(
        f"adjoint gradient with L-BFGS-B (recover_chord_lengths.py): {evaluations} evaluations, each a run and an "
        f"adjoint solve; lengths to {abs(fitted_lengths / true_lengths - 1.0).max():.1e}"
    )

    # A Jacobian by finite differences of runs: one more run per parameter.
    from scipy.optimize import least_squares

    system, chords, geometric, evaluate, _ = problem(device)
    runs = [0]

    def residuals(x):
        runs[0] += 1
        return evaluate(x)[0].reshape(-1)

    by_differences = least_squares(residuals, np.ones(4), jac="2-point", bounds=(0.9, 1.1), xtol=1e-14, gtol=1e-14)
    chords.rest_length.assign(geometric)
    log(
        f"Jacobian by finite differences of runs (SciPy least_squares): {runs[0]} runs; lengths to "
        f"{abs(by_differences.x / (1.0 + CHANGE) - 1.0).max():.1e}"
    )
    return result.evaluations, evaluations, runs[0]


if __name__ == "__main__":
    compare(sys.argv[1] if len(sys.argv) > 1 else None)
