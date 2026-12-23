# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Recover the chord rest lengths of the open mitral input from a closed
shape, by a Levenberg-Marquardt fit with the Jacobian of the forward sweep.

The input is the one of mitral_closure.py (FEBio model repository, project
134): 7,200 quad4 shells, 100 chord springs, pressure, mass damping,
leaflet self-contact, dynamic; run here with the smooth contact tier and
the solver tolerance tightened to `dtol` 1e-6, so that the differences of
two closures are those of the lengths and not of the convergence.

1. A target: the closure with every chord rest length changed by a random
   amount within 3 percent. Its displacements at the end of the run are
   kept.
2. A fit from the lengths of the input: each iteration is one closure and
   one forward sweep for all 100 lengths (sensitivity/forward.py, with the
   chord term alone differenced and the chords sharing evaluations), then a
   Levenberg-Marquardt step (sensitivity/fit.py).
3. What was recovered: the lengths the closed shape sees, and those it does
   not (chords whose column of the Jacobian is zero stay where they
   started).

The target is the model's own result. That is the best case for a fit:
with a target from an image the misfit would not reach zero. The Jacobian
holds the contact pairs and the side of the corner of each chord's law as
each closure found them (docs/design/sensitivity.md, decision S3). No
clinical conclusion is drawn from one model.

The run is not on the `febio_warp` preset. With the contact option alone, as
here, the gradient of closure_gradient.py grew to 1e39 at the input's own
`dtol`; whether that can happen at 1e-6 has not been examined.

    uv run examples/valve/fit_chord_lengths.py [device] [most closures]

It needs a CUDA device and the optional "cudss" solver. About two to four
minutes per iteration on a Quadro RTX 8000.
"""

import pathlib
import sys
import time

import numpy as np
import warp as wp

from febio_warp.analysis.steps import build_system, run
from febio_warp.assembly.system import SolveError
from febio_warp.io import read_feb
from febio_warp.sensitivity.fit import levenberg_marquardt
from febio_warp.sensitivity.forward import run_sensitivity, unit_directions

ROOT = pathlib.Path(__file__).resolve().parents[2]
CASE = ROOT / "references" / "febio" / "originals" / "cardiofem" / "valve_pressurization"
CHANGE = 0.03  # the largest relative change of a rest length in the target


def main(device="cuda:0", most=7, log=print):
    wp.config.quiet = True
    model = read_feb(CASE / "mitral_p2prolapse.feb")
    model.steps[0].control.child("solver").set("dtol", 1e-6)
    system = build_system(model, device=device, contact="smooth")
    parameters = system.parameters()
    keys = [key for key in parameters if key.endswith(".rest_length")]
    base = {key: parameters[key].numpy().copy() for key in keys}
    sizes = [len(base[key]) for key in keys]
    directions, labels = unit_directions(system, keys)
    for direction, (key, index) in zip(directions, labels):
        direction[key] *= base[key][index]  # the unknowns are relative lengths
    seconds = {"closures": 0.0, "sweeps": 0.0}

    def closure(x):
        for key, part in zip(keys, np.split(x, np.cumsum(sizes)[:-1])):
            parameters[key].assign(base[key] * part)
        start = time.perf_counter()
        try:
            return run(system, linear_solver="cudss", keep_states=True)[1]
        finally:
            seconds["closures"] += time.perf_counter() - start

    rng = np.random.default_rng(0)
    truth = 1.0 + CHANGE * rng.uniform(-1.0, 1.0, size=sum(sizes))
    target = closure(truth)[-1].u.numpy().copy()
    log(f"{3 * system.n} unknowns, {len(truth)} chord rest lengths; target closure {seconds['closures']:.0f} s")

    def evaluate(x):
        try:
            states = closure(x)
        except SolveError:
            # A closure that fails is a step too far: refused by the fit.
            return np.full(target.size, 1e30), None
        # Said for every closure, taken or refused, so that a run that is
        # stopped has told how far the lengths were.
        off = abs(x - truth)
        log(f"    closure with lengths off by at most {off.max():.2e} (median {np.median(off):.2e})")
        return states[-1].u.numpy() - target, states

    last = {}

    def jacobian(states):
        start = time.perf_counter()
        columns = run_sensitivity(system, states, directions, "cudss", local=True)[-1]
        seconds["sweeps"] += time.perf_counter() - start
        last["J"] = columns.reshape(len(directions), -1).T
        return last["J"]

    start = time.perf_counter()
    result = levenberg_marquardt(
        evaluate,
        jacobian,
        np.ones(len(truth)),
        bounds=(1.0 - 2.0 * CHANGE, 1.0 + 2.0 * CHANGE),
        max_evaluations=most,
        misfit_tolerance=1e-14,
        log=lambda line: log(f"  {line} ({time.perf_counter() - start:.0f} s)"),
    )
    total = time.perf_counter() - start
    for key in keys:
        parameters[key].assign(base[key])

    norms = np.linalg.norm(last["J"], axis=0)
    seen = norms > 1e-8 * norms.max()
    error = abs(result.x - truth)
    start_error = abs(1.0 - truth)
    log(
        f"fit: {result.evaluations} closures and {result.jacobians} sweeps in {total:.0f} s "
        f"(closures {seconds['closures']:.0f} s with the target's, sweeps {seconds['sweeps']:.0f} s); ended by: "
        f"{result.converged or 'the iteration limit'}"
    )
    log(f"misfit: {result.misfit / result.history[0][0]:.2e} of the start")
    log(
        f"the {int(seen.sum())} lengths the closed shape sees: off by at most {start_error[seen].max():.2e} at the start, "
        f"{error[seen].max():.2e} at the end (median {np.median(error[seen]):.2e})"
    )
    if (~seen).any():
        log(
            f"the {int((~seen).sum())} it does not see (zero columns of the Jacobian): left where they started, "
            f"off by at most {error[~seen].max():.2e}"
        )
    s = np.linalg.svd(last["J"][:, seen], compute_uv=False)
    log(f"singular values of the last Jacobian over the lengths it sees: {s[0]:.3g} down to {s[-1]:.3g}")
    log(
        f"a Jacobian by finite differences of runs would take {len(truth)} more closures per iteration: about "
        f"{len(truth) * seconds['closures'] / (result.evaluations + 1) / 3600.0:.1f} hours each here"
    )
    return result, error, seen


if __name__ == "__main__":
    args = sys.argv[1:]
    main(device=args[0] if args else "cuda:0", most=int(args[1]) if len(args) > 1 else 7)
