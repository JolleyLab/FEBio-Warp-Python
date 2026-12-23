# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The Jacobian of the closed shape of the open mitral input with respect
to its chord rest lengths, by the forward sweep, timed against the reverse
sweep.

The input is the one of mitral_closure.py and closure_gradient.py (FEBio
model repository, project 134): 7,200 quad4 shells, 100 chord springs,
pressure, mass damping, leaflet self-contact, dynamic; run here on the
`febio_warp` preset (analysis/choices.py), with its smooth contact tier. Then:

1. One reverse sweep (sensitivity/over_steps.py) for one scalar output, a
   random weight on every displacement component at the end of the run: its
   gradient with respect to every parameter.
2. Forward sweeps (sensitivity/forward.py) for 1, 16 and all of the chord
   rest lengths: the derivative of every displacement at the end of the run
   with respect to each, with the right-hand sides of all directions going
   to cuDSS together. The chord term alone is differenced (`local=True`),
   once for all the chords that share no free node (`share`, the default).
3. The two are compared (the weight contracted with the forward columns
   against the gradient of the reverse sweep), and the singular values of
   the Jacobian are printed.

findings/2026-11-30_forward-sweep-cost-closure.md records an earlier run. On
this preset the closure takes 254 steps, and the columns agree with the reverse
sweep to 6e-12 of the largest gradient entry.

    uv run examples/valve/closure_jacobian.py [device] [largest number of directions]

It needs a CUDA device and the optional "cudss" solver
(solvers/linear/cudss.py). About 5 minutes on a Quadro RTX 8000.
"""

import pathlib
import sys
import time

import numpy as np
import warp as wp

from febio_warp.analysis.choices import FEBIO_WARP
from febio_warp.analysis.steps import build_system, run
from febio_warp.io import read_feb
from febio_warp.sensitivity import forward
from febio_warp.sensitivity.forward import run_sensitivity, unit_directions
from febio_warp.sensitivity.over_steps import run_gradient
from febio_warp.solvers.linear import cudss, warp_linear

ROOT = pathlib.Path(__file__).resolve().parents[2]
CASE = ROOT / "references" / "febio" / "originals" / "cardiofem" / "valve_pressurization"


def main(device="cuda:0", most=None, log=print):
    wp.config.quiet = True
    system = build_system(read_feb(CASE / "mitral_p2prolapse.feb"), device=device, **FEBIO_WARP)
    start = time.perf_counter()
    _, states = run(system, linear_solver="cudss", keep_states=True)
    log(f"{3 * system.n} unknowns; closure: {len(states) - 1} steps, {time.perf_counter() - start:.1f} s")

    weight = np.random.default_rng(0).normal(size=(system.n, 3))
    cudss.reset_stats()
    start = time.perf_counter()
    gradient = run_gradient(system, states, {-1: weight}, "cudss")
    log(
        f"reverse sweep, one output: {time.perf_counter() - start:.1f} s "
        f"({cudss.STATS['analyses']} analyses, {cudss.STATS['seconds_analysis']:.1f} s)"
    )

    keys = [key for key in system.parameters() if key.endswith(".rest_length")]
    directions, labels = unit_directions(system, keys)
    directions, labels = directions[:most], labels[:most]
    columns = None
    for count in sorted({1, min(16, len(directions)), len(directions)}):
        cudss.reset_stats()
        warp_linear.reset_stats()
        forward.reset_stats()
        start = time.perf_counter()
        columns = run_sensitivity(system, states, directions[:count], "cudss", local=True)[-1]
        log(
            f"forward sweep, {count} directions: {time.perf_counter() - start:.1f} s "
            f"(columns {forward.STATS['seconds_columns']:.1f} s in {forward.STATS['residual_evaluations']} evaluations "
            f"of the chord term; analysis and factorization "
            f"{warp_linear.STATS['seconds_factor']:.1f} s, {cudss.STATS['analyses']} analyses; "
            f"substitutions {warp_linear.STATS['seconds_back_solve']:.1f} s)"
        )

    scale = max(abs(gradient[key]).max() for key in keys)
    worst = max(
        abs(float((weight * columns[j]).sum()) - gradient[key][index]) / scale for j, (key, index) in enumerate(labels)
    )
    log(f"forward columns against the reverse sweep, largest difference of the largest gradient entry: {worst:.1e}")
    jacobian = columns.reshape(len(directions), -1).T
    s = np.linalg.svd(jacobian, compute_uv=False)
    log(f"Jacobian {jacobian.shape[0]} by {jacobian.shape[1]}; singular values, the largest five: {s[:5]}")
    log(
        f"  above 1e-2 of the largest: {int((s > 1e-2 * s[0]).sum())}; above 1e-8 of it: {int((s > 1e-8 * s[0]).sum())} "
        f"of {len(s)}"
    )
    return jacobian, s


if __name__ == "__main__":
    args = sys.argv[1:]
    main(device=args[0] if args else "cuda:0", most=int(args[1]) if len(args) > 1 else None)
