# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Run an input and check, at its last state, that the tangent the terms
assemble is the derivative of the residual.

    uv run tools/check_tangent.py INPUT.feb DEVICE LINEAR_SOLVER [options]

    LINEAR_SOLVER   a method of solvers/linear/warp_linear.py, for the run
    --contact       "smooth" (the default of a run) or "febio"
    --solids        "dedicated" (the default: hex8 and tet4 on the kernels of
                    the brick domain) or "warp.fem"
    --newton        check the tangent Newton uses in place of the exact one:
                    how far it is from the derivative
    --step H        the step of the differences, a displacement in the units
                    of the model (1e-6)
    --tape          compare with reverse passes of a `wp.Tape` over the
                    residual in place of differences: no step, and three
                    passes per group

It prints one line of JSON: the largest difference between an assembled
entry and its difference quotient relative to the largest entry, the block
it is in, and the count of residual evaluations against what one unknown at
a time would take. The entries are moved in groups that share no row of the
tangent's pattern (assembly/coloring.py), so the count does not grow with
the model. It is a tool, not a test: tests/test_tangent_coloring.py holds
what is verified.
"""

import argparse
import json
import sys
import time

import warp as wp

from febio_warp.analysis.steps import build_system, check_linear_solver, run
from febio_warp.assembly.coloring import check_tangent
from febio_warp.io import read_feb


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input")
    parser.add_argument("device")
    parser.add_argument("linear_solver")
    parser.add_argument("--contact", default="smooth")
    parser.add_argument("--solids", default="dedicated")
    parser.add_argument("--newton", action="store_true")
    parser.add_argument("--step", type=float, default=1e-6)
    parser.add_argument("--tape", action="store_true")
    args = parser.parse_args(argv)
    wp.config.quiet = True
    check_linear_solver(None, args.linear_solver)  # before the model is built
    system = build_system(read_feb(args.input), device=args.device, contact=args.contact, solids=args.solids)
    start = time.perf_counter()
    _, states = run(system, linear_solver=args.linear_solver, keep_states=True)
    seconds_run = time.perf_counter() - start
    state = states[-1]
    before = states[-2] if state.v is not None else None
    system.set_step(state.step)
    start = time.perf_counter()
    method = "tape" if args.tape else "differences"
    result = check_tangent(system, state, before, exact=not args.newton, h=args.step, method=method)
    out = {
        "input": args.input,
        "device": args.device,
        "solids": args.solids,
        "unknowns": 3 * system.n,
        "states": len(states) - 1,
        "seconds_run": round(seconds_run, 2),
        "tangent": "newton" if args.newton else "exact",
        "method": method,
        "relative_difference": result.relative,
        "block": result.block,
        "groups": result.groups,
        "evaluations": result.evaluations,
        "one_at_a_time": result.one_at_a_time,
        "seconds_check": round(time.perf_counter() - start, 2),
    }
    print(json.dumps(out))
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
