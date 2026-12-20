# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Measure one run of an input with a chosen Newton strategy and linear solver.

    uv run tools/measure_newton.py INPUT.feb DEVICE NONLINEAR [LINEAR_SOLVER] [options]

    NONLINEAR       "input", "newton" or "reuse" (analysis/choices.py)
    LINEAR_SOLVER   a method of solvers/linear/warp_linear.py; left out: the
                    linear preset's, else "auto"
    --linear-preset NAME   a linear preset of analysis/choices.py ("fp64",
                    "fp64-lazy", "fp32-copy-fp64-refine" or
                    "fp32-copy-fp64-auto", as
                    `--linear-preset` of a run); LINEAR_SOLVER,
                    --contact-pattern, --factor-dtype and --refine given
                    explicitly override it
    --contact-pattern   "pairs" or "neighbours" (analysis/choices.py)
    --preset NAME   the settings of a preset of analysis/choices.py
                    ("febio", "febio_4_13" or "febio_warp", as `--preset` of
                    a run), with NONLINEAR and any flag below given
                    explicitly overriding it. Without --preset or --febio,
                    each area takes the default of a run, except contact
    --contact       "smooth" (the default of this tool without --preset) or
                    "febio" (the default of a run: the interfaces as the
                    input has them)
    --febio         FEBio's value in every area but contact (which stays
                    --contact); `--preset febio` includes contact
    --solids        "dedicated" (the default of a run: hex8 and tet4 on the
                    kernels of the brick domain) or "warp.fem"
    --material-tangent   "febio" (the default of a run: a material's
                    tangent_scale applied) or "exact"; given, it also
                    overrides --febio
    --stop T        end time, if the run is to stop before the input's
    --solver NAME=VALUE   a setting of the input's solver block to change,
                    for example reform_each_time_step=0 or max_ups=20
                    (max_ups and the other settings of qn_method go there)
    --timing        also measure where the time goes; each reading waits for
                    the device, so the wall time of such a run is not the one
                    to quote. seconds_output is the copy of each converged
                    state to the host and its outputs (steps.collect: the
                    contact area, the intersection check and the other
                    results of a state)
    --deterministic Warp's deterministic mode (run to run) for every kernel,
                    with --max-records atomic writes allowed per thread (8:
                    a contact point writes to the nodes of its facet in a
                    loop, which Warp cannot bound when it compiles the kernel)
    --cudss-deterministic   cuDSS's deterministic mode
    --factor-dtype D  the precision of a cuDSS solver's factors: "float64"
                    (the default without a linear preset) or "float32"
                    (`run(factor_dtype=...)`)
    --refine N      steps of refinement in FP64 of every cuDSS back-solve,
                    0, 1 or auto (`run(refine=...)`); by default 1 with float32
                    factors and 0 with float64
    --max-records N see --deterministic
    --save FILE     the final displacement, stresses and principal strains,
                    and the iterations per step (.npz)
    --log           the converged, failed and reformed lines of the run, with
                    the time, on standard error
    --set PATH=VALUE  a module setting of the package, by its dotted path
                    under `febio_warp` (as `--set` of tools/ab_sweep.py), for
                    example `solvers.linear.cudss.MATCHING=AUTO`; set before
                    the model is built. VALUE is read as JSON where it parses,
                    else as text. May repeat

Prints one line of JSON: the preset and the choices the system was built
with, wall time, steps, iterations, residual evaluations, reformations,
cuDSS analyses, the seconds in factorization and back substitution as
solvers/linear/warp_linear.py times them (each waits for the device), the
seconds outside the solver (the wall time less those two: what is left when
cuDSS's own variance is taken out), and with --timing the seconds in
assembly, analysis, the quasi-Newton updates and the output of each state.
It is what the measurements of the linear-solve findings (findings/INDEX.md)
were made with. The cuDSS methods need nvmath-python and CuPy, which are not in the
project environment (see solvers/linear/cudss.py).
"""

import argparse
import importlib
import json
import sys
import time

import numpy as np
import warp as wp

from febio_warp.analysis.choices import LINEAR_PRESETS, choice


def module_settings(pairs) -> dict:
    """`--set` pairs as {dotted path under febio_warp: value}; VALUE is JSON where it parses."""
    out = {}
    for pair in pairs:
        key, eq, value = pair.partition("=")
        if not eq or "." not in key:
            raise SystemExit(f"measure_newton: --set takes PATH=VALUE with a dotted PATH, got {pair!r}")
        try:
            out[key] = json.loads(value)
        except ValueError:
            out[key] = value
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("input")
    parser.add_argument("device")
    parser.add_argument("nonlinear")
    parser.add_argument("linear_solver", nargs="?", default=None)
    parser.add_argument("--contact", default=None)
    parser.add_argument("--solids", default=None)
    preset = parser.add_mutually_exclusive_group()
    preset.add_argument("--preset", default=None, choices=["febio", "febio_4_13", "febio_warp"])
    preset.add_argument("--febio", action="store_true")
    parser.add_argument("--material-tangent", default=None)
    parser.add_argument("--stop", type=float, default=None)
    parser.add_argument("--solver", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--max-records", type=int, default=8)
    parser.add_argument("--cudss-deterministic", action="store_true")
    parser.add_argument("--linear-preset", default=None, choices=list(LINEAR_PRESETS))
    parser.add_argument("--contact-pattern", default=None, choices=list(choice("contact_pattern").values))
    parser.add_argument("--factor-dtype", default=None, choices=["float64", "float32"])
    parser.add_argument("--refine", type=lambda v: v if v == "auto" else int(v), default=None, choices=[0, 1, "auto"])
    parser.add_argument("--save", default=None)
    parser.add_argument("--log", action="store_true")
    parser.add_argument("--set", action="append", default=[], metavar="PATH=VALUE", dest="settings")
    args = parser.parse_args(argv)
    modules = module_settings(args.settings)  # a bad --set stops here, before anything is built

    wp.config.quiet = True
    if args.deterministic:
        # Before any kernel of the package is compiled.
        wp.config.deterministic = wp.DeterministicMode.RUN_TO_RUN
        wp.config.deterministic_max_records = args.max_records

    from febio_warp.analysis import steps
    from febio_warp.analysis.choices import DEFAULTS, FEBIO, PRESETS, linear_settings
    from febio_warp.analysis.steps import build_system, check_linear_solver, run
    from febio_warp.assembly.system import SolveError
    from febio_warp.io import read_feb
    from febio_warp.solvers.linear import warp_linear
    from febio_warp.solvers.nonlinear import newton

    # The linear solve: the linear preset, under LINEAR_SOLVER and the flags
    # given by themselves (analysis/choices.py, linear_settings). The pattern
    # of the physics preset is the default one in every preset.
    settings = linear_settings(
        args.linear_preset,
        {
            "linear_solver": args.linear_solver,
            "contact_pattern": args.contact_pattern,
            "factor_dtype": args.factor_dtype,
            "refine": args.refine,
        },
        DEFAULTS["contact_pattern"],
    )
    settings.check(args.nonlinear)
    linear_solver = settings.linear_solver
    check_linear_solver(None, linear_solver, args.nonlinear)  # before the model is built
    cudss = cudss_reuse = None
    # "auto" counts as the method it stands for on the device, so that a run
    # of the default solve has cuDSS's counters too.
    in_use = warp_linear.resolve(linear_solver, args.device, warn=False)
    if in_use.startswith("cudss") or args.nonlinear == "reuse":
        from febio_warp.solvers.linear import cudss, cudss_reuse

        cudss.DETERMINISTIC = args.cudss_deterministic
        cudss_reuse.reset()
        cudss.reset()
    for dotted, value in modules.items():
        name, attribute = dotted.rsplit(".", 1)
        module = importlib.import_module(f"febio_warp.{name}")
        if not hasattr(module, attribute):
            raise SystemExit(f"measure_newton: febio_warp.{name} has no setting {attribute}")
        setattr(module, attribute, value)

    model = read_feb(args.input)
    control = model.steps[0].control
    if args.stop is not None:
        control.set("time_steps", round(args.stop / float(control.get("step_size"))))
    solver = control.child("solver")
    for setting in args.solver:
        name, value = setting.split("=", 1)
        number = float(value)
        number = int(number) if number == int(number) else number
        qn = solver.child("qn_method")
        target = qn if name in ("max_ups", "max_buffer_size", "cycle_buffer", "cmax") and qn is not None else solver
        target.set(name, number)
    if args.preset is not None:
        chosen = dict(PRESETS[args.preset])
        if args.contact is not None:
            chosen.update(contact=args.contact)
    else:
        chosen = dict(FEBIO) if args.febio else {}
        chosen.update(contact=args.contact or "smooth")
    chosen.update(nonlinear=args.nonlinear, contact_pattern=settings.contact_pattern)
    if args.material_tangent is not None:
        chosen.update(material_tangent=args.material_tangent)
    if args.solids is not None:
        chosen.update(solids=args.solids)
    system = build_system(model, device=args.device, **chosen)
    system.linear_settings = settings
    tangent_scale = sorted(
        {t.tangent_scale for t in system.terms if getattr(t, "apply_tangent_scale", False) and t.tangent_scale != 1.0}
    )

    newton.reset_stats()
    warp_linear.reset_stats()
    newton.TIMING = args.timing
    output_seconds = [0.0]
    if args.timing:
        # The output of each converged state, timed from here by wrapping
        # steps.collect for this run (no library change), with a device wait
        # on both sides as newton.TIMING does.
        collect = steps.collect

        def timed_collect(system, *a, **k):
            if system.device.is_cuda:
                wp.synchronize_device(system.device)
            t = time.perf_counter()
            try:
                return collect(system, *a, **k)
            finally:
                if system.device.is_cuda:
                    wp.synchronize_device(system.device)
                output_seconds[0] += time.perf_counter() - t

        steps.collect = timed_collect
    failed = [0]
    linear_line = [None]

    def log(*message):
        text = " ".join(str(m) for m in message)
        if text.startswith(("linear preset:", "linear solve:")):
            linear_line[0] = text
            print(text, file=sys.stderr, flush=True)
        failed[0] += "failed" in text
        if args.log and ("converged" in text or "failed" in text or "reformed" in text):
            print(f"{time.perf_counter() - start:8.1f} {text[:140]}", file=sys.stderr, flush=True)

    start = time.perf_counter()
    stopped = None
    results = None
    try:
        results = run(system, log=log, **settings.run_arguments())
    except (SolveError, RuntimeError, NotImplementedError) as err:
        # A run that stops is a result too: a step that fails at the smallest
        # step size, or a kernel Warp's deterministic mode refuses.
        stopped = f"{type(err).__name__}: {str(err)[:200]}"
    finally:
        if args.timing:
            steps.collect = collect
    if system.device.is_cuda:
        wp.synchronize_device(system.device)
    wall = time.perf_counter() - start

    out = dict(
        input=args.input.rsplit("/", 1)[-1],
        device=args.device,
        nonlinear=args.nonlinear,
        material_tangent=system.choices["material_tangent"],
        solids=system.choices["solids"],
        linear_solver=linear_solver,
        linear_preset=settings.preset,
        linear_solve=linear_line[0],
        contact=system.choices["contact"],
        preset=args.preset,
        choices=dict(system.choices),
        tangent_scale_applied=tangent_scale,
        solver_settings=args.solver,
        module_settings=modules,
        timing=args.timing,
        deterministic=args.deterministic,
        cudss_deterministic=args.cudss_deterministic,
        factor_dtype=settings.factor_dtype or "float64",
        refine=settings.refine if settings.refine is not None else int(settings.factor_dtype == "float32"),
        wall=round(wall, 2),
        failed_steps=failed[0],
        stopped=stopped,
        iterations=newton.STATS["iterations"],
        residual_evaluations=newton.STATS["residual_evaluations"],
        reformations=newton.STATS["reformations"],
        updates=newton.STATS["updates"],
        factorizations=warp_linear.STATS["factorizations"],
        back_solves=warp_linear.STATS["back_solves"],
        seconds_factor=round(warp_linear.STATS["seconds_factor"], 2),
        seconds_back_solve=round(warp_linear.STATS["seconds_back_solve"], 2),
        seconds_outside_solver=round(
            wall - warp_linear.STATS["seconds_factor"] - warp_linear.STATS["seconds_back_solve"], 2
        ),
    )
    if results is not None:
        # Every converged time step, whatever the plot level keeps.
        out["steps"] = len(results.iterations)
        out["end_time"] = float(results.states[-1].time)
        out["converged_iterations"] = int(sum(results.iterations))
        u = results.states[-1].displacement
        out["displacement_norm"] = float(np.linalg.norm(u))
        if args.save:
            np.savez(
                args.save,
                displacement=u,
                times=np.array([s.time for s in results.states]),
                iterations=np.array([s.iterations for s in results.states]),
                time_step_iterations=np.array(results.iterations),
                **{f"stress_{k}": v for k, v in results.states[-1].stress.items()},
                **{f"principal_{k}": v for k, v in results.states[-1].principal_strain.items()},
            )
    if cudss is not None:
        out["analyses"] = cudss.STATS["analyses"] + cudss_reuse.STATS["analyses"]
        out["seconds_analysis"] = round(cudss.STATS["seconds_analysis"] + cudss_reuse.STATS["seconds_analysis"], 2)
        out["krylov_iterations"] = cudss_reuse.STATS["krylov_iterations"]
        out["reuse_factorizations"] = cudss_reuse.STATS["factorizations"]
        out["reused_solves"] = cudss_reuse.STATS["reused"]
        if args.nonlinear == "reuse":
            # The solve of "cudss-reuse" is one call; its own counters time it.
            out["seconds_reuse_factorization"] = round(cudss_reuse.STATS["seconds_factorization"], 2)
            out["seconds_reuse_krylov"] = round(cudss_reuse.STATS["seconds_krylov"], 2)
            out["seconds_reuse_load"] = round(cudss_reuse.STATS["seconds_load"], 2)
    if args.timing:
        for key in ("seconds_assembly", "seconds_residual", "seconds_update", "seconds_linear"):
            out[key] = round(newton.STATS[key], 2)
        out["seconds_output"] = round(output_seconds[0], 2)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
