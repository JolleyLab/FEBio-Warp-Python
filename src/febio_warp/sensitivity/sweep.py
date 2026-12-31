# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Gradients of end displacements of a whole run, by the adjoint, and their check by differences.

    python -m febio_warp.sensitivity.sweep grad IN.feb OUT.json --preset PRESET --device DEVICE --tol TOL \
        --output SET_A --output SET_B
    python -m febio_warp.sensitivity.sweep fd IN.feb OUT.json --preset PRESET --device DEVICE --tol TOL \
        --output SET_A --move PART.material 0 1e-3 +1
    python -m febio_warp.sensitivity.sweep grad RUN.toml OUT.json --output SET_A

(`tools/gradient_sweep.py` runs the same.) IN may be a run file
(febio_warp/runfile.py): its input, preset, choices, device, [control] and
[step.N] are used, and the options given here come after them (`--tol` over
every dtol and etol, `--preset`, `--linear-preset`, `--choice`, `--device`).

`grad` is refused where the gradient would not be that of the run
(febio_warp/run_record.py, gradient_refusals): before the forward run for a linear
solve that is not exact, a tolerance above the input's (so give `--tol` no more
than the input's tightest) or a model part without a gradient; after it for a
retried time step, or a size the time stepper took from an iteration count.

The linear solve is the run file's (`linear_preset`, the keys of
runfile.LINEAR_FILE_KEYS, a [choices] `contact_pattern`), by the precedence of
a run (analysis/choices.py, linear_settings), with `--linear-preset` over the
file's preset and a `--choice contact_pattern=...` over both. The forward run
solves with it; the reverse sweeps with its linear solver and the module's
factor settings (FP64 unless changed).

Each output is the sum of |u| over a node set at the end of the run. `grad` runs
forward with the States kept, checks the residual on the free rows at some of
the last step's States, and runs one reverse sweep (`run_gradient`) per output;
it writes the gradient of every parameter of the system (`system.parameters()`),
or of those whose key contains one of the `--parameter` strings. `fd` runs forward once
with one parameter entry scaled by (1 + SIGN * REL) and writes the outputs; a
central difference takes two such runs. `--move` may name several keys at once
(repeat it), so that a constant shared by two domains moves in both.

The States are only roots if the forward run converges tightly: `--tol` sets
`dtol` and `etol` of every step, and the time steppers are removed (unless
`--keep-steppers`) so that the differences run on the same time steps as the
gradient (docs/design/sensitivity.md, section 15). Nothing is chosen for
the model here: `--preset` names one of the presets (required unless a run
file names one), and `--choice ARG=VALUE` (repeat) changes one area of it.

A static run without history gives the gradient at its last state
(`parameter_gradient`). What the reverse sweep does not follow it refuses
after the forward run (rigid bodies among them: sensitivity/over_steps.py),
so try an input on a short version of itself first.

An input without the named sets takes them from `--node-sets FILE`, a JSON
object of set name to node ids of that input. Rows of `State.u` are field
entries (`system.fields.entries_of("displacement")`), not node numbers.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import warp as wp

from febio_warp.analysis.choices import (
    DEFAULTS,
    LINEAR_OPTIONAL_KEYS,
    LINEAR_PRESET_CHOICES,
    PRESETS,
    linear_settings,
)
from febio_warp.analysis.choices import check as check_choice
from febio_warp.analysis.steps import build_system, run
from febio_warp.febio_command import screens
from febio_warp.io import read_feb
from febio_warp.model.model import Model
from febio_warp.run_record import gradient_refusals, held_fixed, step_values
from febio_warp.runfile import LINEAR_FILE_KEYS, STEP_KEYS, RunFile, RunFileError, apply, load, resolve_device
from febio_warp.sensitivity.adjoint import hold_corrections, leaves_corrections, parameter_gradient
from febio_warp.sensitivity.over_steps import run_gradient, run_refusals
from febio_warp.solvers.linear.cudss import pivot_in_force


def prepared_model(path, tol, fixed_grid, control=None, steps=None):
    """The input (its path, or the Model read from it) with `control` and `steps` (a run file's [control] and
    [step.N]) applied, then `dtol` and `etol` of every step set to `tol`, and
    with `fixed_grid` its time steppers removed, or kept without it whatever
    `control` says (febio_warp/runfile.py, `apply`). Returns the model, the
    control applied (`tol` in it) and the lines that say what changed."""
    model = path if isinstance(path, Model) else read_feb(str(path))
    control = dict(control or {})
    steps = {n: dict(table) for n, table in (steps or {}).items()}
    said = []
    if fixed_grid:
        control["fixed_grid"] = True
        if control.pop("dtmax", None) is not None:
            said.append("dtmax of the run file not used: the time steppers are removed (--keep-steppers keeps them)")
        for n, table in steps.items():
            for key in [key for key in table if STEP_KEYS[key] == "time_stepper"]:
                del table[key]
                said.append(f"[step.{n}] {key} of the run file not used: the time steppers are removed")
    else:
        control.pop("fixed_grid", None)
    said += apply(model, RunFile(path, path, control=control, steps=steps), {"dtol": tol, "etol": tol})
    if tol is not None:
        control.update(dtol=tol, etol=tol)
    return model, control, said


def refuse(why) -> None:
    """End the program where a gradient is refused (run_record.py, gradient_refusals)."""
    if why:
        raise SystemExit("no gradient of this run (docs/design/run_path.md, section 2):\n" + "\n".join(why))


def node_rows(model, names, node_sets_file):
    """Mesh indices of each named set, from the input or from a file of node ids."""
    given = {}
    if node_sets_file:
        with open(node_sets_file) as f:
            given = json.load(f)
    rows = {}
    for name in names:
        if name in model.mesh.node_sets:
            rows[name] = np.asarray(model.mesh.node_set_indices(name))
        elif name in given:
            try:
                rows[name] = np.asarray(model.mesh.node_index(given[name]))
            except (KeyError, ValueError) as err:
                raise SystemExit(f"--node-sets {name!r}: a node id not in the input ({err})") from err
        else:
            raise SystemExit(f"no node set {name!r} in the input or in --node-sets")
    return rows


@leaves_corrections
def residual_at(system, state, free):
    """(largest component, norm) of the free residual at a State of the
    analysis step the system is in."""
    hold_corrections(system, state)
    system.update(state)
    r = system.residual(state).numpy()[free]
    return float(np.abs(r).max()), float(np.linalg.norm(r))


def main(argv=None):
    """The command line of the module docstring: read the options, run the
    model forward (with the entries of `--move` changed), for `grad` make one
    reverse sweep per output, and write the JSON. What it prints goes through
    the screens of febio_command.py, as `python -m febio_warp run` does."""
    with screens():
        return _main(argv)


def _main(argv):
    """`main`, with what it prints on its way to the screens: the forward
    run, the reverse sweeps of `grad`, and the JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("grad", "fd"))
    parser.add_argument("input")
    parser.add_argument("out")
    parser.add_argument("--device", default=None, help="default: the run file's, else cpu")
    parser.add_argument(
        "--tol", type=float, default=None, help="dtol and etol of every step (grad: refused above the input's)"
    )
    parser.add_argument(
        "--keep-steppers",
        action="store_true",
        help="keep the input's time steppers (grad: refused where one took a size from an iteration count)",
    )
    parser.add_argument("--preset", choices=sorted(PRESETS), default=None, help="required unless a run file names one")
    parser.add_argument(
        "--linear-preset", choices=LINEAR_PRESET_CHOICES, default=None, help="default: the run file's, else none"
    )
    parser.add_argument("--choice", action="append", default=[], metavar="ARG=VALUE", help="one area (repeat)")
    parser.add_argument("--parameter", action="append", default=[], help="report keys containing this (repeat)")
    parser.add_argument("--output", action="append", required=True, help="a node set (repeat)")
    parser.add_argument("--node-sets", help="JSON: set name to node ids, for sets the input lacks")
    parser.add_argument("--move", nargs=4, action="append", default=[], metavar=("KEY", "INDEX", "REL", "SIGN"))
    parser.add_argument(
        "--residual-after",
        type=float,
        default=None,
        help="start time of the last step: check the residual at its States (else the end only); the "
        "system is set to the last step after the run, so an earlier time checks States against the wrong step",
    )
    parser.add_argument("--residual-every", type=int, default=20, help="every n-th State after --residual-after")
    args = parser.parse_args(argv)

    run_file = None
    if args.input.lower().endswith(".toml"):
        try:
            run_file = load(args.input)
        except RunFileError as err:
            raise SystemExit(str(err)) from err
    preset = args.preset or (run_file.preset if run_file is not None else None)
    if preset is None:
        raise SystemExit("--preset: name one (or give a run file that names one)")
    device = args.device or (resolve_device(run_file.device) if run_file is not None else "cpu")
    model = read_feb(str(run_file.input if run_file is not None else args.input))
    before = step_values(model)
    try:
        model, control, said = prepared_model(
            model,
            args.tol,
            not args.keep_steppers,
            run_file.control if run_file is not None else None,
            run_file.steps if run_file is not None else None,
        )
    except RunFileError as err:
        raise SystemExit(str(err)) from err
    for line in said:
        print(line)
    chosen = dict(PRESETS[preset])
    if run_file is not None:
        chosen.update(run_file.choices)
    for item in args.choice:
        name, sep, value = item.partition("=")
        if not sep or name not in chosen:
            raise SystemExit(f"--choice {item!r}: give AREA=VALUE with one of the areas {sorted(chosen)}")
        try:
            chosen[name] = check_choice(name, value)
        except ValueError as err:
            raise SystemExit(f"--choice {item!r}: {err}") from err
    # The linear solve of the forward run: the physics preset < the linear
    # preset < a setting given by itself (a --choice contact_pattern over the
    # run file's). The gradients after it are solved with its linear solver
    # and the module's factor settings and pivoting, FP64 and AUTO unless
    # changed: a run's `pivot`, `symmetric` and the keys of
    # LINEAR_OPTIONAL_KEYS hold for the forward run only.
    given = {key: getattr(run_file, key) for key in LINEAR_FILE_KEYS} if run_file else {}
    pattern = None
    for item in args.choice:  # the last one given, as in `chosen`
        name, _, value = item.partition("=")
        if name == "contact_pattern":
            pattern = value
    pattern = pattern or (run_file.choices.get("contact_pattern") if run_file is not None else None)
    try:
        settings = linear_settings(
            args.linear_preset or (run_file.linear_preset if run_file is not None else None),
            {**given, "contact_pattern": pattern},
            PRESETS[preset]["contact_pattern"],
        )
        settings.check(chosen.get("nonlinear", DEFAULTS["nonlinear"]))
        if any(getattr(settings, key) is not None for key in LINEAR_OPTIONAL_KEYS):
            # As the command line: refused before the model is built, here
            # where --linear-preset changes the run file's solve.
            settings.check_factors(chosen.get("nonlinear", DEFAULTS["nonlinear"]))
    except ValueError as err:
        raise SystemExit(str(err)) from err
    chosen["contact_pattern"] = settings.contact_pattern
    # What the run cannot change is asked before it; its time steps after it.
    start = run_file.restart if run_file is not None else None
    if start is not None:
        print(f"the sweep runs from time zero: restart {start} of the run file is not used")
    if args.mode == "grad":
        refuse(gradient_refusals(settings, chosen["nonlinear"], before, step_values(model)))
    linear_solver = settings.linear_solver
    system = build_system(model, device=device, **chosen)
    system.linear_settings = settings
    if args.mode == "grad":
        refuse(gradient_refusals(terms=run_refusals(system)))
    params = system.parameters()
    disp = system.fields.entries_of("displacement")
    sets = node_rows(model, args.output, args.node_sets)
    info = {
        "input": args.input,
        "model input": str(run_file.input if run_file is not None else args.input),
        "tol": args.tol,
        "control": control,
        # [step.N] of the run file as written.
        "steps": run_file.steps if run_file is not None else {},
        "linear_preset": settings.preset,
        "linear_solver": linear_solver,
        "factor_dtype": settings.factor_dtype or "float64",
        "refine": settings.refine if settings.refine is not None else int(settings.factor_dtype == "float32"),
        # The forward run's pivoting: the one given, else the module's in force.
        "pivot": settings.pivot if settings.pivot is not None else pivot_in_force(),
        # The forward run's type: True for cuDSS's LDL^T, else GENERAL.
        "symmetric": bool(settings.symmetric),
        # The forward run's gate, padding and count of "stagnation"; None: not given (the defaults).
        "analysis_gate": settings.analysis_gate,
        "pattern_pad": settings.pattern_pad,
        "stagnation_fp64_after": settings.stagnation_fp64_after,
        # Its dissection levels and constrained rows; None: not given.
        "nd_nlevels": settings.nd_nlevels,
        "constrained_rows": settings.constrained_rows,
        "mode": args.mode,
        "preset": preset,
        "choices": chosen,
    }
    wanted = lambda key: not args.parameter or any(p in key for p in args.parameter)
    if args.parameter and not any(wanted(k) for k in params):
        raise SystemExit(f"--parameter {args.parameter}: no parameter matches; the keys are {sorted(params)}")

    for key, index, rel, sign in args.move:
        if key not in params:
            raise SystemExit(f"--move {key!r}: no such parameter; the keys are {sorted(params)}")
        a = params[key].numpy().copy()
        if not 0 <= int(index) < a.size:
            raise SystemExit(f"--move {key} {index}: the array has {a.size} entries")
        if float(sign) not in (1.0, -1.0):
            raise SystemExit(f"--move SIGN is +1 or -1, got {sign}")
        a.reshape(-1)[int(index)] *= 1.0 + float(sign) * float(rel)
        params[key].assign(a)
    info["moved"] = args.move

    def log_linear_line(text):
        """The run's line on its linear solve, printed and kept; the rest of its log is not."""
        if text.startswith(("linear preset:", "linear solve:")):
            info["linear solve"] = text
            print(text, flush=True)

    t0 = time.time()
    results, states = run(system, keep_states=True, log=log_linear_line, **settings.run_arguments())
    wp.synchronize()
    info["forward s"] = time.time() - t0
    info["time steps"] = len(states) - 1
    info["iterations"] = int(sum(results.iterations))
    u = states[-1].u.numpy()
    info["J"] = {n: float(np.linalg.norm(u[disp[r]], axis=1).sum()) for n, r in sets.items()}
    print(json.dumps(info), flush=True)

    if args.mode == "grad":
        refuse(gradient_refusals(counts=results.counts))
        free = np.asarray(system.fields.free, dtype=bool)
        # The system is set to the last step after the run, so only that step's States are checked.
        after = states[-1].time if args.residual_after is None else args.residual_after
        last = [k for k, s in enumerate(states) if s.time > after + 1e-9] or [len(states) - 1]
        residuals = []
        for k in sorted(set(last[:: max(args.residual_every, 1)] + [last[-1]])):
            residuals.append((float(states[k].time), *residual_at(system, states[k], free)))
        info["residual (t, max |R| free, |R| free)"] = residuals
        # Not the gradient of the run where this is not empty (run_record.py).
        info["held fixed"] = held_fixed(system)
        if info["held fixed"]:
            print(f"a partial gradient: held fixed as the run found them: {', '.join(info['held fixed'])}")
        info["gradients"], info["sweep s"] = {}, {}
        for name, rows in sets.items():
            ui = u[disp[rows]]
            seed = np.zeros((system.n, 3))
            norm = np.linalg.norm(ui, axis=1, keepdims=True)
            seed[disp[rows]] = np.divide(ui, norm, out=np.zeros_like(ui), where=norm > 0)
            t0 = time.time()
            try:
                g = run_gradient(system, states, {-1: seed}, linear_solver=linear_solver)
            except ValueError as err:
                if "any other static run needs only parameter_gradient" not in str(err):
                    raise
                # A static run without history: the gradient at its last state is that of the run.
                g = parameter_gradient(system, states[-1], seed)[0]
            wp.synchronize()
            info["sweep s"][name] = time.time() - t0
            info["gradients"][name] = {k: np.asarray(v).reshape(-1).tolist() for k, v in g.items() if wanted(k)}
        info["values"] = {k: params[k].numpy().reshape(-1).tolist() for k in params if wanted(k)}

    with open(args.out, "w") as f:
        json.dump(info, f, indent=1)


if __name__ == "__main__":
    main()
