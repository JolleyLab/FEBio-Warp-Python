# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Gradients of end displacements of a whole run, by the adjoint, and their check by differences.

    uv run tools/gradient_sweep.py grad IN.feb OUT.json --preset PRESET --device DEVICE --tol TOL \
        --output SET_A --output SET_B
    uv run tools/gradient_sweep.py fd IN.feb OUT.json --preset PRESET --device DEVICE --tol TOL \
        --output SET_A --move PART.material 0 1e-3 +1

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
the model here: `--preset` names one of the presets, and `--choice ARG=VALUE`
(repeat) changes one area of it.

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
import re
import time

import numpy as np
import warp as wp

from febio_warp.analysis.choices import PRESETS
from febio_warp.analysis.choices import check as check_choice
from febio_warp.analysis.steps import build_system, run
from febio_warp.io import read_feb_string
from febio_warp.sensitivity.adjoint import parameter_gradient
from febio_warp.sensitivity.over_steps import run_gradient


def prepared_text(path, tol, fixed_grid):
    """The input with its tolerances set to `tol`, and its time steppers removed for a fixed grid."""
    with open(path, encoding="latin-1") as f:
        text = f.read()
    # Comments are left out, so that a commented-out tag is neither set nor counted.
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    if fixed_grid:
        text = re.sub(r"\s*<time_stepper\b[^>]*/>", "", text)
        text = re.sub(r"\s*<time_stepper(\s[^>]*)?>.*?</time_stepper>", "", text, flags=re.S)
    if tol is not None:
        steps = max(len(re.findall(r"<solver\b", text)), 1)
        for name in ("dtol", "etol"):
            text, n = re.subn(rf"<{name}>[^<]*</{name}>", f"<{name}>{tol!r}</{name}>", text)
            if n < steps:
                raise SystemExit(f"--tol: {n} <{name}> tags for {steps} solver blocks; add the tag to each step")
    return text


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("grad", "fd"))
    parser.add_argument("input")
    parser.add_argument("out")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--tol", type=float, default=None, help="dtol and etol of every step (set: a looser value loosens them)"
    )
    parser.add_argument("--keep-steppers", action="store_true", help="keep the input's time steppers")
    parser.add_argument("--preset", choices=sorted(PRESETS), required=True)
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

    model = read_feb_string(prepared_text(args.input, args.tol, not args.keep_steppers))
    chosen = dict(PRESETS[args.preset])
    for item in args.choice:
        name, sep, value = item.partition("=")
        if not sep or name not in chosen:
            raise SystemExit(f"--choice {item!r}: give AREA=VALUE with one of the areas {sorted(chosen)}")
        try:
            chosen[name] = check_choice(name, value)
        except ValueError as err:
            raise SystemExit(f"--choice {item!r}: {err}") from err
    system = build_system(model, device=args.device, **chosen)
    params = system.parameters()
    disp = system.fields.entries_of("displacement")
    sets = node_rows(model, args.output, args.node_sets)
    info = {"input": args.input, "tol": args.tol, "mode": args.mode, "preset": args.preset, "choices": chosen}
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

    t0 = time.time()
    results, states = run(system, keep_states=True)
    wp.synchronize()
    info["forward s"] = time.time() - t0
    info["time steps"] = len(states) - 1
    info["iterations"] = int(sum(results.iterations))
    u = states[-1].u.numpy()
    info["J"] = {n: float(np.linalg.norm(u[disp[r]], axis=1).sum()) for n, r in sets.items()}
    print(json.dumps(info), flush=True)

    if args.mode == "grad":
        free = np.asarray(system.fields.free, dtype=bool)
        # The system is set to the last step after the run, so only that step's States are checked.
        after = states[-1].time if args.residual_after is None else args.residual_after
        last = [k for k, s in enumerate(states) if s.time > after + 1e-9] or [len(states) - 1]
        residuals = []
        for k in sorted(set(last[:: max(args.residual_every, 1)] + [last[-1]])):
            system.update(states[k])
            r = system.residual(states[k]).numpy()[free]
            residuals.append((float(states[k].time), float(np.abs(r).max()), float(np.linalg.norm(r))))
        info["residual (t, max |R| free, |R| free)"] = residuals
        info["gradients"], info["sweep s"] = {}, {}
        for name, rows in sets.items():
            ui = u[disp[rows]]
            seed = np.zeros((system.n, 3))
            norm = np.linalg.norm(ui, axis=1, keepdims=True)
            seed[disp[rows]] = np.divide(ui, norm, out=np.zeros_like(ui), where=norm > 0)
            t0 = time.time()
            try:
                g = run_gradient(system, states, {-1: seed})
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
