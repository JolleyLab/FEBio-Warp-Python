# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Scoreboard of the FEBio test suite: what is runnable, and what agrees.

    FEBIO_TEST_SUITE=~/febio/TestSuite uv run tools/suite_scoreboard.py
    uv run tools/suite_scoreboard.py --device cuda:0 --json after.json --compare before.json
    uv run tools/suite_scoreboard.py --only dy01 dy02 sh10       # a few problems
    uv run tools/suite_scoreboard.py --no-run                    # coverage only, a few seconds

Given a checkout of the suite (https://github.com/febiosoftware/TestSuite; the
tests were written against commit 986005f; nothing of it is copied here):

1. `inspect_model` (analysis/steps.py) over every input of one module (solid by
   default): runnable or not, and the features that are missing.
2. Every runnable input is run with FEBio's value in every area
   (`build_system(model, **FEBIO_4_13)`), and the number of steps, the number of
   iterations and the norm of the solution at the free degrees of freedom are
   compared with the values the suite stores (code/linuxGoldStandards.py), as
   tests/test_febio_suite.py does.
3. The totals, the features that are the sole blocker of the most inputs, and
   for each runnable input one of

       counts    steps and iterations equal FEBio's in this run, and the norm
                 agrees (a count is a sum of decisions at thresholds, so it
                 can move by a few with round-off: sh58 does on CUDA)
       norm      the norm agrees; the path differs (round-off on a long run, say)
       differs   the norm does not agree
       failed    the run raised, or passed the time limit
       unstored  the suite stores no values for the input (the oi problems)

   The norm agrees when it is within --norm-tolerance of the stored one,
   relative, 1e-4 by default: the suite inputs converge to dtol 1e-3, so two
   paths to the same solution end that far apart (dy16: 1.4e-5). The column
   "norm error" has the value, which is near 1e-13 where the path is FEBio's.

This is a tool for the loop of a development session, not a test: the lists in
the tests, with their tolerances and reasons, stay the record of what is
verified. An input is tried with the direct solver first and, if that raises,
with "cg" (bt01 has a singular first tangent); the row says which ran.
"""

import argparse
import ast
import collections
import contextlib
import ctypes
import json
import os
import pathlib
import re
import signal
import sys
import threading
import time

# Runnable inputs whose stored norm is not a value to compare, with the reason
# (tests/test_febio_suite.py has the long form). Shown beside the row.
NOTES = {
    "sh52": "the solution at the end is zero: the stored norm is what FEBio's iteration leaves",
    "mi16": "the load returns to zero: the stored norm is what FEBio's iteration leaves",
}


def stored_values(suite):
    """{problem: (steps, iterations, norm)} from the suite's own file."""
    text = (pathlib.Path(suite) / "code" / "linuxGoldStandards.py").read_text()
    out = {}
    for match in re.finditer(r"'(\w+)':\s*(\[[^\]]*\])", text):
        row = ast.literal_eval(match.group(2))
        try:
            out[match.group(1)] = (int(row[1]), int(row[2]), float(row[6]))
        except (ValueError, IndexError):
            continue  # entries of another shape (other modules of the suite)
    return out


def inspect_inputs(paths, module):
    """One row per input of `module`: runnable, and the missing features."""
    from febio_warp.analysis.steps import inspect_model
    from febio_warp.io import read_feb

    rows, others = [], collections.Counter()
    for path in paths:
        row = {"name": path.stem}
        try:
            model = read_feb(path)
        except Exception as err:  # the scoreboard must not stop on one file
            others[f"not read ({type(err).__name__})"] += 1
            continue
        if model.module != module:
            others[f"module {model.module}"] += 1
            continue
        rows.append(row)
        try:
            report = inspect_model(model)
            row["missing"] = sorted({f"{e.category}: {e.febio_name}" for e in report.missing()})
            row["runnable"] = bool(report.runnable)
        except Exception as err:
            row["missing"] = [f"inspect failed: {type(err).__name__}: {err}"[:200]]
            row["runnable"] = False
    return rows, others


class TimeLimit(Exception):
    pass


@contextlib.contextmanager
def limited_to(seconds):
    """Raise TimeLimit in the calling (main) thread once `seconds` have passed
    inside the block. With SIGALRM where the platform has it. Windows has no
    alarm signal: there a timer thread sets the exception in the main thread
    (PyThreadState_SetAsyncExc). Either is raised between two Python
    instructions, so a call into native code ends first."""

    def expired(*_):
        raise TimeLimit(f"over {seconds} s")

    if hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, expired)
        signal.alarm(seconds)
        try:
            yield
        finally:
            signal.alarm(0)
        return

    set_exception = ctypes.pythonapi.PyThreadState_SetAsyncExc
    thread = ctypes.c_ulong(threading.main_thread().ident)
    # It takes a class, so the message is given where it arrives.
    timer = threading.Timer(seconds, lambda: set_exception(thread, ctypes.py_object(TimeLimit)))
    timer.daemon = True
    timer.start()
    try:
        yield
    except TimeLimit:
        expired()
    finally:
        timer.cancel()
        # Too late to cancel: the timer has set it, or is about to. Wait for
        # it, and take back an exception that has not been raised yet.
        timer.join()
        set_exception(thread, None)


def solve(path, device, linear_solver):
    """(steps, iterations, norm) of one input, as FEBio's -task=test counts them."""
    import numpy as np

    from febio_warp.analysis.choices import FEBIO_4_13
    from febio_warp.analysis.steps import build_system, run
    from febio_warp.discretization.fields import FREE
    from febio_warp.io import read_feb

    system = build_system(read_feb(path), device=device, **FEBIO_4_13)
    results, states = run(system, keep_states=True, linear_solver=linear_solver)
    # FEBio's norm is that of its total solution vector, in which the
    # rotation of a beam node is the composed total (State.rotation_total).
    last = states[-1]
    total = last.u if last.rotation_total is None else last.rotation_total
    norm = float(np.linalg.norm(total.numpy()[system.fields.bc == FREE]))
    # Every converged time step, whatever the plot level keeps.
    return len(results.iterations), sum(results.iterations), norm


def run_input(row, path, stored, device, tolerance, time_limit):
    """Run one runnable input and fill in its row."""
    start = time.time()
    for linear_solver in ("direct", "cg"):
        try:
            with limited_to(time_limit):
                row["steps"], row["iterations"], row["norm"] = solve(path, device, linear_solver)
            row["linear_solver"] = linear_solver
            row.pop("error", None)
            break
        except Exception as err:  # the scoreboard must not stop on one input
            row.setdefault("error", f"{type(err).__name__}: {err}"[:200])
            if isinstance(err, TimeLimit):
                break
    row["seconds"] = round(time.time() - start, 1)
    classify(row, stored, tolerance)


def classify(row, stored, tolerance):
    """Set the result of a row that was run (the five results of the module
    docstring) from its steps, iterations and norm and the stored values."""
    if "error" in row:
        row["result"] = "failed"
    elif row["name"] not in stored:
        row["result"] = "unstored"
    else:
        steps, iterations, norm = stored[row["name"]]
        row["febio"] = [steps, iterations, norm]
        row["norm_error"] = abs(row["norm"] - norm) / max(abs(norm), 1e-300)
        if row["norm_error"] > tolerance:
            row["result"] = "differs"
        elif (row["steps"], row["iterations"]) == (steps, iterations):
            row["result"] = "counts"
        else:
            row["result"] = "norm"


def print_scoreboard(rows, others, ran, top):
    runnable = [r for r in rows if r["runnable"]]
    print(f"\ninputs of the module: {len(rows)}   runnable: {len(runnable)}")
    if others:
        print("  left out:", ", ".join(f"{v} {k}" for k, v in others.most_common()))
    blocked = [r for r in rows if not r["runnable"]]
    sole = collections.defaultdict(list)
    for r in blocked:
        if len(r["missing"]) == 1:
            sole[r["missing"][0]].append(r["name"])
    appears = collections.Counter(m for r in blocked for m in r["missing"])
    order = sorted(appears, key=lambda m: (-len(sole[m]), -appears[m], m))
    print(f"\nmissing features, by the inputs each is the sole blocker of (first {top}):")
    print("  sole  appears  feature")
    for m in order[:top]:
        names = "  (" + ", ".join(sole[m]) + ")" if sole[m] else ""
        print(f"  {len(sole[m]):4d}  {appears[m]:7d}  {m}{names}")
    if not ran:
        print("\nrunnable:", " ".join(r["name"] for r in runnable))
        return
    print("\nrunnable inputs, against FEBio's stored values:")
    print("  input   result   steps (FEBio)  iterations (FEBio)  norm error   seconds")
    for r in runnable:
        if "result" not in r:
            continue
        febio = r.get("febio", ["-", "-"])
        line = f"  {r['name']:7s} {r['result']:8s}"
        if "norm" in r:
            line += f" {r['steps']:6d} ({febio[0]!s:>5s})  {r['iterations']:10d} ({febio[1]!s:>5s})"
            line += f"  {r.get('norm_error', float('nan')):10.1e}  {r['seconds']:8.1f}"
            line += "   linear solver: cg" if r["linear_solver"] != "direct" else ""
        else:
            line += f" {r['error']}"
        note = NOTES.get(r["name"])
        print(line + (f"   [{note}]" if note else ""))
    by = collections.Counter(r["result"] for r in runnable if "result" in r)
    print(
        f"\ntotals: {len(rows)} inputs, {len(runnable)} runnable, "
        + ", ".join(f"{by[k]} {k}" for k in ("counts", "norm", "differs", "failed", "unstored") if by[k])
    )
    print("  counts: steps, iterations and norm are FEBio's.  norm: the norm agrees, on another path.")


# The results in which the solution norm agrees with FEBio's stored one.
AGREES = ("counts", "norm")


def regression(was, now):
    """Why the move of one row from `was` to `now` loses ground, or None.

    Two moves are losses: an input that was runnable is refused by the
    coverage report, and an input whose norm agreed ("counts" or "norm") no
    longer agrees, or one that ran ("differs", "unstored") now fails. A move
    between "counts" and "norm" is not: a count is a sum of decisions at
    thresholds and moves by a few with round-off (sh58 on CUDA)."""
    if was == "not runnable" or now == was:
        return None
    if now == "not runnable":
        return "refused"
    if was in AGREES and now not in AGREES:
        return "no longer agrees"
    if was in ("differs", "unstored") and now == "failed":
        return "no longer runs"
    return None


def print_changes(rows, before):
    """What moved since an earlier --json file. Returns the rows that lost
    ground (`regression`), as (name, was, now, why)."""
    old = {r["name"]: r for r in before["rows"]}
    print(f"\nchanges since {before.get('commit', '?')} on {before.get('device', '?')}:")
    changed, lost = 0, []
    for r in rows:
        o = old.get(r["name"])
        if o is None:
            continue
        was = o.get("result", "runnable" if o["runnable"] else "not runnable")
        now = r.get("result", "runnable" if r["runnable"] else "not runnable")
        if any(x["runnable"] and "result" not in x for x in (o, r)):
            # One of the two is a coverage-only run (--no-run): compare
            # what both have.
            was, now = (("runnable" if x["runnable"] else "not runnable") for x in (o, r))
        if was != now:
            changed += 1
            why = regression(was, now)
            print(f"  {r['name']:7s} {was} -> {now}" + (f"   LOST: {why}" if why else ""))
            if why:
                lost.append((r["name"], was, now, why))
    print("  none" if not changed else f"  {changed} inputs")
    return lost


def device_name(device):
    """The model of the device ("Quadro RTX 8000"), for the record; no host name."""
    import warp as wp

    return wp.get_device(device).name


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--suite", default=os.environ.get("FEBIO_TEST_SUITE"), help="the checkout (or FEBIO_TEST_SUITE)")
    p.add_argument(
        "--device",
        default="cpu",
        help='"cpu" or "cuda:0"; a count can differ by a few between devices and runs (sh58 on CUDA)',
    )
    p.add_argument("--module", default="solid")
    p.add_argument("--only", nargs="+", metavar="NAME", help="these problems only (dy01 sh10 ...)")
    p.add_argument("--no-run", action="store_true", help="coverage only: run nothing")
    p.add_argument("--norm-tolerance", type=float, default=1e-4, help="relative, on the solution norm")
    p.add_argument("--time-limit", type=int, default=600, help="seconds per input")
    p.add_argument("--top", type=int, default=15, help="missing features to list")
    p.add_argument("--json", help="write the rows to this file")
    p.add_argument(
        "--compare",
        help="a file written by --json earlier: print what changed, and exit with 1 if an input that was "
        "runnable is refused or one that agreed no longer agrees",
    )
    a = p.parse_args()

    # Once, before any input: run_input tries "direct" and then "cg" and goes
    # on after any error, so without SciPy every row would be a "cg" row.
    from febio_warp.solvers.linear.warp_linear import check_available

    check_available("direct")
    if not a.suite:
        p.error("give --suite or set FEBIO_TEST_SUITE to a checkout of the FEBio test suite")
    import warp as wp

    # No banner and no line per module load between the rows. Warp 1.19 has
    # this as a log level (config.quiet is an earlier name of it).
    if hasattr(wp, "LOG_WARNING"):
        wp.config.log_level = wp.LOG_WARNING
    wp.config.quiet = True
    paths = sorted((pathlib.Path(a.suite) / "Verify").glob("*.feb"))
    if a.only:
        paths = [q for q in paths if q.stem in a.only]
    rows, others = inspect_inputs(paths, a.module)
    if not a.no_run:
        stored = stored_values(a.suite)
        by_name = {q.stem: q for q in paths}
        for row in rows:
            if row["runnable"]:
                run_input(row, by_name[row["name"]], stored, a.device, a.norm_tolerance, a.time_limit)
                print(f"{row['name']}: {row['result']} ({row['seconds']} s)", file=sys.stderr, flush=True)
    print_scoreboard(rows, others, not a.no_run, a.top)
    lost = []
    if a.compare:
        with open(a.compare) as f:
            lost = print_changes(rows, json.load(f))
    if a.json:
        import subprocess

        here = pathlib.Path(__file__).parent

        def head(where):
            return subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"], cwd=where, capture_output=True, text=True, check=False
            ).stdout.strip()

        record = {
            "commit": head(here),
            "suite_commit": head(a.suite),
            "device": a.device,
            "device_name": device_name(a.device),
            "module": a.module,
            "norm_tolerance": a.norm_tolerance,
            "rows": rows,
        }
        with open(a.json, "w") as f:
            json.dump(record, f, indent=1)
    if lost:
        # After --json, so the run that lost ground is on disk to look at.
        print(
            f"\n{len(lost)} inputs lost ground against {a.compare}: " + ", ".join(n for n, *_ in lost),
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
