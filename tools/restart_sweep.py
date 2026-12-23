# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Restart sweep: every input run, written at its middle State, continued in a new process, and compared.

For every input of references/small_problems/inputs and every input of the
FEBio test suite the scoreboard runs (references/febio_suite/
scoreboard_cpu.json, rows with a result), with at least four converged
time steps:

1. the input is run to its end in one process, and the State nearest the
   middle of its converged time steps is written (io/state_file.py);
2. a second process builds the system from the input again, reads the State
   and continues the run to the end;
3. the two are compared (`compare`): the end state against the
   uninterrupted run's, relative to its largest displacement, and the
   iteration counts of the time steps after the State.

What passes (docs/design/restart.md, section 13; Handoff BG, part BG4):

    on the CPU, full Newton         1e-9, and the same counts
    on a GPU, full Newton           1e-12, and the same counts
    where the input's strategy      ten times the input's dtol; the counts
    reforms at a restart            are not compared (`reforms_at_restart`)

On a GPU the sweep follows the rule of that section: both processes run with
Warp's and cuDSS's deterministic modes (`deterministic_modes`), and the
uninterrupted run is made twice in its process, once to find its middle
State and once as the reference, which drops its cuDSS solvers at that State
as a run continued from it does (`uninterrupted`, `drop_at`).

The suite's inputs run with FEBio's value in every area (`FEBIO_4_13`), as
the scoreboard runs them; those of references/small_problems with the
defaults, as their tests do. The table is written with --json, beside the
scoreboard:

    FEBIO_TEST_SUITE=/path/to/TestSuite uv run tools/restart_sweep.py --device cpu \\
        --json references/febio_suite/restart_sweep_cpu.json

With --update FILE and --only, the inputs named are run again and their
rows replaced in a stored table, each with the commit it was run at (the
table's own commit is that of the sweep it was written by).

A process over its limit (`TIME_LIMIT`, or --time-limit) gives the result
"timeout": no verdict on the restart, and not "skipped", which is an input
with no middle State.

The sweep is a tool run, not a test: each input takes two processes, and
the whole sweep some tens of minutes with --workers 4. A first sweep on a
GPU also compiles the kernels in the deterministic mode. tests/
test_restart_standing.py runs the same comparison over one input per term
with history, in the quick tier.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
SMALL = ROOT / "references" / "small_problems" / "inputs"
SCOREBOARD = ROOT / "references" / "febio_suite" / "scoreboard_cpu.json"

#: Fewer converged time steps than this: no middle to restart from.
MIN_STEPS = 4
#: On the CPU with full Newton, relative to the largest displacement.
SAME = 1e-9
#: The same on a GPU, for a reference made by the GPU rule.
SAME_GPU = 1e-12
#: Where the strategy reforms at a restart, times the input's dtol.
REFORM_FACTOR = 10.0
#: Seconds per process. On a GPU the uninterrupted run is made twice, with
#: the deterministic modes, and a first sweep compiles for them.
TIME_LIMIT = {"cpu": 300, "cuda": 1800}


def deterministic_modes() -> None:
    """Turn on Warp's deterministic mode (run to run, with the bound on the
    records of one thread that tests/support.py has) and cuDSS's, for this
    process. To be called before the package is imported: Warp takes a
    module's options when the module is first created. On the CPU neither
    changes anything."""
    if "febio_warp" in sys.modules:
        raise RuntimeError("deterministic_modes: febio_warp is imported already, its kernels without the mode")
    import warp as wp

    wp.config.deterministic = wp.DeterministicMode.RUN_TO_RUN
    wp.config.deterministic_max_records = 8

    from febio_warp.solvers.linear import cudss  # imports without cuDSS too

    cudss.DETERMINISTIC = True


def middle(states) -> int:
    """The index of the State nearest the middle of the converged time
    steps of `states` (every converged State, the initial one first): one
    with a time step before it and one after it."""
    return max(1, min(len(states) - 2, (len(states) - 1) // 2))


def dtol_after(model, step: int) -> float:
    """The largest dtol of the steps from `step` on."""
    from febio_warp.solvers.nonlinear.newton import NewtonSettings

    return max(NewtonSettings.from_record(s.control.child("solver")).dtol for s in model.steps[step:])


def reforms_at_restart(system, step: int) -> bool:
    """Whether a run continued from a State of step `step` reforms where the
    uninterrupted run does not: a step from it on keeps the factors and
    updates of a quasi-Newton strategy from one time step to the next
    (`reform_each_time_step` 0), which a continued run does not have (it
    makes a new strategy, as FEBio makes its solver again at a restart)."""
    from febio_warp.solvers.nonlinear.newton import NewtonSettings

    if getattr(system, "nonlinear", "input") != "input":
        return False
    for s in system.model.steps[step:]:
        settings = NewtonSettings.from_record(s.control.child("solver"))
        if not settings.reform_each_time_step and settings.max_ups != 0:
            return True
    return False


def uninterrupted(system, path, linear_solver: str = "auto", drop_at: float | None = None):
    """Run `system` to the end, write the State nearest the middle to `path`
    (None where the run has fewer than MIN_STEPS converged time steps), and
    return what `compare` needs of the run.

    drop_at: on a GPU, with `deterministic_modes`, the time of the State to
    write in place of the middle one. The run drops its cuDSS solvers when it
    has converged there, before the next attempt, and starts without any an
    earlier run of the process left: the reference of the GPU rule. Not for
    an input that reforms at a restart, whose strategy still needs the
    factors."""
    from febio_warp.analysis.steps import run
    from febio_warp.assembly.system import SolveError
    from febio_warp.io.state_file import write_state
    from febio_warp.solvers.linear.warp_linear import drop_cudss_solvers

    reached = []

    def on_state(state):
        reached.append(state.time)
        if drop_at is not None and state.time == drop_at:
            drop_cudss_solvers(system.device, system.n)

    if drop_at is not None:
        drop_cudss_solvers(system.device, system.n)
    try:
        results, states = run(system, keep_states=True, linear_solver=linear_solver, on_state=on_state)
    except SolveError as error:
        error.converged = max(len(reached) - 1, 0)  # the first State is the initial one
        error.add_note(f"after {error.converged} converged time steps, at time {reached[-1] if reached else 0:g}")
        raise
    out = {
        "steps": len(results.iterations),
        "iterations": [int(n) for n in results.iterations],
        "times": [float(s.time) for s in states[len(states) - len(results.iterations) :]],
        "u": states[-1].u.numpy(),
        "scale": max(float(np.abs(s.u.numpy()).max()) for s in states),
    }
    if out["steps"] < MIN_STEPS:
        out["middle"] = None
        return out
    k = middle(states) if drop_at is None else [s.time for s in states].index(drop_at)
    write_state(path, states[k], system)
    out.update(
        middle=k,
        middle_time=float(states[k].time),
        reforms=reforms_at_restart(system, states[k].step),
        dtol=dtol_after(system.model, states[k].step),
        dropped=drop_at is not None,
    )
    return out


def continued(system, path, linear_solver: str = "auto"):
    """Read the State in `path` onto `system`, a system built anew, and run
    it to the end."""
    from febio_warp.analysis.steps import run
    from febio_warp.io.state_file import read_state

    results, states = run(system, start=read_state(path, system), keep_states=True, linear_solver=linear_solver)
    # The States kept are those of the time steps after the start, which is
    # not among them.
    return {
        "iterations": [int(n) for n in results.iterations],
        "times": [float(s.time) for s in states[len(states) - len(results.iterations) :]],
        "u": states[-1].u.numpy(),
    }


def compare(full: dict, cont: dict, device: str) -> dict:
    """The verdict on a continued run against the uninterrupted one: a dict
    with "result" ("pass" or "fail"), "why" for a failure, the end
    difference relative to the largest displacement, the tolerance, and the
    counts compared."""
    gpu = device.startswith("cuda")
    if gpu and not full["dropped"] and not full["reforms"]:
        # Without the GPU rule: of tests/test_restart_standing.py only, until
        # it follows the rule too.
        tolerance, rule = full["dtol"], "gpu"
    elif full["reforms"]:
        tolerance, rule = REFORM_FACTOR * full["dtol"], "reforms"
    else:
        tolerance, rule = SAME_GPU if gpu else SAME, "same"
    after = [(t, n) for t, n in zip(full["times"], full["iterations"]) if t > full["middle_time"] * (1 + 1e-12)]
    steps = list(zip(cont["times"], cont["iterations"]))
    scale = max(full["scale"], 1e-300)
    difference = float(np.abs(cont["u"] - full["u"]).max()) / scale if cont["u"].shape == full["u"].shape else np.inf
    verdict = {"rule": rule, "tolerance": tolerance, "difference": difference, "steps_after": len(after)}
    verdict["steps_continued"] = len(steps)
    why = []
    end_full, end_cont = full["times"][-1], (cont["times"][-1] if cont["times"] else None)
    if end_cont is None or abs(end_cont - end_full) > 1e-9 * max(abs(end_full), 1.0):
        why.append(f"ends at time {end_cont} and not {end_full:g}")
    if not difference <= tolerance:
        why.append(f"end state {difference:.2g} of the largest displacement (tolerance {tolerance:g})")
    if rule == "same":
        if [n for _, n in steps] != [n for _, n in after] or len(steps) != len(after):
            why.append(f"counts {[n for _, n in steps]} and not {[n for _, n in after]}")
    elif rule == "gpu":
        # Counts within one until the time steps part (an automatic time
        # stepper takes another time step after a count that differs).
        for (t1, n1), (t2, n2) in zip(steps, after):
            if abs(t1 - t2) > 1e-9 * max(abs(t2), 1.0):
                break
            if abs(n1 - n2) > 1:
                why.append(f"at time {t2:g} {n1} iterations and not {n2}")
                break
    counted = list(zip(steps, after))
    verdict["counts_differing"] = sum(1 for (_, a), (_, b) in counted if a != b)
    verdict["result"] = "fail" if why else "pass"
    if why:
        verdict["why"] = "; ".join(why)
    return verdict


# -- the sweep ---------------------------------------------------------------


def build(source: str, path: str, device: str):
    """The system of one input of the sweep: those of the suite with
    FEBio's value in every area, as the scoreboard runs them."""
    from febio_warp.analysis.choices import FEBIO_4_13
    from febio_warp.analysis.steps import build_system
    from febio_warp.io import read_feb

    choices = FEBIO_4_13 if source == "suite" else {}
    return build_system(read_feb(path), device=device, **choices)


def child(phase: str, source: str, path: str, device: str, where: str) -> None:
    """One process of the sweep: the uninterrupted run (phase "full"), or the
    continued one ("continued"). Writes its arrays and numbers to `where`.
    On a GPU the uninterrupted run is made again as the reference, on a
    system built anew, once its middle is known.

    The uninterrupted run tries the linear solver "auto" and then, where that
    converged no time step, "cg" (a suite input whose stiffness is singular
    until its constraints act, bt01); the continued run uses the one that
    ran. A run that fails later is the input's result, an error, and is not
    made again with another solver."""
    import warp as wp

    gpu = device.startswith("cuda")
    if gpu:
        deterministic_modes()

    from febio_warp.assembly.system import SolveError

    wp.config.quiet = True
    where = pathlib.Path(where)
    if phase == "full":
        for linear_solver in ("auto", "cg"):
            try:
                out = uninterrupted(build(source, path, device), where / "state.npz", linear_solver)
                if gpu and out["middle"] is not None and not out["reforms"]:
                    out = uninterrupted(
                        build(source, path, device), where / "state.npz", linear_solver, out["middle_time"]
                    )
                out["linear_solver"] = linear_solver
                break
            except SolveError as error:
                if linear_solver == "cg" or error.converged:
                    raise
    else:
        linear_solver = json.loads((where / "full.json").read_text())["linear_solver"]
        out = continued(build(source, path, device), where / "state.npz", linear_solver)
    u = out.pop("u")
    np.save(where / f"{phase}_u.npy", u)
    (where / f"{phase}.json").write_text(json.dumps(out))


def one(job, device: str, time_limit: int) -> dict:
    """The row of one input: its two processes and the verdict."""
    source, path = job
    row = {"name": pathlib.Path(path).stem, "source": source}
    start = time.time()
    with tempfile.TemporaryDirectory() as where:
        for phase in ("full", "continued"):
            argv = [sys.executable, __file__, "--child", phase, source, path, device, where]
            try:
                done = subprocess.run(argv, capture_output=True, text=True, timeout=time_limit, check=False)
            except subprocess.TimeoutExpired:
                row.update(result="timeout", why=f"{phase}: over {time_limit} s")
                break
            if done.returncode != 0:
                lines = done.stderr.strip().splitlines() or ["?"]
                # The error, and the note of `uninterrupted` where it has one.
                k = next((k for k in range(len(lines) - 1, -1, -1) if "Error" in lines[k]), len(lines) - 1)
                last = " ".join(lines[k : k + 2])[:200]
                row.update(result="error" if phase == "full" else "fail", why=f"{phase}: {last}")
                break
            data = json.loads((pathlib.Path(where) / f"{phase}.json").read_text())
            data["u"] = np.load(pathlib.Path(where) / f"{phase}_u.npy")
            if phase == "full":
                full = data
                row["steps"] = full["steps"]
                if full["middle"] is None:
                    row.update(result="skipped", why=f"{full['steps']} converged time steps")
                    break
                row.update(middle=full["middle"], reforms=full["reforms"], dtol=full["dtol"])
                if full["linear_solver"] != "auto":
                    row["linear_solver"] = full["linear_solver"]
            else:
                row.update(compare(full, data, device))
    row["seconds"] = round(time.time() - start, 1)
    return row


def jobs(suite: str | None, only: list | None) -> list:
    out = [("small", str(p)) for p in sorted(SMALL.glob("*.feb"))]
    if suite:
        rows = json.loads(SCOREBOARD.read_text())["rows"]
        ran = sorted(r["name"] for r in rows if "result" in r and r.get("steps", 0) >= MIN_STEPS)
        out += [("suite", str(pathlib.Path(suite) / "Verify" / f"{name}.feb")) for name in ran]
    if only:
        out = [j for j in out if pathlib.Path(j[1]).stem in only]
    return out


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(*sys.argv[2:7])
        return 0
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--device", default="cpu", help='"cpu" or "cuda:0"; several, comma separated, share the inputs')
    p.add_argument("--suite", default=os.environ.get("FEBIO_TEST_SUITE"), help="the checkout (or FEBIO_TEST_SUITE)")
    p.add_argument("--workers", type=int, default=4, help="inputs at once")
    p.add_argument("--time-limit", type=int, help=f"seconds per process (default: {TIME_LIMIT})")
    p.add_argument("--only", nargs="+", metavar="NAME", help="these inputs only")
    p.add_argument("--json", help="write the table to this file")
    p.add_argument(
        "--update",
        metavar="FILE",
        help="a table written by --json earlier: run the inputs of --only again and replace their rows in it, "
        "each marked with the commit it was run at",
    )
    a = p.parse_args()
    if a.update and not a.only:
        p.error("--update reruns the inputs of --only")
    limit = a.time_limit or TIME_LIMIT["cuda" if "cuda" in a.device else "cpu"]
    todo = jobs(a.suite, a.only)
    devices = a.device.split(",")
    rows = []
    with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
        futures = [pool.submit(one, j, devices[k % len(devices)], limit) for k, j in enumerate(todo)]
        for future in concurrent.futures.as_completed(futures):
            row = future.result()
            rows.append(row)
            print(f"{row['source']:5} {row['name']:40} {row['result']:7} {row.get('why', '')}", flush=True)
    head = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
    ).stdout.strip()
    if a.update:
        # The table as it was, with the rows run here in place of theirs.
        record = json.loads(pathlib.Path(a.update).read_text())
        for row in rows:
            row["commit"] = head
        again = {(r["source"], r["name"]) for r in rows}
        rows = [r for r in record["rows"] if (r["source"], r["name"]) not in again] + rows
    rows.sort(key=lambda r: (r["source"], r["name"]))
    counts = {k: sum(1 for r in rows if r["result"] == k) for k in ("pass", "fail", "error", "timeout", "skipped")}
    print("totals:", ", ".join(f"{v} {k}" for k, v in counts.items()))
    for r in rows:
        if r["result"] in ("fail", "timeout"):
            print(f"  {r['result']}  {r['source']}/{r['name']}: {r['why']}")
    if a.update:
        record.update(totals=counts, rows=rows)
        pathlib.Path(a.update).write_text(json.dumps(record, indent=1) + "\n")
    if a.json:
        record = {"commit": head, "device": a.device, "totals": counts, "rows": rows}
        pathlib.Path(a.json).write_text(json.dumps(record, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
