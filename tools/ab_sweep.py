# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Run the small inputs in two arms and compare them: an A/B sweep.

    uv run tools/ab_sweep.py run A.json [--set KEY=VALUE ...] [--checkout PATH] [--device cuda:0 | --devices cuda:0,cuda:1]
                                        [--deterministic]
    uv run tools/ab_sweep.py run B.json --set linear_solver=cudss-lazy --devices cuda:0,cuda:1
    uv run tools/ab_sweep.py compare A.json B.json [--repeats 2]

An arm is a setting, a commit or an environment. `run` writes one record file
per arm; `compare` puts two of them side by side. It replaces the sweeps
written by hand for one change each (the matching on and off, a retry rule,
a solver option).

run
    Every input of `references/small_problems/inputs` (or those that
    `--inputs` names, or whose name contains a `-k` pattern) runs in a process
    of its own, as `inspect_model` allows: an input that is not runnable is
    recorded as such and not run. Each runs with `--preset febio_warp`, or
    with the defaults where the preset refuses the input (the record says so,
    and why), and with the arm's settings on top:

    --set KEY=VALUE   a run choice (`analysis/choices.py`, as `build_system`
                      takes it); an argument of `run` (`RUN_OPTIONS`:
                      `linear_solver`, "auto" by default, the direct solve of
                      the device; `factor_dtype`; `refine`), so that a named
                      linear setting is a list of these pairs; or
                      a module setting of the package, by its dotted path
                      under `febio_warp`, for example
                      `solvers.linear.cudss.MATCHING=AUTO`. VALUE is read as
                      JSON where it parses, else as text. May repeat.
    --deterministic   Warp's deterministic mode (run to run) for every kernel
                      of each run, with 8 atomic writes allowed per thread,
                      as `measure_newton.py --deterministic`; with
                      `--set solvers.linear.cudss.DETERMINISTIC=true` for
                      cuDSS's, the two switches under which a GPU run's end
                      state is meant to repeat. Kept in the arm.
    --checkout PATH   run the inputs with the code and environment of another
                      checkout (a worktree of another commit): its
                      `.venv/bin/python`, which imports that checkout's
                      `febio_warp`. The inputs are this checkout's.

    Per input the record has the steps, iterations, failed time steps,
    analyses and factorizations, the wall time of the run and the seconds in
    cuDSS's analysis, the guard's counters (refined solves, check failures,
    perturbed factorizations, rowwise_max, near_misses, and for FP32 factors
    the refinement's contraction_max and slow_refinements, and with
    refine="auto" its steps, step_ratio_max and fallbacks), how the run stopped
    if it did, and the end state: its norm, largest |u| and a hash, and the
    displacement itself in `A.states/<input>.npz`, for `compare`. The record
    names the commit, the versions and the run choices, and for each input
    the processes that were on a GPU when it started and the host's load
    before and after it, as `tools/time_applications.py` reads them.

    --devices LIST    share the inputs out between the devices, one process
                      per device at a time, longest first to the least loaded
                      (as `run_tests.py --devices`), by the wall times of an
                      earlier record (`--balance`) or by their number. The
                      timing of such a run is marked "shared": the cards share
                      the host. Timings to quote come from one card alone.

compare
    One table: the inputs that ran to the end in one arm only (lost, gained),
    those whose counts differ, the relative difference of the end states
    (largest |u_B - u_A| over largest |u_A|), largest first and flagged over
    1e-9 and over 1e-6, the guard's counters, and the total time of the
    inputs that ran in both. It exits 1 if an input was lost, or its counts
    differ, or its end state differs by more than 1e-6. Inputs run on a
    loaded host (`time_applications.LOADED`, before or after the run) are
    named, and their times do not count.

    --repeats N       run each input that differs N times more in each arm
                      (the arm as its record has it), and judge each
                      difference against the spread of the arm's own runs: a
                      count whose range in A overlaps its range in B, an end
                      state that differs between the arms by no more than
                      within one, and a lost input that also stops in a run of
                      A, are "within spread" and not counted against B. A
                      count is a sum of decisions at thresholds, and a GPU
                      run's can move from one run to the next
                      (docs/design/restart.md, R10). For these inputs the
                      table also says whether B's median wall time is slower
                      than A's by more than A's spread, capped at 5 % of A's
                      median (`time_applications.SLOWER`), as the pin gate
                      judges time; a note, not a finding, since a sweep's
                      inputs are small and its timing often shared.
"""

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
INPUTS = ROOT / "references" / "small_problems" / "inputs"

#: The counts compared, and the guard's counters (solvers/linear/cudss.py, STATS).
COUNTS = ("steps", "iterations", "failed_steps", "analyses", "factorizations")
GUARD = (
    "refined_solves",
    "check_failures",
    "perturbed_factorizations",
    "rowwise_max",
    "near_misses",
    "slow_refinements",
    "contraction_max",
    "auto_steps",
    "fallbacks",
    "step_ratio_max",
)
#: The guard's counters that are measures, not counts: the table gives the largest, and they move in their last
#: digits from run to run, so an input is not listed for them.
MEASURES = ("rowwise_max", "contraction_max", "step_ratio_max")
#: Distributions whose versions are recorded, where installed.
PACKAGES = (
    "warp-lang",
    "numpy",
    "nvmath-python",
    "nvidia-cudss-cu13",
    "nvidia-cudss-cu12",
    "cupy-cuda13x",
    "cupy-cuda12x",
)
#: The two levels of the end-state flag.
FLAGS = (1e-9, 1e-6)
#: How a child's result line starts.
LINE = "AB_SWEEP "


# --- one input, in a process of its own -------------------------------------------------------


def parse_value(text):
    try:
        return json.loads(text)
    except ValueError:
        return text


#: The --set keys that are arguments of `run` (analysis/steps.py), not run choices of `build_system`:
#: the linear solver and its options. A named set of them (a linear preset) is a list of --set pairs.
RUN_OPTIONS = ("linear_solver", "factor_dtype", "refine")


def split_settings(pairs):
    """`--set` pairs as (run choices, {argument of run: value}, {dotted module path: value}).

    The arguments of run (RUN_OPTIONS) always include linear_solver, "auto" unless set."""
    chosen, modules, options = {}, {}, {"linear_solver": "auto"}
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit(f"ab_sweep: --set takes KEY=VALUE, got {pair!r}")
        key, value = pair.split("=", 1)
        if key in RUN_OPTIONS:
            options[key] = value if key == "linear_solver" else parse_value(value)
        elif "." in key:
            modules[key] = parse_value(value)
        else:
            chosen[key] = parse_value(value)
    return chosen, options, modules


def _stats(module_name):
    try:
        return importlib.import_module(module_name).STATS
    except (ImportError, AttributeError):
        return {}


def one(path, device, state, pairs, deterministic=False):
    """Run one input; return its record (a dict that JSON can hold)."""
    import numpy as np
    import warp as wp

    wp.config.quiet = True
    if deterministic:
        # Before any kernel of the package is compiled (measure_newton.py, --deterministic).
        wp.config.deterministic = wp.DeterministicMode.RUN_TO_RUN
        wp.config.deterministic_max_records = 8
    import febio_warp
    from febio_warp.analysis.choices import PRESETS
    from febio_warp.analysis.steps import build_system, inspect_model, run
    from febio_warp.io import read_feb
    from febio_warp.solvers.linear import warp_linear
    from febio_warp.solvers.nonlinear import newton

    chosen, options, modules = split_settings(pairs)
    solver = options["linear_solver"]
    for dotted, value in modules.items():
        name, attribute = dotted.rsplit(".", 1)
        module = importlib.import_module(f"febio_warp.{name}")
        if not hasattr(module, attribute):
            raise SystemExit(f"ab_sweep: febio_warp.{name} has no setting {attribute}")
        setattr(module, attribute, value)
    out = {"package": os.path.dirname(febio_warp.__file__), "versions": versions()}
    model = read_feb(path)
    report = inspect_model(model)
    if not report.runnable:
        out.update(outcome="not runnable", missing=sorted({f"{e.category}: {e.febio_name}" for e in report.missing()}))
        return out
    try:
        system = build_system(model, device=device, **{**PRESETS["febio_warp"], **chosen})
        out["preset"] = "febio_warp"
    except Exception as err:  # the preset refuses the input: the defaults, and why
        out.update(preset="defaults", preset_refused=f"{type(err).__name__}: {err}"[:300])
        system = build_system(model, device=device, **chosen)
    out["choices"] = {k: v for k, v in dict(system.choices).items() if isinstance(v, (str, int, float, bool))}
    out["linear_solver"] = warp_linear.resolve(solver, system.device, warn=False)
    out["run_options"] = options
    newton.reset_stats()
    warp_linear.reset_stats()
    for name in ("cudss", "cudss_reuse"):
        if importlib.util.find_spec(f"febio_warp.solvers.linear.{name}") is not None:
            try:
                module = importlib.import_module(f"febio_warp.solvers.linear.{name}")
                module.reset()
            except ImportError:  # the cuDSS packages are not installed: no counters
                pass
    failed = [0]

    def log(*message):
        failed[0] += "failed" in " ".join(str(m) for m in message)

    start = time.perf_counter()
    results = None
    try:
        results = run(system, log=log, **options)
        out["outcome"] = "finished"
    except Exception as err:  # a run that stops is a result too
        out.update(outcome="stopped", stopped=f"{type(err).__name__}: {err}"[:300])
    if system.device.is_cuda:
        wp.synchronize_device(system.device)
    out["wall"] = round(time.perf_counter() - start, 3)
    out["iterations"] = newton.STATS["iterations"]
    out["failed_steps"] = failed[0]
    out["factorizations"] = warp_linear.STATS.get("factorizations")
    cudss, reuse = _stats("febio_warp.solvers.linear.cudss"), _stats("febio_warp.solvers.linear.cudss_reuse")
    out["analyses"] = cudss.get("analyses", 0) + reuse.get("analyses", 0)
    out["seconds_analysis"] = round(cudss.get("seconds_analysis", 0.0) + reuse.get("seconds_analysis", 0.0), 3)
    out["guard"] = {k: cudss.get(k) for k in GUARD}
    if results is not None:
        out["steps"] = len(results.iterations)
        u = np.asarray(results.states[-1].displacement, dtype=np.float64)
        out["norm"] = float(np.linalg.norm(u))
        out["largest_u"] = float(np.linalg.norm(u.reshape(len(u), -1), axis=1).max()) if u.size else 0.0
        out["sha256"] = hashlib.sha256(u.tobytes()).hexdigest()
        np.savez_compressed(state, u=u)
    return out


# --- an arm: the inputs, in processes, on one or more devices ---------------------------------


def versions():
    out = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


def commit(root):
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True)
    except OSError:
        return None
    if head.returncode != 0:
        return None
    return head.stdout.strip() + (" with uncommitted changes" if dirty.stdout.strip() else "")


def gpu_processes(ours=()):
    """The compute processes on any GPU but our own (pid and bus), as nvidia-smi lists them."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,gpu_bus_id", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
    except OSError:
        return []
    lines = [line.strip() for line in out.stdout.splitlines() if line.strip()]
    return [line for line in lines if line.split(",")[0].strip() not in {str(p) for p in ours}]


def select(names, patterns, folder=INPUTS):
    """The inputs of `folder` (stems), those `names` names, or whose stem contains a pattern."""
    every = sorted(p.stem for p in pathlib.Path(folder).glob("*.feb"))
    if names:
        missing = sorted(set(names) - set(every))
        if missing:
            raise SystemExit(f"ab_sweep: no input {', '.join(missing)} in {folder}")
        every = [n for n in every if n in names]
    if patterns:
        every = [n for n in every if any(p in n for p in patterns)]
    return every


def _tool(name):
    """Another script of tools/, as a module."""
    spec = importlib.util.spec_from_file_location(f"_{name}", ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_TIME = []


def _time():
    """The pin gate's rules for time (tools/time_applications.py): host_load,
    LOADED and SLOWER. Loaded on first use, in the parent only: the child that
    runs an input may be another checkout, whose package that tool need not
    match."""
    if not _TIME:
        _TIME.append(_tool("time_applications"))
    return _TIME[0]


def _split(names, devices, balance):
    """{device: [inputs]}: run_tests.py's split, each input one "module", by the walls of `balance`."""
    run_tests = _tool("run_tests")
    seconds = None
    if balance:
        record = json.loads(pathlib.Path(balance).read_text())
        seconds = {n: r["wall"] for n, r in record["inputs"].items() if r.get("wall") is not None}
    shares, _ = run_tests.split_modules(dict.fromkeys(names, 1), list(devices), seconds)
    return shares


def run_arm(arm, names, devices, out, balance=None, time_limit=900, folder=INPUTS, say=print):
    """Run `names` in `arm`, write the record to `out`; the record."""
    # Absolute: each input's process runs in the arm's checkout.
    out = pathlib.Path(out).resolve()
    states = out.with_suffix(".states")
    states.mkdir(parents=True, exist_ok=True)
    checkout = pathlib.Path(arm["checkout"]).resolve() if arm.get("checkout") else ROOT
    python = str(checkout / ".venv" / "bin" / "python") if arm.get("checkout") else sys.executable
    record = {
        "tool": "ab_sweep",
        "arm": dict(arm, python=python),
        "commit": commit(checkout),
        "inputs_commit": commit(ROOT),
        "host": platform.node(),
        "devices": list(devices),
        "inputs_dir": str(folder),
        "shared": len(devices) > 1,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "versions": None,
        "inputs": {},
    }
    shares = _split(names, devices, balance) if len(devices) > 1 else {devices[0]: list(names)}
    lock, ours = threading.Lock(), set()

    def save():
        out.write_text(json.dumps(record, indent=1))

    def work(device):
        for name in shares[device]:
            with lock:
                company = gpu_processes(ours)
            load = _time().host_load()
            state = states / f"{name}.npz"
            command = [
                python,
                str(ROOT / "tools" / "ab_sweep.py"),
                "one",
                str(pathlib.Path(folder) / f"{name}.feb"),
                device,
                str(state),
            ]
            for pair in arm.get("set", []):
                command += ["--set", pair]
            if arm.get("deterministic"):
                command.append("--deterministic")
            began = time.perf_counter()
            process = subprocess.Popen(command, cwd=checkout, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            with lock:
                ours.add(process.pid)
            try:
                stdout, stderr = process.communicate(timeout=time_limit)
                lines = [line for line in stdout.splitlines() if line.startswith(LINE)]
                if process.returncode == 0 and lines:
                    result = json.loads(lines[-1][len(LINE) :])
                else:
                    tail = (stderr or stdout).strip().splitlines()[-4:]
                    result = {"outcome": "error", "error": f"exit {process.returncode}: " + " | ".join(tail)}
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
                result = {"outcome": "error", "error": f"over the time limit of {time_limit} s"}
            finally:
                with lock:
                    ours.discard(process.pid)
            result.update(
                device=device,
                process_seconds=round(time.perf_counter() - began, 2),
                gpu_processes_before=company,
                host_load_before=load,
                host_load_after=_time().host_load(),
            )
            with lock:
                if record["versions"] is None and "versions" in result:
                    record["versions"] = result["versions"]
                    record["package"] = result.get("package")
                result.pop("versions", None)
                result.pop("package", None)
                record["inputs"][name] = result
                save()
                done = len(record["inputs"])
            shown = (
                result.get("error")
                or result.get("stopped")
                or (f"{result['wall']:.2f} s" if "wall" in result else result["outcome"])
            )
            say(f"[{device}] {done}/{len(names)} {name}: {result['outcome']}, {shown}", flush=True)

    started = time.perf_counter()
    threads = [threading.Thread(target=work, args=(d,)) for d in shares if shares[d]]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    record["seconds"] = round(time.perf_counter() - started, 1)
    record["inputs"] = dict(sorted(record["inputs"].items()))
    save()
    outcomes = {}
    for r in record["inputs"].values():
        outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
    say(
        f"ab_sweep: {len(names)} inputs in {record['seconds']:.0f} s on {', '.join(devices)}"
        f"{' (timing shared)' if record['shared'] else ''}: "
        + ", ".join(f"{v} {k}" for k, v in sorted(outcomes.items())),
        flush=True,
    )
    return record


# --- compare ----------------------------------------------------------------------------------


def _state(path, name):
    import numpy as np

    file = pathlib.Path(path).with_suffix(".states") / f"{name}.npz"
    return np.load(file)["u"] if file.exists() else None


def end_difference(a, b):
    """max |u_b - u_a| over max |u_a| (per node where u has columns); None where a state is missing."""
    import numpy as np

    if a is None or b is None or a.shape != b.shape:
        return None
    rows = lambda u: np.linalg.norm(u.reshape(len(u), -1), axis=1) if u.size else np.zeros(1)
    scale = max(float(rows(a).max()), 1e-300)
    return float(rows(b - a).max()) / scale


def counts_of(r):
    return {k: r.get(k) for k in COUNTS}


def classify(a_record, b_record, a_path=None, b_path=None):
    """Per input: what differs between two records. {name: {...}}"""
    a, b = a_record["inputs"], b_record["inputs"]
    out = {}
    for name in sorted(set(a) | set(b)):
        x, y = a.get(name, {"outcome": "absent"}), b.get(name, {"outcome": "absent"})
        row = {"a": x["outcome"], "b": y["outcome"]}
        fa, fb = x["outcome"] == "finished", y["outcome"] == "finished"
        if fa and not fb:
            row["lost"] = y.get("stopped") or y.get("error") or y["outcome"]
        elif fb and not fa:
            row["gained"] = x.get("stopped") or x.get("error") or x["outcome"]
        if fa and fb:
            ca, cb = counts_of(x), counts_of(y)
            row["counts"] = {k: (ca[k], cb[k]) for k in COUNTS if ca[k] != cb[k]}
            difference = None
            if a_path and b_path:
                difference = end_difference(_state(a_path, name), _state(b_path, name))
            if difference is None:
                difference = 0.0 if x.get("sha256") == y.get("sha256") else None
            row["end"] = difference
            # The measures (MEASURES) move in their last digits from run to run: the table gives
            # their largest value, and an input is listed only where a count of the guard differs.
            row["guard"] = {
                k: ((x.get("guard") or {}).get(k), (y.get("guard") or {}).get(k))
                for k in GUARD
                if k not in MEASURES and (x.get("guard") or {}).get(k) != (y.get("guard") or {}).get(k)
            }
        out[name] = row
    return out


def differs(row):
    return bool(
        row.get("lost")
        or row.get("gained")
        or row.get("counts")
        or (row.get("end") or 0) > FLAGS[0]
        or row.get("end", 0) is None
    )


def spread(runs, a_runs, b_runs, name):
    """Whether each difference of `name` lies within the spread of the arms' own runs.

    runs: {"a": [records], "b": [records]} of the repeats plus the originals. Returns
    {"counts": {key: bool}, "end": bool or None, "lost": bool or None}."""
    out = {"counts": {}, "end": None, "lost": None}
    ra = [r["inputs"].get(name, {"outcome": "absent"}) for r in runs["a"]]
    rb = [r["inputs"].get(name, {"outcome": "absent"}) for r in runs["b"]]
    fa = [r for r in ra if r["outcome"] == "finished"]
    fb = [r for r in rb if r["outcome"] == "finished"]
    for key in COUNTS:
        va, vb = [r.get(key) for r in fa], [r.get(key) for r in fb]
        if va and vb and None not in va + vb:
            out["counts"][key] = min(va) <= max(vb) and min(vb) <= max(va)
    # The lost input: within spread if A also failed to finish in one of its runs.
    out["lost"] = len(fa) < len(ra)
    out["gained"] = len(fb) < len(rb)
    wa, wb = [r["wall"] for r in fa], [r["wall"] for r in fb]
    if wa and wb:
        allowance = min(max(wa) - min(wa), _time().SLOWER * statistics.median(wa))
        out["slower"] = statistics.median(wb) - statistics.median(wa) > allowance
    ua = [_state(p, name) for p, r in zip(a_runs, ra) if r["outcome"] == "finished"]
    ub = [_state(p, name) for p, r in zip(b_runs, rb) if r["outcome"] == "finished"]
    if ua and ub and all(u is not None for u in ua + ub):
        within = max(
            [end_difference(ua[0], u) or 0.0 for u in ua[1:]]
            + [end_difference(ub[0], u) or 0.0 for u in ub[1:]]
            + [0.0]
        )
        between = end_difference(ua[0], ub[0]) or 0.0
        out["end"] = between <= within
    return out


def table(a_record, b_record, rows, judged=None):
    """(lines, number of findings against B)."""
    judged = judged or {}
    lines = [
        f"A: {a_record['arm']} at {a_record.get('commit')}, {a_record.get('devices')}",
        f"B: {b_record['arm']} at {b_record.get('commit')}, {b_record.get('devices')}",
    ]
    found = set()  # the inputs with a finding against B
    lost = [n for n, r in rows.items() if r.get("lost")]
    gained = [n for n, r in rows.items() if r.get("gained")]
    counted = [n for n, r in rows.items() if r.get("counts")]
    ends = sorted((n for n, r in rows.items() if r.get("end") is None and r["a"] == r["b"] == "finished"))
    both = [n for n, r in rows.items() if r["a"] == "finished" and r["b"] == "finished"]
    lines.append(
        f"inputs: {len(rows)}; finished in both {len(both)}; lost {len(lost)}; gained {len(gained)}; "
        f"counts differ {len(counted)}; not runnable in A {sum(r['a'] == 'not runnable' for r in rows.values())}"
    )

    def mark(name, kind, key=None):
        j = judged.get(name)
        if j is None:
            if kind != "gained":
                found.add(name)
            return ""
        ok = j["counts"].get(key) if kind == "counts" else j.get(kind)
        if ok:
            return " (within spread)"
        if kind != "gained":
            found.add(name)
        return " (beyond spread)" if ok is not None else ""

    lines += ["", "| Lost: finished in A only | B |", "| --- | --- |"]
    lines += [f"| {n}{mark(n, 'lost')} | {rows[n]['lost']} |" for n in lost] or ["| (none) | |"]
    lines += ["", "| Gained: finished in B only | A |", "| --- | --- |"]
    lines += [f"| {n}{mark(n, 'gained')} | {rows[n]['gained']} |" for n in gained] or ["| (none) | |"]
    lines += ["", "| Counts that differ | A -> B |", "| --- | --- |"]
    for n in counted:
        parts = [f"{k} {x} -> {y}{mark(n, 'counts', k)}" for k, (x, y) in rows[n]["counts"].items()]
        lines.append(f"| {n} | {'; '.join(parts)} |")
    if not counted:
        lines.append("| (none) | |")
    lines += ["", "| End state, relative difference (largest first) | difference | flag |", "| --- | --- | --- |"]
    shown = sorted((n for n in both if (rows[n].get("end") or 0) > 0), key=lambda n: -rows[n]["end"])
    for n in shown:
        d = rows[n]["end"]
        flag = "> 1e-6" if d > FLAGS[1] else "> 1e-9" if d > FLAGS[0] else ""
        note = ""
        if d > FLAGS[1]:
            note = mark(n, "end")
        elif d > FLAGS[0] and n in judged:
            note = " (within spread)" if judged[n].get("end") else " (beyond spread)"
        lines.append(f"| {n} | {d:.3g} | {flag}{note} |")
    if not shown:
        lines.append("| (none: every end state the same) | | |")
    for n in ends:
        lines.append(f"| {n} | no states to compare, hashes differ | ? |")
    lines.append(f"identical end states: {sum(1 for n in both if rows[n].get('end') == 0)} of {len(both)}")
    guards = [n for n in both if rows[n].get("guard")]
    lines += ["", "| Guard counter | A | B |", "| --- | --- | --- |"]
    for key in GUARD:
        fold = max if key in MEASURES else sum
        va = fold([(a_record["inputs"][n].get("guard") or {}).get(key) or 0 for n in both] or [0])
        vb = fold([(b_record["inputs"][n].get("guard") or {}).get(key) or 0 for n in both] or [0])
        lines.append(f"| {key} | {va:.3g} | {vb:.3g} |")
    if guards:
        lines.append(
            "guard counts that differ: "
            + "; ".join(
                f"{n} " + ", ".join(f"{k} {x} -> {y}" for k, (x, y) in rows[n]["guard"].items()) for n in guards
            )
        )
    slower = sorted(n for n, j in judged.items() if j.get("slower"))
    if slower:
        lines.append(f"slower in B beyond A's spread (capped at 5 %), of the inputs run again: {', '.join(slower)}")
    loaded_any = set()
    for record, label in ((a_record, "A"), (b_record, "B")):
        loaded = sorted(
            n
            for n, r in record["inputs"].items()
            if any(x is not None and x > _time().LOADED for x in (r.get("host_load_before"), r.get("host_load_after")))
        )
        loaded_any.update(loaded)
        if loaded:
            more = ", ..." if len(loaded) > 8 else ""
            lines.append(
                f"{label}: the host was loaded during {len(loaded)} inputs ({', '.join(loaded[:8])}{more}); "
                "their times do not count"
            )
    shared = " (shared: more than one card at a time)" if a_record.get("shared") or b_record.get("shared") else ""
    # A loaded host's times do not count: the totals leave out an input
    # loaded in either arm.
    timed = [n for n in both if n not in loaded_any]
    wa = sum(a_record["inputs"][n]["wall"] for n in timed)
    wb = sum(b_record["inputs"][n]["wall"] for n in timed)
    sa = sum(a_record["inputs"][n].get("seconds_analysis") or 0 for n in timed)
    sb = sum(b_record["inputs"][n].get("seconds_analysis") or 0 for n in timed)
    left_out = f", leaving out {len(both) - len(timed)} run on a loaded host" if len(timed) < len(both) else ""
    lines += [
        "",
        f"total time of the {len(timed)} inputs finished in both{left_out}{shared}: A {wa:.1f} s, B {wb:.1f} s"
        + (f" ({100 * (wb / wa - 1):+.1f} %)" if wa else "")
        + f"; analysis A {sa:.1f} s, B {sb:.1f} s",
        f"sweep wall time: A {a_record.get('seconds')} s, B {b_record.get('seconds')} s",
    ]
    return lines, len(found)


def compare(args):
    a_record = json.loads(pathlib.Path(args.a).read_text())
    b_record = json.loads(pathlib.Path(args.b).read_text())
    rows = classify(a_record, b_record, args.a, args.b)
    judged = {}
    if args.repeats:
        names = [n for n, r in rows.items() if differs(r) and r["a"] != "not runnable"]
        runs = {"a": [a_record], "b": [b_record]}
        paths = {"a": [args.a], "b": [args.b]}
        if names:
            print(f"ab_sweep: {len(names)} inputs differ; {args.repeats} more runs of each in each arm", flush=True)
        for i in range(args.repeats):
            for side, record in (("a", a_record), ("b", b_record)):
                base = pathlib.Path(args.a if side == "a" else args.b)
                out = base.with_name(f"{base.stem}.repeat{i + 1}.json")
                if names:
                    runs[side].append(
                        run_arm(
                            record["arm"],
                            names,
                            record["devices"],
                            out,
                            time_limit=args.time_limit,
                            folder=record.get("inputs_dir", INPUTS),
                        )
                    )
                    paths[side].append(str(out))
        judged = {n: spread(runs, paths["a"], paths["b"], n) for n in names}
    lines, findings = table(a_record, b_record, rows, judged)
    print("\n".join(lines))
    print(
        f"findings against B: {findings} inputs"
        + (" (differences beyond the arms' own spread)" if args.repeats else "")
    )
    return 1 if findings else 0


# --- command line -----------------------------------------------------------------------------


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run the inputs in one arm")
    r.add_argument("out")
    r.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    r.add_argument("--checkout", default=None, metavar="PATH")
    r.add_argument("--deterministic", action="store_true", help="Warp's deterministic mode (run to run)")
    where = r.add_mutually_exclusive_group()
    where.add_argument("--device", default=None)
    where.add_argument("--devices", default=None, metavar="LIST")
    r.add_argument(
        "--balance", default=None, metavar="RECORD", help="an earlier record whose wall times weigh the split"
    )
    r.add_argument(
        "--inputs", action="append", default=[], metavar="NAMES", help="inputs by name (comma-separated); may repeat"
    )
    r.add_argument(
        "-k", action="append", default=[], dest="patterns", metavar="PATTERN", help="inputs whose name contains PATTERN"
    )
    r.add_argument("--inputs-dir", default=str(INPUTS), help=argparse.SUPPRESS)
    r.add_argument("--time-limit", type=int, default=900, help="seconds per input (default 900)")
    c = sub.add_parser("compare", help="compare two records of run")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--repeats", type=int, default=0)
    c.add_argument("--time-limit", type=int, default=900)
    o = sub.add_parser("one", help="(internal) run one input and print its record")
    o.add_argument("input")
    o.add_argument("device")
    o.add_argument("state")
    o.add_argument("--set", action="append", default=[])
    o.add_argument("--deterministic", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "one":
        print(LINE + json.dumps(one(args.input, args.device, args.state, args.set, args.deterministic)), flush=True)
        return 0
    if args.command == "compare":
        return compare(args)
    split_settings(args.set)  # a bad --set stops here, before any run
    names = select([n for item in args.inputs for n in item.split(",") if n], args.patterns, args.inputs_dir)
    if not names:
        raise SystemExit("ab_sweep: no input selected")
    devices = args.devices.split(",") if args.devices else [args.device or "cuda:0"]
    if len(set(devices)) != len(devices):
        raise SystemExit("ab_sweep: a device is named twice")
    arm = {"set": args.set, "checkout": args.checkout, "deterministic": args.deterministic}
    record = run_arm(arm, names, devices, args.out, args.balance, args.time_limit, args.inputs_dir)
    return 1 if any(r["outcome"] == "error" for r in record["inputs"].values()) else 0


if __name__ == "__main__":
    sys.exit(main())
