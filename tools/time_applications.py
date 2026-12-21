# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Time the four applications of the pin gate, and compare two pins.

    uv run tools/time_applications.py run OUT.json [--device cuda:0] [--repeats 3] [--input NAME ...]
                                          [--linear-preset NAME] [--set PATH=VALUE ...]
    uv run tools/time_applications.py compare BEFORE.json AFTER.json

The gate for a move of the Warp, cuDSS, nvmath-python or CuPy pin, and for a
change to how cuDSS is called ([compatibility](../docs/compatibility.md#version-policy)):
the read-back test of the cuDSS settings (`tests/test_cudss_settings.py`), and
these four inputs timed alone on one card, before and after, with the
analysis seconds and the counts.

run
    Runs each input `--repeats` times, the inputs in turn within each
    repeat, each run in a process of its own (`tools/measure_newton.py`,
    NONLINEAR "input", LINEAR_SOLVER "cudss", `--preset febio_warp`; with
    `--linear-preset NAME`, that linear preset in place of LINEAR_SOLVER,
    its settings, analysis/choices.py `expand`, in the record; with
    `--set PATH=VALUE`, that module setting of the package passed to each
    run, as `--set` of measure_newton.py, and kept in the record), and
    writes the runs to OUT.json with the commit and the versions of Warp,
    nvmath-python, cuDSS and CuPy. "Alone" is the caller's to arrange: no
    other process on the card, and no other heavy work on the host (the
    analysis runs there). Before each run the processes on the GPUs are
    listed (`nvidia-smi`), and before and after it the host's one-minute
    load average is read, so a run that had company is marked so.

compare
    For each input: the median wall time, analysis seconds and seconds
    outside the solver (the wall time less the factorizations and
    back-solves, where both files have it) of each file, and the counts (steps, iterations, reformations, factorizations,
    back-solves, failed steps, analyses). It flags an input whose counts
    differ between the two files or between the runs of one, and one whose
    median wall time, median analysis seconds or median seconds outside the
    solver is slower after than
    before by more than an allowance: the spread (largest less smallest) of
    the runs before, but never more than 5 % of the median before
    (`SLOWER`), so one slow run before cannot hide a slowdown. It exits 1 if
    any is flagged. A count that differs is a finding to explain, not by
    itself a failure: a GPU run's counts can move from one run to the next
    (docs/design/restart.md, R10). It also flags a file with a run on a
    loaded host (a one-minute load average above half the host's
    processors, before or after the run), and one with a run whose load
    could not be read: their times are not shown to be alone.

The inputs are public: three of the FEBio model repository
(`FEBIO_MODEL_REPOSITORY`; projects 134 and 153) and `tv_small_deploy` of
`references/small_problems`.
"""

import argparse
import importlib.metadata
import json
import os
import pathlib
import statistics
import subprocess
import sys

from febio_warp.analysis.choices import LINEAR_PRESETS, expand

ROOT = pathlib.Path(__file__).resolve().parents[1]

#: name -> (where, path): "repository" paths are under FEBIO_MODEL_REPOSITORY.
INPUTS = {
    "Parametric_Mitral": ("repository", "project_153/Parametric_Mitral.feb"),
    "P2Prolapse_Mitral": ("repository", "project_134/P2Prolapse_Mitral.feb"),
    "Dilation_Mitral": ("repository", "project_134/Dilation_Mitral.feb"),
    "tv_small_deploy": ("references", "references/small_problems/inputs/tv_small_deploy.feb"),
}

#: The counts compared, as measure_newton.py names them.
COUNTS = ("steps", "iterations", "reformations", "factorizations", "back_solves", "failed_steps", "analyses")

#: Distributions whose versions are recorded, where installed.
PACKAGES = (
    "warp-lang",
    "nvmath-python",
    "nvidia-cudss-cu13",
    "nvidia-cudss-cu12",
    "cupy-cuda13x",
    "cupy-cuda12x",
)


def input_path(name: str, environ=None) -> pathlib.Path:
    """The .feb file of an input of INPUTS."""
    environ = os.environ if environ is None else environ
    where, path = INPUTS[name]
    if where == "references":
        return ROOT / path
    root = environ.get("FEBIO_MODEL_REPOSITORY")
    if not root:
        raise SystemExit(f"time_applications: {name} needs FEBIO_MODEL_REPOSITORY (the FEBio model repository)")
    return pathlib.Path(root).expanduser() / path


def versions() -> dict:
    out = {}
    for name in PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


def commit() -> str | None:
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    except OSError:
        return None
    if head.returncode != 0:
        return None
    return head.stdout.strip() + (" with uncommitted changes" if dirty.stdout.strip() else "")


def gpu_processes() -> list[str]:
    """The compute processes on any GPU, as nvidia-smi lists them ([] where it cannot be run)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,gpu_bus_id", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
    except OSError:
        return []
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def host_load() -> float | None:
    """The host's one-minute load average per processor (None where it cannot be read)."""
    try:
        return os.getloadavg()[0] / (os.cpu_count() or 1)
    except (AttributeError, OSError):
        return None


#: A run with a larger load per processor than this, before or after it, had company on the host.
LOADED = 0.5

#: The largest allowance for a slower median, as a fraction of the median before.
SLOWER = 0.05


def run_one(name: str, device: str, linear_preset: str | None = None, settings=()) -> dict:
    """One run of an input in a process of its own: measure_newton.py's JSON
    line. With `linear_preset`, the run asks for it in place of "cudss";
    each of `settings` ("PATH=VALUE") goes to it as `--set`."""
    solve = ["--linear-preset", linear_preset] if linear_preset else ["cudss"]
    command = [
        sys.executable,
        str(ROOT / "tools" / "measure_newton.py"),
        str(input_path(name)),
        device,
        "input",
        *solve,
        "--preset",
        "febio_warp",
        *[a for pair in settings for a in ("--set", pair)],
    ]
    out = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    lines = [line for line in out.stdout.splitlines() if line.startswith("{")]
    if out.returncode != 0 or not lines:
        tail = (out.stderr or out.stdout).strip().splitlines()[-5:]
        return {"input": name, "error": f"exit {out.returncode}: " + " | ".join(tail)}
    return dict(json.loads(lines[-1]), input=name)


def run(args) -> int:
    names = args.input or list(INPUTS)
    for name in names:
        if name not in INPUTS:
            raise SystemExit(f"time_applications: no input {name!r}; the inputs are {', '.join(INPUTS)}")
        input_path(name)  # every input found before the first run
    record = {"commit": commit(), "device": args.device, "versions": versions(), "runs": []}
    linear_preset = getattr(args, "linear_preset", None)
    if linear_preset is not None:
        record["linear_preset"] = {linear_preset: expand(linear_preset)}
    settings = getattr(args, "set", None) or []
    if settings:
        record["settings"] = settings
    for repeat in range(args.repeats):
        for name in names:
            company, load = gpu_processes(), host_load()
            result = run_one(name, args.device, linear_preset, settings)
            result.update(
                repeat=repeat, gpu_processes_before=company, host_load_before=load, host_load_after=host_load()
            )
            record["runs"].append(result)
            shown = result.get("error") or f"{result['wall']:.2f} s, {result['analyses']} analyses"
            print(f"{name} {repeat + 1}/{args.repeats}: {shown}", flush=True)
            pathlib.Path(args.out).write_text(json.dumps(record, indent=1))
    return 0 if all("error" not in r for r in record["runs"]) else 1


def summary(record: dict) -> dict:
    """Per input: the walls, the analysis seconds, the seconds outside the
    solver (records made before it was kept have none) and the set of count
    tuples of its runs."""
    out = {}
    for r in record["runs"]:
        if "error" in r:
            continue
        s = out.setdefault(r["input"], {"wall": [], "analysis": [], "outside": [], "counts": set()})
        s["wall"].append(r["wall"])
        s["analysis"].append(r.get("seconds_analysis", 0.0))
        if "seconds_outside_solver" in r:
            s["outside"].append(r["seconds_outside_solver"])
        s["counts"].add(tuple(r.get(k) for k in COUNTS))
    return out


def compare(before: dict, after: dict) -> tuple[list[str], list[str]]:
    """(lines of the table, the flags), for two records of `run`."""
    a, b = summary(before), summary(after)
    lines = [
        f"before: {before.get('commit')} {before.get('versions')}",
        f"after:  {after.get('commit')} {after.get('versions')}",
        "input | wall before | wall after | change | analysis before | analysis after"
        + " | outside before | outside after | counts "
        + "("
        + ", ".join(COUNTS)
        + ")",
    ]
    flags = []
    for name in [n for n in INPUTS if n in a or n in b] + sorted((set(a) | set(b)) - set(INPUTS)):
        if name not in a or name not in b:
            flags.append(f"{name}: runs in only one of the files")
            continue
        x, y = a[name], b[name]
        wx, wy = statistics.median(x["wall"]), statistics.median(y["wall"])
        counts = (
            "same"
            if x["counts"] == y["counts"] and len(x["counts"]) == 1
            else f"{sorted(x['counts'])} -> {sorted(y['counts'])}"
        )
        # Outside the solver: only where every run of both files has it.
        both = len(x["outside"]) == len(x["wall"]) and len(y["outside"]) == len(y["wall"])
        outside = f"{statistics.median(x['outside']):.2f} | {statistics.median(y['outside']):.2f}" if both else "- | -"
        lines.append(
            f"{name} | {wx:.2f} | {wy:.2f} | {100 * (wy / wx - 1):+.1f} % | "
            f"{statistics.median(x['analysis']):.2f} | {statistics.median(y['analysis']):.2f} | {outside} | {counts}"
        )
        if counts != "same":
            flags.append(f"{name}: the counts differ")
        for what in ("wall", "analysis", "outside") if both else ("wall", "analysis"):
            mx, my = statistics.median(x[what]), statistics.median(y[what])
            allowance = min(max(x[what]) - min(x[what]), SLOWER * mx)
            if my - mx > allowance:
                flags.append(f"{name}: {what} {my - mx:.2f} s slower, beyond the allowance ({allowance:.2f} s)")
    for record, label in ((before, "before"), (after, "after")):
        errors = [r["input"] for r in record["runs"] if "error" in r]
        if errors:
            flags.append(f"runs that failed {label}: {', '.join(errors)}")
        loads = [
            (r["input"], [r.get("host_load_before"), r.get("host_load_after")])
            for r in record["runs"]
            if "error" not in r
        ]
        loaded = sorted({n for n, v in loads if any(x is not None and x > LOADED for x in v)})
        if loaded:
            flags.append(f"{label}: the host was loaded during runs of {', '.join(loaded)}; the times do not count")
        unknown = sorted({n for n, v in loads if any(x is None for x in v)} - set(loaded))
        if unknown:
            flags.append(
                f"{label}: the host load is unknown for runs of {', '.join(unknown)}; the times are not shown to be alone"
            )
        crowded = sorted({r["input"] for r in record["runs"] if r.get("gpu_processes_before")})
        if crowded:
            lines.append(f"note: {label}, other processes on a GPU before runs of {', '.join(crowded)}")
    return lines, flags


def read(path: str) -> dict:
    """A record of `run`, or a clear exit where it cannot be read."""
    try:
        return json.loads(pathlib.Path(path).read_text())
    except FileNotFoundError:
        raise SystemExit(f"time_applications: no record {path}") from None
    except (OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"time_applications: cannot read the record {path}: {error}") from None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="time the inputs")
    r.add_argument("out")
    r.add_argument("--device", default="cuda:0")
    r.add_argument("--repeats", type=int, default=3)
    r.add_argument("--input", action="append", default=[], help="one of the inputs (default: all four); may repeat")
    r.add_argument(
        "--linear-preset",
        choices=list(LINEAR_PRESETS),
        default=None,
        help='a linear preset of analysis/choices.py for every run, in place of the linear solver "cudss"',
    )
    r.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="PATH=VALUE",
        help="a module setting of the package for every run, as --set of measure_newton.py; may repeat",
    )
    c = sub.add_parser("compare", help="compare two files of `run`")
    c.add_argument("before")
    c.add_argument("after")
    args = parser.parse_args(argv)
    if args.command == "run":
        return run(args)
    lines, flags = compare(read(args.before), read(args.after))
    print("\n".join(lines))
    print("\n".join(f"FLAG {f}" for f in flags) if flags else "no flags")
    return 1 if flags else 0


if __name__ == "__main__":
    sys.exit(main())
