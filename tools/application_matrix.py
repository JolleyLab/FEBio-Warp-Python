# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The application matrix: which applications run to the end, and how well their runs agree.

    uv run tools/application_matrix.py run OUTDIR [--device cuda:0] [--row NAME ...] [--column NAME ...]
    uv run tools/application_matrix.py table OUTDIR [OUTDIR ...] [--json FILE]

Each row is a public application input (`ROWS`) and each column (`COLUMNS`)
one thing asked of it, all with the physics preset "febio_warp":

    forward     one run, linear preset "fp64" (tools/measure_newton.py)
    lazy        the same, "fp64-lazy"; its end state against `forward`'s
    repeats     `lazy` twice more: completions of three, and the largest
                difference between two of their end states
    restart     a run with "fp64-lazy" to the end, its middle State written,
                and a new process continued from it (tools/restart_sweep.py,
                `uninterrupted` and `continued`)
    kill        `python -m febio_warp run RUN.toml --dump`, sent SIGKILL two
                time steps after the dump at the middle, then `--restart`;
                against the uninterrupted run of `restart`
    gradient    the reverse sweep against central differences of whole runs,
                for the rows with an entry in `GRADIENTS`

The plot file of a killed run ends at the dump only where the input plots
every time step; the device inputs ask for the end of each step alone.

A difference is the largest component of the displacement difference over
the largest displacement component of the end state compared with.

`run` writes one JSON file per cell, OUTDIR/ROW/COLUMN.json, and goes on to
the next: a run that stops, is refused or passes its time limit is a cell
with a "status" and a "reason". A cell that is there is not run again, so an
interrupted queue is started again with the same command (delete a file to
repeat its cell; for a gradient ROW/gradient too, where its runs are kept,
failed ones included, each with the commit it was made at: a cell put
together from them again carries theirs). Every process runs this checkout's package. Rows run one
after the other on one card. `forward` and `lazy` are the timed columns: a
run that compiled kernels is made a second time and that one is the cell's,
and the host's load and the GPU processes before it are in the record
(tools/time_applications.py); that the card is otherwise idle is the
caller's to arrange.

A restart on a GPU without the deterministic modes is judged by item 5 of the
GPU rule (docs/design/restart.md, section 13): 1e-12 and counts within three
per time step, for inputs with one end state. Whether an application has one
is not tested here (ten CPU runs each), so the verdict is a label beside the
difference and the spread of `repeats`, not a pass or a failure of restart.

The inputs are public: the FEBio model repository (FEBIO_MODEL_REPOSITORY)
and references/small_problems. The project 152 row is made from its input by
febio_warp.remesh as tools/remeshed_tpvr_baseline.json records it, and the
sha256 of what is made is checked. The kernel caches are WARP_CACHE_PATH and CUPY_CACHE_DIR,
by default in OUTDIR, caches of its own so that a compile is seen.
"""

import argparse
import hashlib
import itertools
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import restart_sweep
import time_applications

ROOT = pathlib.Path(__file__).resolve().parents[1]
SMALL = "references/small_problems/inputs"
REMESHED = ROOT / "tools" / "remeshed_tpvr_baseline.json"
PRESET = "febio_warp"
COLUMNS = ("forward", "lazy", "repeats", "restart", "kill", "gradient")


@dataclass(frozen=True)
class Row:
    """An application input: `where` it is ("repository", "references" or
    "remeshed", an output of REMESHED), and the time limit in seconds of one
    whole forward run (other processes get multiples of it)."""

    where: str
    path: str
    limit: int


ROWS = {
    "tv_small_deploy": Row("references", f"{SMALL}/tv_small_deploy.feb", 900),
    "tp_cap_mid_excess_penalty": Row("references", f"{SMALL}/tp_cap_mid_excess_penalty.feb", 600),
    "P2Prolapse_Mitral": Row("repository", "project_134/P2Prolapse_Mitral.feb", 1800),
    "Dilation_Mitral": Row("repository", "project_134/Dilation_Mitral.feb", 1800),
    "Parametric_Mitral": Row("repository", "project_153/Parametric_Mitral.feb", 1800),
    "Patient_Mitral": Row("repository", "project_153/Patient_Mitral.feb", 5400),
    "Parametric_Tricuspid": Row("repository", "project_153/Parametric_Tricuspid.feb", 5400),
    "Parametric_Annular_Dilation": Row("repository", "project_153/Parametric_Annular_Dilation.feb", 5400),
    "project_152_remeshed": Row("remeshed", "base_L05.feb", 7200),
}

#: The gradient of a row: the arguments of the reverse sweep's process, and
#: per parameter its entries moved together, [(key, index)], and the relative
#: steps of the central differences. Both deterministic modes are on.
#: "sweep" is febio_warp.sensitivity.sweep (each output the sum of |u| over a
#: node set), at dtol and etol 1e-4 on the fixed time steps, as in finding
#: 2026-12-07_gradients-project-152; "closure" is the objective of examples/valve/closure_gradient.py
#: (the soft contact area at the end, traction scale a tenth of the pressure),
#: at the input's tolerances and with its time stepper, without which it stops.
GRADIENTS = {
    "P2Prolapse_Mitral": {
        "how": "closure",
        "arguments": ["--traction-scale", "1.33"],
        "parameters": {
            "leaflet c2": ([("Part3.material", 2)], (1e-3, 1e-4, 1e-5)),
            "a chord rest length": ([("A1.rest_length", 7)], (1e-3, 1e-4, 1e-5)),
            "pressure": ([("Pressure Load Initial - 1.pressure", 0)], (1e-3, 1e-4, 1e-5)),
        },
    },
    "project_152_remeshed": {
        "how": "sweep",
        "arguments": ["--tol", "1e-4"]
        + ["--output", "VesselNodesOfInterestTop", "--output", "VesselNodesOfInterestBottom"],
        "parameters": {
            "vessel c": ([("Part15.material", 0), ("Part15__2.material", 0)], (1e-3, 1e-4)),
            "vessel k1": ([("Part15.material", 1), ("Part15__2.material", 1)], (1e-3, 1e-4)),
        },
    },
}

NO_GRADIENT = {"status": "not attempted", "reason": "the matrix asks for gradients of two rows"}

#: The first words of a record's "about": how `table --json` knows its own file.
ABOUT = "tools/application_matrix.py: "

FAILED_ATTEMPT = re.compile(r"step to time (\S+) failed")
CONVERGED = re.compile(r"converged at time (\S+) in (\d+) iterations")
#: The exit code of a child ended by `Popen.kill`: SIGKILL, or on Windows
#: TerminateProcess, which ends the process with code 1.
KILLED = 1 if sys.platform == "win32" else -signal.SIGKILL
#: Item 5 of the GPU rule: the difference, and the counts per time step.
ITEM_5 = (1e-12, 3)


# -- processes ---------------------------------------------------------------


def last_time(text: str) -> float | None:
    """The time of the last converged time step a log names."""
    found = CONVERGED.findall(text)
    return float(found[-1][0]) if found else None


def reason(text: str) -> str:
    """The line of a failed process's output that says why."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    errors = [line for line in lines if re.match(r"[\w.]*(Error|Exception|Interrupt)\b", line)]
    return (errors or lines or ["no output"])[-1][:300]


def process(argv, log, limit, env, on_line=None) -> dict:
    """Run argv with its output in the file `log`, for at most `limit`
    seconds. `on_line(line, child)` sees every line. Returns the status
    ("completed", "failed" or "time limit"), the seconds, the exit code, the
    reason of a failure and the time of the last converged time step. A
    SIGTERM or an interrupt stops the child too, and this process once the
    child has ended: a run left alive would write into a cell made again.
    On Windows only an interrupt does: a process ended from outside is ended
    by TerminateProcess, which runs no handler, and its child is left."""
    start = time.perf_counter()
    late, ended = threading.Event(), threading.Event()
    child = None

    def terminated(*_):
        ended.set()
        if child is not None:
            child.kill()

    before = signal.signal(signal.SIGTERM, terminated)
    with open(log, "w") as out:
        timer = None
        try:
            child = subprocess.Popen(
                [str(a) for a in argv], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=ROOT
            )
            if ended.is_set():  # the signal came before `child` was set
                child.kill()

            def stop():
                late.set()
                child.kill()

            timer = threading.Timer(limit, stop)
            timer.start()
            for line in child.stdout:
                out.write(line)
                out.flush()
                if on_line is not None:
                    on_line(line, child)
            child.stdout.close()
            code = child.wait()
        finally:
            if timer is not None:
                timer.cancel()
            if child is not None and child.poll() is None:  # the queue was stopped: its run goes with it
                child.kill()
                child.wait()
            signal.signal(signal.SIGTERM, before)
    if ended.is_set():
        raise SystemExit(128 + signal.SIGTERM)
    text = pathlib.Path(log).read_text()
    result = {"status": "completed", "seconds": round(time.perf_counter() - start, 1), "exit": code}
    if late.is_set():
        result.update(status="time limit", reason=f"over {limit} s", reached=last_time(text))
    elif code != 0:
        result.update(status="failed", reason=reason(text), reached=last_time(text))
    return result


def end_time(path) -> float:
    """The end time of an input's steps."""
    from febio_warp.io import read_feb

    controls = [s.control for s in read_feb(str(path)).steps]
    return float(sum(float(c.get("time_steps")) * float(c.get("step_size")) for c in controls))


def difference(u, reference) -> float:
    """The largest component of u - reference over the largest of the reference."""
    u, reference = np.asarray(u), np.asarray(reference)
    if u.shape != reference.shape:
        return float("inf")
    return float(np.abs(u - reference).max() / max(np.abs(reference).max(), 1e-300))


def counts_apart(times, iterations, other_times, other_iterations) -> dict:
    """Two runs' iteration counts over the time steps they have in common:
    whether every time step is the same, and the largest difference of a
    count until the time steps part."""
    same = 0
    largest = 0
    for t1, n1, t2, n2 in zip(times, iterations, other_times, other_iterations):
        if abs(t1 - t2) > 1e-5 * max(abs(t2), 1e-300):  # a log gives six digits
            break
        same += 1
        largest = max(largest, abs(int(n1) - int(n2)))
    return {"same_time_steps": same == len(times) == len(other_times), "largest_count_difference": largest}


def path_of(log: str) -> list | None:
    """The path of a run by its log: every converged time step with its
    iteration count and every failed attempt, in order. None where the log
    names no converged time step (febio_warp.sensitivity.sweep prints none)."""
    if not CONVERGED.search(log):
        return None
    found = (CONVERGED.search(line) or FAILED_ATTEMPT.search(line) for line in log.splitlines())
    return [m.groups() for m in found if m]


def same_path(runs, logs) -> bool | str:
    """Whether runs took one path. Equal totals do not show it: two time
    steps can trade an iteration. "unknown" where the totals are equal and a
    log does not give the time steps."""
    if len({(r["time steps"], r["iterations"]) for r in runs}) > 1:
        return False
    paths = [path_of(log) for log in logs]
    return "unknown" if None in paths else all(p == paths[0] for p in paths)


def short_of_the_end(reached: float, asked: float) -> str | None:
    """The reason a run is not completed: it ended before the input's end time."""
    return f"ended at time {reached:g} of {asked:g}" if abs(reached - asked) > 1e-6 * asked else None


def item_5(change: float, counts: dict) -> str:
    """The label of a restart compared without the deterministic modes."""
    within = change <= ITEM_5[0] and counts["same_time_steps"] and counts["largest_count_difference"] <= ITEM_5[1]
    return ("within" if within else "not within") + " item 5 of the GPU rule; one end state not established"


def slope_of(row: dict) -> tuple | None:
    """(relative step, its record) of the difference to quote for a reverse
    sweep: the largest step whose two runs took the reverse sweep's path
    (`same_path`). A run that converges in another number of
    iterations, or on other time steps, ends elsewhere by up to its
    tolerance, which a difference divides by the step. Where no step has two
    such runs, the largest step; None where every step failed."""
    ran = [item for item in row["differences"].items() if "failed" not in item[1]]
    steps = sorted(ran, key=lambda item: -float(item[0]))
    return next((item for item in steps if item[1]["same_path"] is True), steps[0] if steps else None)


def central(plus: float, minus: float, rel: float) -> float:
    """The logarithmic derivative p dJ/dp by a central difference."""
    return (plus - minus) / (2.0 * rel)


# -- the queue ---------------------------------------------------------------


class Matrix:
    def __init__(self, out, device: str, scale: float = 1.0):
        self.out = pathlib.Path(out).resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.device, self.scale = device, scale
        self.env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONUNBUFFERED="1")
        self.env.setdefault("WARP_CACHE_PATH", str(self.out / "warp-cache"))
        self.env.setdefault("CUPY_CACHE_DIR", str(self.out / "cupy-cache"))
        self.head = None

    def about(self) -> dict:
        """The commit, the versions and the card class, asked once of a
        process that runs this checkout's package."""
        if self.head is None:
            say = "import json, febio_warp; from febio_warp.environment import describe; "
            say += "print(json.dumps(dict(describe(), file=febio_warp.__file__)))"
            done = subprocess.run([sys.executable, "-c", say], capture_output=True, text=True, env=self.env, check=True)
            told = json.loads(done.stdout[done.stdout.index("{") :])
            if not pathlib.Path(told["file"]).resolve().is_relative_to(ROOT):
                raise SystemExit(f"application_matrix: the package is {told['file']}, not this checkout's")
            card = next((d for d in told["devices"] if d["alias"] == self.device), None)
            self.head = {
                "commit": time_applications.commit(),
                "card": card["name"] if card else self.device,
                "driver": told["driver"],
                "versions": time_applications.versions(),
                "preset": PRESET,
            }
        return self.head

    def input(self, name: str) -> pathlib.Path:
        row = ROWS[name]
        if row.where == "references":
            return ROOT / row.path
        root = os.environ.get("FEBIO_MODEL_REPOSITORY")
        if not root:
            raise SystemExit(f"application_matrix: {name} needs FEBIO_MODEL_REPOSITORY (the FEBio model repository)")
        root = pathlib.Path(root).expanduser()
        if row.where == "repository":
            return root / row.path
        made = self.out / row.path
        entry = next(e for e in json.loads(REMESHED.read_text())["outputs"] if e["output"] == row.path)
        if not made.is_file():
            subprocess.run(
                [sys.executable, ROOT / "tools" / "remesh_frame.py", root / entry["source"], made, *entry["args"]],
                env=self.env,
                check=True,
                stdout=subprocess.DEVNULL,
            )
        if hashlib.sha256(made.read_bytes()).hexdigest() != entry["output_sha256"]:
            raise SystemExit(f"application_matrix: {made} is not the output {REMESHED.name} records")
        return made

    def compiled(self) -> int:
        """The compiled kernels in the caches of Warp and of CuPy (cudss.py)."""
        found = (("WARP_CACHE_PATH", "*.meta"), ("CUPY_CACHE_DIR", "*.cubin"))
        return sum(1 for name, files in found for _ in pathlib.Path(self.env[name]).rglob(files))

    def read(self, name: str, column: str) -> dict | None:
        path = self.out / name / f"{column}.json"
        return json.loads(path.read_text()) if path.is_file() else None

    def cell(self, name: str, column: str) -> dict:
        """The cell, run now if it is not there."""
        have = self.read(name, column)
        if have is not None:
            return have
        folder = self.out / name
        folder.mkdir(exist_ok=True)
        load = time_applications.host_load()
        try:
            result = getattr(self, column)(name, folder)
        except Exception as err:  # a fault of the tool or a file of a run is a cell too; the queue goes on
            result = {"status": "failed", "reason": f"the tool: {type(err).__name__}: {err}"[:300]}
        # A cell made of parts run earlier brings their stamp (`gradient`).
        result = dict(self.about(), host_load_before=load, host_load_after=time_applications.host_load()) | result
        self.write(folder / f"{column}.json", result)
        return result

    @staticmethod
    def write(path, record) -> None:
        part = path.with_suffix(".part")
        part.write_text(json.dumps(record, indent=1) + "\n")
        part.replace(path)

    def limit(self, name: str, factor: float = 1.0) -> float:
        return ROWS[name].limit * self.scale * factor

    # -- the columns --

    def one_forward(self, name, folder, linear_preset, label) -> dict:
        """One run by measure_newton.py: its JSON line, as a cell."""
        saved = folder / f"{label}.npz"
        argv = [sys.executable, ROOT / "tools" / "measure_newton.py", self.input(name), self.device, "input"]
        if linear_preset == "fp64":
            argv.append("cudss")  # what its "auto" is on a GPU; by name, measure_newton.py counts its analyses
        argv += ["--linear-preset", linear_preset, "--preset", PRESET, "--log", "--save", saved]
        company, load, before = time_applications.gpu_processes(), time_applications.host_load(), self.compiled()
        log = folder / f"{label}.log"
        result = process(argv, log, self.limit(name), self.env)
        lines = [line for line in log.read_text().splitlines() if line.startswith("{")]
        if lines:
            told = json.loads(lines[-1])
            keep = ("wall", *time_applications.COUNTS, "seconds_analysis", "end_time", "stopped", "linear_solve")
            result.update({k: told[k] for k in keep if told.get(k) is not None})
            if result["status"] == "completed":
                reached = told.get("end_time", last_time(log.read_text()) or 0.0)
                why = told["stopped"] or short_of_the_end(reached, end_time(self.input(name)))
                if why:
                    result.update(status="stopped", reason=why, reached=reached)
        elif result["status"] == "completed":
            result.update(status="failed", reason="no result line", reached=last_time(log.read_text()))
        result.update(
            linear_preset=linear_preset,
            gpu_processes_before=len(company),
            host_load=[load, time_applications.host_load()],
            kernels_compiled=self.compiled() - before,
        )
        return result

    def timed(self, name, folder, linear_preset, label) -> dict:
        """`one_forward`, again where the first compiled kernels."""
        first = self.one_forward(name, folder, linear_preset, label)
        if first["status"] != "completed" or not first["kernels_compiled"]:
            return first
        return dict(self.one_forward(name, folder, linear_preset, label), first_run_with_compile=first)

    def end_difference(self, folder, label, reference) -> dict:
        a, b = np.load(folder / f"{label}.npz"), np.load(folder / f"{reference}.npz")
        out = {"difference": difference(a["displacement"], b["displacement"])}
        stresses = [k for k in a.files if k.startswith("stress_") and k in b.files and np.size(b[k])]
        if stresses:
            # Over the largest stress of the model: a part that ends unloaded
            # (an emptied crimping tube) holds round-off alone.
            largest = max(float(np.abs(b[k]).max()) for k in stresses)
            out["stress_difference"] = max(float(np.abs(a[k] - b[k]).max()) for k in stresses) / max(largest, 1e-300)
        out["iterations"] = [int(a["time_step_iterations"].sum()), int(b["time_step_iterations"].sum())]
        return out

    def forward(self, name, folder) -> dict:
        return self.timed(name, folder, "fp64", "forward")

    def lazy(self, name, folder) -> dict:
        result = self.timed(name, folder, "fp64-lazy", "lazy")
        if result["status"] == "completed" == (self.read(name, "forward") or {}).get("status"):
            result["against_forward"] = self.end_difference(folder, "lazy", "forward")
        return result

    def repeats(self, name, folder) -> dict:
        first = self.cell(name, "lazy")
        if first["status"] == "time limit":
            return {"status": "not run", "reason": "the first run passed its time limit"}
        runs = {"lazy": first}
        for label in ("lazy2", "lazy3"):
            runs[label] = self.one_forward(name, folder, "fp64-lazy", label)
        done = [label for label, r in runs.items() if r["status"] == "completed"]
        pairs = {f"{a}, {b}": self.end_difference(folder, b, a) for a, b in itertools.combinations(done, 2)}
        return {
            "status": "completed" if len(done) == 3 else "stopped",
            "completions": f"{len(done)} of 3",
            "spread": max((p["difference"] for p in pairs.values()), default=None),
            "pairs": pairs,
            "runs": runs,
            **(
                {}
                if len(done) == 3
                else {"reason": "; ".join(sorted({r["reason"] for r in runs.values() if "reason" in r}))}
            ),
        }

    def child(self, phase, name, folder, limit, *more) -> dict:
        argv = [sys.executable, __file__, "--child", phase, self.input(name), self.device, folder, *more]
        return process(argv, folder / f"{phase}.log", limit, self.env)

    def none_completed(self, name) -> str | None:
        """The reason for no restart: no run of `lazy` or `repeats` reached the end."""
        runs = (self.read(name, "repeats") or {}).get("runs") or {"lazy": self.cell(name, "lazy")}
        if any(r["status"] == "completed" for r in runs.values()):
            return None
        return f"no forward run reached the end ({self.cell(name, 'lazy').get('reason')})"

    def restart(self, name, folder) -> dict:
        why = self.none_completed(name)
        if why:
            return {"status": "not run", "reason": why}
        for phase in ("full", "continued"):  # `kill` compares with "full": none is left from an earlier making
            (folder / f"{phase}.told.json").unlink(missing_ok=True)
        for phase in ("full", "continued"):
            done = self.child(phase, name, folder, self.limit(name))
            if done["status"] != "completed":
                return dict(done, reason=f"{phase}: {done['reason']}")
            told = json.loads((folder / f"{phase}.told.json").read_text())
            if phase == "full":
                full = told
                if full["middle"] is None:
                    return {"status": "not run", "reason": f"{full['steps']} converged time steps"}
            why = short_of_the_end(told["times"][-1] if told["times"] else 0.0, end_time(self.input(name)))
            if why:
                return {"status": "stopped", "reason": f"{phase}: {why}"}
        after = [(t, n) for t, n in zip(full["times"], full["iterations"]) if t > full["middle_time"] * (1 + 1e-12)]
        counts = counts_apart(told["times"], told["iterations"], *zip(*after))
        change = difference(np.load(folder / "continued_u.npy"), np.load(folder / "full_u.npy"))
        size = (folder / "state.npz").stat().st_size
        (folder / "state.npz").unlink()  # the States of an application are large
        return {
            "status": "completed",
            "restarted_at": full["middle_time"],
            "difference": change,
            **counts,
            "dtol": full["dtol"],
            "reforms_at_restart": full["reforms"],
            "state_bytes": size,
            "judged": item_5(change, counts),
        }

    def kill(self, name, folder) -> dict:
        full = folder / "full.told.json"
        if self.cell(name, "restart")["status"] == "not run" or not full.is_file():
            return {"status": "not run", "reason": "no uninterrupted run to compare with (column restart)"}
        full = json.loads(full.read_text())
        source = self.input(name)
        asked = end_time(source)
        why = short_of_the_end(full["times"][-1], asked)
        if why:
            return {"status": "not run", "reason": f"the uninterrupted run {why}"}
        run_file = folder / f"{name}.toml"
        run_file.write_text(
            f"# Written by tools/application_matrix.py.\n"
            f"input = {json.dumps(str(source))}\n"
            f'input_sha256 = "{hashlib.sha256(source.read_bytes()).hexdigest()}"\n'
            f'preset = "{PRESET}"\nlinear_preset = "fp64-lazy"\noutput = "killed.xplt"\n'
        )
        plots = [folder / "killed.xplt", folder / "restarted.xplt"]
        argv = [sys.executable, "-u", "-m", "febio_warp", "run", run_file, "--device", self.device]
        since = [None]

        def after_the_dump(line, child):
            if line.startswith("dump: wrote"):
                since[0] = 0
            elif since[0] is not None and CONVERGED.search(line):
                since[0] += 1
                if since[0] == 2:
                    child.kill()

        try:
            killed = process(
                [*argv, "--dump", full["middle"]], folder / "killed.log", self.limit(name), self.env, after_the_dump
            )
            if killed["exit"] != KILLED or killed["status"] == "time limit":
                why = killed.get("reason", "it ended before it was killed")
                return dict(killed, status="failed", reason=f"the run to be killed: {why}")
            with np.load(folder / "killed.dump.npz") as f:
                killed_at = json.loads(str(f["meta"]))["time"]
            from febio_warp.io.xplt import read_xplt

            plot_end = float(read_xplt(str(plots[0])).times[-1])
            # One dump at the time step that is the last if the run follows
            # the uninterrupted one: the end in double precision.
            after = [(t, n) for t, n in zip(full["times"], full["iterations"]) if t > killed_at * (1 + 1e-12)]
            log = folder / "restarted.log"
            more = ["--restart", folder / "killed.dump.npz", "--dump", len(after), "-o", plots[1]]
            again = process([*argv, *more], log, self.limit(name), self.env)
            if again["status"] != "completed":
                return dict(again, reason=f"the restarted run: {again['reason']}", killed_at=killed_at)
            steps = [(float(t), int(n)) for t, n in CONVERGED.findall(log.read_text())]
            counts = counts_apart(*zip(*steps), *zip(*after))
            end, u, precision = None, None, "double (the last dump)"
            dump = folder / "restarted.dump.npz"
            if dump.is_file():
                with np.load(dump) as f:
                    end, u = json.loads(str(f["meta"]))["time"], f["u"]
            if end is not None and abs(end - full["times"][-1]) <= 1e-9 * full["times"][-1]:
                change = difference(u, np.load(folder / "full_u.npy"))
            else:
                last = read_xplt(str(plots[1]))
                end, precision = float(last.times[-1]), "single (the plot file), against a run of column lazy"
                change = difference(last.variable("displacement")[-1], np.load(folder / "lazy.npz")["displacement"])
            why = short_of_the_end(end, asked)
            return {
                "status": "stopped" if why else "completed",
                **({"reason": f"the restarted run {why}"} if why else {}),
                "killed_after_dump_at": killed_at,
                "plot_file_ends_at": plot_end,
                "plot_file_ends_at_the_dump": abs(plot_end - killed_at) <= 1e-6 * max(killed_at, 1.0),
                "ends_at": end,
                "difference": change,
                "precision": precision,
                **counts,
                "judged": item_5(change, counts),
            }
        finally:
            for path in [*plots, *folder.glob("*.dump.npz")]:
                path.unlink(missing_ok=True)

    def gradient(self, name, folder) -> dict:
        if name not in GRADIENTS:
            return dict(NO_GRADIENT)
        plan = GRADIENTS[name]
        parts = folder / "gradient"
        parts.mkdir(exist_ok=True)

        stamps = []

        def part(label, *arguments):
            out = parts / f"{label}.json"
            if not out.is_file():
                argv = [sys.executable, __file__, "--child", plan["how"], arguments[0], self.input(name), out]
                argv += ["--preset", PRESET, "--linear-preset", "fp64-lazy", "--device", self.device]
                argv += [*plan["arguments"], *arguments[1:]]
                done = process(argv, parts / f"{label}.log", self.limit(name, 3), self.env)
                if done["status"] != "completed":  # kept, as a cell is: not run again
                    self.write(out, {"failed": f"{done['status']}: {done['reason']}"})
                self.write(out, dict(json.loads(out.read_text()), run_at=self.about()))
            told = json.loads(out.read_text())
            stamps.append(told.get("run_at", dict.fromkeys(self.about(), "not recorded")))
            return told

        def log_of(label):
            path = parts / f"{label}.log"
            return path.read_text() if path.is_file() else ""

        def stamped(cell):
            """The cell with the stamp of its parts, not of the code that puts
            them together: each value, or the list of them where they differ."""
            for key in stamps[0]:
                values = []
                for stamp in stamps:
                    if stamp.get(key) not in values:
                        values.append(stamp.get(key))
                cell[key] = values[0] if len(values) == 1 else values
            return dict(cell, put_together_at=self.about()["commit"])

        out = {"status": "completed", "deterministic_modes": "both", "arguments": plan["arguments"], "parameters": {}}
        keys = sorted({key for entries, _ in plan["parameters"].values() for key, _ in entries})
        sweep = part("reverse", "grad", *itertools.chain(*(("--parameter", key) for key in keys)))
        if "failed" in sweep:
            return stamped(dict(out, status="failed", reason=f"the reverse sweep: {sweep['failed']}"))
        out.update({k: sweep[k] for k in ("J", "time steps", "iterations", "forward s", "sweep s")})
        failures = []
        for label, (entries, steps) in plan["parameters"].items():
            # Parameters shared by two parts move together, so the numbers
            # compared are p dJ/dp summed over the entries.
            rows = {
                o: {"reverse_sweep": sum(g[key][i] * sweep["values"][key][i] for key, i in entries), "differences": {}}
                for o, g in sweep["gradients"].items()
            }
            for rel in steps:
                runs, labels = [], [f"{label} {rel:g} {sign}" for sign in ("+1", "-1")]
                for sign in ("+1", "-1"):
                    moves = itertools.chain(*(("--move", key, i, rel, sign) for key, i in entries))
                    runs.append(part(f"{label} {rel:g} {sign}", "fd", *moves))
                    if "failed" in runs[-1]:
                        skipped = "; the -1 run was not made" if sign == "+1" else ""
                        failures.append(f"{label}, step {rel:g}, the {sign} run: {runs[-1]['failed']}{skipped}")
                        break
                for o, row in rows.items():
                    if "failed" in runs[-1]:
                        not_made = {"not_made": "the -1 run"} if len(runs) == 1 else {}
                        row["differences"][f"{rel:g}"] = {"failed": runs[-1]["failed"], **not_made}
                        continue
                    slope = central(runs[0]["J"][o], runs[1]["J"][o], rel)
                    row["differences"][f"{rel:g}"] = {
                        "value": slope,
                        "relative_error": abs(row["reverse_sweep"] - slope) / max(abs(slope), 1e-300),
                        "time_steps": [r["time steps"] for r in (sweep, *runs)],
                        "iterations": [r["iterations"] for r in (sweep, *runs)],
                        "same_path": same_path((sweep, *runs), map(log_of, ("reverse", *labels))),
                    }
            out["parameters"][label] = rows
        if failures:
            out.update(status="partial", reason="; ".join(failures))
        return stamped(out)

    def run(self, rows, columns) -> None:
        for name in rows:
            self.input(name)  # every input found before the first run
        for name in rows:
            for column in columns:
                have = self.read(name, column) is not None
                result = self.cell(name, column)
                print(
                    f"{time.strftime('%F %T')} {name} {column}: {short(column, result)}{' (kept)' * have}", flush=True
                )


# -- the children --------------------------------------------------------------


def child_restart(phase: str, path: str, device: str, folder: str) -> None:
    """The uninterrupted run ("full") or the continued one, by restart_sweep.py."""
    from febio_warp.analysis.choices import PRESETS, linear_settings
    from febio_warp.analysis.steps import build_system
    from febio_warp.io import read_feb

    folder = pathlib.Path(folder)
    # restart_sweep's runs take the linear solver by name; what else the
    # linear preset sets is a run's default (FP64 factors, no refinement).
    settings = linear_settings("fp64-lazy", {}, PRESETS[PRESET]["contact_pattern"])
    chosen = dict(PRESETS[PRESET], contact_pattern=settings.contact_pattern)
    system = build_system(read_feb(path), device=device, **chosen)
    call = restart_sweep.uninterrupted if phase == "full" else restart_sweep.continued
    out = call(system, folder / "state.npz", settings.linear_solver)
    np.save(folder / f"{phase}_u.npy", out.pop("u"))
    (folder / f"{phase}.told.json").write_text(json.dumps(out))


def deterministic_modes() -> None:
    """Both, before the package compiles (docs/design/restart.md, section 13)."""
    import warp as wp

    wp.config.deterministic = wp.DeterministicMode.RUN_TO_RUN
    wp.config.deterministic_max_records = 8
    from febio_warp.solvers.linear import cudss

    cudss.DETERMINISTIC = True


def child_closure(argv) -> None:
    """The soft contact area at the end of a closure
    (examples/valve/closure_gradient.py), with the options and the output
    file of febio_warp.sensitivity.sweep that the gradient column uses."""
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("grad", "fd"))
    p.add_argument("input")
    p.add_argument("out")
    p.add_argument("--preset")
    p.add_argument("--linear-preset")
    p.add_argument("--device")
    p.add_argument("--traction-scale", type=float)
    p.add_argument("--tol", type=float)
    p.add_argument("--parameter", action="append", default=[])
    p.add_argument("--move", nargs=4, action="append", default=[])
    a = p.parse_args(argv)
    from febio_warp.analysis.choices import PRESETS, linear_settings
    from febio_warp.analysis.steps import build_system, run
    from febio_warp.contact.objectives import coaptation_measures
    from febio_warp.sensitivity.over_steps import run_gradient
    from febio_warp.sensitivity.sweep import prepared_model

    settings = linear_settings(a.linear_preset, {}, PRESETS[a.preset]["contact_pattern"])
    # The input's time stepper is kept: without it the closure does not run.
    model, _, _ = prepared_model(a.input, a.tol, fixed_grid=False)
    system = build_system(model, device=a.device, **dict(PRESETS[a.preset], contact_pattern=settings.contact_pattern))
    system.linear_settings = settings
    parameters = system.parameters()
    for key, index, rel, sign in a.move:
        values = parameters[key].numpy().copy()
        values.reshape(-1)[int(index)] *= 1.0 + float(sign) * float(rel)
        parameters[key].assign(values)
    name = "soft contact area"
    output = coaptation_measures(system, a.traction_scale).output(name)
    start = time.perf_counter()
    results, states = run(system, keep_states=True, log=print, **settings.run_arguments())
    value, seed = output(states[-1].u.numpy())
    told = {"J": {name: float(value)}, "time steps": len(states) - 1, "iterations": int(sum(results.iterations))}
    told["forward s"] = time.perf_counter() - start
    if a.mode == "grad":
        start = time.perf_counter()
        gradient = run_gradient(system, states, {-1: seed}, settings.linear_solver)
        told["sweep s"] = {name: time.perf_counter() - start}
        flat = lambda x: np.asarray(x).reshape(-1).tolist()
        told["gradients"] = {name: {k: flat(g) for k, g in gradient.items()}}
        told["values"] = {k: flat(v.numpy()) for k, v in parameters.items()}
    pathlib.Path(a.out).write_text(json.dumps(told, indent=1))


def child(phase, *argv) -> None:
    if phase in ("full", "continued"):
        child_restart(phase, *argv)
        return
    deterministic_modes()
    if phase == "closure":
        child_closure(argv)
    else:
        from febio_warp.sensitivity.sweep import main as sweep

        sweep(list(argv))


# -- the table -----------------------------------------------------------------


def short(column: str, r: dict) -> str:
    """A cell in a few words."""
    if r["status"] in ("not run", "not attempted"):
        return f"{r['status']}: {r['reason']}"
    if column == "gradient":
        errors = []
        for label, rows in r.get("parameters", {}).items():
            for output, row in rows.items():
                quoted = slope_of(row)
                said = "no difference"
                if quoted is not None and quoted[1]["same_path"] is True:
                    said = f"{quoted[1]['relative_error']:.1e} at step {quoted[0]}"
                elif quoted is not None:
                    other = "path unknown" if quoted[1]["same_path"] == "unknown" else "on another"
                    said = (
                        f"no difference on the same path ({other}, step {quoted[0]}: {quoted[1]['relative_error']:.1e})"
                    )
                errors.append(f"{label}, {output}: {said}")
        if "note" in r:  # added by hand to the cell
            errors.append(r["note"])
        return "; ".join(errors + ([] if r["status"] == "completed" else [f"{r['status']}: {r['reason']}"]))
    if column == "repeats" and "completions" in r:
        spread = "" if r["spread"] is None else f", spread {r['spread']:.1e}"
        return r["completions"] + spread + (f": {r['reason']}" if "reason" in r else "")
    if r["status"] != "completed":
        reached = "" if r.get("reached") is None else f" (reached t = {r['reached']:g})"
        return f"{r['status']}{reached}: {r['reason']}"
    if column in ("forward", "lazy"):
        text = f"{r['wall']:.1f} s, {r['steps']} steps, {r['iterations']} iterations, {r.get('analyses', '?')} analyses"
        if "against_forward" in r:
            text += f"; {r['against_forward']['difference']:.1e} from fp64"
        return text
    return f"{r['difference']:.1e}, counts within {r['largest_count_difference']}; {r['judged']}"


def table(folders) -> dict:
    """The record of the cells in the output folders of `run`. What was done
    to them by hand or later is said in OUTDIR/about.txt, which ends "about"."""
    rows, more = {}, []
    for folder in map(pathlib.Path, folders):
        if (folder / "about.txt").is_file():
            more.append(" ".join((folder / "about.txt").read_text().split()))
        for name in ROWS:
            for column in COLUMNS:
                path = folder / name / f"{column}.json"
                if path.is_file():
                    if column in rows.setdefault(name, {}):
                        raise SystemExit(f"application_matrix: {name} {column} is in two folders")
                    rows[name][column] = json.loads(path.read_text())
    for name in rows.keys() - GRADIENTS.keys():
        rows[name].setdefault("gradient", dict(NO_GRADIENT))
    return {
        "about": ABOUT + "what each column is, and how a difference is taken. "
        "A record, not a gate: a run that stopped or was refused is a result." + "".join(f" {m}" for m in more),
        "rows": {name: rows[name] for name in ROWS if name in rows},
    }


def write_record(path, record: dict, drop: bool = False) -> None:
    """Write the record, over an earlier one of this tool and no other file,
    and over one with cells that `record` has not only where `drop` says so."""
    path = pathlib.Path(path)
    if path.exists():
        try:
            old = json.loads(path.read_text())
            mine = old["about"].startswith(ABOUT)
            cells = [(name, column) for name, row in old["rows"].items() for column in row]
        except (ValueError, KeyError, TypeError, AttributeError):
            mine = False
        if not mine:
            raise SystemExit(f"application_matrix: {path} is not a record of this tool; it is kept")
        lost = [f"{name} {column}" for name, column in cells if column not in record["rows"].get(name, {})]
        if lost and not drop:
            raise SystemExit(
                f"application_matrix: {path} is kept: it has cells the folders have not (--drop to lose them): "
                + ", ".join(lost)
            )
    path.write_text(json.dumps(record, indent=1) + "\n")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--child"]:
        child(*argv[1:])
        return 0
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run the cells that are not in OUTDIR")
    r.add_argument("out")
    r.add_argument("--device", default="cuda:0")
    r.add_argument("--row", action="append", choices=list(ROWS), help="default: all; may repeat")
    r.add_argument("--column", action="append", choices=COLUMNS, help="default: all; may repeat")
    r.add_argument("--limit-scale", type=float, default=1.0, help="multiplies every time limit")
    t = sub.add_parser("table", help="the cells of one or more OUTDIRs, as Markdown and JSON")
    t.add_argument("out", nargs="+")
    t.add_argument("--json", help="write the record here; an earlier one that has more cells is kept")
    t.add_argument("--drop", action="store_true", help="with --json: write it although cells are lost")
    args = parser.parse_args(argv)
    if args.command == "run":
        Matrix(args.out, args.device, args.limit_scale).run(args.row or list(ROWS), args.column or COLUMNS)
        return 0
    record = table(args.out)
    if args.json:
        write_record(args.json, record, args.drop)
    print("| Row | " + " | ".join(COLUMNS) + " |\n" + "| --- " * (len(COLUMNS) + 1) + "|")
    for name, cells in record["rows"].items():
        print(f"| {name} | " + " | ".join(short(c, cells[c]) if c in cells else "" for c in COLUMNS) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
