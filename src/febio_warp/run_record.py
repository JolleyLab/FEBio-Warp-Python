# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""What a run of a run file was: its record, and whether a gradient may be taken with its settings.

Design note: docs/design/run_path.md, section 2.

`febio_warp run FILE.toml` writes `<output stem>.run.json` beside the plot
file at its end, and when it stops on an error (RunRecord). An input given by
itself has no record. In it:

    run_file, input, start, output   each a path and its sha256; the start
                       also its time and whether a failed run kept it
    kept               States kept at named times, by time
    device
    settings           "written": the run file's keys and the options of the
                       command line; "run": the preset and choices, the
                       arguments of `run`, and seven values of each step
                       (`step_values`)
    counts             Results.counts, per step: retries are the cut-backs
    completed, failed  with the failed time, the last converged time, the
                       error and the State kept
    gradients          "allowed" or "refused", gradients_refused_because
    seconds            of the run, without reading and writing
    cudss              what the cuDSS solvers counted in this run, or null
    versions

It warns of nothing. A caller adds a block of its own with `add_block`.

Gradients. An adjoint is that of the run's equations at its States, on its
time steps: `gradient_refusals` gives the reasons why that does not hold, for
the record and for the gradient sweep (sensitivity/sweep.py), which refuses
with them. FEBio counterpart: none (docs/design/beyond_febio.md).
"""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

from .runfile import RunFile, sha256

#: The linear solvers that factor the tangent. "auto" is one of them on every
#: device; "cudss-reuse" solves on earlier factors to the backward error of
#: the others. A solver added by `warp_linear.register` is not known to be one.
DIRECT = ("auto", "direct", "sparse", "cudss", "cudss-padded", "cudss-reuse", "cudss-lazy")


def step_values(model) -> dict:
    """The seven values of each step that a run file can set, by the step's
    id, as a run reads them (FEBio's defaults where the input gives none):
    `dtol`, `etol`, `rtol` of the solver; `dtmax`, `dtmin`, `max_retries` of
    the time stepper, None without one, a `dtmax` on a load curve by its
    name; and `first_step`, the step size."""
    from .analysis.static import TimeStepController
    from .solvers.nonlinear.newton import NewtonSettings

    values = {}
    for step in model.steps:
        solver = NewtonSettings.from_record(step.control.child("solver"))
        size = float(step.control.get("step_size", 0.1))
        stepper = step.control.child("time_stepper")
        row = {"dtol": solver.dtol, "etol": solver.etol, "rtol": solver.rtol}
        row.update(dtmax=None, dtmin=None, max_retries=None, first_step=size)
        if stepper is not None:
            read = TimeStepController(stepper, model, size, size)
            row.update(dtmax=read.dtmax, dtmin=read.dtmin, max_retries=read.max_retries)
            if read.must_curve is not None:
                row["dtmax"] = f"load curve {stepper.child('dtmax').attrs['lc']}"
        values[step.id] = row
    return values


def gradient_refusals(
    settings=None,
    nonlinear: str | None = None,
    before: dict | None = None,
    as_run: dict | None = None,
    counts=(),
    completed: bool = True,
    start_failed: bool = False,
) -> list:
    """Why a gradient may not be taken with a run's settings, one reason
    each; none means that it may. What is not given is not asked, so that a
    caller can ask before its run what the run cannot change.

    Args:
        settings: The run's linear solve (analysis/choices.py, LinearSettings).
        nonlinear: The run's Newton strategy: "reuse" solves with
            "cudss-reuse" whatever the settings say.
        before: `step_values` of the input as read.
        as_run: `step_values` of the model as run.
        counts: The StepCounts of the run.
        completed: Whether the run came to its end.
        start_failed: Whether it started from a State a failed run kept.
    """
    why = []
    if not completed:
        why.append("the run did not complete")
    if start_failed:
        why.append("the run started from a State kept by a failed run")
    if settings is not None:
        from .solvers.linear import cudss

        method = "cudss-reuse" if nonlinear == "reuse" else settings.linear_solver
        if method not in DIRECT:
            why.append(f'the linear solver "{method}" is not one of the direct solvers {", ".join(DIRECT)}')
        factor_dtype, refine = cudss.resolve_factor_options(settings.factor_dtype, settings.refine)
        pivot = cudss.pivot_in_force() if settings.pivot is None else settings.pivot
        gate = cudss.gate_in_force()[0] if settings.analysis_gate is None else settings.analysis_gate
        why += cudss.inexact_reasons("a gradient", pivot, refine, gate, factor_dtype)
    for n, now in (as_run or {}).items():
        for name in ("dtol", "etol"):
            asked = before[n][name]
            if asked > 0 and now[name] <= 0:
                why.append(
                    f"step {n}: {name} 0 switches off the input's test at {asked:g}: the States are not roots to "
                    "the input's tolerance"
                )
            elif asked > 0 and now[name] > asked:
                why.append(
                    f"step {n}: {name} {now[name]:g} is above the input's {asked:g}: the States are not roots to "
                    "the input's tolerance"
                )
    for c in counts:
        if c.retries:
            why.append(f"step {c.step}: {c.retries} time step(s) retried: the time steps depend on the parameters")
        if c.sizes_from_iterations:
            why.append(
                f"step {c.step}: {c.sizes_from_iterations} time step size(s) taken from an iteration count: the "
                "time steps depend on the parameters"
            )
    return why


def is_failed_state(path) -> bool:
    """Whether a state file says that a failed run kept it (io/state_file.py,
    `provenance`). A file that says nothing, or is not one, does not:
    `read_state` is what refuses a file."""
    from .io.state_file import read_provenance

    try:
        return bool((read_provenance(path) or {}).get("failed"))
    except (OSError, ValueError, KeyError):
        return False


def _file(path) -> dict | None:
    return None if path is None else {"path": str(Path(path).resolve()), "sha256": sha256(Path(path))}


def _versions() -> dict:
    from .environment import LIBRARIES, installed
    from .io.state_file import provenance

    here = provenance()
    libraries = {key: installed(*names) for key, names in LIBRARIES.items() if key != "febio_warp"}
    return {"febio_warp": here["package"], "commit": here["commit"], **libraries}


def _cudss_counts() -> dict:
    """The counts of the cuDSS modules now. They are the process's: the
    sums are read before and after a run; a maximum cannot be."""
    from .solvers.linear import cudss, cudss_reuse

    return {
        name: {k: v for k, v in stats.items() if not isinstance(v, list) and not k.endswith("_max")}
        for name, stats in (("solves", cudss.STATS), ("reuse", cudss_reuse.STATS))
    }


class RunRecord:
    """The record of one run, made before it (what it reads can change while
    it goes) and written after it.

    Args:
        run_file: The run file.
        options: The options of the command line that were given, by name.
        before: `step_values` of the input as read.
        system: The system, whose model is as it runs.
        settings: The linear solve (LinearSettings).
        preset: The preset in use, or None.
        output: The plot file.
        start: The state file the run starts from, or None.
    """

    def __init__(self, run_file: RunFile, options: dict, before: dict, system, settings, preset, output, start=None):
        self.path = Path(output).with_suffix(".run.json")
        self.output, self.settings, self.before = Path(output), settings, before
        self.as_run = step_values(system.model)
        self.nonlinear = system.choices["nonlinear"]
        self.start_failed = start is not None and is_failed_state(start)
        #: States kept at named times, {time: path}; set by the caller.
        self.kept = {}
        self.head = {
            "run_file": _file(run_file.path),
            "input": _file(run_file.input),
            "start": None if start is None else {**_file(start), "failed": self.start_failed},
        }
        self.told = {
            "device": str(system.device),
            "settings": {
                "written": {"run_file": dataclasses.asdict(run_file), "options": options},
                "run": {
                    "preset": preset,
                    "choices": dict(system.choices),
                    "linear_preset": settings.preset,
                    "arguments": settings.run_arguments(),
                    "steps": self.as_run,
                },
            },
        }
        from .analysis.steps import CUDSS_METHODS, chosen_linear_solver

        used = "cudss-reuse" if self.nonlinear == "reuse" else chosen_linear_solver(system, settings.linear_solver)
        self.told["linear_solver"] = used
        self.counted = _cudss_counts() if used in CUDSS_METHODS else None
        self.began, self.seconds = time.perf_counter(), None

    def begin(self, start=None) -> None:
        """The run starts now, from the State `start` if any."""
        if start is not None:
            self.head["start"]["time"] = float(start.time)
        self.began = time.perf_counter()

    def end(self) -> None:
        """The run has ended: its seconds stop here, before the files are written."""
        self.seconds = time.perf_counter() - self.began

    def stopped(self, results, error, failed_state=None) -> Path:
        """Write the record of a run that ended in `error` (`write`)."""
        return self.write(results, error, failed_state)

    def make(self, results, error=None, failed_state=None) -> dict:
        """The record, as plain values. `error` is the exception the run
        ended in, with what `run` hands back on it, and `failed_state` the
        file its last converged State was written to, if any."""
        counts = list(getattr(results, "counts", None) or ())
        why = gradient_refusals(
            self.settings, self.nonlinear, self.before, self.as_run, counts, error is None, self.start_failed
        )
        failed = None
        if error is not None:
            failed = {
                "failed_time": getattr(error, "failed_time", None),
                "converged_time": getattr(error, "converged_time", None),
                "error": str(error),
                "error_type": type(error).__name__,
                "state": _file(failed_state),
            }
        used = None
        if self.counted is not None:
            from .solvers.linear import cudss

            used = {
                name: {k: v if k == "union_blocks" else v - self.counted[name][k] for k, v in stats.items()}
                for name, stats in _cudss_counts().items()
            }
            used["refinement"] = dict(cudss.RUN_REFINEMENT)
        return {
            **self.head,
            "output": _file(self.output if self.output.is_file() else None),
            "kept": {f"{t:g}": _file(path) for t, path in self.kept.items()},
            **self.told,
            "counts": [dataclasses.asdict(c) for c in counts],
            "completed": error is None,
            "failed": failed,
            "gradients": "refused" if why else "allowed",
            "gradients_refused_because": why,
            "seconds": self.seconds,
            "cudss": used,
            "versions": _versions(),
        }

    def write(self, results, error=None, failed_state=None) -> Path:
        """Write the record (`make`) and return its path."""
        from .io.atomic import replace_file

        replace_file(self.path, json.dumps(self.make(results, error, failed_state), indent=2, default=str))
        return self.path


def add_block(path, name: str, block) -> None:
    """Add `block` (JSON values) under `name` to the record at `path`, for a
    caller with something of its own to say of the run. A name the record
    has is refused."""
    from .io.atomic import replace_file

    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if name in record:
        raise ValueError(f"{path}: the record has {name!r}; give the block another name")
    record[name] = block
    replace_file(path, json.dumps(record, indent=2))
