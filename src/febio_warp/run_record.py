# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""What a run of a run file was: its record, and whether a gradient may be taken with its settings.

Design note: docs/design/run_path.md, section 2.

`febio_warp run FILE.toml` writes `<output stem>.run.json` beside the plot
file, also when it stops on an error (RunRecord). It is there from the start of
the run, as one that did not complete, so that a run that is killed leaves no
older record in its place. An input given by itself has no record. In it:

    run_file, input, start, output   each a path and its sha256; the start
                       also its time and the provenance its file carries; the
                       output only where this run wrote it
    kept               States kept at named times, by time
    device
    settings           "written": the run file's keys and the options of the
                       command line; "run": the preset and choices, the
                       arguments of `run`, and seven values of each step
                       (`step_values`)
    counts             Results.counts, per step: retries are the cut-backs
    completed, failed  with the failed time, the last converged time, the
                       error and the State kept; false with null is a run that
                       was killed or still goes on
    gradients          "allowed": the gradient is that of the run as it was;
                       "partial": something of the run's path is held fixed,
                       named in gradients_held (`held_fixed`), so it is not
                       the gradient of the run, and its sign can be another;
                       or "refused", with gradients_refused_because
    gradient_method    "reverse": the verdict is for the reverse gradients
                       (sensitivity/adjoint.py, over_steps.py). Forward
                       sensitivities (forward.py) refuse more
    seconds            of the solve, with the dumps and kept States written
                       while it goes, without reading the input and writing
                       the output at its end
    cudss              what the cuDSS solvers counted in this run, or null
    versions
    settled            where the last step is dynamic, how far the end is from
                       static equilibrium (analysis/settled_line.py), or
                       "not_checked" with the reason; added when all is written

It warns of nothing. A caller adds a block of its own with `add_block`.

A record is shared with results, so no absolute path is in it (`shareable`):
a file in the record's folder or below it has its path from there, any other
its name alone, in the options, the run file's values and the text of an error
too. What it does tell: the names of files, the device, the versions.

Gradients. An adjoint is that of the run's equations at its States, on its
time steps: `gradient_refusals` gives the reasons why that does not hold, for
the record and for the gradient sweep (sensitivity/sweep.py), which refuses
with them. FEBio counterpart: none (docs/design/beyond_febio.md).
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import time
from pathlib import Path

import numpy as np

from .first_step import first_size
from .runfile import RunFile, sha256

#: The linear solvers that factor the tangent. "auto" is one of them on every
#: device; "cudss-reuse" solves on earlier factors to the backward error of
#: the others. A solver added by `warp_linear.register` is not known to be one.
DIRECT = ("auto", "direct", "sparse", "cudss", "cudss-padded", "cudss-reuse", "cudss-lazy")


def step_keys(model) -> list:
    """The name of each step in a record: its id, and its place too where
    a step before it has that id (so that `last_step`, which cuts the steps
    after one, changes no name)."""
    ids = [step.id for step in model.steps]
    return [n if n not in ids[: i - 1] else f"{n} (place {i})" for i, n in enumerate(ids, start=1)]


def step_values(model, start=None) -> dict:
    """The seven values of each step that a run file can set, by `step_keys`,
    as a run reads them (FEBio's defaults where the input gives none):
    `dtol`, `etol`, `rtol` of the solver; `dtmax`, `dtmin`, `max_retries` of
    the time stepper, None without one, a `dtmax` on a load curve by its
    name; and `first_step`, the size of the first time step the step takes
    (first_step.py), None where the run goes on from the State `start` after it."""
    from .analysis.static import TimeStepController
    from .solvers.nonlinear.newton import NewtonSettings

    values = {}
    place = -1 if start is None else start.step
    after = None if start is None else (place, start.restart.step_end)
    for i, (key, step) in enumerate(zip(step_keys(model), model.steps, strict=True)):
        solver = NewtonSettings.from_record(step.control.child("solver"))
        size = float(step.control.get("step_size", 0.1))
        stepper = step.control.child("time_stepper")
        row = {"dtol": solver.dtol, "etol": solver.etol, "rtol": solver.rtol}
        row.update(dtmax=None, dtmin=None, max_retries=None)
        passed = i < place or (i == place and start.restart.completed > 0)
        row["first_step"] = None if passed else first_size(model, i, after=after)
        if stepper is not None:
            read = TimeStepController(stepper, model, size, size)
            row.update(dtmax=read.dtmax, dtmin=read.dtmin, max_retries=read.max_retries)
            if read.must_curve is not None:
                row["dtmax"] = f"load curve {stepper.child('dtmax').attrs['lc']}"
        values[key] = row
    return values


def gradient_refusals(
    settings=None,
    nonlinear: str | None = None,
    before: dict | None = None,
    as_run: dict | None = None,
    counts=(),
    completed: bool = True,
    start_history=(),
    terms=(),
) -> list:
    """Why a gradient may not be taken with a run's settings, one reason
    each; none means that it may. What is not given is not asked, so that a
    caller can ask before its run what the run cannot change.

    Args:
        settings: The run's linear solve (analysis/choices.py, LinearSettings).
        nonlinear: The run's Newton strategy: "reuse" solves with
            "cudss-reuse" whatever the settings say.
        before: `step_values` of the input as read.
        as_run: `step_values` of the model as run, of the steps it solves.
        counts: The StepCounts of the run.
        completed: Whether the run came to its end.
        start_history: The terms whose material history spans the run's
            start (`start_effect`). A start by itself is no reason, the last
            State of a failed run included: every State kept is converged.
        terms: What the gradient functions refuse of the model
            (sensitivity/over_steps.py, `run_refusals`).
    """
    why = []
    if not completed:
        why.append("the run did not complete")
    if start_history:
        why.append(
            f"the run started from a State with material history ({', '.join(start_history)}): a restart restores it "
            "by value, and no gradient passes through it"
        )
    why += list(terms)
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
        for name in ("dtol", "etol", "rtol"):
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


def _steps_read(system, start) -> tuple:
    """The places of the steps, of those a run from `start` (None: from the
    beginning) solves, that its end depends on, and whether it depends on the
    state they begin from.

    A static step ends at a root of its own equations, whatever it starts
    from, unless it takes something from the state before it: a prescribed
    condition with `relative` (its offset, read when the step starts); a term
    acting in it that keeps something from one time step to the next
    (Term.has_history: anchors, multipliers) or takes the state its step
    starts from (Term.activate); a beam's rotations; a velocity, where a mass
    damping load acts. A dynamic step takes velocity and acceleration, and
    static steps before it hand them on. So the end depends on the start
    where each step still to be solved takes something, from the last back to
    the first. What a later step takes is not in the start's restart record,
    so this asks the model, not the record."""
    from .assembly.system import Term
    from .sensitivity.over_steps import _damped, first_step_left

    moving = start is not None and (start.v is not None or start.v_material is not None)

    def takes(i):
        if (start is not None and start.rotation_total is not None) or (moving and _damped(system, i)):
            return True
        if any(p.relative and p.declared for p in system.fields.steps[i].prescribed):
            return True
        acting = [term for term in system.all_terms if term.steps is None or i in term.steps]
        return any(term.has_history() or type(term).activate is not Term.activate for term in acting)

    dynamic, read = False, []
    for i in reversed(range(first_step_left(start), len(system.model.steps))):
        read.append(i)
        control = system.model.steps[i].control
        dynamic = dynamic or str(control.get("analysis", "STATIC")).upper() == "DYNAMIC"
        if not (dynamic or takes(i)):
            return read, False
    return read, True


def start_effect(system, start) -> tuple:
    """What a run takes from the State `start`: whether its end depends on
    it (`_steps_read`), and the names of the terms whose material history
    spans it, which the sweeps themselves refuse but at time zero
    (sensitivity/over_steps.py, `_check_history_passes`)."""
    from .sensitivity.over_steps import begins_the_run

    history = (
        [] if begins_the_run(start) else [term.name for term in system.all_terms if getattr(term, "history", False)]
    )
    return _steps_read(system, start)[1], history


def held_fixed(system, start=None) -> list:
    """What of the path of a run every gradient holds fixed although the end
    depends on it and it moves with the parameters, by name; empty where a
    gradient is that of the run.

        start                  the State the run began from (`start_effect`)
        anchors                of a sticky contact: where each node met the
                               surface (docs/design/sensitivity.md, section 14).
                               Those of a tied contact are placed in the
                               undeformed mesh and depend on nothing
        multipliers            of an anchored contact by augmented Lagrangian
        prestrain corrections  of a prestrain constraint
                               (constraints/prestrain.py): that it updates in
                               this run, or that the start brings, whatever
                               its `update` is now
    """
    from .contact.anchored import ON_CROSSING, AnchoredPoints

    read, from_start = _steps_read(system, start)
    acting = [
        term
        for term in system.all_terms
        if isinstance(term, AnchoredPoints) and (term.steps is None or any(i in term.steps for i in read))
    ]
    held = {
        "start": start is not None and from_start,
        "anchors": any(term.chosen == ON_CROSSING for term in acting),
        "multipliers": any(term.augmented for term in acting),
        "prestrain corrections": _corrected(system, start),
    }
    return [name for name, is_held in held.items() if is_held]


def _corrected(system, start) -> bool:
    """Whether the run was at prestrain corrections found by an iteration: a
    constraint updates them, or those it begins with (of the start, or left
    by an earlier run of the system) are not the identity."""
    constraints = getattr(system, "augmentations", ())
    if any(constraint.active for constraint in constraints):
        return True
    keys = system.restart_keys() if constraints and start is not None else {}
    for constraint in constraints:
        brought = constraint.restart_data() if start is None else start.restart.terms.get(keys[id(constraint)])
        if any((np.asarray(Fc) != np.eye(3)).any() for Fc in (brought or {}).values()):
            return True
    return False


class _Paths:
    """How a platform writes an absolute path in a text: `root`, how it
    starts; `quoted`, in quotes (it may have spaces); `bare`, without them.
    Not the slash of a unit (N/mm) or of an address (https://). On Windows a
    drive (C:\\ or C:/), a share (\\\\server) or a slash, with \\\\?\\ before
    it or not, and parts separated by either slash."""

    def __init__(self, windows: bool):
        self.windows = windows
        start = r"\\\\[?.]\\(?:UNC\\|[A-Za-z]:[\\/])?|[A-Za-z]:[\\/]|\\\\|/" if windows else "/"
        slash = r"\\/" if windows else "/"
        part = rf"[^\s{slash}'\"`,;:()\[\]<>]"
        self.root = re.compile(f"(?:{start})")
        self.quoted = re.compile(rf"""(?P<quote>['"`])(?P<path>(?:{start})[^'"`\n]+)(?P=quote)""")
        self.bare = re.compile(rf"(?<![\w.{slash}~-])(?:{start}){part}+(?:[{slash}]{part}*)*")

    def below(self, folder) -> tuple:
        """Two patterns of a known `folder` bare in a text, where its spaces
        would end a bare path: up to the paths below it, and by itself. On
        Windows in either slash and case."""
        if self.windows:
            parts = [re.escape(part) for part in re.split(r"[\\/]+", str(folder)) if part]
            share = str(folder).startswith("\\\\")
            lead = r"\\\\(?:[?.]\\UNC\\)?" if share else r"(?:\\\\[?.]\\)?"
            name, slash, flags = lead + r"[\\/]+".join(parts), r"[\\/]+", re.IGNORECASE
        else:
            name, slash, flags = re.escape(str(folder)), "/", 0
        inside = re.compile(name + slash + r"(?=[^\s'\"])", flags)
        return inside, re.compile(rf"(?<![\w./\\~-]){name}(?:{slash})?(?![\w-]|\.\w)", flags)

    def plain(self, path: str) -> str:
        r"""`path` without the \\?\ of Windows: \\?\C:\a is C:\a, and
        \\?\UNC\server\a is \\server\a. Another name after it (a volume) stays."""
        if not self.windows:
            return path
        lead = r"^\\\\[?.]\\(?:(UNC\\)|(?=[A-Z]:))"
        return re.sub(lead, lambda m: r"\\" if m[1] else "", path, flags=re.IGNORECASE)


_PATHS = _Paths(os.name == "nt")


def _is_a_home(path: Path) -> bool:
    """Whether the name of `path` is a user's: the home folder, one beside
    it, or a folder of this user's name elsewhere."""
    home = Path.home()
    return path.name == home.name or (path.parent == home.parent and len(home.parts) > 2)


def _short(path, folder: Path) -> str:
    """`path` from `folder`, the record's, where it lies in or below it, else
    its name; "~" for a home folder."""
    path = Path(os.path.abspath(_PATHS.plain(str(path))))
    if path.is_relative_to(folder):
        return path.relative_to(folder).as_posix()
    resolved = path.resolve()
    if resolved.is_relative_to(folder):
        return resolved.relative_to(folder).as_posix()
    return "~" if _is_a_home(path) else path.name


def shareable(value, folder: Path):
    """`value` (the values of a record, nested) without an absolute path or
    the home folder: see the top of this module."""
    if isinstance(value, dict):
        return {shareable(k, folder) if isinstance(k, str) else k: shareable(v, folder) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [shareable(v, folder) for v in value]
    if isinstance(value, Path):
        return _short(value, folder)
    if not isinstance(value, str):
        return value
    # A value that is a path as a whole may have spaces in it.
    if _PATHS.root.match(value) and not re.search(r"[\n,;]|: ", value) and Path(value).parent.is_dir():
        return _short(value, folder)
    text = _PATHS.quoted.sub(lambda m: m["quote"] + _short(m["path"], folder) + m["quote"], value)
    # Folders with spaces, bare in a text: the known ones first.
    for known in (folder, Path.cwd(), Path.home()):
        if len(known.parts) > 1:
            text = _PATHS.below(known)[0].sub("", text)
    if len(Path.home().parts) > 1 and not _PATHS.bare.fullmatch(str(Path.home())):
        text = _PATHS.below(Path.home())[1].sub("~", text)
    # A full stop after a path is the sentence's.
    return _PATHS.bare.sub(lambda m: _short(m[0].rstrip("."), folder) + "." * m[0].endswith("."), text)


def _file(path) -> dict | None:
    return None if path is None else {"path": Path(path).resolve(), "sha256": sha256(Path(path))}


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
    it goes) and written at its start (`begin`), its end and again with the
    files it wrote.

    Args:
        run_file: The run file.
        options: The options of the command line that were given, by name.
        before: `step_values` of the input as read.
        system: The system, whose model is as it runs.
        settings: The linear solve (LinearSettings).
        preset: The preset in use, or None.
        output: The plot file, whose name the record's follows.
        start: The state file the run starts from, or None.
    """

    def __init__(self, run_file: RunFile, options: dict, before: dict, system, settings, preset, output, start=None):
        self.path = Path(output).with_suffix(".run.json")
        self.settings, self.before, self.system = settings, before, system
        self.as_run = step_values(system.model)
        self.nonlinear = system.choices["nonlinear"]
        carried = None
        if start is not None:
            from .io.state_file import read_provenance

            carried = read_provenance(start)
        self.start, self.start_history = None, []
        #: The plot file, once this run has written it; set by the caller.
        self.output = None
        #: States kept at named times, {time: path}; set by the caller.
        self.kept = {}
        self.head = {
            "run_file": _file(run_file.path),
            "input": _file(run_file.input),
            "start": None if start is None else {**_file(start), "provenance": carried},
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
        """The run starts now, from the State `start` if any. Written as a
        run that did not complete, over the record of an earlier run."""
        if start is not None:
            self.head["start"]["time"] = float(start.time)
            self.as_run.update(step_values(self.system.model, start))
            self.start = start
            self.start_history = start_effect(self.system, start)[1]
        self.write()
        self.began = time.perf_counter()

    def end(self) -> None:
        """The run has ended, by an error or not: its seconds stop here,
        before the files are written."""
        self.seconds = time.perf_counter() - self.began

    def make(self, results=None, error=None, failed_state=None) -> dict:
        """The record, as plain values. `results` are the run's, None before
        it has ended; `error` is the exception it ended in, with what `run`
        hands back on it, and `failed_state` the file its last converged
        State was written to, if any."""
        completed = results is not None and error is None
        counts = list(getattr(results, "counts", None) or ())
        from .sensitivity.over_steps import first_step_left, run_refusals

        # A step the start has passed was not solved, whatever its tolerances say.
        solved = step_keys(self.system.model)[first_step_left(self.start) :]
        why = gradient_refusals(
            self.settings,
            self.nonlinear,
            self.before,
            {n: self.as_run[n] for n in solved},
            counts,
            completed,
            self.start_history,
            run_refusals(self.system, self.start, solved=True) if completed else (),
        )
        held = [] if why else held_fixed(self.system, self.start)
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
        record = {
            **self.head,
            "output": _file(self.output),
            "kept": {f"{t:g}": _file(path) for t, path in self.kept.items()},
            **self.told,
            "counts": [dataclasses.asdict(c) for c in counts],
            "completed": completed,
            "failed": failed,
            "gradients": "refused" if why else "partial" if held else "allowed",
            "gradient_method": "reverse",
            "gradients_held": held,
            "gradients_refused_because": why,
            "seconds": self.seconds,
            "cudss": used,
            "versions": _versions(),
        }
        return shareable(record, self.path.resolve().parent)

    def write(self, results=None, error=None, failed_state=None) -> Path:
        """Write the record (`make`) and return its path."""
        from .io.atomic import replace_file

        replace_file(self.path, json.dumps(self.make(results, error, failed_state), indent=2, default=str))
        return self.path


def add_block(path, name: str, block) -> None:
    """Add `block` (JSON values) under `name` to the record at `path`, for a
    caller with something of its own to say of the run, as given: keeping
    private paths out of it is the caller's. A name the record has is refused."""
    from .io.atomic import replace_file

    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if name in record:
        raise ValueError(f"{path}: the record has {name!r}; give the block another name")
    record[name] = block
    replace_file(path, json.dumps(record, indent=2))
