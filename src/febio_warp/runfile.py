# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Run files: what `febio_warp run` reads in place of an input and options.

A run file is TOML::

    input = "model_repository:project_152/sensitivity_baseline_sim.feb"
    input_sha256 = "0fb8ffde..."  # for a file from outside the repository: checked when given, line endings aside
    preset = "febio_warp"  # one of the presets, or left out (the defaults)
    linear_preset = "fp64-lazy"  # a linear preset, or left out (the linear solve of a run without one); --linear-preset
    device = "auto"  # Warp's default device: the first GPU, else the CPU
    linear_solver = "auto"  # over the linear preset's; --linear-solver
    factor_dtype = "float64"  # "float32": FP32 factors of a cuDSS solver, for exploration; --factor-dtype
    refine = 0  # refinement in FP64 of every cuDSS back-solve: 0, 1, "auto" or "stagnation" (float32); unset: 1 with float32; --refine
    pivot = "AUTO"  # cuDSS's pivoting; "NONE": no pivoting, exploration only (no gradients); --pivot
    symmetric = false  # true: cuDSS's LDL^T, for a model with a symmetric stiffness; --symmetric
    analysis_gate = 0.0  # "cudss-lazy" keeps its analysis over small blocks; above 0 exploration only; --analysis-gate
    pattern_pad = "none"  # "keep_last": "cudss-lazy" pads with the pattern before (zero blocks only); --pattern-pad
    stagnation_fp64_after = (
        2  # refine "stagnation": FP64 retries after this many failed attempts; --stagnation-fp64-after
    )
    nd_nlevels = 10  # the levels of cuDSS's nested dissection: the time of a solve, not its solution; --nd-nlevels
    constrained_rows = "keep"  # "leave_out": "cudss-lazy" factors without the constrained nodes' rows; --constrained-rows
    output = "out/baseline.xplt"  # relative to the run file; default beside the run file
    reference = "baseline_febio.xplt"  # FEBio's plot file of the input: compared after the run
    dump = 10  # write the State every 10 converged time steps (true: every one); --dump
    restart = "out/baseline.dump.npz"  # continue from this State; --restart
    restart_sha256 = "5d41402a..."  # of the restart file, checked when given
    keep = [1.0, 1.5]  # write the States at these times, as <output stem>_state_t<time>.npz (KeptStates)

    [choices]  # one area of the preset changed (analysis/choices.py)
    beams = "invariant"

    [control]  # in every analysis step of the input
    dtol = 1e-4
    etol = 1e-4
    dtmax = 0.02
    fixed_grid = true  # the time steppers removed: the input's step size throughout
    last_step = 1  # the run ends with this analysis step of the input

    [step.2]  # in the input's analysis step of id 2 only, after [control]
    first_step = 0.02  # its step size, its length unchanged
    dtmax = 0.04

The linear solve goes by precedence: the physics preset, then the linear
preset, then `linear_solver`, `factor_dtype`, `refine`, `pivot`, `symmetric`, `analysis_gate`,
`pattern_pad`, `stagnation_fp64_after`, `nd_nlevels`, `constrained_rows` and a `contact_pattern` of [choices] given by themselves; at each level the command line comes first
(analysis/choices.py, linear_settings). Every key: docs/solver_options.md.

`[step.N]` has the keys of STEP_KEYS (`read_step_tables`), N the `id` of the
step in the input, which the log prints. The order is [control], [step.N],
then the command line's `--dtol`, `--etol`, `--rtol`, `--dtmax` and
`--first-step`, which act in every step the run solves (`apply`). It is the
input edited by hand: nothing here has a value of its own.

A file names nothing else (the smoothing lengths of the command line
have no key): an unknown key is an error, every choice is
checked against the choices of this version, and there is no inheritance
between run files. Options on the command line come after the file
(`--device`, `-o`, a choice, `--dump`, `--restart`).

Inputs. A path is relative to the run file. `model_repository:` names a
file of the FEBio model repository (https://repo.febio.org/modelRepo), as
`model_repository:project_<number>/<file>`, under the folder in
FEBIO_MODEL_REPOSITORY, or by default under ~/.cache/febio_warp/model_repository.
A missing file raises with where to put it; `input_sha256` is checked, and CRLF
line endings in the file count as LF.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tomllib
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from .first_step import first_size, step_length
from .model.model import Record

#: The prefix of an input of the FEBio model repository.
REPOSITORY = "model_repository:"
#: Where repository files are looked for without FEBIO_MODEL_REPOSITORY.
DEFAULT_REPOSITORY = Path.home() / ".cache" / "febio_warp" / "model_repository"
#: The page of the open projects of the FEBio model repository.
REPOSITORY_PAGE = "https://repo.febio.org/modelRepo/UserProjects"

KEYS = {
    "input",
    "input_sha256",
    "input_help",
    "preset",
    "linear_preset",
    "device",
    "linear_solver",
    "factor_dtype",
    "refine",
    "pivot",
    "symmetric",
    "analysis_gate",
    "pattern_pad",
    "stagnation_fp64_after",
    "nd_nlevels",
    "constrained_rows",
    "output",
    "reference",
    "choices",
    "control",
    "step",
    "dump",
    "restart",
    "restart_sha256",
    "keep",
}
CONTROL_KEYS = {"dtol", "etol", "dtmax", "fixed_grid", "last_step"}
#: The keys of a [step.N] table, and where each acts in the step's Control.
STEP_KEYS = {
    "dtol": "solver",
    "etol": "solver",
    "rtol": "solver",
    "dtmax": "time_stepper",
    "dtmin": "time_stepper",
    "max_retries": "time_stepper",
    "first_step": "control",
}
#: The keys of STEP_KEYS the command line has a flag for (`--first-step`).
STEP_FLAGS = ("dtol", "etol", "rtol", "dtmax", "first_step")


class RunFileError(ValueError):
    """A run file that cannot be read as one, or whose input is not there."""


@dataclass
class RunFile:
    path: Path
    input: Path
    preset: str | None = None
    #: A name of choices.linear_preset_names() (a built-in, registered or
    #: old name), or None.
    linear_preset: str | None = None
    choices: dict = field(default_factory=dict)
    device: str = "auto"
    #: None: not given (the linear preset's, else "auto").
    linear_solver: str | None = None
    #: The precision of a cuDSS solver's factors and its refinement steps
    #: (solvers/linear/cudss.py, FACTOR_DTYPE and REFINE); None: not given.
    factor_dtype: str | None = None
    refine: int | str | None = None
    #: cuDSS's pivoting, a name of cudss.PIVOTS (cudss.PIVOT); None: not given.
    pivot: str | None = None
    #: cuDSS's symmetric type (LDL^T), true or false; None: not given.
    symmetric: bool | None = None
    #: The analysis gate and padding of "cudss-lazy" (cudss.ANALYSIS_GATE,
    #: cudss.PATTERN_PAD) and the count of refine "stagnation"
    #: (cudss.STAGNATION_FP64_AFTER); None: not given.
    analysis_gate: float | None = None
    pattern_pad: str | None = None
    stagnation_fp64_after: int | None = None
    #: The levels of cuDSS's nested dissection, and "keep" or "leave_out" for
    #: the constrained rows with "cudss-lazy"; None: not given.
    nd_nlevels: int | None = None
    constrained_rows: str | None = None
    output: Path | None = None
    reference: Path | None = None
    control: dict = field(default_factory=dict)
    #: The [step.N] tables, by the step's id in the input.
    steps: dict = field(default_factory=dict)
    #: --dump: the stride, or None; --restart: the State file, or None.
    dump: int | None = None
    restart: Path | None = None
    #: The sha256 `restart` was checked against, as written, or None.
    restart_sha256: str | None = None
    #: The times whose States are kept (`KeptStates`), as written.
    keep: list = field(default_factory=list)


def repository_root() -> Path:
    """The folder of the FEBio model repository's files: FEBIO_MODEL_REPOSITORY, or the default."""
    value = os.environ.get("FEBIO_MODEL_REPOSITORY")
    return Path(value).expanduser() if value else DEFAULT_REPOSITORY


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def matches_sha256(path: Path, expected: str) -> bool:
    """Whether `expected` is the sha256 of the file, either of its bytes as
    they are or of its bytes with every CRLF as LF: a text file that Git or a
    download wrote with Windows line endings is the same input."""
    expected = expected.lower()
    if sha256(path) == expected:
        return True
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == expected


def resolve_input(spec: str, base: Path, expected_sha256: str | None = None, help_text: str | None = None) -> Path:
    """The file an input names: a path relative to `base`, or a file of the
    FEBio model repository (`model_repository:project_<n>/<file>`). Raises
    RunFileError where it is missing (with where to get it) or where it
    does not match `expected_sha256` (matches_sha256)."""
    if spec.startswith(REPOSITORY):
        relative = spec[len(REPOSITORY) :].lstrip("/")
        if ".." in Path(relative).parts:
            raise RunFileError(f"input {spec!r}: a repository file is named without '..'")
        root = repository_root()
        path = root / relative
        if not path.is_file():
            project = relative.split("/", 1)[0]
            lines = [
                f"input {spec!r}: {path} not found.",
                f"Download {project} from the FEBio model repository ({REPOSITORY_PAGE}) and unpack it so that "
                f"{root / relative} exists, or set FEBIO_MODEL_REPOSITORY to the folder that holds {project}/.",
            ]
            if help_text:
                lines.append(help_text)
            raise RunFileError("\n".join(lines))
    else:
        path = (base / spec).resolve()
        if not path.is_file():
            raise RunFileError(f"input {spec!r}: {path} not found" + (f"\n{help_text}" if help_text else ""))
    if expected_sha256 is not None:
        if not matches_sha256(path, expected_sha256):
            raise RunFileError(
                f"input {spec!r}: {path} has sha256 {sha256(path)}, the run file asks for {expected_sha256}: "
                "another version of the file"
            )
    return path


#: The keys of a run file that set the linear solve (choices.LINEAR_KEYS
#: but `contact_pattern`, which is in [choices]).
LINEAR_FILE_KEYS = (
    "linear_solver",
    "factor_dtype",
    "refine",
    "pivot",
    "symmetric",
    "analysis_gate",
    "pattern_pad",
    "stagnation_fp64_after",
    "nd_nlevels",
    "constrained_rows",
)


def _check_linear_solve(path, data: dict, preset, linear_preset, choices: dict) -> None:
    """Raise RunFileError where the run of the file would refuse its linear
    solve whatever the device, as the command line puts it together
    (choices.linear_settings): a linear preset beside nonlinear="reuse",
    and the factor options, pivoting and type against the method the run
    solves with (LinearSettings.check and check_factors), such as a linear
    preset with a `linear_solver` that is not cuDSS under FP32 factors.
    Only where the file sets the linear solve, so that a file without it
    is read without the linear solvers."""
    if linear_preset is None and not any(key in data for key in LINEAR_FILE_KEYS):
        return
    from .analysis.choices import DEFAULTS, PRESETS, linear_settings

    physics = PRESETS[preset] if preset else DEFAULTS
    try:
        settings = linear_settings(
            linear_preset,
            dict({key: data.get(key) for key in LINEAR_FILE_KEYS}, contact_pattern=choices.get("contact_pattern")),
            physics["contact_pattern"],
        )
        nonlinear = choices.get("nonlinear", physics["nonlinear"])
        settings.check(nonlinear)
        settings.check_factors(nonlinear)
    except ValueError as err:
        raise RunFileError(f"{path}: {err}") from err


def _check_restart(path, restart, expected) -> None:
    """Raise RunFileError where `restart_sha256` is given and the `restart`
    file (a full path, or None) is not that file. Asked when the run file is
    read, as `input_sha256` is; `--restart` names another file, which is
    not checked, as the run says."""
    if expected is None:
        return
    if not isinstance(expected, str):
        raise RunFileError(f"{path}: restart_sha256 must be a string")
    if restart is None:
        raise RunFileError(f"{path}: restart_sha256 without restart: there is no file to check")
    if not restart.is_file():
        raise RunFileError(f"{path}: restart {restart} not found")
    found = sha256(restart)
    if found != expected.lower():
        raise RunFileError(
            f"{path}: restart {restart} has sha256 {found}, the run file asks for {expected}: another State"
        )


def _read_keep(path, times) -> list:
    """The times of `keep`, checked: numbers from 0, each with a file name of
    its own (KeptStates.name)."""
    if not isinstance(times, list):
        raise RunFileError(f"{path}: keep must be a list of times")
    names = {}
    for t in times:
        if isinstance(t, bool) or not isinstance(t, int | float) or not (math.isfinite(t) and t >= 0):
            raise RunFileError(f"{path}: keep holds {t!r}; it is a list of times, 0 or more")
        name = KeptStates.name("", t)
        if name in names:
            raise RunFileError(f"{path}: keep holds {names[name]!r} and {t!r}, whose files would have one name")
        names[name] = t
    return [float(t) for t in times]


def check_step_value(name: str, value, where: str) -> None:
    """Raise RunFileError unless `value` is one the step key `name` takes:
    `max_retries` a whole number from 0, `dtmax` and `first_step` above 0,
    the others 0 or more (a tolerance of 0 switches its test off, as in the
    input). `where` is what the message calls the key's place."""
    said = f"{where}{name} = {value!r}"
    if name == "max_retries":
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise RunFileError(f"{said}: a whole number, 0 or more")
        return
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise RunFileError(f"{said}: must be a number, and finite")
    if name in ("dtmax", "first_step") and not value > 0:
        raise RunFileError(f"{said}: must be above zero")
    if value < 0:
        raise RunFileError(f"{said}: must be zero or more")


def read_step_tables(data, fixed_grid: bool = False) -> dict:
    """The [step.N] tables of a run file, checked, by the step's id: N a
    whole number without a leading zero, the keys of STEP_KEYS, the values
    in range (`check_step_value`), and no key of the time stepper beside
    [control] `fixed_grid`, which removes it. Whether the input has the
    steps is asked when they are applied (`apply`)."""
    if not isinstance(data, dict):
        raise RunFileError("step: give tables [step.N], N the id of a step in the input")
    tables = {}
    for key, table in data.items():
        if not (key.isascii() and key.isdigit()) or not isinstance(table, dict):
            raise RunFileError(f"step.{key}: give tables [step.N], N the id of a step in the input (a whole number)")
        if str(int(key)) != key:
            raise RunFileError(f"step.{key}: write the step's id as {int(key)}, with no leading zero")
        unknown = set(table) - set(STEP_KEYS)
        if unknown:
            raise RunFileError(f"unknown [step.{key}] keys {sorted(unknown)}; [step.N] has {sorted(STEP_KEYS)}")
        for name, value in table.items():
            check_step_value(name, value, f"[step.{key}] ")
            if fixed_grid and STEP_KEYS[name] == "time_stepper":
                raise RunFileError(f"[step.{key}] {name} has no effect with fixed_grid (no time stepper)")
        tables[int(key)] = dict(table)
    return dict(sorted(tables.items()))


def load(path) -> RunFile:
    """Read and check a run file (the module docstring)."""
    from .analysis.choices import CHOICES, LINEAR_OPTIONAL_KEYS, PRESETS, linear_preset_names
    from .analysis.choices import check as check_choice

    path = Path(path).resolve()
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as err:
        raise RunFileError(f"{path}: cannot be read ({err})") from err
    except tomllib.TOMLDecodeError as err:
        raise RunFileError(f"{path}: not TOML: {err}") from err
    unknown = set(data) - KEYS
    if unknown:
        raise RunFileError(f"{path}: unknown keys {sorted(unknown)}; a run file has {sorted(KEYS)}")
    if "input" not in data:
        raise RunFileError(f"{path}: no input")
    for name in (
        "input",
        "input_sha256",
        "input_help",
        "preset",
        "linear_preset",
        "device",
        "linear_solver",
        "output",
        "reference",
    ):
        if name in data and not isinstance(data[name], str):
            raise RunFileError(f"{path}: {name} must be a string")
    if "factor_dtype" in data and data["factor_dtype"] not in ("float64", "float32"):
        raise RunFileError(f'{path}: factor_dtype must be "float64" or "float32"')
    if "refine" in data and (isinstance(data["refine"], bool) or data["refine"] not in (0, 1, "auto", "stagnation")):
        raise RunFileError(f'{path}: refine must be 0, 1, "auto" or "stagnation"')
    if "pivot" in data:
        from .solvers.linear.cudss import check_pivot

        try:
            check_pivot(data["pivot"])
        except ValueError as err:
            raise RunFileError(f"{path}: {err}") from err
    if "symmetric" in data and not isinstance(data["symmetric"], bool):
        raise RunFileError(f"{path}: symmetric must be true or false")
    if any(name in data for name in LINEAR_OPTIONAL_KEYS):
        from .solvers.linear import cudss

        try:
            # Each by itself, as the command line and a preset's keys are.
            if "analysis_gate" in data:
                cudss.check_gate(data["analysis_gate"], cudss.PATTERN_PAD)
            if "pattern_pad" in data:
                cudss.check_gate(cudss.ANALYSIS_GATE, data["pattern_pad"])
            if "stagnation_fp64_after" in data:
                cudss.check_stagnation_fp64_after(data["stagnation_fp64_after"])
            if "nd_nlevels" in data:
                cudss.check_nd_nlevels(data["nd_nlevels"])
            if "constrained_rows" in data:
                cudss.check_constrained_rows(data["constrained_rows"])
        except ValueError as err:
            raise RunFileError(f"{path}: {err}") from err
    for name in ("choices", "control"):
        if name in data and not isinstance(data[name], dict):
            raise RunFileError(f"{path}: [{name}] must be a table")
    preset = data.get("preset")
    if preset is not None and preset not in PRESETS:
        raise RunFileError(f"{path}: preset {preset!r} is not one of {sorted(PRESETS)}")
    linear_preset = data.get("linear_preset")
    if linear_preset is not None and linear_preset not in linear_preset_names():
        raise RunFileError(f"{path}: linear_preset {linear_preset!r} is not one of {linear_preset_names()}")
    arguments = {c.argument for c in CHOICES}
    choices = dict(data.get("choices", {}))
    for name, value in choices.items():
        if name not in arguments:
            raise RunFileError(f"{path}: [choices] {name!r} is not a choice; the choices are {sorted(arguments)}")
        try:
            check_choice(name, value)
        except ValueError as err:
            raise RunFileError(f"{path}: [choices] {err}") from err
    _check_linear_solve(path, data, preset, linear_preset, choices)
    control = dict(data.get("control", {}))
    unknown = set(control) - CONTROL_KEYS
    if unknown:
        raise RunFileError(f"{path}: unknown [control] keys {sorted(unknown)}; [control] has {sorted(CONTROL_KEYS)}")
    for name in ("dtol", "etol", "dtmax"):
        if name in control and (not isinstance(control[name], int | float) or isinstance(control[name], bool)):
            raise RunFileError(f"{path}: [control] {name} must be a number")
        if name in control and control[name] <= 0:
            raise RunFileError(f"{path}: [control] {name} must be above zero")
    if "fixed_grid" in control and not isinstance(control["fixed_grid"], bool):
        raise RunFileError(f"{path}: [control] fixed_grid must be true or false")
    if "last_step" in control and (
        not isinstance(control["last_step"], int) or isinstance(control["last_step"], bool) or control["last_step"] < 1
    ):
        raise RunFileError(f"{path}: [control] last_step must be a whole number from 1")
    if control.get("fixed_grid") and "dtmax" in control:
        raise RunFileError(f"{path}: [control] dtmax has no effect with fixed_grid (no time stepper)")
    try:
        steps = read_step_tables(data.get("step", {}), bool(control.get("fixed_grid")))
    except RunFileError as err:
        raise RunFileError(f"{path}: {err}") from err
    dump = data.get("dump")
    if dump is not None:
        if dump is True:
            dump = 1
        elif dump is False:
            dump = None
        elif not isinstance(dump, int) or dump < 1:
            raise RunFileError(f"{path}: dump must be true, false or a whole number from 1 (the stride)")
    restart = data.get("restart")
    if restart is not None and not isinstance(restart, str):
        raise RunFileError(f"{path}: restart must be a string")
    base = path.parent
    restart = (base / restart).resolve() if restart else None
    _check_restart(path, restart, data.get("restart_sha256"))
    output = data.get("output")
    reference = data.get("reference")
    if reference is not None:
        reference = (base / reference).resolve()
        if not reference.is_file():
            raise RunFileError(f"{path}: reference {reference} not found")
    return RunFile(
        path=path,
        input=resolve_input(data["input"], base, data.get("input_sha256"), data.get("input_help")),
        preset=preset,
        linear_preset=linear_preset,
        choices=choices,
        device=str(data.get("device", "auto")),
        linear_solver=data.get("linear_solver"),
        factor_dtype=data.get("factor_dtype"),
        refine=data.get("refine"),
        pivot=data.get("pivot"),
        symmetric=data.get("symmetric"),
        analysis_gate=data.get("analysis_gate"),
        pattern_pad=data.get("pattern_pad"),
        stagnation_fp64_after=data.get("stagnation_fp64_after"),
        nd_nlevels=data.get("nd_nlevels"),
        constrained_rows=data.get("constrained_rows"),
        output=(base / output).resolve() if output else None,
        reference=reference,
        control=control,
        steps=steps,
        dump=dump,
        restart=restart,
        restart_sha256=data.get("restart_sha256"),
        keep=_read_keep(path, data.get("keep", [])),
    )


def apply_control(model, control: dict) -> list:
    """Set [control] in every analysis step of `model` (in place): `dtol`
    and `etol` of the solver, `dtmax` of the time stepper (a step without
    one is left as it is: it runs at its own step size), and with
    `fixed_grid` the time steppers removed. Returns what was changed, one
    line per change, for the run to print. With `last_step` the steps after
    it are left out."""
    said = []
    if "last_step" in control:
        n = int(control["last_step"])
        if n > len(model.steps):
            raise RunFileError(f"[control] last_step {n}: the input has {len(model.steps)} analysis steps")
        if n < len(model.steps):
            del model.steps[n:]
            said.append(f"the run ends with step {n} of the input")
    for step in model.steps:
        where = f"step {step.id}" + (f" ({step.name})" if step.name else "")
        solver = step.control.child("solver")
        for name in ("dtol", "etol"):
            if name in control:
                if solver is None:
                    solver = Record("solver")
                    step.control.children.append(solver)
                solver.set(name, float(control[name]))
                said.append(f"{where}: {name} = {control[name]!r}")
        stepper = step.control.child("time_stepper")
        if control.get("fixed_grid") and stepper is not None:
            step.control.children.remove(stepper)
            said.append(f"{where}: time stepper removed (fixed grid of step size {step.control.get('step_size')})")
        elif "dtmax" in control and stepper is not None:
            current = stepper.child("dtmax")
            if current is not None and "lc" in current.attrs:
                raise RunFileError(
                    f"{where}: dtmax has a load curve (must points) in the input; [control] dtmax would drop it"
                )
            stepper.set("dtmax", float(control["dtmax"]))
            said.append(f"{where}: dtmax = {control['dtmax']!r}")
    if "dtmax" in control and not any(line.endswith(f"dtmax = {control['dtmax']!r}") for line in said):
        said.append("dtmax: no step of the input has a time stepper; nothing changed")
    return said


def start_of(path) -> dict | None:
    """Where the State in a state file stands (io/state_file.py), read
    without a system: the index of its step, its time, the end of that step
    and the time steps completed in it. None for a file that does not say
    (`read_state` refuses it later, with the reason)."""
    import numpy as np

    try:
        with np.load(path, allow_pickle=False) as file:
            meta = json.loads(str(file["meta"]))
        record = meta["restart"]
        return {
            "step": int(meta["step"]),
            "time": float(meta["time"]),
            "step_end": float(record["step_end"]),
            "completed": int(record["completed"]),
        }
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile):
        return None


def _why_not(model, index: int, name: str, value, start: dict | None) -> str | None:
    """Why the step key `name` cannot act in the step of place `index`, or None."""
    step = model.steps[index]
    if start is not None and index <= start["step"]:
        end = start["step_end"]
        if index < start["step"] or end - start["time"] <= 1e-12 * max(1.0, abs(end)):
            return f"the run starts at time {start['time']:g}, at or after the end of the step"
        if name == "first_step" and start["completed"] > 0:
            return f"the run starts inside the step, at time {start['time']:g}, and goes on with that State's time step"
    stepper = step.control.child("time_stepper")
    if STEP_KEYS[name] == "time_stepper" and stepper is None:
        return "the step has no time stepper"
    if name == "dtmax":
        current = stepper.child("dtmax")
        if current is not None and "lc" in current.attrs:
            return "dtmax has a load curve (must points) in the input, which it would drop"
    if name == "dtmin":
        if bool(stepper.get("dtforce", 0)):
            return "dtforce takes dtmax for every time step"
        return _above_dtmax(model, step, value)
    if name == "first_step":
        dtmin = float(stepper.get("dtmin", 0.0)) if stepper is not None else 0.0
        if value < dtmin:
            return f"it is below the step's dtmin {dtmin:g}"
        length = step_length(step)
        count = round(length / value)
        if count < 1 or abs(count * value - length) > 1e-9 * length:
            return f"the length of the step, {length:g}, is not a whole number of them"
        size = first_size(model, index, value, _after(start))
        if not _same_size(size, value):
            return f"the time stepper starts the step with {size:g} ({_what_sets(stepper)})"
    return None


def _bounds(stepper) -> tuple[float, float]:
    """dtmin and dtmax of a time stepper, or zeros without one."""
    return (float(stepper.get("dtmin", 0.0)), float(stepper.get("dtmax", 0.1))) if stepper is not None else (0.0, 0.0)


def _above_dtmax(model, step, dtmin: float) -> str | None:
    """Why this dtmin limits no size of the step, or None: TimeStepController
    holds a size at dtmin first and at dtmax after. A dtmax of 0 is no limit."""
    stepper = step.control.child("time_stepper")
    dtmax = stepper.child("dtmax")
    limit, name = float(stepper.get("dtmax", 0.1)), "dtmax"
    if dtmax is not None and "lc" in dtmax.attrs:
        curve = model.load_controller(int(dtmax.attrs["lc"]))
        ends = curve.value(sum(step_length(each) for each in model.steps))
        limits = [*(float(v) for v in curve.points[:, 1]), float(ends)]
        limit, name = (max(limits) if min(limits) > 0 else 0.0), "dtmax, a load curve of at most"
    return f"it is above the step's {name} {limit:g}, which limits every time step" if 0 < limit < dtmin else None


def _after(start: dict | None):
    """The `after` of first_step.py for a start (`start_of`)."""
    return None if start is None else (start["step"], start["step_end"])


def _same_size(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 * abs(b)


def _what_sets(stepper) -> str:
    """What of a time stepper can set the first size, for a message."""
    dtmax = stepper.child("dtmax")
    curve = dtmax is not None and "lc" in dtmax.attrs
    limit = "the load curve of its dtmax, or a must point of it" if curve else f"dtmax {stepper.get('dtmax', 0.1):g}"
    return limit + (", taken as it is by dtforce" if stepper.get("dtforce", 0) else "")


def _set_step_key(step, name: str, value) -> str:
    """Set one step key in the step's Control; the line that says so."""
    where = f"step {step.id}" + (f" ({step.name})" if step.name else "")
    control = step.control
    if name == "first_step":
        length = step_length(step)
        count = round(length / value)
        control.set("time_steps", count)
        control.set("step_size", float(value))
        return f"{where}: first_step = {value!r} ({count} time steps of it, length {length:g})"
    record = control.child(STEP_KEYS[name])
    if record is None:
        record = control.set(STEP_KEYS[name], None)
    record.set(name, value if name == "max_retries" else float(value))
    return f"{where}: {name} = {value!r}"


def apply(model, run_file: RunFile | None = None, flags: dict | None = None, start=None) -> list:
    """Set what a run file and the command line say of the steps, in every
    step of `model` (in place), in this order: [control] (`apply_control`,
    `last_step` first), [step.N], then `flags`. The one way to it: `run`,
    the gradient sweep and any command over `run` call this. Without
    [step.N] and flags it is `apply_control` alone.

    Args:
        model: The input as read.
        run_file: The run file, or None (an input given by itself).
        flags: Values of STEP_FLAGS given over every step the run solves;
            None values are left out.
        start: The state file the run continues from, if any: a step it has
            passed is not one the run solves.

    Returns what was changed, one line per change, for the run to print.

    Raises RunFileError for a [step.N] that would not act (`_why_not`, or no
    step of that id), and for a flag that acts in no step. A step in which a
    flag cannot act is passed, with a line. A `--dtmax` below a table's
    `first_step` comes over it, which is said with the size taken. So is a
    dtmin that a dtmax given here has left without effect.
    """
    said, asked = [], {}
    steppers = [step.control.child("time_stepper") for step in model.steps]
    bounds_read = [_bounds(stepper) for stepper in steppers]
    place = start_of(start) if start is not None else None
    if run_file is not None:
        said += [f"Run file [control]: {line}" for line in apply_control(model, run_file.control)]
        ids = [step.id for step in model.steps]
        index = {n: i for i, n in enumerate(ids)}
        for n, table in run_file.steps.items():
            if n not in index:
                raise RunFileError(f"[step.{n}]: the run has no step of id {n}; it has {sorted(index)}")
            if ids.count(n) > 1:
                raise RunFileError(
                    f"[step.{n}]: {ids.count(n)} steps of the input have the id {n} (a step without one has its "
                    f"place); the ids in order are {ids}. Give each step an id of its own"
                )
            # dtmin is held against the dtmax of the same table, first_step against both.
            for name in sorted(table, key=lambda key: {"dtmin": 1, "first_step": 2}.get(key, 0)):
                why = _why_not(model, index[n], name, table[name], place)
                if why is not None:
                    raise RunFileError(f"[step.{n}] {name} = {table[name]!r} would not act: {why}")
                said.append(f"Run file [step.{n}]: {_set_step_key(model.steps[index[n]], name, table[name])}")
                if name == "first_step":
                    asked[index[n]] = table[name]
    for name, value in (flags or {}).items():
        if value is None:
            continue
        flag = "--" + name.replace("_", "-")
        if name not in STEP_FLAGS:
            raise RunFileError(f"{flag}: not a step key of the command line; they are {list(STEP_FLAGS)}")
        check_step_value(name, value, "command line: ")
        passed = []
        for i, step in enumerate(model.steps):
            why = _why_not(model, i, name, value, place)
            if why is None:
                said.append(f"Command line: {_set_step_key(step, name, value)}")
                if name == "first_step":
                    asked.pop(i, None)
            else:
                passed.append(f"step {step.id}: {flag} not used ({why})")
        if len(passed) == len(model.steps):
            raise RunFileError(f"{flag} {value:g} acts in no step of the run: " + "; ".join(passed))
        said += [f"Command line: {line}" for line in passed]
    for i, value in asked.items():
        size = first_size(model, i, after=_after(place))
        if not _same_size(size, value):
            said.append(
                f"Command line: step {model.steps[i].id}: --dtmax takes the place of first_step = {value!r} of the "
                f"run file: the first time step is {size:g}"
            )
    for i, step in enumerate(model.steps):
        stepper = step.control.child("time_stepper")
        dtmin, _ = _bounds(stepper)
        if dtmin > 0 and _bounds(stepper) != bounds_read[i] and not stepper.get("dtforce", 0):
            why = _above_dtmax(model, step, dtmin)
            if why is not None:
                said.append(f"step {step.id}: its dtmin {dtmin:g} has no effect: {why}")
    return said


def resolve_device(name: str | None, warn=print):
    """`"auto"` (or None) is Warp's preferred device: the first GPU where
    there is one, else the CPU. A GPU this build of Warp cannot compile for
    (the PyPI wheel is built with CUDA 13, which needs compute capability
    7.5: a Pascal P100 is refused) gives the CPU, with one line through
    `warn`, in place of failing at the first kernel. Any other name is
    returned as it is."""
    if name not in (None, "auto"):
        return name
    import warp as wp

    device = wp.get_preferred_device()
    if device.is_cuda:
        try:
            device.get_cuda_compile_arch()
        except RuntimeError as err:
            warn(f'device "auto": {device.alias} cannot run with this Warp ({err}); running on the CPU')
            return "cpu"
    return str(device)


class KeptStates:
    """The States of `keep`: a callback for `run`'s `on_state` that writes
    the converged State at each of the times to a file of its own beside the
    plot file (io/state_file.py), as it converges, so that a run that fails
    later has them. A State is at a time when it is within 1e-9 of it
    (relative, above 1); the time stepper is not made to meet it.

    Args:
        times: The times to keep.
        out: The plot file of the run.
        write: `write(path, state)`, which writes one State.
        then: Another callback, called after this one, or None.
        say: Where the line of each file goes.
    """

    def __init__(self, times, out, write, then=None, say=print):
        self.times, self.out, self.write, self.then, self.say = list(times), Path(out), write, then, say
        #: The files written, by time.
        self.written = {}

    @staticmethod
    def name(stem: str, time: float) -> str:
        return f"{stem}_state_t{time:g}.npz"

    @classmethod
    def path(cls, out, time: float) -> Path:
        """The file of a time, beside the plot file `out`."""
        return Path(out).with_name(cls.name(Path(out).stem, time))

    def __call__(self, state) -> None:
        for t in self.times:
            if abs(state.time - t) <= 1e-9 * max(1.0, abs(t)):
                path = self.path(self.out, t)
                self.write(path, state)
                self.written[t] = path
                self.say(f"keep: wrote {path} at time {state.time:g}")
        if self.then is not None:
            self.then(state)

    def missing(self, reached: float | None = None) -> list:
        """What was not kept, one line per time: a time after `reached`,
        the last converged time of a run that stopped, was not reached;
        any other had no converged State."""
        lines = []
        for t in self.times:
            if t in self.written:
                continue
            if reached is not None and t > reached:
                lines.append(f"keep: time {t:g} was not reached")
            else:
                lines.append(f"keep: no converged State at time {t:g} in this run")
        return lines


def compare_plot_files(run, reference) -> list:
    """The displacement of a run's plot file against a reference plot file
    of the same input (FEBio's), at each time both hold: the largest
    difference at a node, in percent of the reference's largest
    displacement at that time. Plot files hold single precision, which
    limits the agreement to about 1e-5 percent. A reference that cannot be
    read, has no displacement or other node ids gives one line that says so."""
    import numpy as np

    from .io.xplt import read_xplt

    try:
        mine, ref = read_xplt(str(run)), read_xplt(str(reference))
        u_mine, u_ref = mine.variable("displacement"), ref.variable("displacement")
    except (OSError, KeyError, ValueError) as err:
        return [f"reference {reference}: not compared ({type(err).__name__}: {err})"]
    if not np.array_equal(np.asarray(mine.node_ids), np.asarray(ref.node_ids)):
        return [f"reference {reference}: its nodes are not the run's (ids or order differ): not compared"]
    times = np.asarray(ref.times, dtype=float)
    # Within a hundredth of the smallest time step of the reference.
    gap = np.diff(np.unique(times))
    tol = 0.01 * float(gap.min()) if gap.size else 1e-6
    lines = []
    for i, t in enumerate(mine.times):
        j = next((j for j, r in enumerate(times) if abs(r - t) <= tol), None)
        if j is None or t == 0.0:
            continue
        largest = float(np.linalg.norm(u_ref[j], axis=1).max())
        diff = float(np.linalg.norm(np.asarray(u_mine[i]) - np.asarray(u_ref[j]), axis=1).max())
        share = 100.0 * diff / largest if largest > 0 else float("nan")
        lines.append(
            f"against {Path(reference).name} at time {t:g}: largest difference of the displacement {diff:.3g}, "
            f"{share:.2g} % of the largest displacement ({largest:.4g})"
        )
    return lines or [f"reference {reference}: no time in common with the run"]
