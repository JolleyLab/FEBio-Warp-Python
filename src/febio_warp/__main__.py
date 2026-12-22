"""Command line: inspect or run a FEBio input file, or describe the environment.

    python -m febio_warp inspect model.feb
    python -m febio_warp info [--json]
    python -m febio_warp run model.feb [-o model.xplt] [--vtkhdf model.vtkhdf]
                                       [--dump [STRIDE]] [--restart FILE]

`run` writes the plot file and, where the input has a <logfile>, its log
data: a log file beside the plot file (the same name with .log) and the data
files the records name, in that folder. A run that does not end normally (it
fails, is interrupted, receives a termination signal, or meets any other
error) writes the plot file and log data of the states so far and its last
converged State beside them, `<output stem>.failed.npz` (io/state_file.py,
`read_state`), says so in one line, and exits with the error.

With `--dump`, `run` writes the last converged State to `<output stem>.dump.npz`
after every converged time step, or every STRIDE of them, replacing it each
time (whole or not at all: a run killed outright leaves the last one written),
and with it the plot file and log data of the states so far. With `--restart
FILE` it continues from the State in FILE (a dump, a `.failed.npz`, or a file
of `write_state`) to the end of the model's steps; the plot file and log data
of that run hold the states after the State, by default in
`<input stem>.restarted.xplt` and `.log`, and the run says once where the
states before it are. The State must fit the model (io/state_file.py,
`structure`): the controls, load curves and material constants may differ,
and steps may have been added after the State's. FEBio's `-dump` and `-r`,
with this package's own file (docs/design/restart.md, section 12). A run file
has the same as the keys `dump` and `restart` (runfile.py).

A run of a run file also writes its record, `<output stem>.run.json`: the files,
the settings as written and as run, the counts, and whether a gradient may be
taken with them (run_record.py). An input given by itself has none.

With `--axial-force`, `run` also writes the axial force of each truss part
(the chord tension), which FEBio has no output for, to a data file of its own
beside the plot file, and to a cell array of the VTKHDF file if one is written
(output/truss_force.py).

The exit codes are in exit_codes.py.

`inspect` prints the coverage report: every feature of the file and whether
FEBio-Warp implements it. `run` refuses a file that is not yet runnable and
prints the same report. Both go through the run path (analysis/steps.py), so
the report covers the loads and element types the run path can build.

`info` prints what this environment runs with: the cards and their compute
capability, the driver, Warp's CUDA version, and the versions of Warp, cuDSS,
nvmath-python and CuPy (environment.py; docs/compatibility.md says what a card
needs). With `--json` it prints the same as JSON, for a run's record.
"""

import argparse
import sys
from pathlib import Path

from .exit_codes import COMPLETED, FILE_MISSING


def unused_areas(model) -> tuple:
    """The arguments of the choices that change the model only through
    records the input does not have: `contact` acts on a `contact potential`
    and an `edge-to-surface contact potential`, and on nothing else;
    `edge_contact` on an `edge-to-surface sliding contact`; `contact_pattern`
    on either edge-to-surface sliding form; `beams` acts on
    line2 parts of FEBio's beam. The run banner says such a value changes
    nothing here."""
    from .contact import edge_to_surface, edge_to_surface_sliding, in_run
    from .model.activity import records_and_steps

    types = {r.type for family in ("contact", "constraint") for r, _ in records_and_steps(model, family)}
    from .contact import edge_sliding

    acts_on = {
        "contact": {*in_run.TYPES, *edge_to_surface.TYPES},
        "edge_contact": {edge_to_surface_sliding.TYPE},
        "contact_pattern": {edge_to_surface_sliding.TYPE, edge_sliding.TYPE},
    }
    unused = [argument for argument, kinds in acts_on.items() if not types & kinds]
    beam_parts = [
        b
        for b in model.mesh.blocks
        if b.febio_type == "line2"
        and (d := model.domain_of(b.name)) is not None
        and d.kind == "BeamDomain"
        and d.params.attrs.get("type") in (None, "linear-beam")
    ]
    if not beam_parts:
        unused.append("beams")
    return tuple(unused)


def earlier_plot_file(state_file) -> Path | None:
    """The plot file beside a state file that `--dump` or a run that stopped
    wrote: `<stem>.xplt` for `<stem>.dump.npz` and `<stem>.failed.npz`, if it
    is there."""
    path = Path(state_file)
    name = path.name.removesuffix(".npz")
    for marker in (".dump", ".failed"):
        if name.endswith(marker):
            candidate = path.with_name(name.removesuffix(marker) + ".xplt")
            return candidate if candidate.is_file() else None
    return None


def write_partial(model, err, out, log_path, system=None, source=None, record=None) -> None:
    """What a run that did not end normally had: the plot file and the log
    data of its states, and its last converged State beside them as
    `<output stem>.failed.npz` (io/state_file.py), which `read_state` reads
    to continue the run; and the record of a run file's run (`record`,
    run_record.py, or None). Said in one line. The error that stopped the run
    goes on whatever happens here: a write that fails is said, not raised."""
    from .io import write_xplt
    from .io.state_file import write_state
    from .output.logdata import write_logfile

    written, failed = [], None
    results = getattr(err, "results", None)
    state = getattr(err, "state", None)
    try:
        if results is not None and results.states:
            write_xplt(model, results, out)
            if record is not None:
                record.output = out
            written.append(f"{out} with the {len(results.states)} states before it")
        if results is not None and log_path is not None:
            written += [str(path) for path in write_logfile(model, results, log_path, overwrite=True)]
        if state is not None:
            path = Path(out).with_suffix(".failed.npz")
            failed = write_state(path, state, system, source=source, failed=True)
            written.append(f"{failed} with the last converged State, at time {state.time:g}")
    except Exception as failure:
        # The error of the run is the one that goes on; this one is said.
        written.append(f"nothing more: {failure!r}")
    if record is not None:
        try:
            written.append(str(record.write(results, err, failed)))
        except Exception as failure:
            written.append(f"no record: {failure!r}")
    what = type(err).__name__
    print(f"the run stopped ({what}): wrote " + ("; ".join(written) if written else "nothing"))


def write_record(record, results, say=None) -> bool:
    """Write the record of a run that completed (run_record.py); whether it
    was written. A failure is said and not raised: the plot file and the
    log data are still to be written, or are."""
    try:
        path = record.write(results)
    except Exception as failure:
        print(f"no record: {failure!r}")
        return False
    if say is not None:
        say(f"wrote {path}")
    return True


def given_options(args) -> dict:
    """The options of `run` that were given, by name, for the run's record."""
    switches = ("overwrite_log", "axial_force", "febio")
    left_out = lambda name, value: value is None or name in ("command", "input") or (name in switches and not value)
    return {name: value for name, value in vars(args).items() if not left_out(name, value)}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="febio_warp")
    sub = parser.add_subparsers(dest="command", required=True)
    info = sub.add_parser("info", help="the cards, the driver and the library versions of this environment")
    info.add_argument("--json", action="store_true", help="print it as JSON")
    for name in ("inspect", "run"):
        p = sub.add_parser(name)
        p.add_argument("input", help="a FEBio input (.feb), or a run file (.toml: src/febio_warp/runfile.py)")
        if name == "inspect":
            p.add_argument(
                "--beams",
                choices=["febio", "invariant"],
                default=None,
                help="beam element: the report as a run with this value would build it "
                "(default: the run file's, else febio)",
            )
        if name == "run":
            p.add_argument(
                "-o",
                "--output",
                help=(
                    "plot file to write (default: input name with .xplt). Where the input has a <logfile>, "
                    "its log data is written beside the plot file: the same name with .log, and the data "
                    "files its records name with file=, all in that folder"
                ),
            )
            p.add_argument(
                "--overwrite-log",
                action="store_true",
                help=(
                    "write the log data also where a .log not written by this program is in the way "
                    "(FEBio's log of the same input); without it that log is kept and no log data is written"
                ),
            )
            p.add_argument("--vtkhdf", help="also write results as VTKHDF")
            p.add_argument(
                "--axial-force",
                action="store_true",
                help="also write the axial force of each truss part (the chord tension) to a data file "
                "beside the plot file, and as a cell array of the VTKHDF file if one is written; not a FEBio output",
            )
            p.add_argument("--device", default=None, help='a Warp device, or "auto" (the first GPU, else the CPU)')
            from .analysis.choices import LINEAR_PRESET_CHOICES

            p.add_argument(
                "--linear-preset",
                choices=LINEAR_PRESET_CHOICES,
                default=None,
                help="a named set of the linear solve, beside --preset (analysis/choices.py, LINEAR_PRESETS). "
                'fp64: "auto" (cuDSS on a GPU, SciPy on the CPU), the pairs\' contact pattern, FP64 factors. '
                'fp64-lazy: "cudss-lazy" on the "neighbours" contact pattern, FP64 factors. fp64-lazy-symmetric: '
                "the same with LDL^T, for a model with a symmetric stiffness (checked). fp32-refine1: fp64-lazy "
                "with FP32 factors and one FP64 refinement, for exploration. fp32-auto: the "
                "same refined until the forward error estimate is within 1e-6, FP64 factors after a stall. "
                "fp32-stagnation-symmetric: the same with LDL^T, refined until the row-wise backward error "
                "stops improving, a stalled solve redone on FP64 factors; exploration only, no gradients. "
                "fp32-refine0-gated: fp64-lazy with FP32 factors, no refinement, an analysis gate of 0.1 and "
                'the "keep_last" padding; fp32-refine0-gated-symmetric: the same with LDL^T; exploration only, '
                "no gradients. The old names fp32-copy-fp64-refine, fp32-copy-fp64-auto and fp32-copy-fp64-stagnation-symmetric "
                "are accepted, and a preset added by register_linear_preset. --linear-solver, "
                "--contact-pattern, --factor-dtype, --refine, --pivot, --symmetric, --analysis-gate, --pattern-pad "
                "and --stagnation-fp64-after given beside it come first. Default: the run "
                "file's, else none (the linear solve of a run without one). Every option: docs/solver_options.md",
            )
            p.add_argument(
                "--linear-solver",
                default=None,
                help='a method of solvers/linear/warp_linear.py ("auto", "direct", "cudss", "cudss-lazy", ...); '
                "default: the run file's, else the linear preset's, else auto (given, it comes over the preset)",
            )
            p.add_argument(
                "--factor-dtype",
                choices=["float64", "float32"],
                default=None,
                help="the precision of the factors of a cuDSS linear solver (default: the run file's, else "
                "float64). float32 factors a float32 copy of the scaled matrix and keeps the residual and the "
                "backward error test in float64; for exploration, not for a result to report, no gradients",
            )
            p.add_argument(
                "--refine",
                type=lambda v: v if v in ("auto", "stagnation") else int(v),
                choices=[0, 1, "auto", "stagnation"],
                default=None,
                help="steps of refinement with a float64 residual after every cuDSS back-solve, or auto with "
                "float32 factors: refined until the forward error estimate is within 1e-6, and float64 factors "
                "for the rest of the run where the refinement stalls, or stagnation with float32 factors: refined "
                "until the row-wise backward error stops improving, a stalled solve redone on float64 factors, "
                "the retries of a failed time step on float64 factors; exploration only, no gradients (default: the "
                "run file's, else 1 with "
                "float32 factors and 0 with float64)",
            )
            p.add_argument(
                "--pivot",
                default=None,
                metavar="PIVOT",
                help="cuDSS's pivoting of a cuDSS linear solver: AUTO, cuDSS's own, or another name of its "
                "PivotType without the PIVOT_ prefix, such as NONE, no pivoting (default: the run file's, else "
                "AUTO). Other than AUTO it is exploration only, with float64 or float32 factors: the backward "
                "error test is then the only guard of a solve, and gradients (several right-hand sides) are "
                "refused",
            )
            p.add_argument(
                "--symmetric",
                action=argparse.BooleanOptionalAction,
                default=None,
                help="factor with cuDSS's symmetric indefinite type (LDL^T of the lower triangle) in place of LU, "
                "for a model whose stiffness is symmetric; a cuDSS linear solver only. A tangent that is not "
                "symmetric ends the run with an error (default: the run file's, else --no-symmetric)",
            )
            p.add_argument(
                "--analysis-gate",
                type=float,
                default=None,
                metavar="GATE",
                help='the analysis gate of the linear solver "cudss-lazy", a number >= 0: the analysis is kept '
                "where the blocks outside its pattern have a norm at most GATE times that of the blocks contact "
                "added since the start, and those blocks are left out of the factored matrix. 0, the default, "
                "keeps it only where they are zero (exact). Above 0 exploration only, no gradients",
            )
            p.add_argument(
                "--pattern-pad",
                choices=["none", "keep_last"],
                default=None,
                help='how "cudss-lazy" pads the pattern of a new analysis: none, the default, its own pattern; '
                "keep_last, united with the pattern of the analysis before (zero blocks: the same matrix and "
                "gradients; exploration only beside --analysis-gate above 0)",
            )
            p.add_argument(
                "--stagnation-fp64-after",
                type=int,
                default=None,
                metavar="N",
                help="with --refine stagnation: the failed attempts of a time step after which its retries "
                "solve on float64 factors (default 2; a step's last retry always does). Exploration only",
            )
            p.add_argument(
                "--dump",
                nargs="?",
                type=int,
                const=1,
                default=None,
                metavar="STRIDE",
                help="write the last converged State to <output stem>.dump.npz after every converged time step, or "
                "every STRIDE of them, replacing it each time, and with it the plot file and log data of the states "
                "so far; --restart continues from it (FEBio's -dump, in this package's own file)",
            )
            p.add_argument(
                "--restart",
                default=None,
                metavar="FILE",
                help="continue from the State in FILE (a .dump.npz or .failed.npz, or one written by write_state) "
                "to the end; the plot file and log data then hold the states after it, by default in "
                "<input stem>.restarted.xplt (FEBio's -r, from this package's own file)",
            )
            # One option per area where this code has a form of its own
            # beside FEBio's (analysis/choices.py). That module does not
            # import Warp, so listing the choices stays cheap.
            from .analysis.choices import CHOICES

            for c in CHOICES:
                p.add_argument(
                    f"--{c.argument.replace('_', '-')}",
                    choices=list(c.values),
                    default=None,
                    help=f"{c.area}: default {c.default}; FEBio's is {c.febio}",
                )
            p.add_argument(
                "--spring-smoothing-length", type=float, default=None, help="with --springs smooth: the rounding length"
            )
            p.add_argument(
                "--truss-smoothing-strain", type=float, default=None, help="with --trusses smooth: the rounding strain"
            )
            preset = p.add_mutually_exclusive_group()
            preset.add_argument(
                "--preset",
                choices=["febio", "febio_4_13", "febio_warp"],
                default=None,
                help="a named set of the settings above. febio: FEBio's behavior in every area. febio_4_13: the "
                "same with the contact potential and the stiffness of mass damping and of the slide-line as FEBio "
                "4.13.0 had them, to follow the stored references of that version. febio_warp: the "
                "settings that suit FEBio-Warp where they are not FEBio's (the smooth contact potential, which is "
                "another contact model; the invariant beam, which is another element; the exact material tangent). "
                "A single option given beside it comes first",
            )
            preset.add_argument("--febio", action="store_true", help="the same as --preset febio")
    args = parser.parse_args(argv)

    if args.command == "info":
        from .environment import describe, report

        if args.json:
            import json

            print(json.dumps(describe(), indent=1))
        else:
            print(report())
        return 0

    from .io import read_feb, write_vtkhdf, write_xplt

    run_file, before = None, None
    if args.input.lower().endswith(".toml"):
        from .runfile import RunFileError, apply_control, load

        try:
            run_file = load(args.input)
        except RunFileError as err:
            print(err)
            return 2
        model = read_feb(str(run_file.input))
        print(f"Run file {run_file.path}: input {run_file.input}")
        if args.command == "run":
            from .run_record import step_values

            before = step_values(model)
        try:
            for line in apply_control(model, run_file.control):
                print(f"Run file [control]: {line}")
        except RunFileError as err:
            print(err)
            return 2
    else:
        model = read_feb(args.input)
    if args.command == "inspect":
        # Importing the run path imports Warp. The model and the file layers
        # above do not need it.
        from .analysis.steps import inspect_model

        beams = args.beams
        if beams is None and run_file is not None:
            from .analysis.choices import PRESETS

            beams = run_file.choices.get("beams", PRESETS[run_file.preset]["beams"] if run_file.preset else None)
        report = inspect_model(model, beams=beams or "febio")
        print(report.table())
        return 0 if report.runnable else 1
    from .analysis.choices import CHOICES, PRESETS, summary
    from .analysis.steps import build_system, run
    from .coverage import CoverageError
    from .runfile import resolve_device

    preset = "febio" if args.febio else args.preset
    if preset is None and run_file is not None:
        preset = run_file.preset
    chosen = dict(PRESETS[preset]) if preset else {}
    if run_file is not None:
        chosen.update(run_file.choices)
    for c in CHOICES:
        if getattr(args, c.argument) is not None:
            chosen[c.argument] = getattr(args, c.argument)
    if args.spring_smoothing_length is not None:
        chosen["spring_smoothing_length"] = args.spring_smoothing_length
    if args.truss_smoothing_strain is not None:
        chosen["truss_smoothing_strain"] = args.truss_smoothing_strain
    # The linear solve, by precedence: the physics preset < the linear
    # preset < a setting given by itself; within each, the command line
    # over the run file (analysis/choices.py, linear_settings).
    from .analysis.choices import DEFAULTS, LINEAR_KEYS, linear_settings

    def given(name):
        value = getattr(args, name)
        if value is None and run_file is not None:
            value = run_file.choices.get(name) if name == "contact_pattern" else getattr(run_file, name)
        return value

    try:
        settings = linear_settings(
            args.linear_preset or (run_file.linear_preset if run_file is not None else None),
            {name: given(name) for name in LINEAR_KEYS},
            (PRESETS[preset] if preset else DEFAULTS)["contact_pattern"],
        )
        settings.check(chosen.get("nonlinear", DEFAULTS["nonlinear"]))
        if any(value is not None for value in (settings.analysis_gate, settings.pattern_pad)) or (
            settings.stagnation_fp64_after is not None
        ):
            # Refused here, before the model is built, whatever the method:
            # "auto" as well, which the check below leaves to the run.
            settings.check_factors(chosen.get("nonlinear", DEFAULTS["nonlinear"]))
    except ValueError as err:
        print(err)
        return 2
    chosen["contact_pattern"] = settings.contact_pattern
    linear_solver, factor_dtype, refine = settings.linear_solver, settings.factor_dtype, settings.refine
    pivot, symmetric = settings.pivot, settings.symmetric
    from .solvers.linear.warp_linear import methods

    if linear_solver not in methods():
        print(f"linear_solver {linear_solver!r} is not one of {methods()}")
        return 2
    if linear_solver != "auto":
        from .solvers.linear.warp_linear import check_cudss_factors

        try:
            check_cudss_factors(
                linear_solver,
                factor_dtype,
                refine,
                pivot,
                symmetric,
                settings.analysis_gate,
                settings.pattern_pad,
                settings.stagnation_fp64_after,
            )
        except ValueError as err:
            print(err)
            return 2
    try:
        device = args.device or (run_file.device if run_file is not None else None)
        system = build_system(model, device=resolve_device(device) if device else None, **chosen)
        system.linear_settings = settings
        # The linear solve can run here (installed, and on a CUDA device for
        # cuDSS), said now and not at the first solve.
        from .analysis.steps import check_linear_solver

        try:
            check_linear_solver(system, linear_solver)
        except (ValueError, RuntimeError, ImportError) as err:
            print(err)
            return 2
        # Which settings were selected, said before the run, with what
        # changes the model first (Steve Maas, issue 70).
        print(summary(system.choices, preset, unused_areas(model)))
        print(f'Line search in use: "{system.line_search}" (line_search="{system.choices["line_search"]}").')
        for entry in system.report.entries:
            if entry.category == "contact" and (
                "smooth contact potential" in f"{entry.febio_name} {entry.note}"
                or entry.note.startswith('edge_contact="closest"')
            ):
                print(f"NOT FEBIO'S MODEL: contact interface {entry.where!r} ({entry.febio_name}): {entry.note}")
            if entry.category == "domain" and entry.febio_name.startswith("invariant-beam"):
                print(f"NOT FEBIO'S MODEL: {entry.where} runs the invariant-beam of this code, not FEBio's element")
    except CoverageError as err:
        print(err.report.table())
        return 1
    # Where the files go is settled before the run, so that a folder that
    # cannot be made, or a log in the way, is known now and not after it.
    # Log data is written where the input has a <logfile> with records that
    # can be written: the log file beside the plot file, and the data files
    # it names in the same folder.
    from .output.logdata import is_foreign_log, log_file_targets, log_records, write_logfile

    dump = args.dump if args.dump is not None else (run_file.dump if run_file is not None else None)
    restart = args.restart or (str(run_file.restart) if run_file is not None and run_file.restart else None)
    if dump is not None and dump < 1:
        print(f"--dump {dump}: the stride is a whole number from 1")
        return 2
    # The input the system was built from, whose sha256 a state file holds.
    source = run_file.input if run_file is not None else Path(args.input)
    if args.output:
        out = args.output
    elif run_file is not None:
        out = str(run_file.output or run_file.path.with_suffix(".xplt"))
    else:
        out = str(Path(args.input).with_suffix(".xplt"))
    earlier = None
    if restart is not None:
        earlier = earlier_plot_file(restart)
        if not args.output and not (run_file is not None and run_file.output):
            # The plot file of the run before keeps its states.
            out = str(Path(out).with_name(Path(out).stem + ".restarted.xplt"))
        if earlier is not None and Path(out).resolve() == earlier.resolve():
            print(
                f"--restart: {out} holds the states before {restart} and would be written over; "
                "give another plot file with -o"
            )
            return 2
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    log_path = Path(out).with_suffix(".log")
    write_log = any(not r.problem for r in log_records(model))
    if write_log and is_foreign_log(log_path) and not args.overwrite_log:
        print(
            f"{log_path} was not written by this program (FEBio's log?): it is kept, and no log data "
            "is written. Use -o with another folder, or --overwrite-log."
        )
        write_log = False
    if write_log:
        for target in log_file_targets(model, log_path).values():
            target.parent.mkdir(parents=True, exist_ok=True)
    # A termination signal ends the run as an interrupt does, so that what
    # the run had is written below (signal handlers are set in the main
    # thread only).
    import signal
    import threading

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signal.Signals(signum).name}")

    start = None
    if restart is not None:
        from .io.state_file import read_state

        try:
            start = read_state(restart, system)
        except (OSError, ValueError) as err:
            print(f"--restart: {err}")
            return 2
        said = (
            f"continuing from {restart} at time {start.time:g} (step {model.steps[start.step].id}): the plot file "
            f"and log data of this run hold the states after it"
        )
        print(said + (f"; the states before it are in {earlier}" if earlier is not None else ""))
    from .results import Results

    results = Results(log_states=[])
    on_state, record = None, None
    if dump is not None:
        from .io.state_file import write_state

        dump_path = Path(out).with_suffix(".dump.npz")
        steps_done = [0]

        def on_state(state):
            """--dump: the State, and the plot file and log data so far,
            after every `dump` converged time steps (not the state at time
            zero). The State is written whole or not at all (write_state)."""
            if state.time == 0.0 and state.restart.completed == 0:
                return
            steps_done[0] += 1
            if steps_done[0] % dump:
                return
            write_state(dump_path, state, system, source=source)
            if results.states:
                write_xplt(model, results, out)
                if record is not None:
                    record.output = out
            if write_log:
                write_logfile(model, results, log_path, overwrite=True)
            print(f"dump: wrote {dump_path} at time {state.time:g}")

    if run_file is not None:
        from .run_record import RunRecord

        record = RunRecord(run_file, given_options(args), before, system, settings, preset, out, restart)
        record.begin(start)

    on_main = threading.current_thread() is threading.main_thread()
    previous = signal.signal(signal.SIGTERM, interrupted) if on_main else None
    try:
        results = run(
            system,
            log=print,
            start=start,
            on_state=on_state,
            results=results,
            **settings.run_arguments(),
        )
    except BaseException as err:
        # FEBio writes each state as it converges, so a failed run leaves a
        # plot file of the states before the failure. Here they are written
        # when the run stops, whatever stopped it, with the log data and the
        # last converged State, before the error goes on.
        if record is not None:
            record.end()
        write_partial(model, err, out, log_path if write_log else None, system, source, record)
        raise
    finally:
        if on_main:
            signal.signal(signal.SIGTERM, previous)
    if record is not None:
        record.end()
        # Before the files, so that one that cannot be written leaves the record
        # of a completed run; again with the plot file.
        write_record(record, results)
    write_xplt(model, results, out)
    print(f"wrote {out}")
    recorded = True
    if record is not None:
        record.output = out
        recorded = write_record(record, results, print)
    if write_log:
        for written in write_logfile(model, results, log_path, overwrite=True):
            print(f"wrote {written}")
    if args.axial_force:
        from .output.truss_force import write_axial_force

        for written in write_axial_force(model, results, Path(out).with_suffix("")):
            print(f"wrote {written}")
    if args.vtkhdf:
        write_vtkhdf(model, results, args.vtkhdf, axial_force=args.axial_force)
        print(f"wrote {args.vtkhdf}")
    if run_file is not None and run_file.reference is not None:
        from .runfile import compare_plot_files

        for line in compare_plot_files(out, run_file.reference):
            print(line)
    return COMPLETED if recorded else FILE_MISSING


if __name__ == "__main__":
    sys.exit(main())
