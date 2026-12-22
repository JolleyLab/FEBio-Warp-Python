# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A run called as FEBio is called: `-i` input, `-o` log, `-p` plot.

    COMMAND -i model.feb [-o model.log] [-p model.xplt] [-silent]
                         [--restart FILE] [any option of `python -m febio_warp run`]

COMMAND is the console script of this module; its name is in `pyproject.toml`,
`[project.scripts]`, and nowhere else in the code. It is `python -m febio_warp
run` (__main__.py) with FEBio's file names, log and exit status, so it runs
the input with the same defaults (FEBio's value in every area) and has what
`run` has: the partial plot file and `.failed.npz` of a run that stops,
`--dump`, `--restart`, `--preset`, the linear presets.

FEBio counterpart
    FEBioLib/cmdoptions.cpp (the options), FEBioModel::InitLogFile and
    on_cb_solved, on_cb_stepSolved (FEBioLib/FEBioModel.cpp), FEAnalysis::Solve
    and FETimeStepController::Retry (FECore), at e4df3f8.

Same as FEBio
    By default the log and the plot file are beside the input, with its name.
    An existing log is written over, FEBio's own included. One log file holds
    the course of the run and its log data: a data record follows the line of
    the time step it belongs to (DataRecord::Write), and a record with `file=`
    writes its rows to that file, beside the input. Written as the run goes.
    The lines other tools read have FEBio's words:

        ------- converged at time : 0.1
        ------- failed to converge at time : 0.2
        Retrying time step. Retry attempt 1 of max 5
        AUTO STEPPER: retry step, dt = 0.05
        the iteration counts of each step and of the run, the timing block
        N O R M A L   T E R M I N A T I O N, or E R R O R

    The exit status is 0 on a normal termination and not 0 otherwise.

Different, and why
    The lines between them (the settings, the iterations) are those of `run`.
    Counts and times that are not measured (right hand evaluations, the parts
    of the solve) are left out, not written as zero. A restart writes files
    of its own, `<input>.restarted.log` and `.xplt`, as `run` does, where
    FEBio appends; data files are appended to, as in FEBio.

A launcher that passes `-i` alone chooses the device by the environment
variable FEBIO_WARP_DEVICE; `--device` comes over it.

Only the standard library is imported here, so that an installation without
Warp gets a message and not a traceback.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
import traceback
from pathlib import Path

DEVICE_VARIABLE = "FEBIO_WARP_DEVICE"
NORMAL = " N O R M A L   T E R M I N A T I O N"
ERROR = " E R R O R   T E R M I N A T I O N"


def _clock(seconds: float) -> str:
    """FEBio's `0:00:12 (12.3 sec)` (Timer::time_str, on_cb_solved)."""
    whole = int(seconds + 0.5)
    return f"{whole // 3600}:{whole % 3600 // 60:02d}:{whole % 60:02d} ({seconds:.6g} sec)"


class FebioLog:
    """The log file of a run, in FEBio's words.

    Called with a line, it writes the line; the lines of a time step that
    converged or failed are events (results.py, TimeStepConverged and
    TimeStepFailed) and are written as FEBio writes them. `run` puts it around
    the run path, for the log data and the times.
    """

    def __init__(self, input_path, plot_path, log_path, echo=True, append_data=False):
        self.input_path, self.plot_path, self.log_path = Path(input_path), Path(plot_path), Path(log_path)
        self.echo = echo
        self.append_data = append_data
        self.start = time.perf_counter()
        self.input_seconds = None  # until the run starts
        self.solve_seconds = 0.0
        self.io_seconds = 0.0
        self.file = None
        self.results = None
        self.iterations = []  # per analysis step, of its converged time steps
        self.retries_left = None

    # writing

    def open(self):
        """Start the file: from here on an earlier log is gone, so that its
        last lines are not read as those of this run."""
        from . import __version__
        from .output.logdata import RUN_LOG_HEAD

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.log_path.open("w")
        self.write(f"FEBio-Warp {__version__}{RUN_LOG_HEAD}\n")
        self.write(f"\tInput file : {self.input_path}")
        self.write(f"\tPlot file  : {self.plot_path}")
        self.write(f"\tLog file   : {self.log_path}\n")

    def write(self, text: str = "", echo: bool | None = None):
        self.file.write(text + "\n")
        self.file.flush()
        if self.echo if echo is None else echo:
            print(text, flush=True)

    def __call__(self, *parts):
        from .results import TimeStepConverged, TimeStepFailed

        self._catch_up()
        event = parts[0] if len(parts) == 1 else None
        if isinstance(event, TimeStepConverged):
            self.retries_left = None
            self.iterations[-1] += event.iterations
            self.write(f"\n------- converged at time : {event.time:.6g}\n")
        elif isinstance(event, TimeStepFailed):
            self.retries_left = event.max_retries - event.retry
            self._failed(event.time, event.reason)
            self.write(f"Retrying time step. Retry attempt {event.retry} of max {event.max_retries}\n")
            self.write(f"\nAUTO STEPPER: retry step, dt = {event.dt:.6g}\n")
        else:
            self.write(" ".join(str(p) for p in parts))

    def _failed(self, at: float, reason):
        self.write(f"\n reason: {' '.join(str(reason).split())}")
        self.write(f"\n------- failed to converge at time : {at:.6g}\n")

    # the run

    def run(self, run, system, *, results, on_state=None, **arguments):
        """`run(system, ...)` of analysis/steps.py, with the log data written
        as the states converge."""
        from .output.logdata import log_file_targets, log_records

        self.input_seconds = time.perf_counter() - self.start
        self.model, self.results = system.model, results
        self.records = [r for r in log_records(self.model) if not r.problem]
        # Beside the input, as FEBioOutputSection::ParseLogfile places them.
        targets = log_file_targets(self.model, self.input_path.with_suffix(".log"))
        self.data_files = {r.number: targets[r.number] for r in self.records if r.file}
        for target in self.data_files.values():
            target.parent.mkdir(parents=True, exist_ok=True)
            if not self.append_data:
                target.write_text("")
        self.logged = self.steps_done = 0

        def converged(state):
            begin = time.perf_counter()
            self._catch_up()
            if on_state is not None:
                on_state(state)
            self.io_seconds += time.perf_counter() - begin

        begin = time.perf_counter()
        try:
            return run(system, results=results, on_state=converged, **arguments)
        finally:
            self.solve_seconds = time.perf_counter() - begin
            self._catch_up()

    def _catch_up(self):
        """Write what the run has added to its Results since the last line:
        log data, and the counts of an analysis step that is over."""
        if self.results is None:
            return
        from .output.logdata import record_entry

        records = self.logged < len(self.results.logged) and bool(self.records)
        while self.logged < len(self.results.logged):
            state = self.results.logged[self.logged]
            self.logged += 1
            for record in self.records:
                heading, rows = record_entry(self.model, record, state)
                # To the file only, as FEBioModel::WriteData.
                self.write(heading.removesuffix("\n"), echo=False)
                if record.file:
                    with self.data_files[record.number].open("a") as file:
                        file.write(rows)
        if records:
            self.write(echo=False)  # a reader takes the rows up to the empty line
        while self.steps_done < len(self.results.counts) - 1:
            self._step_counts()
        while len(self.iterations) < len(self.results.counts):
            self.iterations.append(0)

    def _step_counts(self):
        k = self.steps_done
        self.steps_done += 1
        steps, iterations = self.results.counts[k].time_steps, self.iterations[k]
        self.write("\n\n N O N L I N E A R   I T E R A T I O N   I N F O R M A T I O N\n")
        self.write(f"\tNumber of time steps completed .................... : {steps}\n")
        self.write(f"\tTotal number of equilibrium iterations ............ : {iterations}\n")
        self.write(f"\tAverage number of equilibrium iterations .......... : {iterations / max(steps, 1):.6g}\n")

    # the end

    def stopped(self, error: BaseException):
        """What stopped the run, before `close`: a time step that did not
        converge, or anything else."""
        from .assembly.system import SolveError

        at = getattr(error, "failed_time", None)
        if at is None or not isinstance(error, SolveError):
            self.write(f"\n {type(error).__name__}: {error}")
            return
        self._failed(at, error)
        if self.retries_left == 0:
            self.write("Max. nr of retries reached.\n")

    def close(self, normal: bool):
        """The counts, the times, and how the run ended."""
        total = time.perf_counter() - self.start
        if self.results is not None:
            while self.steps_done < len(self.results.counts):
                self._step_counts()
            if len(self.results.counts) > 1:
                self.write("\n\n N O N L I N E A R   I T E R A T I O N   S U M M A R Y\n")
                steps = sum(c.time_steps for c in self.results.counts)
                self.write(f"\tNumber of time steps completed .................... : {steps}\n")
                self.write(f"\tTotal number of equilibrium iterations ............ : {sum(self.iterations)}\n")
        started = self.input_seconds is not None
        read = self.input_seconds if started else total
        # What follows the solve is the plot file.
        io = self.io_seconds + (total - read - self.solve_seconds)
        self.write("\n T I M I N G   I N F O R M A T I O N\n")
        self.write(f"\tInput time ...................... : {_clock(read)}\n")
        self.write(f"\tSolve time ...................... : {_clock(self.solve_seconds)}\n")
        self.write(f"\t   IO-time (plot, dmp, data) .... : {_clock(io)}\n")
        self.write(f"\tTotal elapsed time .............. : {_clock(total)}\n")
        self.write("\n" + (NORMAL if normal else ERROR) + "\n")
        self.file.close()


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run a FEBio input file with FEBio-Warp, called as FEBio is called. "
        "Every other option of `python -m febio_warp run` is accepted too (see its --help).",
        epilog=f"The device of a run without --device: the environment variable {DEVICE_VARIABLE}, "
        "else Warp's current device.",
        allow_abbrev=False,
    )
    p.add_argument("-i", dest="input", metavar="FILE", required=True, help="the FEBio input file (.feb)")
    p.add_argument("-o", dest="log", metavar="FILE", help="log file (default: the input's name with .log)")
    p.add_argument("-p", dest="plot", metavar="FILE", help="plot file (default: the input's name with .xplt)")
    p.add_argument("-silent", "--silent", action="store_true", help="write the log to its file only")
    p.add_argument(
        "--restart",
        metavar="FILE",
        help="continue from the State in FILE; the log and plot files are then <input>.restarted.log and .xplt",
    )
    return p


def main(argv=None) -> int:
    p = parser()
    args, others = p.parse_known_args(argv)
    source = Path(args.input)
    if any(a.startswith("--out") for a in others):
        p.error("the plot file is given with -p, and the log with -o")
    if source.suffix.lower() == ".toml":
        p.error("-i takes a FEBio input; a run file runs with `python -m febio_warp run`")
    if not source.is_file():
        print(f"{p.prog}: no input file {source}", file=sys.stderr)
        return 1
    if importlib.util.find_spec("warp") is None:
        print(
            f"{p.prog}: running a model needs Warp, which is not installed here. Install the package with its "
            '"warp" extra (a run on the CPU) or its "gpu" extra. Without them it reads and writes models and '
            "results only.",
            file=sys.stderr,
        )
        return 1
    if args.silent:
        import warp as wp

        # Before the first kernel module is imported, which starts Warp.
        wp.config.log_level = max(wp.config.log_level, wp.LOG_WARNING)
    from .__main__ import main as run_command
    from .assembly.system import SolveError

    stem = source.with_suffix("")
    if args.restart:
        stem = stem.with_name(stem.name + ".restarted")
    log_path = Path(args.log or f"{stem}.log")
    plot_path = Path(args.plot or f"{stem}.xplt")
    log = FebioLog(source, plot_path, log_path, echo=not args.silent, append_data=bool(args.restart))
    command = ["run", str(source)]
    if os.environ.get(DEVICE_VARIABLE):
        command += ["--device", os.environ[DEVICE_VARIABLE]]
    if args.restart:
        command += ["--restart", args.restart]
    try:
        code = run_command([*command, *others, "-o", str(plot_path)], log=log)
    except (Exception, KeyboardInterrupt) as error:
        # Whatever stopped it, the log has to say how the run ended.
        if log.file is None:
            raise
        log.stopped(error)
        if not isinstance(error, (SolveError, KeyboardInterrupt)):
            traceback.print_exc()
        code = 1
    log.close(normal=code == 0)
    return code


if __name__ == "__main__":
    sys.exit(main())
