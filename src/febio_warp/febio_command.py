# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A run called as FEBio is called: `-i` input, `-o` log, `-p` plot.

    COMMAND [-i] model.feb [-o model.log] [-p model.xplt] [-silent]
            [any option of `python -m febio_warp run`: --device, --restart, ...]

COMMAND is the console script of this module; its name is in `pyproject.toml`,
`[project.scripts]`. It is `python -m febio_warp run` (__main__.py) with
FEBio's file names, log and exit status, so it runs the input with the same
defaults (FEBio's value in every area) and has what `run` has: the partial
plot file and `.failed.npz` of a run that stops, `--dump`, `--restart`,
`--preset`, the linear presets.

FEBio counterpart
    FEBioApp::ParseCmdLine and RunModel (FEBio/FEBioApp.cpp; the options),
    FEBioModel::Input (the names an input gives its log and plot file),
    InitLogFile, on_cb_solved and on_cb_stepSolved (FEBioLib/FEBioModel.cpp),
    FEAnalysis::Solve and FETimeStepController::Retry (FECore), at a2a2bdac.

Same as FEBio
    By default the log and the plot file are beside the input, with its name;
    `file=` of <logfile> and <plotfile> comes over that and over -o and -p. An
    existing log is written over. One log file holds the course of the run and
    its log data: a data record follows the line of the time step it belongs
    to (DataRecord::Write), and a record with `file=` writes its rows to that
    file, a relative name being taken from the folder of the input. Written as the run goes. The lines other tools
    read have FEBio's words:

        ------- converged at time : 0.1
        ------- failed to converge at time : 0.2
        Retrying time step. Retry attempt 1 of max 5
        AUTO STEPPER: retry step, dt = 0.05
        the iteration counts of each step and of the run, the elapsed time,
        the timing block
        N O R M A L   T E R M I N A T I O N, or E R R O R

    The exit status is 0 on a normal termination and 1 otherwise.

Different, and why
    docs/design/deviations.md, rows 8v to 8z.

When the log is started
    When every check has passed and the first analysis step begins (`FebioLog`,
    `_catch_up`). Until then the lines wait, and no file of an earlier run
    changes. A run refused before that writes its log only where none is.

A launcher that passes `-i` alone chooses the device by the environment
variable FEBIO_WARP_DEVICE; `--device` comes over it.

Only the standard library is imported here, so that an installation without
Warp gets a message and not a traceback.
"""

from __future__ import annotations

import contextlib
import errno
import importlib.util
import os
import re
import signal
import sys
import threading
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


class NotRun(Exception):
    """The command cannot run as it was called; the message says why."""


#: Written to a temporary file beside them and renamed (io/atomic.py).
RENAMED = ("the plot file", "the State of a run that fails", "the State of --dump")


def names_a_folder(name) -> bool:
    """Whether the name ends in a slash (or `/.`), which `Path` drops."""
    return re.search(r"/(\./?)*$", str(name)) is not None


def unwritable(path: Path, renamed: bool = False) -> str:
    """Why the file cannot be written, or "". Like FEBio's fopen, no folder is
    made and a link is followed. renamed: its writer needs the folder as well,
    and puts the file in the place of a link."""
    links = 0
    while not renamed and os.path.islink(path):
        path, links = path.parent / os.readlink(path), links + 1
        if links > 40:
            return "a link that leads to itself"
    if os.path.isdir(path):
        return "it is a folder"
    if os.path.exists(path):
        if not os.access(path, os.W_OK):
            return "no permission to write to it"
        if not (renamed and os.path.isfile(path)):  # a device or a pipe is written itself
            return ""
    folder = path.absolute().parent
    if not os.path.isdir(folder):
        return f"there is no folder {folder}"
    return "" if os.access(folder, os.W_OK) else f"no permission to write in {folder}"


def check_files(written: dict, read: dict):
    """Refuse a run that would write over a file it reads, or two of its files
    into one, or that cannot write one. written, read: {what the file is: its
    path}. Nothing is open yet.

    FEBio does not check: `file=` with the name of the input empties the input
    (docs/design/deviations.md, row 8y). /dev/null may be named more than once."""

    def same(a, b):
        if a.resolve() == b.resolve():
            return True
        return os.path.exists(a) and os.path.exists(b) and a.samefile(b)  # a hard link

    earlier = {what: Path(path) for what, path in read.items()}
    for what, path in ((what, Path(path)) for what, path in written.items()):
        for other, there in earlier.items():
            if same(path, there) and not same(path, Path(os.devnull)):
                raise NotRun(f"{what} would be written over {other}: {path}. Give it another name")
        earlier[what] = path
        reason = unwritable(path, what in RENAMED)
        if reason:
            raise NotRun(f"{what} cannot be written: {path} ({reason})")


class FebioLog:
    """The log file of a run, in FEBio's words.

    Called with a line, it writes the line; the lines of a time step that
    converged or failed are events (results.py, TimeStepConverged and
    TimeStepFailed) and are written as FEBio writes them. `run` puts it around
    the run path, for the log data and the times. log_path and plot_path are
    the names given on the command line, or None; restart, dump, vtkhdf and
    axial_force are those options of `run`.
    """

    def __init__(
        self,
        input_path,
        plot_path=None,
        log_path=None,
        echo=True,
        restart=None,
        dump=None,
        vtkhdf=None,
        axial_force=False,
    ):
        self.input_path = Path(input_path)
        self.given = {"logfile": log_path, "plotfile": plot_path}
        self.echo = echo
        self.restart, self.dump, self.vtkhdf, self.axial_force = restart, dump, vtkhdf, axial_force
        self.restart_time = None
        self.start = time.perf_counter()
        self.input_seconds = None  # until the run starts
        self.solve_seconds = 0.0
        self.io_seconds = 0.0
        self.file = None
        self.waiting = []  # the lines before the file is there
        self.results = None
        self.iterations = []  # per analysis step, of its converged time steps
        self.retries_left = None
        self.log_path, self.plot_path = (self._path(tag) for tag in self.given)

    # the files

    def _path(self, tag, named=None) -> Path:
        """The log or plot file: the name in the input, else the one given,
        else the input's. A restart keeps the files of the run before: the
        name given comes first there, and the others get `.restarted`."""
        given = self.given[tag]
        name = given if given and (self.restart or not named) else named
        if name and names_a_folder(name):
            what = {"logfile": "log", "plotfile": "plot file"}[tag]
            raise NotRun(f"the {what} cannot be written: {name} (the name of a folder)")
        if given and (self.restart or not named):
            return Path(given)
        if named:
            # A name without a folder is beside the input
            # (FEBioOutputSection::ParseLogfile, FSPath::isPath).
            path = Path(named) if re.search(r"[/\\]", named) else self.input_path.parent / named
        else:
            path = self.input_path.with_suffix({"logfile": ".log", "plotfile": ".xplt"}[tag])
        return path.with_name(f"{path.stem}.restarted{path.suffix}") if self.restart else path

    def name_files(self, model) -> Path:
        """Settle the names and check them, once the input is read and before
        anything is opened; returns the plot file."""
        from .output.logdata import log_records

        for tag in self.given:
            named = [s.attrs["file"] for s in model.output.all(tag) if s.attrs.get("file")]
            if not named:
                continue
            path = self._path(tag, named[-1])
            setattr(self, tag.replace("file", "_path"), path)
            what = {"logfile": "Log", "plotfile": "Plot"}[tag]
            said = f'{what} file: {path}. The input names it: <{tag} file="{named[-1]}">'
            if self.given[tag] and self.restart:
                said = f'{what} file: {path}, as given, and not the <{tag} file="{named[-1]}"> of the input (a restart)'
            elif self.given[tag]:
                said += f", which comes over the {self.given[tag]} given, as in FEBio"
            self.write(said)
        # The file named and no other: a relative name from the folder of the
        # input (FEBioOutputSection::ParseLogfile), an absolute one as it is
        # (row 8z). FEBio writes the rows of a file it cannot open to the log.
        self.data_files, data = {}, {}
        for record in log_records(model):
            if record.problem or record.file is None:
                continue
            path = self.input_path.parent / record.file
            reason = "the name of a folder" if names_a_folder(record.file) else unwritable(path)
            if reason:
                self.write(
                    f"FAILED CREATING DATA FILE {path} ({reason}): "
                    f"the rows of data record {record.number} go to this log, as in FEBio"
                )
                continue
            self.data_files[record.number] = path
            data[f'data record {record.number} (file="{record.file}")'] = path
        written = {
            "the log": self.log_path,
            "the plot file": self.plot_path,
        }
        if os.path.isfile(self.plot_path) or not os.path.exists(self.plot_path):  # no name beside a device
            written["the State of a run that fails"] = self.plot_path.with_suffix(".failed.npz")
        if self.dump is not None:
            written["the State of --dump"] = self.plot_path.with_suffix(".dump.npz")
        if self.vtkhdf:
            written["the VTKHDF file"] = self.vtkhdf
        if self.axial_force:
            from .output.truss_force import axial_force_path

            for block in model.mesh.blocks:
                if block.febio_type == "line2":
                    what = f"the axial force of {block.name!r}"
                    written[what] = axial_force_path(self.plot_path.with_suffix(""), block.name)
        written |= data
        # A file the input includes is not read, and such an input is refused.
        read = {"the input": self.input_path}
        if self.restart:
            from .run_files import plot_file_before

            read["the State of --restart"] = self.restart
            earlier = plot_file_before(self.restart)
            if earlier is not None and earlier.is_file():
                read["the plot file of the run before"] = earlier
        check_files(written, read)
        return self.plot_path

    def open(self):
        """Start the file: from here on an earlier log is gone, so that its
        last lines are not read as those of this run. A restart appends to a
        log that is there, under a box, as FEBioRestart::Init does."""
        from . import __version__

        self.file = self.log_path.open("a" if self.restart else "w", encoding="utf-8")
        if self.restart and self.file.tell():
            line = " " + "*" * 73 + "\n"
            self.file.write(f"\n{line} * {' - R E S T':>33}{' A R T -':<36} *\n")
            if self.restart_time is not None:
                self.file.write(f" * {f'Restarting from time {self.restart_time:g}.':<69} *\n")
            self.file.write(f"{line}\n")
        self.file.write(f"FEBio-Warp {__version__}: log of the run.\n\n")
        self.file.write(f"\tInput file : {self.input_path}\n")
        self.file.write(f"\tPlot file  : {self.plot_path}\n")
        self.file.write(f"\tLog file   : {self.log_path}\n\n")
        self.file.writelines(self.waiting)
        self.file.flush()

    # writing

    def write(self, text: str = "", echo: bool | None = None):
        if self.file is None:
            self.waiting.append(text + "\n")
        else:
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
        from .coverage import NOT_WRITTEN
        from .output.logdata import log_records

        self.input_seconds = time.perf_counter() - self.start
        self.model, self.results = system.model, results
        self.records = [r for r in log_records(self.model) if not r.problem]
        for record in self.records:
            path = self.data_files.get(record.number)
            record.file = None if path is None else str(path)
        for entry in system.report.entries:
            if entry.status == NOT_WRITTEN:
                note = f" ({entry.note})" if entry.note else ""
                self.write(f"NOT WRITTEN, this package does not make it: {entry.category} {entry.febio_name}{note}")
        if arguments.get("start") is not None:
            self.restart_time = arguments["start"].time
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
            if self.file is not None:
                self._catch_up()

    def _catch_up(self):
        """Write what the run has added to its Results since the last line:
        log data, and the counts of an analysis step that is over."""
        if self.results is None or not self.results.counts:
            return
        if self.file is None:
            # The run is in its first analysis step: every check has passed.
            self.open()
            for target in self.data_files.values():
                if not self.restart:
                    target.write_text("", encoding="utf-8")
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
                    with self.data_files[record.number].open("a", encoding="utf-8") as file:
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
        at = getattr(error, "failed_time", None)
        if at is None or not solve_failed(error):
            self.write(f"\n {type(error).__name__}: {error}")
            return
        from .solvers.nonlinear.newton import STATS

        self._failed(at, error)
        # FEAnalysis::Solve adds the iterations of an attempt before it looks
        # at its outcome; a retry takes them back, and here there is none.
        self.iterations[-1] += STATS["attempt_iterations"]
        if self.retries_left == 0:
            self.write("Max. nr of retries reached.\n")

    def close(self, normal: bool):
        """The counts, the times, and how the run ended."""
        if self.file is None:
            if self.log_path.is_file():
                print(f"The run did not start. {self.log_path} is of an earlier run and is kept.", file=sys.stderr)
                return
            try:
                self.open()
            except OSError as error:
                print(f"The run did not start, and its log cannot be written: {error}", file=sys.stderr)
                return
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
        self.write(f"\n Elapsed time : {_clock(self.solve_seconds).split(' ')[0]}\n")  # FEModel's solve timer
        self.write("\n T I M I N G   I N F O R M A T I O N\n")
        self.write(f"\tInput time ...................... : {_clock(read)}\n")
        self.write(f"\tSolve time ...................... : {_clock(self.solve_seconds)}\n")
        self.write(f"\t   IO-time (plot, dmp, data) .... : {_clock(io)}\n")
        self.write(f"\tTotal elapsed time .............. : {_clock(total)}\n")
        self.write("\n" + (NORMAL if normal else ERROR) + "\n")
        self.file.close()


def solve_failed(error) -> bool:
    """Whether the error is a time step that did not converge. Nothing is
    imported to find out: the import of Warp may be what failed."""
    system = sys.modules.get("febio_warp.assembly.system")
    return isinstance(error, getattr(system, "SolveError", ()))


class _Screen:
    """A standard stream whose reader may go away (`| head`): what is printed
    after that is dropped, and the run goes on. A character the stream's
    encoding lacks (a file or a pipe on Windows) is printed as its escape."""

    def __init__(self, stream):
        self.stream = stream

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def _try(self, action, *arguments):
        try:
            return action(*arguments)
        except OSError as error:
            # Windows says EINVAL of a pipe whose reader has gone.
            gone = isinstance(error, BrokenPipeError) or (os.name == "nt" and error.errno == errno.EINVAL)
            if not gone:
                raise
            # Also for what is still in the buffer, which the interpreter
            # writes at its exit (exit status 120).
            null = os.open(os.devnull, os.O_WRONLY)
            os.dup2(null, self.stream.fileno())
            os.close(null)

    def write(self, text):
        try:
            self._try(self.stream.write, text)
        except UnicodeEncodeError:
            encoding = self.stream.encoding  # the error names some only as "charmap"
            self._try(self.stream.write, text.encode(encoding, "backslashreplace").decode(encoding))
        return len(text)

    def flush(self):
        self._try(self.stream.flush)


@contextlib.contextmanager
def screens():
    """Standard output and standard error as `_Screen`s while a command
    runs, flushed at its end. For every command that prints the lines of a
    run: the line on a linear preset has an arrow, which a file or a pipe on
    Windows lacks."""
    out, err = _Screen(sys.stdout), _Screen(sys.stderr)
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            yield
        finally:
            out.flush()
            err.flush()


HELP = """usage: {name} [-i] FILE [-o LOG] [-p PLOT] [-silent] [options of `python -m febio_warp run`]

Run a FEBio input file with FEBio-Warp, called as FEBio is called.

  -i FILE       the FEBio input file; without an extension, .feb is added
  -o FILE       log file (default: the input's name with .log)
  -p FILE       plot file (default: the input's name with .xplt)
  -silent       write the log to its file only
  -config FILE, -noconfig, -nosplash, -no_title
                accepted as FEBio has them; without effect here
  --restart FILE
                continue from the State in FILE; the log and the plot file
                are then <name>.restarted.log and .xplt
  --help        this text; the other options: python -m febio_warp run --help

The exit status is 0 only for a run that ended normally. A run that is refused
or stopped before its first analysis step leaves an earlier log as it is, with
the ending of that earlier run: read the exit status, not only the log.
The plot file follows plot_stride; a --vtkhdf file has every state.

Without --device, the environment variable {variable} chooses the device,
else it is Warp's current device."""

#: FEBio's options that take a value, and those that do not.
WITH_VALUE = ("-i", "-o", "-p", "-config", "-cnf")
FLAGS = ("-silent", "-nosplash", "-no_title", "-noconfig")
#: What to use for some that are not taken.
INSTEAD = {"-r": "--restart FILE, with this package's own file", "-dump": "--dump [STRIDE]"}


def arguments(argv) -> tuple:
    """(FEBio's options, the rest) of a command line; the rest is for `run`.
    An option of FEBio's that is not taken is refused, never left out."""
    febio, others = {}, []
    tokens = iter(argv)
    for token in tokens:
        if token in WITH_VALUE:
            febio[token] = next(tokens, None)
            if not febio[token]:
                raise NotRun(f"{token} needs a file name")
        elif token in FLAGS:
            febio[token] = True
        elif token.startswith("-") and not token.startswith("--") and token != "-h":
            instead = INSTEAD.get(re.split("[=_]", token)[0])
            raise NotRun(f"the option {token} is not taken here" + (f"; use {instead}" if instead else ""))
        else:
            others.append(token)
    return febio, others


def with_extension(name: str) -> str:
    return name if Path(name).suffix else name + ".feb"


def main(argv=None) -> int:
    name = Path(sys.argv[0]).name
    argv = sys.argv[1:] if argv is None else list(argv)

    def terminated(signum, frame):
        raise KeyboardInterrupt(f"signal {signal.Signals(signum).name}")

    # `run` has the same handler, for the time it solves only.
    on_main = threading.current_thread() is threading.main_thread()
    previous = signal.signal(signal.SIGTERM, terminated) if on_main else None
    with screens():
        try:
            if "-h" in argv or "--help" in argv:
                print(HELP.format(name=name, variable=DEVICE_VARIABLE))
                return 0
            return command(argv)
        except NotRun as error:
            print(f"{name}: {error}", file=sys.stderr)
            return 1
        except KeyboardInterrupt as error:
            print(f"{name}: stopped before the run ({str(error) or 'interrupt'})", file=sys.stderr)
            return 1
        finally:
            if on_main:
                signal.signal(signal.SIGTERM, previous)


def command(argv) -> int:
    """Run an input as FEBio's command line does: `-i` and the options that are
    not FEBio's go to `python -m febio_warp run`; `-o`, `-p` and `-silent` set
    up the log and the plot file (`FebioLog`). Returns the exit status, 0 or 1;
    raises NotRun where the options or a file name do not allow a run."""
    febio, others = arguments(argv)
    if importlib.util.find_spec("warp") is None:
        raise NotRun(
            "running a model needs Warp, which is not installed here. Install the package with its "
            '"warp" extra (a run on the CPU) or its "gpu" extra. Without them it reads and writes models and '
            "results only."
        )
    from .__main__ import command_parser
    from .__main__ import main as run_command

    try:
        given = [with_extension(febio["-i"])] if "-i" in febio else []
        args = command_parser().parse_args(["run", *given, *others])
    except SystemExit:
        # argparse has said what is wrong; FEBio's exit status is 1.
        return 1
    args.input = with_extension(args.input)
    if args.output is not None:
        raise NotRun("the plot file is given with -p, and the log with -o")
    source = Path(args.input)
    if source.suffix.lower() == ".toml":
        raise NotRun("this command takes a FEBio input; a run file runs with `python -m febio_warp run`")
    if not source.is_file():
        raise NotRun(f"no input file {source}")
    if args.device is None:
        args.device = os.environ.get(DEVICE_VARIABLE) or None
    silent = "-silent" in febio
    if silent:
        import warp as wp

        # Before the first kernel module is imported, which starts Warp.
        wp.config.log_level = max(wp.config.log_level, wp.LOG_WARNING)

    options = {name: getattr(args, name) for name in ("restart", "dump", "vtkhdf", "axial_force")}
    log = FebioLog(source, febio.get("-p"), febio.get("-o"), echo=not silent, **options)
    for option in ("-config", "-cnf"):
        if option in febio:
            log.write(
                f"{option} {febio[option]}: not read. FEBio's configuration file loads plugins and sets its default "
                "linear solver; an input that needs a plugin is refused here"
            )
    return run(run_command, args, log)


def run(run_command, args, log) -> int:
    """`run_command` with its log, which says how the run ended, whatever
    ended it."""
    try:
        code = run_command(args, log=log)
    except NotRun:
        raise  # the names of the files do not go together: no log either
    except (Exception, KeyboardInterrupt) as error:
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, signal.SIG_IGN)  # the ending is written whole
        log.stopped(error)
        if not isinstance(error, KeyboardInterrupt) and not solve_failed(error):
            traceback.print_exc()
        code = 1
    if code != 0 and log.file is None and not log.echo:
        # A run that was refused says why, also with -silent.
        print("".join(log.waiting), file=sys.stderr)
    log.close(normal=code == 0)
    return min(code, 1)


if __name__ == "__main__":
    sys.exit(main())
