# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The FEBio-style command (febio_command.py): files, log, exit status.

Compared with FEBio 4.13.0 at e4df3f8 (MKL 2024.2 Pardiso, one thread) on two
inputs of references/small_problems. Its log of `bk_levels_mixed` has 5 and 4
time steps and 15 and 12 equilibrium iterations in the two steps, 9 and 27 in
the summary; that of `bm_retry_one_element` 6 time steps, 18 iterations and 6
failed attempts. With the load of `JUMP` that input fails: 2 time steps and 8
iterations, 3 and 3 of them and 2 of the last attempt, which stops in its
third. The records and plot files are the stored references. FEBio develop at
a2a2bdac (MKL Pardiso, one thread) has the same counts in all three.
"""

import contextlib
import importlib
import io
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import tomllib
import unittest
from unittest import mock

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.__main__ import command_parser
from febio_warp.__main__ import main as run_command
from febio_warp.assembly.system import SolveError
from febio_warp.febio_command import DEVICE_VARIABLE, ERROR, NORMAL, FebioLog, _Screen, main
from febio_warp.io import atomic, read_feb, read_xplt
from febio_warp.output.logdata import LOG_HEAD, is_foreign_log, read_data_file, read_log_records

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
CONVERGED = re.compile(r"^------- converged at time : (\S+)$", re.M)
# The load of bm_retry_one_element, past what a retry can take.
JUMP = ("<pt>0.5,1</pt>", "<pt>0.1,0.2</pt><pt>0.101,1e6</pt><pt>0.5,1e6</pt>")
FAILED = re.compile(r"^------- failed to converge at time : (\S+)$", re.M)
RETRY = re.compile(r"^Retrying time step\. Retry attempt (\d+) of max (\d+)$", re.M)


def count(log, line):
    return [int(n) for n in re.findall(rf"^\t{line} \.+ : (\d+)$", log, re.M)]


class InAFolder(unittest.TestCase):
    def setUp(self):
        self.folder = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.dict(os.environ))
        os.environ.pop(DEVICE_VARIABLE, None)
        self.enterContext(mock.patch.object(wp.config, "log_level", wp.config.log_level))  # -silent sets it

    def input(self, case, *changes):
        text = (CASES / "inputs" / f"{case}.feb").read_text()
        for old, new in changes:
            self.assertEqual(text.count(old), 1, old)
            text = text.replace(old, new)
        path = self.folder / f"{case}.feb"
        path.write_text(text)
        return path

    def call(self, *arguments):
        """(exit status, what it printed)."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = main([str(a) for a in arguments])
        return code, out.getvalue()


class OneLog(InAFolder):
    def test_two_steps_against_febio(self):
        """`-i` alone: the files beside the input, one log with the course of
        the run and the data records of FEBio's, each after its time step."""
        case = "bk_levels_mixed"
        feb = self.input(case)
        feb.with_suffix(".log").write_text("FEBio's log of an earlier run\n" + NORMAL + "\n")
        code, printed = self.call("-i", feb, "--device", DEVICE)
        self.assertEqual(code, 0)
        log = feb.with_suffix(".log").read_text()
        self.assertTrue(log.endswith(NORMAL + "\n\n") or log.endswith(NORMAL + "\n"))
        self.assertEqual((log.count(NORMAL), log.count(ERROR)), (1, 0))
        self.assertIn("------- converged at time : 0.2\n", printed)
        self.assertNotIn("Data Record", printed)  # to the file only, as FEBio

        plot, febio_plot = read_xplt(feb.with_suffix(".xplt")), read_xplt(CASES / "febio" / f"{case}.xplt")
        np.testing.assert_allclose(plot.times, febio_plot.times, rtol=0, atol=1e-6)  # single precision
        times = [float(t) for t in CONVERGED.findall(log)]
        np.testing.assert_allclose(times, [0.2, 0.4, 0.6, 0.8, 1, 1.25, 1.5, 1.75, 2], rtol=0, atol=1e-6)
        self.assertEqual(count(log, "Number of time steps completed"), [5, 4, 9])
        self.assertEqual(count(log, "Total number of equilibrium iterations"), [15, 12, 27])

        (record,) = read_log_records(log)
        (febio,) = json.loads((CASES / "febio" / f"{case}.json").read_text())["records"]
        self.assertEqual((record["data"], record["items"]), (febio["data"], febio["items"]))
        np.testing.assert_allclose(record["times"], febio["times"], rtol=0, atol=1e-9)
        values = np.array(febio["values"])
        np.testing.assert_allclose(record["values"], values, rtol=0, atol=1e-9 * abs(values).max())
        # Each record follows its time step and comes before the next one.
        order = re.findall(r"^------- converged at time : (\S+)$|^Time = (\S+)\nData = ux;uy;uz$", log, re.M)
        self.assertEqual(order[:4], [("", "0"), ("0.2", ""), ("", "0.2"), ("0.4", "")])

        name = "levels_x1.txt"
        mine, theirs = read_data_file(self.folder / name), read_data_file(CASES / "febio" / f"{case}.files" / name)
        self.assertEqual([m[:3] for m in mine], [t[:3] for t in theirs])
        for (*_, rows), (*_, febio_rows) in zip(mine, theirs, strict=True):
            np.testing.assert_allclose(rows, febio_rows, rtol=0, atol=1e-6 * abs(febio_rows).max())

    def test_failed_time_steps_against_febio(self):
        feb = self.input("bm_retry_one_element")
        log_path, plot_path = self.folder / "out" / "run.txt", self.folder / "plots" / "run.xplt"
        for path in (log_path, plot_path):
            path.parent.mkdir()  # none is made: FEBio makes none
        code, printed = self.call("-i", feb, "-o", log_path, "-p", plot_path, "-silent", "--device", DEVICE)
        self.assertEqual((code, printed), (0, ""))
        log = log_path.read_text()
        (febio,) = json.loads((CASES / "febio" / "bm_retry_one_element.json").read_text())["records"]
        np.testing.assert_allclose([float(t) for t in CONVERGED.findall(log)], febio["times"][1:], rtol=1e-5)
        self.assertEqual(len(FAILED.findall(log)), 6)
        self.assertEqual({m for _, m in RETRY.findall(log)}, {"10"})
        self.assertEqual(log.count("AUTO STEPPER: retry step, dt = "), 6)
        # A failed attempt's iterations are not in FEBio's total.
        self.assertEqual(count(log, "Total number of equilibrium iterations"), [18])
        self.assertEqual(len(read_xplt(plot_path).states), 7)
        self.assertEqual(sorted(p.name for p in self.folder.iterdir()), [feb.name, "out", "plots"])

    def test_a_step_flag_is_in_the_log(self):
        """`--dtol` of `run`: what it set, and why it could not, go to the
        log and not to the screen of a silent run."""
        feb = self.input("bk_levels_mixed")
        call = ("-i", feb, "-silent", "--device", DEVICE)
        self.assertEqual(self.call(*call, "--dtol", "1e-9"), (0, ""))
        self.assertRegex(feb.with_suffix(".log").read_text(), r"step 1.*dtol.*1e-09")
        code, printed = self.call(*call, "--first-step", "7")
        self.assertEqual(code, 1)
        self.assertIn("--first-step 7 acts in no step of the run", printed)


class Endings(InAFolder):
    def test_a_run_that_fails(self):
        """No normal termination, not in an earlier log either; the partial
        plot file and the State are there, and a restart goes on from it."""
        feb = self.input("bm_retry_one_element", JUMP)
        log_path = feb.with_suffix(".log")
        log_path.write_text(NORMAL + "\n")
        code, printed = self.call("-i", feb, "--device", DEVICE)
        self.assertEqual(code, 1)
        self.assertNotIn("Traceback", printed)
        log = log_path.read_text()
        self.assertEqual((log.count(NORMAL), log.count(ERROR)), (0, 1))
        self.assertIn("Max. nr of retries reached.", log)
        self.assertEqual(len(FAILED.findall(log)), len(RETRY.findall(log)) + 1)
        done = len(CONVERGED.findall(log))
        self.assertEqual(done, 2)
        # The last failed attempt is in FEBio's total, up to the iteration it stopped in.
        self.assertEqual(count(log, "Total number of equilibrium iterations"), [8])
        self.assertRegex(log, r"(?m)^ Elapsed time : \d+:\d\d:\d\d$")
        self.assertEqual(len(read_xplt(feb.with_suffix(".xplt")).states), done + 1)
        state = feb.with_suffix(".failed.npz")
        self.assertTrue(state.is_file())

        self.input("bm_retry_one_element")
        code, _ = self.call("-i", feb, "--restart", state, "--device", DEVICE)
        self.assertEqual(code, 0)
        self.assertEqual(log_path.read_text(), log)
        restarted = (self.folder / "bm_retry_one_element.restarted.log").read_text()
        self.assertEqual(CONVERGED.findall(restarted)[-1], "0.2")
        self.assertTrue((self.folder / "bm_retry_one_element.restarted.xplt").is_file())

    def test_an_interrupt_and_another_error(self):
        for error, traceback in ((KeyboardInterrupt("signal SIGTERM"), False), (MemoryError("made to fail"), True)):
            with self.subTest(type(error).__name__):
                feb = self.input("bk_levels_mixed")
                # `run` as `febio_warp run` imports it, with the error at its first time step.
                with mock.patch("febio_warp.analysis.steps.solve_step", side_effect=error):
                    code, printed = self.call("-i", feb, "--device", DEVICE)
                log = feb.with_suffix(".log").read_text()
                self.assertEqual(code, 1)
                self.assertIn(f"{type(error).__name__}: {error}", log)
                self.assertEqual((log.count(NORMAL), log.count(ERROR), len(FAILED.findall(log))), (0, 1, 0))
                self.assertEqual("Traceback" in printed, traceback)

    def test_an_input_that_cannot_run(self):
        feb = self.input("bk_levels_final")
        feb.write_text(feb.read_text().replace("PLOT_FINAL", "PLOT_MINOR_ITRS"))
        code, _ = self.call("-i", feb, "--device", DEVICE)
        self.assertNotEqual(code, 0)
        log = feb.with_suffix(".log").read_text()
        self.assertIn("Verdict: not yet runnable", log)
        self.assertEqual((log.count(NORMAL), log.count(ERROR)), (0, 1))

    def test_a_refused_run_leaves_the_files_of_the_earlier_run(self):
        """A restart from the dump of a restart would write over the plot file
        with the states before it: refused, and that run's files stay. So do
        they for an argument that only `run` itself refuses."""
        feb = self.input("bk_levels_mixed")
        self.assertEqual(self.call("-i", feb, "--dump", 2, "--device", DEVICE)[0], 0)
        dump = [self.folder / f"bk_levels_mixed{name}.dump.npz" for name in ("", ".restarted")]
        self.assertEqual(self.call("-i", feb, "--restart", dump[0], "--dump", 1, "--device", DEVICE)[0], 0)
        before = {path: path.read_bytes() for path in self.folder.iterdir()}
        self.assertTrue(dump[1].is_file())
        for more in (["--restart", dump[1]], ["--restart", feb], ["--dump", 0], ["--no-such-option"], ["-o", feb]):
            for silent in ([], ["-silent"]):
                with self.subTest(more=more, silent=silent):
                    code, printed = self.call("-i", feb, *more, *silent, "--device", DEVICE)
                    self.assertEqual(code, 1)
                    self.assertRegex(printed, "restart|dump|no-such-option|written over")
                    self.assertNotIn("Traceback", printed)
                    self.assertEqual({path: path.read_bytes() for path in self.folder.iterdir()}, before)
        with mock.patch("febio_warp.analysis.steps._run_steps", side_effect=ValueError("refused by run")):
            self.assertEqual(self.call("-i", feb, "--device", DEVICE)[0], 1)
        self.assertEqual({path: path.read_bytes() for path in before}, before)

    def test_a_restart_appends_to_a_log_that_is_there(self):
        """As FEBioRestart::Init, whichever way the log is named."""
        feb = self.input("bk_levels_mixed")
        self.assertEqual(self.call("-i", feb, "--dump", 2, "--device", DEVICE)[0], 0)
        first, second = feb.with_suffix(".log"), self.folder / "bk_levels_mixed.restarted.log"
        dump = self.folder / "bk_levels_mixed.dump.npz"
        for log, more in ((first, ["-o", first, "-p", self.folder / "a.xplt"]), (second, []), (second, [])):
            with self.subTest(log.name, more=more):
                before = log.read_text() if log.exists() else ""
                self.assertEqual(self.call("-i", feb, "--restart", dump, *more, "--device", DEVICE)[0], 0)
                after = log.read_text()
                self.assertTrue(after.startswith(before))
                self.assertIn("log of the run", after[len(before) :])
                self.assertEqual("- R E S T A R T -" in after[len(before) :], bool(before))
                self.assertEqual(after.count(NORMAL), before.count(NORMAL) + 1)

    def test_a_signal_while_warp_is_imported(self):
        """The import it stops leaves modules that cannot be imported again."""
        feb = self.input("bk_levels_mixed")
        broken = dict.fromkeys(("febio_warp.assembly.system", "febio_warp.solvers.nonlinear.newton"))
        for where in ("febio_warp.__main__.main", "febio_warp.__main__.command_parser"):
            with self.subTest(where), mock.patch.dict(sys.modules, broken):
                with mock.patch(where, side_effect=lambda *_, **__: signal.raise_signal(signal.SIGTERM)):
                    code, printed = self.call("-i", feb)
            self.assertEqual(code, 1)
            self.assertIn("signal SIGTERM", printed)
            self.assertNotIn("Traceback", printed)

    def test_a_signal_outside_the_solve(self):
        """SIGTERM while the model is built, and while the plot file is written."""

        # Raised in this process: on Windows `os.kill` would end it with no
        # handler run, and a signal from another process is not delivered.
        def terminate(*_, **__):
            signal.raise_signal(signal.SIGTERM)

        for where in ("febio_warp.analysis.steps.build_system", "febio_warp.io.write_xplt"):
            with self.subTest(where), mock.patch(where, side_effect=terminate):
                feb = self.input("bk_levels_mixed")
                feb.with_suffix(".log").unlink(missing_ok=True)
                self.assertEqual(self.call("-i", feb, "--device", DEVICE)[0], 1)
                log = feb.with_suffix(".log").read_text()
                self.assertIn("KeyboardInterrupt: signal SIGTERM", log)
                self.assertEqual((log.count(NORMAL), log.count(ERROR)), (0, 1))
                self.assertTrue(log.endswith(ERROR + "\n\n"))
        self.assertEqual(signal.getsignal(signal.SIGTERM), signal.SIG_DFL)

    def test_a_reader_of_the_screen_that_goes_away(self):
        """As `| head`: the log gets its ending, and the exit status is the run's."""
        feb = self.input("bk_levels_mixed")
        read, write = os.pipe()
        os.close(read)
        with os.fdopen(write, "w") as screen:
            command = [sys.executable, "-m", "febio_warp.febio_command", "-i", str(feb), "--device", DEVICE]
            done = subprocess.run(command, stdout=screen, stderr=subprocess.PIPE, text=True, check=False)
        # Warp may say on stderr that it found no GPU.
        self.assertEqual((done.returncode, "BrokenPipe" in done.stderr, "Traceback" in done.stderr), (0, False, False))
        self.assertTrue(feb.with_suffix(".log").read_text().endswith(NORMAL + "\n\n"))
        self.assertTrue(feb.with_suffix(".xplt").is_file())

    def test_a_screen_without_a_letter_of_the_name(self):
        """Output to a file or a pipe on Windows has the platform's encoding:
        a letter it lacks is escaped there, and whole in the log."""
        out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", write_through=True)
        feb = self.input("bk_levels_mixed").rename(self.folder / "\u0394.feb")
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["-i", str(feb), "--device", DEVICE]), 0)
        self.assertIn(b"\\u0394.xplt", out.buffer.getvalue())
        self.assertIn("\u0394.feb", feb.with_suffix(".log").read_text(encoding="utf-8"))

        # A letter of Latin-1 that this encoding lacks, beside one it has.
        out = io.TextIOWrapper(io.BytesIO(), encoding="cp1251", write_through=True)
        _Screen(out).write("\u0416\u00e9")
        self.assertEqual(out.buffer.getvalue(), b"\xc6\\xe9")

    def test_run_keeps_the_log_of_the_command(self):
        from febio_warp.__main__ import main as run

        feb = self.input("bk_levels_mixed")
        self.assertEqual(self.call("-i", feb, "--device", DEVICE)[0], 0)
        log = feb.with_suffix(".log")
        text = log.read_text()
        self.assertTrue(is_foreign_log(log))
        feb.write_text(feb.read_text().replace("<logfile>", '<logfile file="named.log">'))
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(run(["run", str(feb), "--device", DEVICE]), 0)
        self.assertIn('the name file="named.log" of <logfile> is not followed', printed.getvalue())
        self.assertEqual(log.read_text(), text)
        self.assertIn("it is kept, and no log data", printed.getvalue())
        log.unlink()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run(["run", str(feb), "--device", DEVICE]), 0)
        self.assertIn(LOG_HEAD, log.read_text().splitlines()[0])


class Arguments(InAFolder):
    """FEBioApp::ParseCmdLine."""

    def given(self, *arguments):
        """The arguments `run` gets, and the log."""
        with mock.patch("febio_warp.__main__.main", return_value=0) as run, mock.patch.object(FebioLog, "close"):
            self.assertEqual(self.call(*arguments)[0], 0)
        return run.call_args.args[0], run.call_args.kwargs["log"]

    def test_the_device_of_the_environment(self):
        feb = self.input("bk_levels_final")
        self.assertIsNone(self.given("-i", feb)[0].device)
        os.environ[DEVICE_VARIABLE] = "cuda:1"
        self.assertEqual(self.given("-i", feb)[0].device, "cuda:1")
        self.assertEqual(self.given("-i", feb, "--device", "cpu")[0].device, "cpu")

    def test_the_options_of_run_are_passed_on_and_none_is_added(self):
        feb = self.input("bk_levels_final")
        self.assertEqual(self.given("-i", feb)[0], command_parser().parse_args(["run", str(feb)]))
        more = ["--dump", "2", "--preset", "febio"]
        self.assertEqual(self.given("-i", feb, *more)[0], command_parser().parse_args(["run", str(feb), *more]))

    def test_the_input(self):
        """With and without `-i`, and `.feb` where the name has no extension."""
        feb = self.input("bk_levels_final")
        for arguments in (
            ["-i", feb],
            [feb],
            ["-i", feb.with_suffix("")],
            ["--dump", "2", "-silent", feb.with_suffix("")],
        ):
            with self.subTest(arguments):
                args, log = self.given(*arguments)
                self.assertEqual((args.input, log.input_path, log.log_path), (str(feb), feb, feb.with_suffix(".log")))

    def test_the_options_of_febio_without_effect_here(self):
        feb = self.input("bk_levels_final")
        args, log = self.given("-nosplash", "-noconfig", "-no_title", "-i", feb)
        self.assertEqual((args, log.waiting), (command_parser().parse_args(["run", str(feb)]), []))
        log = self.given("-i", feb, "-config", "febio.xml")[1]
        self.assertIn("-config febio.xml: not read", "".join(log.waiting))

    def test_what_is_refused(self):
        feb = self.input("bk_levels_final")
        for arguments in (
            [],
            ["-i"],
            ["-i", self.folder / "absent.feb"],
            ["-i", feb, "second.feb"],
            ["-i", feb, "--output", "x.xplt"],
            ["-i", feb, "-task=diagnose"],
            ["-i", feb, "-import", "plugin.so"],
            ["-i", feb, "-output_negative_jacobians=1"],
            ["-i", feb, "-dump=2"],
            ["-r", "model.dmp"],
        ):
            with self.subTest(arguments):
                code, printed = self.call(*arguments)
                self.assertEqual(code, 1)
                self.assertTrue(printed)
        self.assertEqual(list(self.folder.iterdir()), [feb])

    def test_no_file_is_written_over_another(self):
        """Every pair of names that would lose a file is refused before the
        first is opened, and every file stays."""
        record = 'file="levels_x1.txt"'
        case = "bk_levels_mixed"
        feb = self.input(case)
        dump, link = self.folder / f"{case}.dump.npz", self.folder / "link"
        self.assertEqual(self.call("-i", feb, "--dump", 2, "--device", DEVICE)[0], 0)
        os.link(feb, link)
        text = feb.read_text()
        self.assertEqual(text.count(record), 1)
        restart = ["--restart", dump]
        table = [
            # file= of the record, the arguments
            (f"{case}.feb", []),
            (f"{case}.log", []),
            (f"{case}.xplt", []),
            (f"{case}.failed.npz", []),
            ("link", []),
            ("v.hdf", ["--vtkhdf", self.folder / "v.hdf"]),
            (f"{case}.dump.npz", ["--dump"]),
            (f"{case}.dump.npz", restart),
            (f"{case}.restarted.log", restart),
            (None, ["-o", feb]),
            (None, ["-o", link]),
            (None, ["-p", feb]),
            (None, ["-p", self.folder / "sub" / ".." / feb.name]),
            (None, ["-o", self.folder / "x", "-p", self.folder / "x"]),
            (None, ["-o", feb.with_suffix(".failed.npz")]),
            (None, ["--vtkhdf", feb]),
            (None, ["--vtkhdf", feb.with_suffix(".log")]),
            (None, [*restart, "-p", dump]),
            (None, [*restart, "-o", dump]),
            (None, [*restart, "--dump", "-p", self.folder / f"{case}.new"]),
            (None, ["-p", self.folder]),
            (None, ["-p", feb / "under_a_file.xplt"]),
            (None, ["-p", self.folder / "none" / "x.xplt"]),
            (None, ["-p", f"{link}/"]),
            (None, ["-o", f"{link}/."]),
            (f"{case}.xplt", restart),
            (None, [*restart, "-o", feb.with_suffix(".xplt")]),
            (None, ["-o", self.folder / "none" / "x.log"]),
            (None, ["--vtkhdf", self.folder / "none" / "x.hdf"]),
            (feb, []),
            ('two.txt" node_set="x1"/><node_data data="ux" file="two.txt', []),  # two records
        ]
        for name, more in table:
            with self.subTest(file=name, more=more):
                # Written in place, so that the hard link stays one.
                feb.write_text(text.replace(record, f'file="{name}"') if name else text)
                before = {path: path.read_bytes() for path in self.folder.iterdir()}
                with mock.patch("febio_warp.analysis.steps.build_system", side_effect=AssertionError("not refused")):
                    code, printed = self.call("-i", feb, *more)
                self.assertEqual(code, 1)
                self.assertRegex(printed, "would be written over|cannot be written")
                self.assertNotIn("Traceback", printed)
                self.assertEqual({path: path.read_bytes() for path in self.folder.iterdir()}, before)
        # What is written to /dev/null is lost in FEBio too, so it may be named twice.
        null = pathlib.Path(os.devnull)
        levels = "levels_x1.txt"
        for name, more, kept in (
            (None, ["-o", null], [levels, f"{case}.xplt"]),
            (None, ["-p", null], [levels, f"{case}.log"]),
            (null, ["-o", null, "-p", null], []),
            (f'{null}" node_set="x1"/><node_data data="ux" file="{null}', [], [f"{case}.log", f"{case}.xplt"]),
        ):
            with self.subTest(file=name, more=more), tempfile.TemporaryDirectory() as folder:
                feb = pathlib.Path(folder) / f"{case}.feb"
                feb.write_text(text.replace(record, f'file="{name}"') if name else text)
                self.assertEqual(self.call("-i", feb, *more, "--device", DEVICE)[0], 0)
                self.assertEqual({p.name for p in feb.parent.iterdir()}, {feb.name, *kept})
                self.assertTrue(null.is_char_device())

    def test_text_files_state_their_encoding(self):
        """Python warns where a text file is opened with the platform's
        encoding: an error here, for the log, the data files and what reads
        them. (On Windows that encoding is not UTF-8.)"""
        feb = self.input("bk_levels_mixed")
        script = self.folder / "script.py"
        script.write_text(
            "import sys\n"
            "from febio_warp.febio_command import main\n"
            "from febio_warp.io.atomic import replace_file\n"
            "from febio_warp.output.logdata import is_foreign_log, read_data_file, read_log_records\n"
            "feb, log, data, text = sys.argv[1:]\n"
            "assert main(['-i', feb, '--device', 'cpu', '-silent']) == 0\n"
            "assert is_foreign_log(log) and read_log_records(log) is not None and read_data_file(data)\n"
            "replace_file(text, '\\u0394')\n"
        )
        modules = ("febio_warp.febio_command", "febio_warp.io.atomic", "febio_warp.output.logdata")
        flags = [part for name in modules for part in ("-W", f"error::EncodingWarning:{name}")]
        names = (feb, feb.with_suffix(".log"), self.folder / "levels_x1.txt", self.folder / "a.txt")
        done = subprocess.run(
            [sys.executable, "-X", "warn_default_encoding", *flags, script, *names], capture_output=True, text=True
        )
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual((self.folder / "a.txt").read_bytes(), "\u0394".encode())

    def test_a_data_file_is_the_one_named(self):
        """An absolute name, folders and `..`: that file is written, and one
        with the same last part beside the input is not touched. As FEBio
        develop (a2a2bdac) called from the folder of the input; where there is
        no such folder, it writes the rows to the log."""
        folder = self.folder / "in"
        for path in (folder / "sub", self.folder / "elsewhere"):
            path.mkdir(parents=True)
        there = self.folder / "elsewhere" / "notes.txt"
        no_links = ""
        try:
            (folder / "link").symlink_to(self.folder / "none" / "notes.txt")
            (folder / "loop").symlink_to("loop")
        except OSError as error:  # Windows: only with Developer Mode or as an administrator
            no_links = f"no symbolic link can be made here: {error}"
        for name, file in (
            ("notes.txt/", None),
            ("", None),
            ("link", None),
            ("loop", None),
            (there, there),
            ("../elsewhere/notes.txt", there),
            ("sub/notes.txt", folder / "sub" / "notes.txt"),
            (self.folder / "none" / "notes.txt", None),
            ("none/notes.txt", None),
        ):
            with self.subTest(name):
                if no_links and name in ("link", "loop"):
                    self.skipTest(no_links)
                feb = folder / "a.feb"
                feb.write_text(self.input("bk_levels_mixed", ("levels_x1.txt", str(name))).read_text())
                (folder / "notes.txt").write_text("unrelated")
                there.unlink(missing_ok=True)
                code, _ = self.call("-i", feb, "--device", DEVICE)
                self.assertEqual(code, 0)
                self.assertEqual((folder / "notes.txt").read_text(), "unrelated")
                self.assertFalse((self.folder / "none").exists() or (folder / "none").exists())
                log = feb.with_suffix(".log").read_text()
                if file is None:
                    self.assertIn("FAILED CREATING DATA FILE", log)
                    self.assertNotIn("File = ", log)
                    self.assertEqual(len(re.findall(r"^Data = x;y;z\n2 1", log, re.M)), 7)
                else:
                    self.assertEqual(file.read_text().count("*Step"), 7)
                    self.assertEqual(set(re.findall(r"^File = (.*)$", log, re.M)), {str(folder / name)})

    @unittest.skipIf(hasattr(os, "geteuid") and os.geteuid() == 0, "root can write to a read-only file")
    def test_a_read_only_file(self):
        """The log: one line, exit 1, as FEBio. A data file: its rows go to the log."""
        feb = self.input("bk_levels_mixed")
        log, data = feb.with_suffix(".log"), self.folder / "levels_x1.txt"
        log.write_text("earlier")
        log.chmod(0o444)
        code, printed = self.call("-i", feb, "--device", DEVICE)
        self.assertEqual((code, len(printed.strip().splitlines())), (1, 1), printed)
        self.assertIn(f"the log cannot be written: {log} (no permission to write to it)", printed)
        self.assertEqual({p.name for p in self.folder.iterdir()}, {feb.name, log.name})
        self.assertEqual(log.read_text(), "earlier")
        log.chmod(0o644)  # Windows does not delete a read-only file
        log.unlink()
        data.write_text("earlier")
        data.chmod(0o444)
        self.addCleanup(data.chmod, 0o644)
        self.assertEqual(self.call("-i", feb, "--device", DEVICE)[0], 0)
        self.assertIn("FAILED CREATING DATA FILE", log.read_text())
        self.assertEqual(data.read_text(), "earlier")
        # The plot file is renamed into place, which needs its folder; a
        # folder that cannot be entered is no traceback either. Not on
        # Windows, where the mode of a folder keeps no file out of it.
        folder_modes = sys.platform != "win32"
        (self.folder / "plots").mkdir()
        (self.folder / "plots" / "a.xplt").write_text("earlier")
        for mode in (0o555, 0) if folder_modes else ():
            (self.folder / "plots").chmod(mode)
            for option in ("-p", "-o") if mode == 0 else ("-p",):
                with self.subTest(mode=mode, option=option):
                    code, printed = self.call("-i", feb, option, self.folder / "plots" / "a.xplt", "--device", DEVICE)
                    self.assertEqual((code, len(printed.strip().splitlines()[1:])), (1, 1), printed)
                    what = {"-p": "the plot file", "-o": "the log"}[option]
                    self.assertIn(f"{what} cannot be written", printed)
        (self.folder / "plots").chmod(0o755)
        # An input that cannot be read, where no log can be made: no folder is.
        feb.write_text('<febio_spec version="2.5"/>')
        code, printed = self.call("-i", feb, "-o", self.folder / "none" / "new.log")
        self.assertEqual((code, (self.folder / "none").exists()), (1, False))
        self.assertIn("its log cannot be written", printed)
        if not folder_modes:
            return
        self.folder.chmod(0o555)
        self.addCleanup(self.folder.chmod, 0o755)
        code, printed = self.call("-i", feb, "-o", self.folder / "new.log")
        self.assertEqual(code, 1)
        self.assertIn("its log cannot be written", printed)

    def test_what_is_not_made_is_said(self):
        """A record and a plot variable this package does not make: one line
        each, in the log and on the screen."""
        feb = self.input(
            "bk_levels_mixed",
            ('<var type="displacement"/>', '<var type="displacement"/><var type="heat flux"/>'),
            ("</logfile>", '<domain_data data="volume" domain="Part1"/></logfile>'),
        )
        code, printed = self.call("-i", feb, "--device", DEVICE)
        self.assertEqual(code, 0)
        for text in (printed, feb.with_suffix(".log").read_text()):
            said = [line for line in text.splitlines() if line.startswith("NOT WRITTEN")]
            self.assertEqual(len(said), 2, said)
            self.assertIn("heat flux", said[0])
            self.assertIn("volume", said[1])

    def test_the_name_of_a_folder_in_the_input(self):
        """`file="keep/"` of the log and the plot file: `keep` is not written over."""
        keep = self.folder / "keep"
        keep.write_text("unrelated")
        for tag in ('<plotfile type="febio">', "<logfile>"):
            with self.subTest(tag):
                feb = self.input("bk_levels_mixed", (tag, f'{tag[:-1]} file="{keep}/">'))
                code, printed = self.call("-i", feb, "--device", DEVICE)
                self.assertEqual(code, 1)
                self.assertIn(f"cannot be written: {keep}/ (the name of a folder)", printed)
                self.assertEqual({p.name for p in self.folder.iterdir()}, {feb.name, "keep"})
                self.assertEqual(keep.read_text(), "unrelated")

    def test_the_names_in_the_input(self):
        """`file=` comes over -o and -p (FEBioModel::Input), and the log says so."""
        feb = self.input(
            "bk_levels_mixed",
            ('<plotfile type="febio">', '<plotfile type="febio" file="named.xplt">'),
            ("<logfile>", '<logfile file="named.log">'),
        )
        code, _ = self.call("-i", feb, "-o", self.folder / "o.log", "-p", self.folder / "p.xplt", "--device", DEVICE)
        self.assertEqual(code, 0)
        names = {feb.name, "named.log", "named.xplt", "levels_x1.txt"}
        self.assertEqual({p.name for p in self.folder.iterdir()}, names)
        log = (self.folder / "named.log").read_text()
        self.assertIn(f"\tPlot file  : {self.folder / 'named.xplt'}\n", log)
        for name, given in (("named.log", "o.log"), ("named.xplt", "p.xplt")):
            self.assertRegex(log, rf"{name}. The input names it: .*, which comes over the \S*{given} given")

        model = read_feb(feb)
        model.output.all("logfile")[-1].attrs["file"] = "sub/named.log"
        (self.folder / "sub").mkdir()
        self.enterContext(contextlib.chdir(self.folder))
        log = FebioLog(feb, echo=False)
        log.name_files(model)
        self.assertEqual((log.log_path, log.plot_path), (pathlib.Path("sub/named.log"), self.folder / "named.xplt"))
        log = FebioLog(feb, plot_path="p.xplt", echo=False, restart="state.npz")
        log.name_files(model)
        self.assertEqual(
            (log.log_path, log.plot_path), (pathlib.Path("sub/named.restarted.log"), pathlib.Path("p.xplt"))
        )

    def test_the_console_script(self):
        scripts = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["scripts"]
        self.assertEqual(list(scripts), ["febio-warp"])
        module, function = scripts["febio-warp"].split(":")
        self.assertIs(getattr(importlib.import_module(module), function), main)
        code, printed = self.call("--help")
        self.assertEqual(code, 0)
        self.assertIn(DEVICE_VARIABLE, printed)


class AFileThatIsOpen(unittest.TestCase):
    """Windows refuses to replace a file that another program has open (io/atomic.py)."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = pathlib.Path(folder.name) / "a.xplt"
        self.path.write_bytes(b"earlier")

    def names(self):
        return {p.name for p in self.path.parent.iterdir()}

    def test_a_short_lock_is_waited_for(self):
        rename, refusals = os.replace, [PermissionError(13, "in use")] * 2

        def replace(*names):
            if refusals:
                raise refusals.pop()
            rename(*names)

        with mock.patch.object(atomic.os, "replace", replace), mock.patch.object(atomic.time, "sleep") as sleep:
            atomic.replace_file(self.path, b"new")
        self.assertEqual([call.args[0] for call in sleep.call_args_list], list(atomic.WAITS[:2]))
        self.assertEqual((self.path.read_bytes(), self.names()), (b"new", {"a.xplt"}))

    def test_a_long_lock_keeps_the_new_file(self):
        """The lock is a real one on Windows, and stands for one elsewhere."""
        refused = mock.patch.object(atomic.os, "replace", side_effect=PermissionError(13, "in use"))
        with self.path.open("rb"), contextlib.nullcontext() if sys.platform == "win32" else refused:
            with mock.patch.object(atomic.time, "sleep") as sleep, self.assertRaises(PermissionError) as raised:
                atomic.replace_file(self.path, b"new")
        self.assertEqual(sleep.call_count, len(atomic.WAITS))
        self.assertEqual(self.path.read_bytes(), b"earlier")
        (kept,) = self.names() - {"a.xplt"}
        self.assertEqual((self.path.parent / kept).read_bytes(), b"new")
        self.assertIn(kept, str(raised.exception))
        self.assertEqual(raised.exception.filename, str(self.path))

    def test_an_interrupt_while_it_waits_leaves_no_file(self):
        refused = mock.patch.object(atomic.os, "replace", side_effect=PermissionError(13, "in use"))
        with refused, mock.patch.object(atomic.time, "sleep", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                atomic.replace_file(self.path, b"new")
        self.assertEqual((self.path.read_bytes(), self.names()), (b"earlier", {"a.xplt"}))


class AnOutputThatIsOpen(InAFolder):
    """One output file that cannot be written does not stop the others."""

    EARLIER = f"FEBio-Warp{LOG_HEAD}\n"  # a log of ours, which a run writes over

    @contextlib.contextmanager
    def held(self, *paths):
        """The files `paths` open in another program: really on Windows, and
        elsewhere with their rename refused."""
        rename = os.replace

        def replace(temporary, path):
            if pathlib.Path(path) in paths:
                raise PermissionError(13, "in use")
            rename(temporary, path)

        with contextlib.ExitStack() as stack:
            for path in paths:
                path.write_text(self.EARLIER)
                stack.enter_context(path.open("rb"))
            stack.enter_context(mock.patch.object(atomic, "WAITS", ()))
            if sys.platform != "win32":
                stack.enter_context(mock.patch.object(atomic.os, "replace", replace))
            yield

    def run_raising(self, error, *arguments):
        """(the error, what was printed) of `febio_warp run`."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(error) as raised:
            run_command(["run", *map(str, arguments), "--device", DEVICE])
        return raised.exception, out.getvalue()

    def test_a_run_that_completes(self):
        record = '<element_data data="sx" file="sx.txt" elem_set="Chords"/>'
        feb = self.input("ch_truss_chords", ("<logfile>", "<logfile>" + record))
        plot, log, hdf = (feb.with_suffix(end) for end in (".xplt", ".log", ".vtkhdf"))
        with self.held(plot, log):
            error, printed = self.run_raising(PermissionError, feb, "-o", plot, "--axial-force", "--vtkhdf", hdf)
        self.assertEqual(error.filename, str(plot))  # the first
        self.assertEqual([path.read_text() for path in (plot, log)], [self.EARLIER] * 2)
        self.assertEqual(printed.count("not written: PermissionError"), 2, printed)
        self.assertEqual(len(read_data_file(self.folder / "sx.txt")), 11)
        for path in (self.folder / "sx.txt", self.folder / "ch_truss_chords_Chords_axial_force.dat", hdf):
            self.assertTrue(path.is_file(), path)
            self.assertIn(f"wrote {path}", printed)

    def test_a_run_that_fails(self):
        """The log data and the State to continue from are there."""
        feb = self.input("bm_retry_one_element", JUMP)
        plot, log, state = (feb.with_suffix(end) for end in (".xplt", ".log", ".failed.npz"))
        with self.held(plot):
            _, printed = self.run_raising(SolveError, feb, "-o", plot)
        self.assertEqual(plot.read_text(), self.EARLIER)
        self.assertTrue(log.is_file() and state.is_file(), printed)
        (said,) = [line for line in printed.splitlines() if line.startswith("the run stopped")]
        for part in (f"wrote {log}; {state} with", "not written: PermissionError", repr(str(plot))):
            self.assertIn(part, said)


class WithoutWarp(unittest.TestCase):
    def test_a_clear_message(self):
        """In a fresh interpreter with the import of warp blocked, as an
        installation without extras has it."""
        with tempfile.TemporaryDirectory() as folder:
            feb = shutil.copy(CASES / "inputs" / "bk_levels_final.feb", folder)
            code = (
                "import sys; sys.modules['warp'] = None\n"
                "from febio_warp.febio_command import main\n"
                f"sys.exit(main(['-i', {str(feb)!r}]))\n"
            )
            done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
            self.assertEqual(done.returncode, 1)
            self.assertIn("needs Warp, which is not installed", done.stderr)
            self.assertNotIn("Traceback", done.stderr)
            self.assertEqual(os.listdir(folder), ["bk_levels_final.feb"])


if __name__ == "__main__":
    unittest.main()
