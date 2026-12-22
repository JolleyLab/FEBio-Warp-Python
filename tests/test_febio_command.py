# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The FEBio-style command (febio_command.py): files, log, exit status.

Compared with FEBio 4.13.0 at e4df3f8 (MKL 2024.2 Pardiso, one thread) on two
inputs of references/small_problems. Its log of `bk_levels_mixed` has 5 and 4
time steps and 15 and 12 equilibrium iterations in the two steps, 9 and 27 in
the summary; that of `bm_retry_one_element` 6 time steps, 18 iterations and 6
failed attempts. The records and plot files are the stored references.
"""

import contextlib
import importlib
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from unittest import mock

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.febio_command import DEVICE_VARIABLE, ERROR, NORMAL, main
from febio_warp.io import read_xplt
from febio_warp.output.logdata import is_foreign_log, read_data_file, read_log_records

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
CONVERGED = re.compile(r"^------- converged at time : (\S+)$", re.M)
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
        self.assertFalse(is_foreign_log(feb.with_suffix(".log")))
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


class Endings(InAFolder):
    def test_a_run_that_fails(self):
        """No normal termination, not in an earlier log either; the partial
        plot file and the State are there, and a restart goes on from it."""
        jump = "<pt>0.1,0.2</pt><pt>0.101,1e6</pt><pt>0.5,1e6</pt>"  # of the load, past what a retry can take
        feb = self.input("bm_retry_one_element", ("<pt>0.5,1</pt>", jump))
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
        self.assertGreater(done, 0)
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

    def test_what_is_wrong_before_the_run_leaves_the_log(self):
        feb = self.input("bk_levels_final")
        feb.with_suffix(".log").write_text("kept")
        for arguments in (["--no-such-option"], ["--output", "x.xplt"]):
            with self.assertRaises(SystemExit) as caught:
                self.call("-i", feb, *arguments)
            self.assertEqual(caught.exception.code, 2)
        self.assertEqual(feb.with_suffix(".log").read_text(), "kept")
        self.assertEqual(self.call("-i", self.folder / "absent.feb")[0], 1)


class Arguments(InAFolder):
    def passed(self, *arguments):
        """The arguments `run` gets."""
        feb = self.input("bk_levels_final")
        with mock.patch("febio_warp.__main__.main", side_effect=lambda argv, log: log.open() or 0) as run:
            self.assertEqual(self.call("-i", feb, *arguments)[0], 0)
        return run.call_args.args[0]

    def test_the_device_of_the_environment(self):
        self.assertNotIn("--device", self.passed())
        os.environ[DEVICE_VARIABLE] = "cuda:1"
        given = self.passed()
        self.assertEqual(given[given.index("--device") + 1], "cuda:1")
        # argparse takes the last one.
        given = self.passed("--device", "cpu")
        self.assertEqual(given[len(given) - 1 - given[::-1].index("--device") + 1], "cpu")

    def test_the_options_of_run_are_passed_on_and_none_is_added(self):
        plot = str(self.folder / "bk_levels_final.xplt")
        feb = str(self.folder / "bk_levels_final.feb")
        self.assertEqual(self.passed(), ["run", feb, "-o", plot])
        self.assertEqual(
            self.passed("--dump", "2", "--preset", "febio"),
            ["run", feb, "--dump", "2", "--preset", "febio", "-o", plot],
        )

    def test_the_console_script(self):
        scripts = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["scripts"]
        self.assertEqual(len(scripts), 1)
        module, function = next(iter(scripts.values())).split(":")
        self.assertIs(getattr(importlib.import_module(module), function), main)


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
