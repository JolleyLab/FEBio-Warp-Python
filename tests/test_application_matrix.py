# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""tools/application_matrix.py, without a run of an application: what makes a
queue of long runs safe to leave.

    process     a process that passes its time limit, fails or is killed
                gives a result with its reason and the time it reached,
                and a queue that is ended takes its run with it
    cells       a cell that is there is not run again, a column that raises
                is a cell, and a compiled kernel means a second timed run
    compare     the difference, the counts and item 5 of the GPU rule
    table       two output folders in one table; one cell in both is refused
    rows        every input is public
"""

import importlib.util
import json
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

TOOL = pathlib.Path(__file__).resolve().parents[1] / "tools" / "application_matrix.py"
_spec = importlib.util.spec_from_file_location("application_matrix", TOOL)
tool = importlib.util.module_from_spec(_spec)
sys.modules["application_matrix"] = tool  # dataclass looks its module up
_spec.loader.exec_module(tool)

ROW = "tv_small_deploy"
STEP = "print('converged at time 0.25 in 3 iterations', flush=True); "


class Folder(unittest.TestCase):
    def setUp(self):
        where = tempfile.TemporaryDirectory()
        self.addCleanup(where.cleanup)
        self.where = pathlib.Path(where.name)


class Process(Folder):
    def result(self, code, limit=60, on_line=None):
        return tool.process([sys.executable, "-c", code], self.where / "log", limit, dict(os.environ), on_line)

    def test_a_time_limit_is_a_result(self):
        out = self.result(STEP + "import time; time.sleep(60)", limit=1)
        self.assertEqual((out["status"], out["reached"]), ("time limit", 0.25))
        self.assertLess(out["seconds"], 30)

    def test_a_failure_gives_its_reason(self):
        out = self.result(STEP + "raise ValueError('no such part')")
        self.assertEqual((out["status"], out["reason"], out["reached"]), ("failed", "ValueError: no such part", 0.25))

    def test_a_run_that_ends(self):
        out = self.result(STEP)
        self.assertEqual((out["status"], out["exit"]), ("completed", 0))

    def test_a_line_can_kill_it(self):
        out = self.result(STEP + "import time; time.sleep(60)", on_line=lambda line, child: child.kill())
        self.assertEqual((out["status"], out["exit"]), ("failed", tool.KILLED))

    @unittest.skipIf(sys.platform == "win32", "Windows ends a process without a signal: no handler runs")
    def test_sigterm_ends_the_child_too(self):
        """The queue in a process of its own, its run a child that sleeps."""
        child = "import os, time; print(os.getpid(), flush=True); time.sleep(120)"
        queue = f"""
import os, sys
sys.path.insert(0, {str(TOOL.parent)!r})
import application_matrix as tool
tool.process([sys.executable, "-c", {child!r}], {str(self.where / "log")!r}, 100, dict(os.environ),
             lambda line, child: print(line, end="", flush=True))
"""
        with subprocess.Popen([sys.executable, "-c", queue], stdout=subprocess.PIPE, text=True) as running:
            pid = int(running.stdout.readline())
            running.terminate()
            self.assertEqual(running.wait(timeout=30), 128 + signal.SIGTERM)
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)


class Cells(Folder):
    def setUp(self):
        super().setUp()
        self.matrix = tool.Matrix(self.where, "cpu")
        self.matrix.head = {"commit": "abc1234"}

    def test_a_cell_is_run_once_and_a_fault_is_a_cell(self):
        with mock.patch.object(tool.Matrix, "forward", side_effect=OSError("disk full")) as forward:
            first = self.matrix.cell(ROW, "forward")
            again = tool.Matrix(self.where, "cpu").cell(ROW, "forward")
        self.assertEqual(forward.call_count, 1)
        self.assertEqual(first, again)
        self.assertEqual(first["status"], "failed")
        self.assertIn("disk full", first["reason"])
        self.assertEqual(first["commit"], "abc1234")

    def test_a_run_that_compiled_is_timed_again(self):
        runs = [{"status": "completed", "kernels_compiled": n, "wall": w} for n, w in ((4, 90.0), (0, 30.0))]
        with mock.patch.object(tool.Matrix, "one_forward", side_effect=runs):
            cell = self.matrix.timed(ROW, self.where, "fp64", "forward")
        self.assertEqual((cell["wall"], cell["first_run_with_compile"]["wall"]), (30.0, 90.0))

    def test_no_restart_where_no_run_reached_the_end(self):
        self.matrix.write(self.folder("lazy.json"), {"status": "stopped", "reason": "at the smallest time step"})
        for column in ("restart", "kill"):
            self.assertEqual(self.matrix.cell(ROW, column)["status"], "not run")
        self.assertEqual(self.matrix.cell(ROW, "gradient")["status"], "not attempted")

    def test_a_difference_run_that_fails_leaves_the_others(self):
        """One run of a central difference fails: that step says so, the
        other step and parameters keep their numbers, and nothing is run again."""
        key, moved = "Part.material", []

        def process(argv, log, limit, env, on_line=None):
            out, argv = pathlib.Path(argv[6]), [str(a) for a in argv]
            log.write_text("converged at time 1 in 9 iterations\n")
            told = {"J": {"area": 2.0}, "time steps": 4, "iterations": 9}
            if argv[4] == "grad":
                told.update({"gradients": {"area": {key: [2.0]}}, "values": {key: [1.0]}, "forward s": 1, "sweep s": 1})
            else:
                rel, sign = map(float, argv[argv.index("--move") + 3 :][:2])
                moved.append((rel, sign))
                if rel == 1e-4:
                    return {"status": "failed", "reason": "no convergence"}
                told["J"]["area"] = 2.0 * (1 + sign * rel)
            out.write_text(json.dumps(told))
            return {"status": "completed"}

        plan = {ROW: {"how": "sweep", "arguments": [], "parameters": {"c": ([(key, 0)], (1e-3, 1e-4))}}}
        self.folder("")
        with mock.patch.object(tool, "GRADIENTS", plan), mock.patch.object(tool, "process", process):
            cell = self.matrix.cell(ROW, "gradient")
            self.folder("gradient.json").unlink()
            self.matrix.head = {"commit": "def5678"}
            again = self.matrix.cell(ROW, "gradient")
        # The runs kept, the failed one too, are not stamped with the later commit.
        self.assertEqual((cell["commit"], cell["put_together_at"]), ("abc1234", "abc1234"))
        self.assertEqual((again["commit"], again["put_together_at"]), ("abc1234", "def5678"))
        self.assertEqual(cell["parameters"], again["parameters"])
        self.assertEqual(moved, [(1e-3, 1.0), (1e-3, -1.0), (1e-4, 1.0)])
        self.assertEqual(cell["status"], "partial")
        steps = cell["parameters"]["c"]["area"]["differences"]
        self.assertLess(steps["0.001"]["relative_error"], 1e-9)
        self.assertIs(steps["0.001"]["same_path"], True)
        self.assertEqual(steps["0.0001"]["not_made"], "the -1 run")
        self.assertIn("no convergence", steps["0.0001"]["failed"])
        self.assertIn("no convergence", tool.short("gradient", cell))

    def test_a_run_without_a_result_or_short_of_the_end_is_not_completed(self):
        told = {"stopped": None, "end_time": 0.5}
        for lines, status, reason in (
            ("converged at time 0.5 in 3 iterations\n", "failed", "no result line"),
            (json.dumps(told) + "\n", "stopped", "ended at time 0.5 of 2"),
            (json.dumps(dict(told, end_time=2.0)) + "\n", "completed", None),
        ):

            def process(argv, log, limit, env, on_line=None, lines=lines):
                log.write_text(lines)
                return {"status": "completed"}

            with (
                self.subTest(status=status),
                mock.patch.object(tool, "process", process),
                mock.patch.object(tool, "end_time", return_value=2.0),
                mock.patch.object(tool.time_applications, "gpu_processes", return_value=[]),
            ):
                out = self.matrix.one_forward(ROW, self.where, "fp64", "forward")
                self.assertEqual((out["status"], out.get("reason")), (status, reason))

    def test_a_continued_run_short_of_the_end_is_not_completed(self):
        self.matrix.write(self.folder("lazy.json"), {"status": "completed"})
        full = {"times": [1.0, 2.0], "iterations": [3, 3], "middle": 1, "middle_time": 1.0, "steps": 2}

        def child(phase, name, folder, limit):
            told = full if phase == "full" else {"times": [1.5], "iterations": [3]}
            (folder / f"{phase}.told.json").write_text(json.dumps(told))
            return {"status": "completed"}

        with (
            mock.patch.object(self.matrix, "child", child),
            mock.patch.object(self.matrix, "none_completed", return_value=None),
            mock.patch.object(tool, "end_time", return_value=2.0),
        ):
            out = self.matrix.restart(ROW, self.where / ROW)
        self.assertEqual((out["status"], out["reason"]), ("stopped", "continued: ended at time 1.5 of 2"))

    def test_no_kill_against_the_full_run_of_an_earlier_restart(self):
        self.matrix.write(self.folder("lazy.json"), {"status": "completed"})
        self.matrix.write(self.folder("full.told.json"), {"times": [2.0], "iterations": [3], "middle": 1})
        failed = {"status": "failed", "reason": "no convergence"}
        with (
            mock.patch.object(self.matrix, "child", return_value=failed),
            mock.patch.object(tool, "process", side_effect=AssertionError("a run was started")),
        ):
            self.assertEqual(self.matrix.cell(ROW, "restart")["status"], "failed")
            self.assertEqual(self.matrix.cell(ROW, "kill")["status"], "not run")

    def test_a_record_with_more_cells_is_kept(self):
        path = self.where / "record.json"
        cell = {"status": "completed"}
        more = {"about": tool.ABOUT, "rows": {ROW: {"lazy": cell, "kill": cell}, "Patient_Mitral": {"lazy": cell}}}
        fewer = {"about": tool.ABOUT, "rows": {ROW: {"lazy": cell}}}
        tool.write_record(path, more)
        with self.assertRaisesRegex(SystemExit, f"{ROW} kill, Patient_Mitral lazy"):
            tool.write_record(path, fewer)
        self.assertEqual(json.loads(path.read_text()), more)
        tool.write_record(path, fewer, drop=True)
        self.assertEqual(json.loads(path.read_text()), fewer)

    def test_only_a_record_of_this_tool_is_written_over(self):
        path = self.where / "record.json"
        for _ in range(2):
            tool.write_record(path, tool.table([self.where]))
        for other in ('{"about": "another tool"}', "[1]", "not JSON"):
            path.write_text(other)
            with self.assertRaisesRegex(SystemExit, "not a record of this tool"):
                tool.write_record(path, tool.table([self.where]))
            self.assertEqual(path.read_text(), other)

    def test_the_stress_difference_is_over_the_largest_of_the_model(self):
        for label, noise in (("a", 0.0), ("b", 1e-9)):
            stress = {"stress_wall": np.full(3, 10.0), "stress_unloaded": np.full(3, noise)}
            np.savez(self.where / f"{label}.npz", displacement=np.ones(3), time_step_iterations=np.array([3]), **stress)
        out = self.matrix.end_difference(self.where, "a", "b")
        self.assertAlmostEqual(out["stress_difference"], 1e-10)

    def folder(self, name):
        (self.where / ROW).mkdir(exist_ok=True)
        return self.where / ROW / name

    def test_two_folders_in_one_table(self):
        self.matrix.write(self.folder("lazy.json"), {"status": "failed", "reason": "why"})
        with tempfile.TemporaryDirectory() as other:
            record = tool.table([self.where, other])
        self.assertEqual(
            record["rows"], {ROW: {"lazy": {"status": "failed", "reason": "why"}, "gradient": tool.NO_GRADIENT}}
        )
        with self.assertRaisesRegex(SystemExit, "in two folders"):
            tool.table([self.where, self.where])


class Compare(unittest.TestCase):
    def test_the_difference_is_relative_to_the_largest_component(self):
        self.assertAlmostEqual(tool.difference([[0.0, 2.0]], [[0.0, 4.0]]), 0.5)
        self.assertEqual(tool.difference(np.zeros(3), np.zeros(4)), float("inf"))

    def test_counts_until_the_time_steps_part(self):
        out = tool.counts_apart([1.0, 2.0, 3.0], [4, 9, 4], [1.0, 2.0, 3.5], [4, 5, 40])
        self.assertEqual(out, {"same_time_steps": False, "largest_count_difference": 4})

    def test_item_5(self):
        same = {"same_time_steps": True, "largest_count_difference": 3}
        self.assertTrue(tool.item_5(1e-13, same).startswith("within"))
        self.assertTrue(tool.item_5(1e-11, same).startswith("not within"))
        self.assertTrue(tool.item_5(1e-13, dict(same, largest_count_difference=4)).startswith("not within"))

    def test_the_central_difference_is_p_dJ_dp(self):
        p, rel = 3.0, 1e-4
        J = lambda x: x**3
        np.testing.assert_allclose(tool.central(J(p * (1 + rel)), J(p * (1 - rel)), rel), 3 * p**3, rtol=1e-7)

    def test_equal_totals_are_not_the_same_path(self):
        def log(*counts):
            return "".join(f"converged at time {i + 1} in {n} iterations\n" for i, n in enumerate(counts))

        run = {"time steps": 2, "iterations": 7}
        retried = "step to time 1 failed (why); retrying with dt 0.5\n" + log(4, 3)
        self.assertIs(tool.same_path([run] * 3, [log(4, 3)] * 3), True)
        self.assertIs(tool.same_path([run] * 3, [log(4, 3), log(4, 3), log(3, 4)]), False)
        self.assertIs(tool.same_path([run] * 2, [log(4, 3), retried]), False)
        self.assertEqual(tool.same_path([run] * 2, [log(4, 3), "no time steps"]), "unknown")
        self.assertIs(tool.same_path([run, dict(run, iterations=8)], ["", ""]), False)

    def test_the_step_quoted_is_the_largest_on_the_same_path(self):
        row = {
            "differences": {f"{h:g}": {"same_path": same} for h, same in ((1e-5, True), (1e-3, False), (1e-4, True))}
        }
        self.assertEqual(tool.slope_of(row)[0], "0.0001")
        for other in (False, "unknown"):
            for d in row["differences"].values():
                d["same_path"] = other
            self.assertEqual(tool.slope_of(row)[0], "0.001")
        self.assertIsNone(tool.slope_of({"differences": {"0.001": {"failed": "why"}}}))


class Rows(unittest.TestCase):
    def test_every_input_is_public(self):
        remeshed = {e["output"] for e in json.loads(tool.REMESHED.read_text())["outputs"]}
        for name, row in tool.ROWS.items():
            with self.subTest(name=name):
                if row.where == "references":
                    self.assertTrue((tool.ROOT / row.path).is_file())
                elif row.where == "remeshed":
                    self.assertIn(row.path, remeshed)
                else:
                    self.assertEqual(row.where, "repository")
        self.assertLessEqual(set(tool.GRADIENTS), set(tool.ROWS))


if __name__ == "__main__":
    unittest.main()
