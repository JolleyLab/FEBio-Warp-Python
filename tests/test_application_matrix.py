# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""tools/application_matrix.py, without a run of an application: what makes a
queue of long runs safe to leave.

    process     a process that passes its time limit, fails or is killed
                gives a result with its reason and the time it reached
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
        self.assertEqual((out["status"], out["exit"]), ("failed", -9))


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
            cell = self.matrix.gradient(ROW, self.where / ROW)
            again = self.matrix.gradient(ROW, self.where / ROW)
        self.assertEqual(cell, again)
        self.assertEqual(moved, [(1e-3, 1.0), (1e-3, -1.0), (1e-4, 1.0)])
        self.assertEqual(cell["status"], "partial")
        steps = cell["parameters"]["c"]["area"]["differences"]
        self.assertLess(steps["0.001"]["relative_error"], 1e-9)
        self.assertIn("no convergence", steps["0.0001"]["failed"])
        self.assertIn("no convergence", tool.short("gradient", cell))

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

    def test_the_step_quoted_is_the_largest_on_the_same_path(self):
        row = {
            "differences": {f"{h:g}": {"same_path": same} for h, same in ((1e-5, True), (1e-3, False), (1e-4, True))}
        }
        self.assertEqual(tool.slope_of(row)[0], "0.0001")
        for d in row["differences"].values():
            d["same_path"] = False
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
