# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The suite scoreboard (tools/suite_scoreboard.py): how it classifies a row.

Without the suite: the five results of a row from made-up numbers, the reading
of the suite's file of stored values from a file of the same shape, and the
list of changes between two runs.

With a checkout of the FEBio test suite (FEBIO_TEST_SUITE; written against
commit 986005f, values of FEBio 4.13.0 as stored there): three fast inputs
through the whole path, one of each kind that does not depend on the solver
strategy. di01 is run by full Newton in FEBio and must come out as "counts";
oi06 has no stored values; ar01 needs mesh adaptation and is not runnable.
"""

import contextlib
import importlib.util
import io
import os
import pathlib
import tempfile
import time
import unittest
from unittest import mock

from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

ROOT = pathlib.Path(__file__).resolve().parents[1]
SUITE = os.environ.get("FEBIO_TEST_SUITE")

# tools/ is not a package: load the script as a module.
_spec = importlib.util.spec_from_file_location("suite_scoreboard", ROOT / "tools" / "suite_scoreboard.py")
scoreboard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scoreboard)

STORED = {"aa01": (10, 30, 2.0)}


def ran(name="aa01", steps=10, iterations=30, norm=2.0, **more):
    return {"name": name, "runnable": True, "steps": steps, "iterations": iterations, "norm": norm, **more}


class Classification(unittest.TestCase):
    def result(self, row, tolerance=1e-4):
        scoreboard.classify(row, STORED, tolerance)
        return row["result"]

    def test_counts_needs_steps_iterations_and_norm(self):
        self.assertEqual(self.result(ran()), "counts")
        self.assertEqual(self.result(ran(norm=2.0 * (1 + 5e-5))), "counts")

    def test_norm_when_the_path_differs(self):
        self.assertEqual(self.result(ran(iterations=31)), "norm")
        self.assertEqual(self.result(ran(steps=11)), "norm")

    def test_differs_when_the_norm_is_off_whatever_the_counts(self):
        row = ran(norm=2.0 * (1 + 2e-4))
        self.assertEqual(self.result(row), "differs")
        self.assertAlmostEqual(row["norm_error"], 2e-4, places=12)
        self.assertEqual(row["febio"], [10, 30, 2.0])
        self.assertEqual(self.result(ran(norm=2.0 * (1 + 2e-4), iterations=31)), "differs")
        # The tolerance is the option --norm-tolerance.
        self.assertEqual(self.result(ran(norm=2.0 * (1 + 2e-4)), tolerance=1e-3), "counts")

    def test_failed_and_unstored(self):
        self.assertEqual(self.result({"name": "aa01", "runnable": True, "error": "RuntimeError: x"}), "failed")
        self.assertEqual(self.result(ran(name="zz99")), "unstored")

    def test_a_stored_norm_of_zero_does_not_divide_by_zero(self):
        row = ran(name="bb01", norm=0.0)
        scoreboard.classify(row, {"bb01": (10, 30, 0.0)}, 1e-4)
        self.assertEqual(row["result"], "counts")


class StoredValues(unittest.TestCase):
    def test_reads_steps_iterations_and_norm(self):
        """The shape of code/linuxGoldStandards.py: the second, third and
        seventh entries of each list. Entries of another shape are left out."""
        with tempfile.TemporaryDirectory() as tmp:
            (pathlib.Path(tmp) / "code").mkdir()
            (pathlib.Path(tmp) / "code" / "linuxGoldStandards.py").write_text(
                "stds = {\n"
                " 'aa01': ['Normal', 10, 30, 30, 0, 0, 1.5e-2],\n"
                " 'bb02': ['Normal', 5, 12, 12, 0, 0, 7],\n"
                " 'cc03': ['Normal', 'x'],\n"
                "}\n"
            )
            self.assertEqual(scoreboard.stored_values(tmp), {"aa01": (10, 30, 0.015), "bb02": (5, 12, 7.0)})


class Changes(unittest.TestCase):
    def changes(self, rows, before):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            scoreboard.print_changes(rows, {"rows": before})
        return out.getvalue()

    def test_lists_what_moved(self):
        before = [{"name": "aa01", "runnable": False}, {**ran("bb02"), "result": "norm"}]
        now = [{**ran("aa01"), "result": "counts"}, {**ran("bb02"), "result": "norm"}]
        text = self.changes(now, before)
        self.assertIn("aa01    not runnable -> counts", text)
        self.assertNotIn("bb02", text)

    def test_a_coverage_only_run_compares_what_both_have(self):
        """--no-run rows have no result: against a full run only the change
        of runnable is listed, not every row."""
        before = [{**ran("aa01"), "result": "counts"}, {"name": "bb02", "runnable": False}]
        now = [{"name": "aa01", "runnable": True}, {"name": "bb02", "runnable": True}]
        text = self.changes(now, before)
        self.assertNotIn("aa01", text)
        self.assertIn("bb02    not runnable -> runnable", text)


class LostGround(unittest.TestCase):
    """--compare is a gate: the rows that lose ground are returned, and main
    exits with 1 when there are any."""

    def lost(self, rows, before):
        with contextlib.redirect_stdout(io.StringIO()):
            return scoreboard.print_changes(rows, {"rows": before})

    def test_each_move(self):
        cases = {
            ("counts", "norm"): None,  # a count moves with round-off (sh58 on CUDA)
            ("norm", "counts"): None,
            ("not runnable", "counts"): None,
            ("differs", "counts"): None,
            ("failed", "differs"): None,
            ("counts", "differs"): "no longer agrees",
            ("norm", "failed"): "no longer agrees",
            ("counts", "not runnable"): "refused",
            ("unstored", "not runnable"): "refused",
            ("runnable", "not runnable"): "refused",
            ("unstored", "failed"): "no longer runs",
            ("differs", "failed"): "no longer runs",
        }
        for (was, now), why in cases.items():
            self.assertEqual(scoreboard.regression(was, now), why, msg=f"{was} -> {now}")

    def test_returns_the_rows_that_lost_ground(self):
        before = [
            {**ran("aa01"), "result": "counts"},
            {**ran("bb02"), "result": "counts"},
            {**ran("cc03"), "result": "unstored"},
            {**ran("dd04"), "result": "counts"},
        ]
        now = [
            {**ran("aa01"), "result": "norm"},
            {"name": "bb02", "runnable": False, "missing": ["material: x"]},
            {**ran("cc03"), "result": "unstored"},
            {**ran("dd04"), "result": "differs"},
        ]
        lost = self.lost(now, before)
        self.assertEqual(
            lost,
            [("bb02", "counts", "not runnable", "refused"), ("dd04", "counts", "differs", "no longer agrees")],
        )

    def test_a_coverage_only_run_loses_ground_only_by_a_refusal(self):
        before = [{**ran("aa01"), "result": "counts"}, {**ran("bb02"), "result": "differs"}]
        now = [{"name": "aa01", "runnable": True}, {"name": "bb02", "runnable": False}]
        self.assertEqual(self.lost(now, before), [("bb02", "differs", "not runnable", "refused")])

    def test_inputs_left_out_by_only_are_not_lost(self):
        before = [{**ran("aa01"), "result": "counts"}, {**ran("bb02"), "result": "counts"}]
        self.assertEqual(self.lost([{**ran("aa01"), "result": "counts"}], before), [])


class TimeLimits(unittest.TestCase):
    """The time limit of a run, by the alarm signal or, on Windows, by a
    timer thread: a run past it is a row that failed, and the solvers left
    are not tried; a run within it leaves nothing to be raised later."""

    def row(self, solve, limit=1):
        row = {"name": "aa01", "runnable": True}
        with mock.patch.object(scoreboard, "solve", solve):
            scoreboard.run_input(row, "aa01.feb", STORED, "cpu", 1e-4, limit)
        return row

    def test_a_run_past_the_limit_failed(self):
        tried = []

        def endless(path, device, linear_solver):
            tried.append(linear_solver)
            stop = time.monotonic() + 30
            while time.monotonic() < stop:
                pass

        row = self.row(endless)
        self.assertEqual((row["result"], row["error"], tried), ("failed", "TimeLimit: over 1 s", ["direct"]))
        self.assertLess(row["seconds"], 10)

    def test_a_run_within_the_limit_is_left_alone(self):
        row = self.row(lambda *_: (10, 30, 2.0), limit=1)
        self.assertEqual(row["result"], "counts")
        stop = time.monotonic() + 1.5  # past the limit: nothing is raised here
        while time.monotonic() < stop:
            pass


@unittest.skipUnless(SUITE, "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite")
class OnTheSuite(unittest.TestCase):
    def test_three_fast_inputs(self):
        verify = pathlib.Path(SUITE) / "Verify"
        paths = [verify / f"{name}.feb" for name in ("ar01", "di01", "oi06")]
        rows, others = scoreboard.inspect_inputs(paths, "solid")
        self.assertFalse(others)
        rows = {r["name"]: r for r in rows}
        self.assertFalse(rows["ar01"]["runnable"])
        self.assertTrue(rows["ar01"]["missing"])
        stored = scoreboard.stored_values(SUITE)
        # FEBio 4.13.0, as the suite stores it: 10 steps, 30 iterations.
        self.assertEqual(stored["di01"][:2], (10, 30))
        for name in ("di01", "oi06"):
            self.assertTrue(rows[name]["runnable"], msg=name)
            self.assertEqual(rows[name]["missing"], [])
            scoreboard.run_input(rows[name], verify / f"{name}.feb", stored, DEVICE, 1e-4, 600)
        # Three iterations in each of ten steps, none near a tolerance: the
        # counts are compared exactly, on either device.
        self.assertEqual(rows["di01"]["result"], "counts")
        self.assertEqual((rows["di01"]["steps"], rows["di01"]["iterations"]), (10, 30))
        # The suite stores the norm of this problem to 8 digits (measured 3e-8).
        self.assertLess(rows["di01"]["norm_error"], 1e-6)
        self.assertEqual(rows["oi06"]["result"], "unstored")

    def test_module_filter(self):
        """An input of another module is left out and counted."""
        verify = pathlib.Path(SUITE) / "Verify"
        rows, others = scoreboard.inspect_inputs([verify / "di01.feb"], "biphasic")
        self.assertEqual(rows, [])
        self.assertEqual(dict(others), {"module solid": 1})


if __name__ == "__main__":
    unittest.main()
