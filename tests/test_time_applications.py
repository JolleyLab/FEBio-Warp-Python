# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The comparison of `tools/time_applications.py`, the timing half of the pin
gate (docs/compatibility.md, "Version policy"), on records made up here: it
runs nothing.

    same     two pins with the same counts and walls within the spread: no flag
    counts   a count that differs, between the files or between runs of one
    slower   a median wall time, analysis time or time outside the solver
             slower than the allowance:
             the spread of the runs before, at most 5 % of the median
    missing  an input in one file only, a run that failed, a record that
             is not there
    loaded   a run on a loaded host, before or after it, and one whose load
             is unknown
    inputs   every input of the gate is public: in references/ or the FEBio
             model repository
"""

import importlib.util
import pathlib
import subprocess
import unittest
from unittest import mock

TOOL = pathlib.Path(__file__).resolve().parents[1] / "tools" / "time_applications.py"
_spec = importlib.util.spec_from_file_location("time_applications", TOOL)
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

COUNTS = dict(steps=130, iterations=811, reformations=167, factorizations=167, back_solves=840, failed_steps=29)


def record(walls, analyses=87, name="Parametric_Mitral", analysis=3.3, **changes):
    runs = [
        dict(
            COUNTS,
            input=name,
            wall=w,
            seconds_analysis=analysis,
            analyses=analyses,
            host_load_before=0.1,
            host_load_after=0.1,
            **changes,
        )
        for w in walls
    ]
    return {"commit": "abc1234", "versions": {"warp-lang": "1.20.1"}, "runs": runs}


class Compare(unittest.TestCase):
    def test_the_same_counts_within_the_spread_raise_no_flag(self):
        _, flags = tool.compare(record([18.2, 18.1, 18.2]), record([18.3, 18.2, 18.0]))
        self.assertEqual(flags, [])

    def test_a_count_that_differs_is_flagged(self):
        _, flags = tool.compare(record([18.2, 18.1, 18.2]), record([18.2, 18.1, 18.2], analyses=113))
        self.assertEqual(flags, ["Parametric_Mitral: the counts differ"])
        moving = record([18.2, 18.1])
        moving["runs"][1]["iterations"] += 1
        _, flags = tool.compare(moving, moving)
        self.assertEqual(flags, ["Parametric_Mitral: the counts differ"])

    def test_a_median_slower_than_the_spread_is_flagged(self):
        lines, flags = tool.compare(record([18.0, 18.1, 18.2]), record([18.6, 18.5, 18.7]))
        self.assertEqual(flags, ["Parametric_Mitral: wall 0.50 s slower, beyond the allowance (0.20 s)"])
        self.assertIn("+2.8 %", lines[-1])

    def test_one_slow_run_before_does_not_hide_a_slowdown(self):
        # The spread before is 4.70 s; the allowance is 5 % of 42.30 s, 2.115 s.
        _, flags = tool.compare(record([42.10, 42.30, 46.80]), record([47.0, 46.9, 47.1]))
        self.assertEqual(flags, ["Parametric_Mitral: wall 4.70 s slower, beyond the allowance (2.11 s)"])
        self.assertEqual(tool.compare(record([42.10, 42.30, 46.80]), record([43.9, 44.0, 44.1]))[1], [])

    def test_a_slower_analysis_is_flagged(self):
        _, flags = tool.compare(record([18.1, 18.2], analysis=3.3), record([18.1, 18.2], analysis=3.8))
        self.assertEqual(flags, ["Parametric_Mitral: analysis 0.50 s slower, beyond the allowance (0.00 s)"])

    def test_an_input_in_one_file_and_a_failed_run_are_flagged(self):
        after = record([18.1])
        after["runs"] += record([12.9], name="tv_small_deploy")["runs"]
        after["runs"].append({"input": "Dilation_Mitral", "error": "exit 1: ..."})
        _, flags = tool.compare(record([18.1]), after)
        self.assertEqual(
            flags, ["tv_small_deploy: runs in only one of the files", "runs that failed after: Dilation_Mitral"]
        )

    def test_a_run_on_a_loaded_host_is_flagged(self):
        flagged = ["after: the host was loaded during runs of Parametric_Mitral; the times do not count"]
        for when in ("host_load_before", "host_load_after"):
            with self.subTest(when=when):
                loaded = record([18.1, 18.2])
                loaded["runs"][1][when] = 1.25
                self.assertEqual(tool.compare(record([18.1, 18.2]), loaded)[1], flagged)
                loaded["runs"][1][when] = 0.4
                self.assertEqual(tool.compare(record([18.1, 18.2]), loaded)[1], [])

    def test_a_load_that_could_not_be_read_is_unknown(self):
        for unread in ({"host_load_after": None}, {"host_load_before": None}):
            with self.subTest(unread=unread):
                after = record([18.1, 18.2])
                after["runs"][0].update(unread)
                self.assertEqual(
                    tool.compare(record([18.1, 18.2]), after)[1],
                    [
                        "after: the host load is unknown for runs of Parametric_Mitral; the times are not shown to be alone"
                    ],
                )

    def test_a_missing_record_is_a_clear_exit(self):
        with self.assertRaisesRegex(SystemExit, "no record"):
            tool.main(["compare", "/nonexistent/before.json", "/nonexistent/after.json"])

    def test_a_linear_preset_goes_to_each_run(self):
        """--linear-preset NAME takes the place of the linear solver "cudss"
        in measure_newton.py's command, and without it the command is as before."""
        done = subprocess.CompletedProcess([], 0, stdout='{"wall": 1.0}\n', stderr="")
        with (
            mock.patch.object(tool, "input_path", return_value=pathlib.Path("x.feb")),
            mock.patch.object(tool.subprocess, "run", return_value=done) as called,
        ):
            tool.run_one("tv_small_deploy", "cuda:0", "fp64-lazy")
            tool.run_one("tv_small_deploy", "cuda:0")
        with_preset, without = (c.args[0][4:] for c in called.call_args_list)
        self.assertEqual(with_preset, ["input", "--linear-preset", "fp64-lazy", "--preset", "febio_warp"])
        self.assertEqual(without, ["input", "cudss", "--preset", "febio_warp"])
        with self.assertRaises(SystemExit):
            tool.main(["run", "out.json", "--linear-preset", "fp16"])

    def test_a_module_setting_goes_to_each_run(self):
        """--set PATH=VALUE goes to measure_newton.py's command as --set, in order."""
        done = subprocess.CompletedProcess([], 0, stdout='{"wall": 1.0}\n', stderr="")
        with (
            mock.patch.object(tool, "input_path", return_value=pathlib.Path("x.feb")),
            mock.patch.object(tool.subprocess, "run", return_value=done) as called,
        ):
            tool.run_one("tv_small_deploy", "cuda:0", None, ["a.B=1", "c.D=x"])
        self.assertEqual(called.call_args.args[0][-4:], ["--set", "a.B=1", "--set", "c.D=x"])

    def test_the_seconds_outside_the_solver_are_compared(self):
        """Where both files keep the seconds outside the solver, their medians
        are shown and a slower median is flagged like the wall time; a file
        made before they were kept shows none and raises no flag for them."""
        before = record([10.0, 10.1, 10.2], seconds_outside_solver=4.0)
        lines, flags = tool.compare(before, record([10.0, 10.1, 10.2], seconds_outside_solver=4.0))
        self.assertIn("| 4.00 | 4.00 |", lines[-1])
        self.assertEqual(flags, [])
        _, flags = tool.compare(before, record([10.0, 10.1, 10.2], seconds_outside_solver=4.5))
        self.assertEqual(len(flags), 1)
        self.assertIn("outside 0.50 s slower", flags[0])
        lines, flags = tool.compare(record([10.0, 10.1, 10.2]), before)
        self.assertIn("| - | - |", lines[-1])
        self.assertEqual(flags, [])

    def test_every_input_is_public(self):
        for name, (where, path) in tool.INPUTS.items():
            with self.subTest(name=name):
                self.assertIn(where, ("references", "repository"))
                if where == "references":
                    self.assertTrue((tool.ROOT / path).is_file(), path)
                else:
                    self.assertEqual(tool.input_path(name, {"FEBIO_MODEL_REPOSITORY": "/r"}).parts[:2], ("/", "r"))
        with self.assertRaises(SystemExit):
            tool.input_path("Dilation_Mitral", {})


if __name__ == "__main__":
    unittest.main()
