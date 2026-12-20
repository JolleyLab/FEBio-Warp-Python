# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The comparison of `tools/time_applications.py`, the timing half of the pin
gate (docs/compatibility.md, "Version policy"), on records made up here: it
runs nothing.

    same     two pins with the same counts and walls within the spread: no flag
    counts   a count that differs, between the files or between runs of one
    slower   a median slower than the spread of the runs before
    missing  an input in one file only, and a run that failed
    loaded   a run that started on a loaded host
    inputs   every input of the gate is public: in references/ or the FEBio
             model repository
"""

import importlib.util
import pathlib
import unittest

TOOL = pathlib.Path(__file__).resolve().parents[1] / "tools" / "time_applications.py"
_spec = importlib.util.spec_from_file_location("time_applications", TOOL)
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

COUNTS = dict(steps=130, iterations=811, reformations=167, factorizations=167, back_solves=840, failed_steps=29)


def record(walls, analyses=87, name="Parametric_Mitral", **changes):
    runs = [dict(COUNTS, input=name, wall=w, seconds_analysis=3.3, analyses=analyses, **changes) for w in walls]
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
        self.assertEqual(len(flags), 1)
        self.assertIn("slower, beyond the spread before (0.20 s)", flags[0])
        self.assertIn("+2.8 %", lines[-1])

    def test_an_input_in_one_file_and_a_failed_run_are_flagged(self):
        after = record([18.1])
        after["runs"] += record([12.9], name="tv_small_deploy")["runs"]
        after["runs"].append({"input": "Dilation_Mitral", "error": "exit 1: ..."})
        _, flags = tool.compare(record([18.1]), after)
        self.assertEqual(
            flags, ["tv_small_deploy: runs in only one of the files", "runs that failed after: Dilation_Mitral"]
        )

    def test_a_run_on_a_loaded_host_is_flagged(self):
        loaded = record([18.1, 18.2])
        loaded["runs"][1]["host_load_before"] = 1.25
        _, flags = tool.compare(record([18.1, 18.2]), loaded)
        self.assertEqual(flags, ["after: the host was loaded before runs of Parametric_Mitral; the times do not count"])
        loaded["runs"][1]["host_load_before"] = 0.1
        self.assertEqual(tool.compare(record([18.1, 18.2]), loaded)[1], [])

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
