# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""tools/ab_sweep.py: the A/B sweep of the small inputs (docs/design/testing.md, TT11).

`compare` is tested on records made up here: lost and gained inputs, counts
that differ, the end-state flags, and the judgement against an arm's own
spread. `run` is tested once for real, on two of the smallest inputs on the
CPU (a few seconds), as each input runs in a process of its own.
"""

import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "ab_sweep.py"

_spec = importlib.util.spec_from_file_location("ab_sweep", TOOL)
ab_sweep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ab_sweep)

#: Two of the smallest inputs, about half a second each on the CPU.
TINY = ("bk_initial_velocity", "bk_initial_velocity_damped")


def finished(steps=10, iterations=30, analyses=2, wall=1.0, **more):
    guard = dict.fromkeys(ab_sweep.GUARD, 0)
    return dict(
        outcome="finished",
        steps=steps,
        iterations=iterations,
        failed_steps=0,
        analyses=analyses,
        factorizations=iterations,
        wall=wall,
        seconds_analysis=0.1,
        guard=guard,
        **more,
    )


def write(folder, name, inputs, states=None, **head):
    """A record of `run` with these inputs, and its states ({input: u})."""
    path = pathlib.Path(folder) / f"{name}.json"
    record = dict(
        arm={"set": [], "checkout": None}, commit="abc1234", devices=["cpu"], shared=False, seconds=1.0, inputs=inputs
    )
    record.update(head)
    path.write_text(json.dumps(record))
    folder_states = path.with_suffix(".states")
    folder_states.mkdir(exist_ok=True)
    for input_name, u in (states or {}).items():
        np.savez_compressed(folder_states / f"{input_name}.npz", u=u)
    return path


class Compare(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.u = np.arange(12.0).reshape(4, 3) + 1.0

    def test_refinement_counters(self):
        """FP32's refinement: slow_refinements is a count of the guard, contraction_max a measure (its largest)."""
        x, y = finished(), finished()
        x["guard"].update(slow_refinements=3, contraction_max=0.2)
        y["guard"].update(slow_refinements=5, contraction_max=0.9)
        a = write(self.folder, "a", {"one": x}, {"one": self.u})
        b = write(self.folder, "b", {"one": y}, {"one": self.u})
        rows, (lines, _) = self.compare(a, b)
        self.assertEqual(rows["one"]["guard"], {"slow_refinements": (3, 5)})
        text = "\n".join(lines)
        self.assertIn("| slow_refinements | 3 | 5 |", text)
        self.assertIn("| contraction_max | 0.2 | 0.9 |", text)

    def compare(self, a, b):
        rows = ab_sweep.classify(json.loads(a.read_text()), json.loads(b.read_text()), str(a), str(b))
        return rows, ab_sweep.table(json.loads(a.read_text()), json.loads(b.read_text()), rows)

    def test_lost_gained_and_counts(self):
        stopped = dict(outcome="stopped", stopped="SolveError: no convergence")
        a = write(
            self.folder,
            "a",
            {"one": finished(), "two": stopped, "three": finished(), "four": finished()},
            {"one": self.u, "three": self.u, "four": self.u},
        )
        b = write(
            self.folder,
            "b",
            {"one": stopped, "two": finished(), "three": finished(iterations=31), "four": finished()},
            {"two": self.u, "three": self.u, "four": self.u},
        )
        rows, (lines, findings) = self.compare(a, b)
        self.assertIn("lost", rows["one"])
        self.assertIn("gained", rows["two"])
        self.assertEqual(rows["three"]["counts"], {"iterations": (30, 31), "factorizations": (30, 31)})
        self.assertNotIn("counts", {k for k, v in rows["four"].items() if v})
        self.assertEqual(rows["four"]["end"], 0.0)
        text = "\n".join(lines)
        self.assertIn("lost 1; gained 1; counts differ 1", text)
        self.assertIn("| three | iterations 30 -> 31; factorizations 30 -> 31 |", text)
        # The lost input and the counts are findings; a gained input is not.
        self.assertEqual(findings, 2)

    def test_end_state_flags(self):
        names = ("same", "small", "medium", "large")
        a = write(self.folder, "a", {n: finished() for n in names}, dict.fromkeys(names, self.u))
        scale = np.linalg.norm(self.u, axis=1).max()
        moved = {}
        for name, relative in zip(names, (0.0, 1e-12, 1e-8, 1e-5)):
            v = self.u.copy()
            v[0, 0] += relative * scale
            moved[name] = v
        b = write(self.folder, "b", {n: finished() for n in names}, moved)
        rows, (lines, findings) = self.compare(a, b)
        self.assertEqual(rows["same"]["end"], 0.0)
        self.assertAlmostEqual(rows["medium"]["end"], 1e-8, delta=1e-12)
        text = "\n".join(lines)
        self.assertRegex(text, r"\| large \| 1e-05 \| > 1e-6 \|")
        self.assertRegex(text, r"\| medium \| 1e-08 \| > 1e-9 \|")
        self.assertRegex(text, r"\| small \| 1e-12 \|  \|")
        # Largest first.
        self.assertLess(text.index("| large |"), text.index("| medium |"))
        # Only the end state over 1e-6 is a finding.
        self.assertEqual(findings, 1)

    def test_identical_records_have_no_finding(self):
        a = write(self.folder, "a", {"one": finished()}, {"one": self.u})
        b = write(self.folder, "b", {"one": finished()}, {"one": self.u})
        _, (lines, findings) = self.compare(a, b)
        self.assertEqual(findings, 0)
        self.assertIn("identical end states: 1 of 1", "\n".join(lines))

    def test_shared_timing_is_marked(self):
        a = write(self.folder, "a", {"one": finished(wall=2.0)}, {"one": self.u}, shared=True)
        b = write(self.folder, "b", {"one": finished(wall=1.0)}, {"one": self.u})
        _, (lines, _) = self.compare(a, b)
        self.assertIn(
            "finished in both (shared: more than one card at a time): A 2.0 s, B 1.0 s (-50.0 %)", "\n".join(lines)
        )


class Load(unittest.TestCase):
    """The pin gate's rules for time (tools/time_applications.py), in a sweep."""

    def test_inputs_on_a_loaded_host_are_named(self):
        folder = tempfile.mkdtemp()
        u = np.ones((2, 3))
        busy = finished(host_load_before=0.1, host_load_after=ab_sweep._time().LOADED + 0.1)
        a = write(
            folder, "a", {"one": busy, "two": finished(host_load_before=0.1, host_load_after=0.1)}, {"one": u, "two": u}
        )
        b = write(folder, "b", {"one": finished(), "two": finished()}, {"one": u, "two": u})
        ra, rb = json.loads(a.read_text()), json.loads(b.read_text())
        lines, _ = ab_sweep.table(ra, rb, ab_sweep.classify(ra, rb, str(a), str(b)))
        self.assertIn("A: the host was loaded during 1 inputs (one); their times do not count", "\n".join(lines))
        self.assertNotIn("B: the host was loaded", "\n".join(lines))
        total = [line for line in lines if line.startswith("total time")]
        self.assertEqual(len(total), 1)
        self.assertIn("of the 1 inputs finished in both, leaving out 1 run on a loaded host", total[0])

    def test_the_timing_rules_load_in_the_parent_only(self):
        # The child that runs an input may be another checkout, whose package
        # tools/time_applications.py need not match: importing the tool must
        # not load it.
        code = (
            "import importlib.util, sys; "
            f"spec = importlib.util.spec_from_file_location('s', {str(TOOL)!r}); "
            "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
            "sys.exit(1 if m._TIME else 0)"
        )
        self.assertEqual(subprocess.run([sys.executable, "-c", code]).returncode, 0)


class Spread(unittest.TestCase):
    """A difference between the arms against the spread of each arm's own runs."""

    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.u = np.ones((4, 3))

    def runs(self, side, values, states=None):
        return [
            write(self.folder, f"{side}{i}", {"x": v}, {"x": s} if s is not None else {})
            for i, (v, s) in enumerate(zip(values, states or [None] * len(values)))
        ]

    def judge(self, a_values, b_values, a_states=None, b_states=None):
        a = self.runs("a", a_values, a_states)
        b = self.runs("b", b_values, b_states)
        runs = {"a": [json.loads(p.read_text()) for p in a], "b": [json.loads(p.read_text()) for p in b]}
        return ab_sweep.spread(runs, [str(p) for p in a], [str(p) for p in b], "x")

    def test_counts_whose_ranges_overlap_are_within_spread(self):
        judged = self.judge(
            [finished(iterations=30), finished(iterations=33)], [finished(iterations=32), finished(iterations=31)]
        )
        self.assertTrue(judged["counts"]["iterations"])
        self.assertTrue(judged["counts"]["steps"])

    def test_counts_apart_are_beyond_spread(self):
        judged = self.judge(
            [finished(iterations=30), finished(iterations=31)], [finished(iterations=35), finished(iterations=36)]
        )
        self.assertFalse(judged["counts"]["iterations"])

    def test_end_state_against_the_arms_own_difference(self):
        near = self.u + 1e-7
        within = self.judge([finished(), finished()], [finished(), finished()], [self.u, near], [self.u + 5e-8, self.u])
        self.assertTrue(within["end"])
        beyond = self.judge(
            [finished(), finished()], [finished(), finished()], [self.u, self.u], [self.u + 1e-4, self.u + 1e-4]
        )
        self.assertFalse(beyond["end"])

    def test_slower_is_judged_by_the_spread_capped_at_five_percent(self):
        # A's spread is 1.0 s, but the allowance is capped at 5 % of A's median (0.525 s): 0.75 s slower is slower.
        self.assertTrue(
            self.judge([finished(wall=10.0), finished(wall=11.0)], [finished(wall=11.2), finished(wall=11.3)])["slower"]
        )
        # Within A's spread (2 %): not slower.
        self.assertFalse(
            self.judge([finished(wall=10.0), finished(wall=10.2)], [finished(wall=10.1), finished(wall=10.2)])["slower"]
        )

    def test_a_lost_input_that_also_stops_in_a_is_within_spread(self):
        stopped = dict(outcome="stopped", stopped="SolveError")
        self.assertTrue(self.judge([finished(), stopped], [stopped, stopped])["lost"])
        self.assertFalse(self.judge([finished(), finished()], [stopped, stopped])["lost"])


class Arguments(unittest.TestCase):
    def test_set_splits_choices_solver_and_module_settings(self):
        chosen, options, modules = ab_sweep.split_settings(
            [
                "contact=febio",
                "linear_solver=cudss-lazy",
                "factor_dtype=float32",
                "refine=1",
                "solvers.linear.cudss.MATCHING=AUTO",
                "beam_retry=febio",
            ]
        )
        self.assertEqual(chosen, {"contact": "febio", "beam_retry": "febio"})
        # The arguments of run, not run choices: what a linear preset expands to.
        self.assertEqual(options, {"linear_solver": "cudss-lazy", "factor_dtype": "float32", "refine": 1})
        self.assertEqual(ab_sweep.split_settings([])[1], {"linear_solver": "auto"})
        self.assertEqual(modules, {"solvers.linear.cudss.MATCHING": "AUTO"})
        self.assertEqual(ab_sweep.split_settings(["x=1.5"])[0], {"x": 1.5})

    def test_deterministic_goes_to_each_input_and_the_record(self):
        """`run --deterministic` asks each input's process for Warp's
        deterministic mode, and the record's arm says so; without it the
        command is as before. Nothing is run: the process is a stand-in."""
        from unittest import mock

        class Done:
            pid, returncode = 0, 0

            def communicate(self, timeout=None):
                return ab_sweep.LINE + json.dumps({"outcome": "finished"}) + "\n", ""

        for deterministic in (True, False):
            with (
                tempfile.TemporaryDirectory() as folder,
                mock.patch.object(ab_sweep, "commit", return_value="abc1234"),
                mock.patch.object(ab_sweep, "gpu_processes", return_value=[]),
                mock.patch.object(ab_sweep.subprocess, "Popen", return_value=Done()) as started,
            ):
                arm = {"set": ["a.B=1"], "checkout": None, "deterministic": deterministic}
                record = ab_sweep.run_arm(
                    arm, [TINY[0]], ["cpu"], os.path.join(folder, "a.json"), say=lambda *a, **k: None
                )
            command = started.call_args.args[0]
            self.assertEqual("--deterministic" in command, deterministic)
            self.assertEqual(command[command.index("--set") + 1], "a.B=1")
            self.assertEqual(record["arm"]["deterministic"], deterministic)

    def test_inputs_by_name_and_pattern(self):
        self.assertEqual(ab_sweep.select(list(TINY), []), sorted(TINY))
        self.assertTrue(all("damped" in n for n in ab_sweep.select([], ["damped"])))
        with self.assertRaises(SystemExit):
            ab_sweep.select(["no_such_input"], [])


class Run(unittest.TestCase):
    """One real sweep: two tiny inputs on the CPU, each in its own process, compared with itself."""

    def test_two_inputs_on_the_cpu(self):
        folder = tempfile.mkdtemp()
        out = os.path.join(folder, "a.json")
        # A path relative to where the tool is called, as from a shell: each input's process runs in the
        # checkout, so the tool must make it absolute.
        done = subprocess.run(
            [sys.executable, str(TOOL), "run", "a.json", "--device", "cpu", "--inputs", ",".join(TINY)],
            capture_output=True,
            text=True,
            cwd=folder,
        )
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        record = json.loads(pathlib.Path(out).read_text())
        self.assertEqual(sorted(record["inputs"]), sorted(TINY))
        self.assertEqual(record["devices"], ["cpu"])
        self.assertIn("warp-lang", record["versions"])
        for name, r in record["inputs"].items():
            self.assertEqual(r["outcome"], "finished", r)
            self.assertEqual(r["preset"], "febio_warp")
            for key in (
                *ab_sweep.COUNTS,
                "wall",
                "norm",
                "largest_u",
                "sha256",
                "guard",
                "gpu_processes_before",
                "host_load_before",
                "host_load_after",
            ):
                self.assertIn(key, r)
            self.assertTrue((pathlib.Path(folder) / "a.states" / f"{name}.npz").exists())
        same = subprocess.run(
            [sys.executable, str(TOOL), "compare", out, out], capture_output=True, text=True, cwd=ROOT
        )
        self.assertEqual(same.returncode, 0, same.stdout + same.stderr)
        self.assertIn("identical end states: 2 of 2", same.stdout)


if __name__ == "__main__":
    unittest.main()
