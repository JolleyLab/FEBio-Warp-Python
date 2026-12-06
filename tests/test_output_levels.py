# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""`plot_level` and `output_level` of each step: which states go to the plot
file and which to the log (analysis/steps.py, `run`; Results.log_states;
Handoff AD3).

FEBio (our reading of FEBioModel::WritePlot and WriteData,
FEBioLib/FEBioModel.cpp, at e4df3f8): each event reads the level of the step
that runs. PLOT_STEP_FINAL writes at CB_STEP_SOLVED, once per step;
PLOT_FINAL at CB_SOLVED, once when the whole run ends, with the last step's
level. OUTPUT_MAJOR_ITRS writes a log record at CB_INIT and at every
converged time step; OUTPUT_FINAL once at CB_SOLVED. The state at time zero:
in a run of several steps it is written when the first step is activated,
whatever plot_zero_state and plot_range.

Seen with FEBio 4.13.0 at e4df3f8 (MKL 2024.2 Pardiso, one thread; the skyline
build writes the same states and records) on
the four `bk_levels_*` inputs of references/small_problems, two static steps
(times 0 to 1 in 5 time steps, 1 to 2 in 4); states of FEBio's plot file
and records of its log and of its data file (file=):

    both PLOT_STEP_FINAL, OUTPUT_FINAL,   plot 0, 1, 2; log and file one
      plot_zero_state 0 and 1             record, at 2
    PLOT_STEP_FINAL + OUTPUT_MAJOR_ITRS,  plot 0, 1, 1.25, 1.5, 1.75, 2;
      then PLOT_MAJOR_ITRS + OUTPUT_FINAL log 0, 0.2, ..., 1, then 2
    both PLOT_FINAL, OUTPUT_MAJOR_ITRS    plot 0, 2; log every time step

The TPVR inputs of model repository project 152 ask for PLOT_STEP_FINAL and
OUTPUT_FINAL in all three steps.
"""

import hashlib
import json
import pathlib
import tempfile
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.io import read_feb
from febio_warp.io.xplt import read_xplt
from febio_warp.output.logdata import read_data_file, write_logfile

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
LEVEL_CASES = ("bk_levels_step_final_zero0", "bk_levels_step_final_zero1", "bk_levels_mixed", "bk_levels_final")


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


class ReportTests(unittest.TestCase):
    def test_the_levels_are_read(self):
        for case in LEVEL_CASES:
            _, model = load(case)
            report = inspect_model(model)
            with self.subTest(case):
                self.assertTrue(report.runnable, report.missing())
                levels = [e for e in report.entries if e.febio_name.startswith(("plot_level", "output_level"))]
                self.assertEqual(len(levels), 4)
                self.assertTrue(all(e.status == "implemented" for e in levels))

    def test_levels_not_built(self):
        _, model = load("bk_levels_final")
        model.steps[0].control.set("plot_level", "PLOT_MINOR_ITRS")
        model.steps[1].control.set("output_level", "OUTPUT_MINOR_ITRS")
        report = inspect_model(model)
        self.assertEqual([e.febio_name for e in report.missing()], ["plot_level PLOT_MINOR_ITRS"])
        row = next(e for e in report.entries if e.febio_name == "output_level OUTPUT_MINOR_ITRS")
        self.assertEqual(row.status, "no effect here")


class FebioAgreementTests(unittest.TestCase):
    def check(self, case):
        ref, model = load(case)
        results = run(build_system(model, device=DEVICE))
        febio_plot = [s.time for s in read_xplt(CASES / "febio" / f"{case}.xplt").states]
        np.testing.assert_allclose(results.times, febio_plot, rtol=0, atol=1e-6)  # single precision
        record = ref["records"][0]
        logged = [s.time for s in results.logged]
        np.testing.assert_allclose(logged, record["times"], rtol=0, atol=1e-12)
        # The values of the records, at FEBio's times, to 1e-9 of the largest.
        mine = np.stack([s.displacement[np.array(record["items"]) - 1] for s in results.logged])
        values = np.array(record["values"])
        np.testing.assert_allclose(mine, values, rtol=0, atol=1e-9 * abs(values).max())
        # The data file of the second record, against FEBio's.
        febio_file = read_data_file(CASES / "febio" / f"{case}.files" / "levels_x1.txt")
        with tempfile.TemporaryDirectory() as folder:
            write_logfile(model, results, pathlib.Path(folder) / f"{case}.log")
            written = read_data_file(pathlib.Path(folder) / "levels_x1.txt")
        self.assertEqual([round(t, 9) for _, t, *_ in written], [round(t, 9) for _, t, *_ in febio_file])
        for (_, _, _, items, rows), (_, _, _, febio_items, febio_rows) in zip(written, febio_file, strict=True):
            np.testing.assert_array_equal(items, febio_items)
            np.testing.assert_allclose(rows, febio_rows, rtol=0, atol=1e-6 * abs(febio_rows).max())
        return febio_plot, record["times"]

    def test_step_final_without_the_zero_state_flag(self):
        """plot_zero_state 0 in both steps: FEBio still writes time zero."""
        plot, log = self.check("bk_levels_step_final_zero0")
        self.assertEqual((len(plot), len(log)), (3, 1))

    def test_step_final_with_the_zero_state_flag(self):
        plot, log = self.check("bk_levels_step_final_zero1")
        self.assertEqual((len(plot), len(log)), (3, 1))

    def test_levels_that_differ_by_step(self):
        """Each step's own levels, with a time stepper."""
        plot, log = self.check("bk_levels_mixed")
        self.assertEqual((len(plot), len(log)), (6, 7))

    def test_plot_final(self):
        plot, log = self.check("bk_levels_final")
        self.assertEqual((len(plot), len(log)), (2, 10))

    def test_kept_states_do_not_follow_the_plot_level(self):
        """The device States a run keeps (for a restart or the adjoint) are
        every converged time step, whatever the plot level."""
        _, model = load("bk_levels_step_final_zero0")
        results, states = run(build_system(model, device=DEVICE), keep_states=True)
        self.assertEqual(len(results.states), 3)
        self.assertEqual(len(states), 10)

    def test_must_points_without_a_time_stepper(self):
        """FEBio's isMustPoint needs a time controller, so PLOT_MUST_POINTS
        and OUTPUT_MUST_POINTS write nothing in a step without one: the
        plot has the state at time zero only, and the log no record (seen
        with FEBio 4.13.0 by the review of December 6, 2026). The
        iterations of every time step are counted all the same."""
        _, model = load("bk_levels_final")
        for step in model.steps:
            step.control.set("plot_level", "PLOT_MUST_POINTS")
            step.control.set("output_level", "OUTPUT_MUST_POINTS")
        results = run(build_system(model, device=DEVICE))
        self.assertEqual(list(results.times), [0.0])
        self.assertEqual(results.logged, [])
        self.assertEqual(len(results.iterations), 9)

    def test_output_never_in_one_step(self):
        """OUTPUT_NEVER in the first step, OUTPUT_MAJOR_ITRS in the second:
        records at the second step's time steps only, and the report says
        the level is followed."""
        _, model = load("bk_levels_final")
        model.steps[0].control.set("output_level", "OUTPUT_NEVER")
        row = next(e for e in inspect_model(model).entries if e.febio_name == "output_level OUTPUT_NEVER")
        self.assertEqual((row.status, row.note), ("implemented", "no record in this step"))
        results = run(build_system(model, device=DEVICE))
        np.testing.assert_allclose([s.time for s in results.logged], [1.25, 1.5, 1.75, 2.0], rtol=0, atol=1e-12)


class SingleStepRunnerTests(unittest.TestCase):
    """The single-step runner (compiled.py `compile` and analysis/static.py
    `run`), which shares the coverage report, follows the same levels."""

    def solve(self, plot_level, output_level="OUTPUT_MAJOR_ITRS"):
        from febio_warp.analysis.static import run as run_single
        from febio_warp.compiled import compile

        model = read_feb(CASES.parent / "single_element" / "hex8_neo_hookean.feb")
        self.assertIsNone(model.steps[0].control.child("time_stepper"))
        model.steps[0].control.set("plot_level", plot_level)
        model.steps[0].control.set("output_level", output_level)
        return run_single(compile(model, device=DEVICE), linear_solver="direct")

    def test_step_final(self):
        every = self.solve("PLOT_MAJOR_ITRS")
        final = self.solve("PLOT_STEP_FINAL", "OUTPUT_FINAL")
        self.assertEqual(list(final.times), [0.0, every.times[-1]])
        self.assertEqual([s.time for s in final.logged], [every.times[-1]])
        self.assertEqual(final.iterations, every.iterations)
        self.assertEqual(len(every.iterations), len(every.states) - 1)
        np.testing.assert_array_equal(final.states[-1].displacement, every.states[-1].displacement)

    def test_must_points_without_a_time_stepper(self):
        results = self.solve("PLOT_MUST_POINTS")
        self.assertEqual(list(results.times), [0.0])
        self.assertGreater(len(results.iterations), 0)


if __name__ == "__main__":
    unittest.main()
