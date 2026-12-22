# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""`plot_stride` of <Control>: which states the plot file has.

The rule and its source are in results.py, PlotStride. FEBio develop at
a2a2bdac (MKL 2024.2 Pardiso, one thread; `febio_dev/`), which the settings a
run has by default follow, on `bk_plot_stride` of
references/small_problems, two steps whose time steps fail and are tried again:

    step 1  plot_stride 3, plot_range 2,-1, a must point at 0.33: of 10 time
            steps the plot file has 2, 4 (the must point), 5 and 8, and not
            the last one
    step 2  plot_stride 4: of 6 time steps 4 and the last one

Where a run fails after a state the stride left out, FEBio writes the state
of the attempt that failed, which is not converged; here the last converged
state is written (docs/design/deviations.md, row 8u).
"""

import json
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run, solve_step
from febio_warp.assembly.system import SolveError
from febio_warp.io import read_feb, read_xplt, write_xplt
from febio_warp.model import Record
from febio_warp.results import PlotStride, Results, StateResult

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
CASE = "bk_plot_stride"


def model_of(strides=None):
    model = read_feb(CASES / "inputs" / f"{CASE}.feb")
    for step, stride in zip(model.steps, strides or (), strict=False):
        step.control.set("plot_stride", stride)
    return model


def written(model, results):
    """The plot file written for the results, read back."""
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / "run.xplt"
        write_xplt(model, results, path)
        return read_xplt(path)


class AgainstFebio(unittest.TestCase):
    def test_the_states_of_the_plot_file(self):
        model = model_of()
        results, states = run(build_system(model, device=DEVICE), keep_states=True)
        # The path is FEBio's: its time steps, failed attempts included.
        reference = json.loads((CASES / "febio_dev" / f"{CASE}.json").read_text())
        times = reference["records"][0]["times"]
        np.testing.assert_allclose(results.times, times, rtol=0, atol=1e-8)  # 9 digits in the log
        self.assertEqual([c.time_steps for c in results.counts], [10, 6])
        self.assertEqual([c.retries for c in results.counts], [7, 2])
        ours, febio = written(model, results), read_xplt(CASES / "febio_dev" / f"{CASE}.xplt")
        # A plot file holds single precision.
        np.testing.assert_allclose(ours.times, febio.times, rtol=0, atol=1e-6)
        self.assertEqual(len(febio.states), 7)
        u, u_febio = (np.stack(p.variable("displacement")) for p in (ours, febio))
        np.testing.assert_allclose(u, u_febio, rtol=0, atol=1e-6 * abs(u_febio).max())
        # Every converged state stays in the results and among the States.
        self.assertEqual((len(results.states), len(states)), (17, 17))

    def test_stride_1_writes_every_state(self):
        model = model_of((1, 1))
        results = run(build_system(model, device=DEVICE))
        self.assertEqual(len(results.states), 17)
        np.testing.assert_allclose(written(model, results).times, results.times, rtol=0, atol=1e-6)

    def stopped(self, after, plot_level="PLOT_MAJOR_ITRS"):
        """The results of a run stopped after `after` converged time steps;
        plot_level is that of step 2."""
        done = []

        def stop(state):
            done.append(state)
            if len(done) == after + 1:  # the state at time zero comes first
                raise KeyboardInterrupt

        model = model_of()
        model.steps[1].control.set("plot_level", plot_level)
        with self.assertRaises(KeyboardInterrupt) as caught:
            run(build_system(model, device=DEVICE), on_state=stop)
        return model, caught.exception.results

    def test_a_run_that_stops_writes_its_last_converged_state(self):
        """Time step 7, which the stride leaves out, is in the partial plot
        file; time step 10, the end of step 1, no longer once step 2 has a state."""
        model, results = self.stopped(7)
        self.assertEqual(len(results.states), 8)
        np.testing.assert_allclose(written(model, results).times, results.times[[0, 2, 4, 5, 7]], rtol=0, atol=1e-6)
        model, results = self.stopped(11)
        np.testing.assert_allclose(written(model, results).times, results.times[[0, 2, 4, 5, 8, 11]], rtol=0, atol=1e-6)

    def test_a_later_step_that_fails_before_its_first_time_step(self):
        """The last converged state is then the end of step 1, which the
        stride leaves out."""

        def solve(system, state, time, *arguments):
            if time > 1.0 + 1e-9:
                raise SolveError("made to fail")
            return solve_step(system, state, time, *arguments)

        for level in ("PLOT_MAJOR_ITRS", "PLOT_FINAL"):
            with self.subTest(level), mock.patch("febio_warp.analysis.steps.solve_step", side_effect=solve):
                model = model_of()
                model.steps[1].control.set("plot_level", level)
                with self.assertRaises(SolveError) as caught:
                    run(build_system(model, device=DEVICE))
                results = caught.exception.results
                self.assertEqual((results.times[-1], len(results.states)), (caught.exception.state.time, 11))
                np.testing.assert_allclose(
                    written(model, results).times, results.times[[0, 2, 4, 5, 8, 10]], rtol=0, atol=1e-6
                )

    def test_a_later_step_whose_level_does_not_write_its_time_step(self):
        """The end of step 1 is not the last converged state either."""
        model, results = self.stopped(11, plot_level="PLOT_FINAL")
        self.assertEqual(len(results.states), 11)
        np.testing.assert_allclose(written(model, results).times, results.times[[0, 2, 4, 5, 8]], rtol=0, atol=1e-6)

    def test_the_single_step_runner(self):
        from febio_warp.analysis.static import run as run_single
        from febio_warp.compiled import compile

        model = read_feb(CASES.parent / "single_element" / "hex8_neo_hookean.feb")
        model.steps[0].control.set("plot_stride", 3)
        results = run_single(compile(model, device=DEVICE), linear_solver="direct")
        n = len(results.states) - 1
        self.assertEqual(n, 10)
        np.testing.assert_allclose(results.times[[0, 3, 6, 9, 10]], [s.time for s in results.plotted])


class Rule(unittest.TestCase):
    """PlotStride alone, on time steps 1 to 7 of a step."""

    def plotted(self, steps=7, must=(), **control):
        marks, results = PlotStride(), Results()
        record = Record("Control", children=[Record(k, value=v) for k, v in control.items()])
        marks.start_step(record)
        for k in range(1, steps + 1):
            state = StateResult(float(k), np.zeros((0, 3)))
            marks.add(state, k, k in must)
            results.states.append(state)
        return [int(s.time) for s in results.plotted]

    def test_the_count_starts_at_nmin(self):
        self.assertEqual(self.plotted(), [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(self.plotted(plot_stride=3), [3, 6, 7])
        self.assertEqual(self.plotted(plot_stride=3, plot_range=np.array([1.0, -1.0])), [1, 4, 7])
        # Also below nmin, and from the end of the step for a negative one: 7 - 2 + 1 = 6.
        self.assertEqual(self.plotted(plot_stride=3, plot_range=np.array([5.0, -1.0])), [2, 5, 7])
        self.assertEqual(self.plotted(plot_stride=4, plot_range=np.array([-2.0, -1.0]), time_steps=7), [2, 6, 7])

    def test_must_points_and_the_last_state(self):
        self.assertEqual(self.plotted(plot_stride=3, must=(4,)), [3, 4, 6, 7])
        # At each moment the last state is written: a partial plot file has it.
        self.assertEqual(self.plotted(plot_stride=3, steps=5), [3, 5])

    def test_other_plot_levels_do_not_read_the_stride(self):
        self.assertEqual(self.plotted(plot_stride=3, plot_level="PLOT_MUST_POINTS"), [1, 2, 3, 4, 5, 6, 7])


class Report(unittest.TestCase):
    def row(self, stride):
        report = inspect_model(model_of((stride, 1)))
        return report, next(e for e in report.entries if e.febio_name == "plot_stride")

    def test_the_stride_is_followed(self):
        self.assertEqual((self.row(1)[1].status, self.row(1)[1].note), ("implemented", ""))
        self.assertEqual(self.row(3)[1].status, "implemented")

    def test_a_stride_below_1_is_refused(self):
        """FEAnalysis::Init returns false for it."""
        report, row = self.row(0)
        self.assertFalse(report.runnable)
        self.assertIn("below 1", row.note)


if __name__ == "__main__":
    unittest.main()
