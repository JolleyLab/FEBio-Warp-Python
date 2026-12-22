# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The record of a run file's run and the gradient guard (src/febio_warp/run_record.py),
the count of time step sizes taken from an iteration count
(analysis/static.py, `TimeStepController.auto`), and the guard in the
gradient sweep (docs/design/run_path.md, section 2)."""

import json
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401
from three_step_case import JUMP, command, edit_by_hand, three_steps

from febio_warp.analysis.choices import linear_settings
from febio_warp.io import read_feb
from febio_warp.results import StepCounts
from febio_warp.run_record import DIRECT, add_block, gradient_refusals, step_values
from febio_warp.runfile import sha256

ROOT = pathlib.Path(__file__).resolve().parents[1]
RETRY = ROOT / "references" / "small_problems" / "inputs" / "bm_retry_one_element.feb"
ON_GPU = str(DEVICE).startswith("cuda")


class Controller(unittest.TestCase):
    """Which sizes `auto` counts as taken from an iteration count."""

    def controller(self, dt0=0.01, tend=1.0, curve=None, **values):
        from febio_warp.analysis.static import TimeStepController
        from febio_warp.model.model import Record

        record = Record("time_stepper")
        for name, value in {"opt_iter": 10, "dtmin": 0.001, "dtmax": 0.05, **values}.items():
            record.set(name, value)
        model = None
        if curve is not None:
            record.child("dtmax").attrs["lc"] = "1"
            points = np.asarray(curve)
            controller = mock.Mock(points=points, value=lambda t: float(np.interp(t, points[:, 0], points[:, 1])))
            model = mock.Mock(load_controller=lambda _: controller)
        return TimeStepController(record, model, dt0, tend)

    def test_the_first_size_is_the_inputs(self):
        c = self.controller()
        self.assertEqual((c.auto(0, 0.0, 0.01), c.sizes_from_iterations), (0.01, 0))

    def test_growth_and_reduction_are_counted(self):
        c = self.controller()
        self.assertGreater(c.auto(5, 0.01, 0.01), 0.01)
        self.assertEqual(c.sizes_from_iterations, 1)
        self.assertLess(c.auto(40, 0.03, 0.01), 0.018)
        self.assertEqual(c.sizes_from_iterations, 2)

    def test_dtmax_sets_the_size(self):
        c = self.controller(dt0=0.05)
        self.assertEqual((c.auto(5, 0.05, 0.05), c.sizes_from_iterations), (0.05, 0))
        self.assertLess(c.auto(40, 0.1, 0.05), 0.05)  # below it again, by the count
        self.assertEqual(c.sizes_from_iterations, 1)

    def test_a_load_curve_on_dtmax_and_its_must_points(self):
        c = self.controller(dt0=0.05, curve=[[0.0, 0.05], [0.5, 0.05], [1.0, 0.05]])
        self.assertEqual((c.auto(5, 0.05, 0.05), c.sizes_from_iterations), (0.05, 0))
        c = self.controller(dt0=0.01, curve=[[0.0, 0.2], [0.105, 0.2], [1.0, 0.2]])
        self.assertAlmostEqual(c.auto(5, 0.1, 0.01), 0.005)  # cut at the must point
        self.assertEqual((c.at_must, c.sizes_from_iterations), (True, 0))
        c.auto(5, 0.105, 0.005)
        self.assertEqual(c.sizes_from_iterations, 1)

    def test_dtforce_and_the_end_of_the_step(self):
        c = self.controller(dtforce=1)
        self.assertEqual((c.auto(5, 0.01, 0.01), c.sizes_from_iterations), (0.05, 0))
        c = self.controller()
        self.assertAlmostEqual(c.auto(5, 0.995, 0.01), 0.005)
        self.assertEqual(c.sizes_from_iterations, 0)


class Refusals(unittest.TestCase):
    STEP = dict(dtol=0.001, etol=0.01)

    def why(self, **given):
        return gradient_refusals(linear_settings(None, given))

    def test_the_linear_solve(self):
        for solver in DIRECT:
            self.assertEqual(self.why(linear_solver=solver), [], solver)
        self.assertEqual(self.why(linear_solver="cudss", symmetric=True, refine=1), [])
        self.assertEqual(self.why(linear_solver="cudss-lazy", analysis_gate=0.0, pattern_pad="keep_last"), [])
        for given, said in (
            (dict(linear_solver="cg"), "not one of the direct solvers"),
            (dict(linear_solver="mine"), "not one of the direct solvers"),
            (dict(linear_solver="cudss", factor_dtype="float32"), "FP32 factors"),
            (dict(linear_solver="cudss", pivot="NONE"), "pivot 'NONE'"),
            (dict(linear_solver="cudss-lazy", analysis_gate=0.1), "analysis_gate 0.1"),
        ):
            with self.subTest(**given):
                self.assertEqual(len(self.why(**given)), 1)
                self.assertIn(said, self.why(**given)[0])
        self.assertEqual(len(self.why(linear_solver="cudss", factor_dtype="float32", refine="stagnation")), 2)
        # The strategy "reuse" has a linear solver of its own.
        self.assertEqual(gradient_refusals(linear_settings(None, {"linear_solver": "cg"}), "reuse"), [])

    def test_the_guard_and_the_adjoint_refuse_the_same(self):
        """Every combination of the factor settings: refused here where
        `refuse_gradient_without_pivoting` raises, with the same words."""
        from febio_warp.solvers.linear import cudss
        from febio_warp.solvers.linear.warp_linear import cudss_factors

        for dtype, refine in (
            ("float64", 0),
            ("float64", 1),
            ("float32", 1),
            ("float32", "auto"),
            ("float32", "stagnation"),
        ):
            for pivot in ("AUTO", "NONE"):
                for gate in (0.0, 0.1):
                    with self.subTest(dtype=dtype, refine=refine, pivot=pivot, gate=gate):
                        why = self.why(
                            linear_solver="cudss-lazy",
                            factor_dtype=dtype,
                            refine=refine,
                            pivot=pivot,
                            analysis_gate=gate,
                        )
                        raised = None
                        with cudss_factors(dtype, refine, pivot, False, gate):
                            try:
                                cudss.refuse_gradient_without_pivoting("a gradient")
                            except cudss.CudssNumericalError as err:
                                raised = str(err)
                        self.assertEqual(raised, why[0] if why else None)

    def test_the_tolerances(self):
        def why(before, after):
            return gradient_refusals(before={2: {**self.STEP, **before}}, as_run={2: {**self.STEP, **before, **after}})

        self.assertEqual(why({}, {}), [])
        self.assertEqual(why({}, dict(dtol=1e-4, etol=1e-6)), [])
        self.assertEqual(why(dict(dtol=0.0), dict(dtol=0.1)), [])  # the input has no such test
        self.assertIn("step 2: dtol 0.01 is above the input's 0.001", why({}, dict(dtol=0.01))[0])
        self.assertIn("step 2: etol 0 switches off", why({}, dict(etol=0.0))[0])

    def test_the_time_steps_and_the_ends_of_the_run(self):
        self.assertEqual(gradient_refusals(counts=[StepCounts(1, 5, 20)]), [])
        self.assertIn("step 2: 3 time step(s) retried", gradient_refusals(counts=[StepCounts(2, retries=3)])[0])
        why = gradient_refusals(counts=[StepCounts(3, sizes_from_iterations=4)])
        self.assertIn("step 3: 4 time step size(s) taken from an iteration count", why[0])
        self.assertEqual(gradient_refusals(completed=False), ["the run did not complete"])
        self.assertIn("kept by a failed run", gradient_refusals(start_failed=True)[0])


class Folder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.dir = pathlib.Path(folder.name).resolve()
        cls.feb = cls.dir / "three.feb"
        cls.feb.write_text(three_steps())
        cls.jump = cls.dir / "jump.feb"
        text = edit_by_hand(three_steps(), {2: [("max_retries", "10", "0")]})
        assert JUMP[0] in text
        cls.jump.write_text(text.replace(*JUMP))

    def write(self, name, text="", feb=None):
        path = self.dir / f"{name}.toml"
        path.write_text(f'input = "{feb or self.feb}"\npreset = "febio_warp"\ndevice = "{DEVICE}"\n{text}')
        return path

    def record(self, name):
        return json.loads((self.dir / f"{name}.run.json").read_text())

    def run_file(self, name, text="", feb=None, options=(), fails=None):
        ran = command(["run", self.write(name, text, feb), *options], fails=fails)
        if fails is None:
            self.assertEqual(ran.code, 0, ran.text)
        return ran, self.record(name)


class Records(Folder):
    def test_a_run(self):
        """The input's own time steps at dtmax, and a tighter dtol: allowed."""
        ran, record = self.run_file("plain", "[control]\ndtol = 1e-9\n")
        self.assertIn(f"wrote {self.dir / 'plain.run.json'}", ran.text)
        for key, path in (
            ("run_file", self.dir / "plain.toml"),
            ("input", self.feb),
            ("output", self.dir / "plain.xplt"),
        ):
            self.assertEqual(record[key], {"path": str(path), "sha256": sha256(path)}, key)
        self.assertEqual((record["start"], record["kept"], record["failed"]), (None, {}, None))
        self.assertEqual((record["completed"], record["device"]), (True, str(DEVICE)))
        self.assertEqual((record["gradients"], record["gradients_refused_because"]), ("allowed", []))
        self.assertEqual(
            [(c["step"], c["time_steps"], c["iterations"], c["retries"]) for c in record["counts"]], ran.counts
        )
        self.assertEqual([c["sizes_from_iterations"] for c in record["counts"]], [0, 0, 0])
        self.assertGreater(record["seconds"], 0.0)
        settings = record["settings"]
        self.assertEqual(settings["written"]["run_file"]["control"], {"dtol": 1e-9})
        self.assertEqual(settings["written"]["options"], {})
        self.assertEqual(settings["run"]["preset"], "febio_warp")
        self.assertEqual(settings["run"]["arguments"]["linear_solver"], "auto")
        later = dict(dtol=1e-9, etol=1e-12, rtol=0.0, dtmax=0.01, dtmin=0.001, max_retries=10, first_step=0.01)
        first = {**later, "dtmax": None, "dtmin": None, "max_retries": None, "first_step": 0.2}
        self.assertEqual(settings["run"]["steps"], {"1": first, "2": later, "3": later})
        self.assertIn("warp", record["versions"])
        self.assertIn("commit", record["versions"])
        if ON_GPU and record["linear_solver"] == "cudss":
            self.assertGreater(record["cudss"]["solves"]["checked_columns"], 0)
        else:
            self.assertIsNone(record["cudss"])

    def test_the_options_of_the_command_line(self):
        _, record = self.run_file("options", "[control]\nlast_step = 1\n", options=["--linear-solver", "direct"])
        self.assertEqual(record["settings"]["written"]["options"], {"linear_solver": "direct"})
        self.assertEqual(record["linear_solver"], "direct")
        self.assertEqual(list(record["settings"]["run"]["steps"]), ["1"])

    def test_what_refuses_gradients(self):
        """A looser tolerance by [control]; the input's own stepper given
        room to grow; and an input that needs retries."""
        _, record = self.run_file("loose", "[control]\ndtol = 0.005\n")
        self.assertEqual(record["gradients"], "refused")
        self.assertEqual(len(record["gradients_refused_because"]), 1)  # steps 2 and 3 have 0.01
        self.assertIn("step 1: dtol 0.005 is above the input's 1e-08", record["gradients_refused_because"][0])
        ran, record = self.run_file("grow", "[control]\ndtmax = 0.05\n")
        self.assertLess(ran.counts[1][1], 20)
        self.assertEqual(len(record["gradients_refused_because"]), 2)
        self.assertIn("taken from an iteration count", record["gradients_refused_because"][0])
        self.assertGreater(record["counts"][1]["sizes_from_iterations"], 0)
        ran, record = self.run_file("retry", feb=RETRY)
        self.assertGreater(ran.counts[0][3], 0)
        self.assertIn(f"{ran.counts[0][3]} time step(s) retried", record["gradients_refused_because"][0])

    def test_a_run_that_fails_and_one_from_its_state(self):
        from febio_warp.assembly.system import SolveError

        ran, record = self.run_file("jump", feb=self.jump, fails=SolveError)
        self.assertIsNone(ran.code)
        self.assertIn("jump.run.json", ran.text)
        self.assertFalse(record["completed"])
        failed, state = record["failed"], self.dir / "jump.failed.npz"
        self.assertAlmostEqual(failed["failed_time"], 1.06)
        self.assertAlmostEqual(failed["converged_time"], 1.05)
        self.assertEqual(failed["error_type"], "SolveError")
        self.assertTrue(failed["error"])
        self.assertEqual(failed["state"], {"path": str(state), "sha256": sha256(state)})
        self.assertEqual(record["gradients_refused_because"], ["the run did not complete"])
        self.assertEqual([c["time_steps"] for c in record["counts"]], [5, 5])
        # From its State on the input without the jump: run, said, and refused (R10).
        _, record = self.run_file("again", f'restart = "{state}"\noutput = "again.xplt"\n')
        self.assertTrue(record["completed"])
        self.assertEqual((record["start"]["sha256"], record["start"]["failed"]), (sha256(state), True))
        self.assertAlmostEqual(record["start"]["time"], 1.05)
        self.assertEqual(record["gradients_refused_because"], ["the run started from a State kept by a failed run"])

    def test_the_error_goes_on_where_the_record_cannot_be_written(self):
        from febio_warp.assembly.system import SolveError
        from febio_warp.run_record import RunRecord

        with mock.patch.object(RunRecord, "make", side_effect=OSError("no space")):
            ran = command(["run", self.write("full", feb=self.jump)], fails=SolveError)
        self.assertIn("no record: OSError('no space')", ran.text)

    def test_an_input_by_itself_has_none(self):
        out = self.dir / "alone.xplt"
        ran = command(["run", RETRY, "-o", out, "--device", DEVICE])
        self.assertEqual(ran.code, 0, ran.text)
        self.assertTrue(out.is_file())
        self.assertFalse((self.dir / "alone.run.json").exists())
        self.assertNotIn("run.json", ran.text)

    def test_a_block_of_a_caller(self):
        self.run_file("block", "[control]\nlast_step = 1\n")
        path = self.dir / "block.run.json"
        before = self.record("block")
        add_block(path, "mine", {"bar": 0.1})
        self.assertEqual(self.record("block"), {**before, "mine": {"bar": 0.1}})
        for name in ("mine", "counts"):
            with self.assertRaisesRegex(ValueError, "another name"):
                add_block(path, name, 1)

    def test_step_values_of_a_load_curve(self):
        model = read_feb(str(self.feb))
        model.steps[1].control.child("time_stepper").child("dtmax").attrs["lc"] = "1"
        self.assertEqual(step_values(model)[2]["dtmax"], "load curve 1")


class Sweep(Folder):
    """The gradient sweep refuses with the guard's reasons: before the
    forward run what is known then, after it what the time steps say."""

    def grad(self, name, text="", options=()):
        from febio_warp.sensitivity import sweep

        out = self.dir / f"{name}.json"
        sweep.main(
            ["grad", str(self.write(name, text)), str(out), "--output", "Top", "--parameter", "Part1.", *options]
        )
        return json.loads(out.read_text())

    def refused(self, name, text="", options=(), forward=False):
        from febio_warp.sensitivity import sweep

        real, ran = sweep.run, []

        def run(*args, **kwargs):
            ran.append(1)
            return real(*args, **kwargs)

        reverse = mock.Mock(side_effect=AssertionError("the reverse sweep ran"))
        with (
            mock.patch.object(sweep, "run", run),
            mock.patch.object(sweep, "run_gradient", reverse),
            self.assertRaises(SystemExit) as caught,
        ):
            self.grad(name, text, options)
        self.assertEqual(bool(ran), forward)
        return str(caught.exception)

    def test_refused_before_the_forward_run(self):
        self.assertIn("step 1: dtol 0.001 is above the input's 1e-08", self.refused("tol", options=["--tol", "1e-3"]))
        self.assertIn("FP32 factors", self.refused("fp32", 'linear_preset = "fp32-refine1"\n'))
        self.assertIn('"cg" is not one of the direct solvers', self.refused("cg", 'linear_solver = "cg"\n'))
        from febio_warp.assembly.system import SolveError

        command(["run", self.write("stop", feb=self.jump)], fails=SolveError)
        self.assertIn("kept by a failed run", self.refused("start", 'restart = "stop.failed.npz"\n'))

    def test_a_size_from_an_iteration_count(self):
        said = self.refused("grow", "[control]\ndtmax = 0.05\n", ["--keep-steppers"], forward=True)
        self.assertIn("step 2: ", said)
        self.assertIn("taken from an iteration count", said)

    def test_the_inputs_steppers_at_dtmax_are_allowed(self):
        """The same time steps with the steppers kept and removed: the same gradient."""
        kept = self.grad("kept", options=["--tol", "1e-12", "--keep-steppers", "--choice", "nonlinear=newton"])
        fixed = self.grad("fixed", options=["--tol", "1e-12", "--choice", "nonlinear=newton"])
        self.assertEqual((kept["time steps"], fixed["time steps"]), (45, 45))
        a, b = (np.concatenate(list(info["gradients"]["Top"].values())) for info in (kept, fixed))
        self.assertGreater(np.abs(b).max(), 0.0)
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-9 * np.abs(b).max())

    def test_differences_are_not_refused(self):
        from febio_warp.sensitivity import sweep

        out = self.dir / "fd.json"
        sweep.main(["fd", str(self.write("fd")), str(out), "--output", "Top", "--tol", "1e-3"])
        self.assertTrue(json.loads(out.read_text())["J"]["Top"] > 0.0)


if __name__ == "__main__":
    unittest.main()
