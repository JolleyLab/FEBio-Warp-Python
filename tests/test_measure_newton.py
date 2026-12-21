# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""tools/measure_newton.py on a small input: the line of JSON it prints.

The tool is what the measurements of the linear-solve findings (findings/INDEX.md)
were made with, on inputs too large for a test. Here it runs the truss chords of
references/small_problems on the test device with the host sparse solve, so
that its options and its counters are exercised: the two strategies, the
material tangent, a solver setting changed, a preset, the timing counters
and the saved file. The numbers of the large runs are not tested.
"""

import contextlib
import importlib.util
import io
import json
import pathlib
import tempfile
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

#: The line search's value, restored after a test that sets it.
BRACKET_STEPS = 10

ROOT = pathlib.Path(__file__).resolve().parents[1]
INPUT = ROOT / "references" / "small_problems" / "inputs" / "ch_truss_chords.feb"


def tool():
    spec = importlib.util.spec_from_file_location("measure_newton", ROOT / "tools" / "measure_newton.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def measure(*options):
    """The tool's output for the input, as a dict."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        tool().main([str(INPUT), DEVICE, *options])
    return json.loads(out.getvalue().strip().splitlines()[-1])


class MeasureNewton(unittest.TestCase):
    def tearDown(self):
        from febio_warp.solvers.nonlinear import newton

        newton.TIMING = False  # the tool sets it for a run with --timing
        newton.BRACKET_STEPS = BRACKET_STEPS  # a test below sets it through --set

    def test_full_newton_counts(self):
        out = measure("newton", "sparse")
        self.assertEqual(
            (out["nonlinear"], out["material_tangent"], out["linear_solver"]), ("newton", "febio", "sparse")
        )
        self.assertEqual((out["steps"], out["failed_steps"], out["stopped"]), (10, 0, None))
        # Full Newton: one factorization and one back substitution per iteration.
        self.assertEqual(out["iterations"], out["converged_iterations"])
        self.assertEqual(out["reformations"], out["iterations"])
        self.assertEqual(out["factorizations"], out["iterations"])
        self.assertEqual(out["back_solves"], out["iterations"])
        self.assertEqual(out["updates"], 0)
        self.assertGreater(out["displacement_norm"], 0.0)

    def test_a_linear_preset(self):
        """--linear-preset fills LINEAR_SOLVER left out, and the flags given
        by themselves come over it; the record names both, with the run's
        line on its linear solve. Beside nonlinear "reuse" it is refused."""
        out = measure("newton", "--linear-preset", "fp64")
        self.assertEqual(
            (out["linear_preset"], out["linear_solver"], out["factor_dtype"], out["refine"]),
            ("fp64", "auto", "float64", 0),
        )
        self.assertEqual(out["choices"]["contact_pattern"], "pairs")
        self.assertTrue(out["linear_solve"].startswith('linear preset: fp64 \u2192 linear_solver "auto"'))
        out = measure("newton", "sparse", "--linear-preset", "fp64")
        self.assertEqual(out["linear_solver"], "sparse")
        self.assertTrue(out["linear_solve"].endswith('(overrides: linear_solver "sparse")'), out["linear_solve"])
        out = measure("newton", "sparse")
        self.assertEqual((out["linear_preset"], out["factor_dtype"], out["refine"]), (None, "float64", 0))
        self.assertTrue(out["linear_solve"].endswith("(no linear preset)"))
        with self.assertRaisesRegex(ValueError, 'nonlinear="reuse"'):
            measure("reuse", "--linear-preset", "fp64")

    def test_the_input_strategy_with_a_setting_changed(self):
        """FEBio's counts for this input with BFGS and max_ups 10 (40
        iterations in 10 steps, one reformation each;
        tests/test_quasi_newton.py, FEBIO_COUNTS), through the tool."""
        out = measure("input", "sparse", "--febio", "--solver", "max_ups=10")
        self.assertEqual((out["nonlinear"], out["material_tangent"], out["contact"]), ("input", "febio", "smooth"))
        self.assertEqual(out["solver_settings"], ["max_ups=10"])
        if DEVICE == "cpu":
            self.assertEqual((out["steps"], out["iterations"], out["reformations"]), (10, 40, 10))
        self.assertEqual(out["factorizations"], out["reformations"])
        self.assertEqual(out["updates"], out["iterations"] - out["steps"] - (out["reformations"] - out["steps"]))
        # The material tangent can be named apart from --febio.
        exact = measure("input", "sparse", "--febio", "--material-tangent", "exact", "--solver", "max_ups=10")
        self.assertEqual(exact["material_tangent"], "exact")

    def test_timing_and_the_saved_file(self):
        with tempfile.TemporaryDirectory() as folder:
            saved = pathlib.Path(folder) / "run.npz"
            out = measure(
                "input", "sparse", "--solver", "max_ups=10", "--timing", "--stop", "0.3", "--save", str(saved)
            )
            self.assertEqual(out["steps"], 3)
            for key in (
                "seconds_assembly",
                "seconds_residual",
                "seconds_update",
                "seconds_factor",
                "seconds_back_solve",
                "seconds_output",
            ):
                # Present; their size is not asserted (a small input rounds to zero).
                self.assertGreaterEqual(out[key], 0.0, key)
            data = np.load(saved)
            self.assertEqual(len(data["iterations"]), 4)  # the initial state and three steps
            self.assertAlmostEqual(float(np.linalg.norm(data["displacement"])), out["displacement_norm"], places=12)
        from febio_warp.analysis import steps

        self.assertEqual(steps.collect.__name__, "collect")  # the tool's wrapper is removed after the run
        # Without --timing Newton's counters are not kept, and not printed; the
        # linear solve's are, with the seconds outside it.
        out = measure("newton", "sparse", "--stop", "0.1")
        self.assertNotIn("seconds_assembly", out)
        self.assertAlmostEqual(
            out["seconds_outside_solver"], out["wall"] - out["seconds_factor"] - out["seconds_back_solve"], delta=0.02
        )

    def test_a_module_setting(self):
        """--set PATH=VALUE sets a module constant of the package before the
        run, VALUE read as JSON, and the record lists it; a setting the
        module does not have, or a PATH without a dot, stops the tool."""
        from febio_warp.solvers.nonlinear import newton

        out = measure("newton", "sparse", "--stop", "0.1", "--set", "solvers.nonlinear.newton.BRACKET_STEPS=12")
        self.assertEqual(out["module_settings"], {"solvers.nonlinear.newton.BRACKET_STEPS": 12})
        self.assertEqual(newton.BRACKET_STEPS, 12)
        self.assertEqual(measure("newton", "sparse", "--stop", "0.1")["module_settings"], {})
        with self.assertRaisesRegex(SystemExit, "has no setting NO_SUCH"):
            measure("newton", "sparse", "--set", "solvers.nonlinear.newton.NO_SUCH=1")
        with self.assertRaisesRegex(SystemExit, "dotted PATH"):
            measure("newton", "sparse", "--set", "TIMING=1")

    def test_a_preset_and_what_overrides_it(self):
        """--preset builds the system with every value of the preset, which
        the output lists; NONLINEAR and a flag given explicitly override it."""
        from febio_warp.analysis.choices import FEBIO_WARP

        out = measure("newton", "sparse", "--preset", "febio_warp", "--stop", "0.1")
        self.assertEqual(out["preset"], "febio_warp")
        self.assertEqual(out["choices"], {**FEBIO_WARP, "nonlinear": "newton"})
        out = measure("input", "sparse", "--preset", "febio_warp", "--material-tangent", "febio", "--stop", "0.1")
        self.assertEqual(out["choices"], {**FEBIO_WARP, "material_tangent": "febio"})
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            measure("input", "sparse", "--preset", "febio_warp", "--febio")


if __name__ == "__main__":
    unittest.main()
