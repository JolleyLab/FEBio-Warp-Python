# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FEBio's load controller of type "math" (model/math_expression.py).

FEBio counterpart: FEMathController, a function of the time `t` given as an
expression. Compared with FEBio through `bm_spun_arm`
(tests/test_beam_febio.py), whose prescribed rotation follows one.
No device code: plain tests.
"""

import math
import unittest

import numpy as np

from febio_warp.model import LoadController, Record
from febio_warp.model.math_expression import (
    MathExpressionError,
    compile_point_function,
    compile_time_function,
    point_function_names,
)


def controller(text, var=None):
    record = Record("load_controller", {"id": "1", "type": "math"})
    record.set("math", text)
    if var is not None:
        record.set("var", var)
    return LoadController(id=1, type="math", params=record)


class ExpressionTests(unittest.TestCase):
    def test_the_expressions_of_suite_problem_bt04(self):
        first = compile_time_function("(6/15)*(0.5*t*t + ((7.5/pi)^2)*(cos(pi*t/7.5) - 1))")
        for t in (0.0, 1.3, 7.5, 15.0):
            expected = (6 / 15) * (0.5 * t * t + ((7.5 / math.pi) ** 2) * (math.cos(math.pi * t / 7.5) - 1))
            self.assertAlmostEqual(first(t), expected, places=14)
        second = compile_time_function("6*t-45")
        self.assertEqual(second(15.0), 45.0)
        # The two meet at t = 15, where bt04 changes from one to the other.
        self.assertAlmostEqual(first(15.0), second(15.0), places=12)

    def test_operators_and_functions(self):
        cases = {
            "2^3": 8.0,
            "-t^2": -4.0,  # the power binds tighter than the sign
            "2^-1": 0.5,
            "1e-3*t": 0.002,
            "sqrt(t*8)": 4.0,
            "abs(1 - t)": 1.0,
            "exp(ln(t))": 2.0,
            "log(100*t/2)": 2.0,  # base 10
            "sin(pi/2) + cos(0)": 2.0,
            "(t + 1)*(t - 1)/3": 1.0,
        }
        for text, expected in cases.items():
            with self.subTest(text):
                self.assertAlmostEqual(compile_time_function(text)(2.0), expected, places=13)

    def test_anything_else_is_refused_and_nothing_runs(self):
        for text in (
            "x*t",  # a variable that is not t
            "fem.a*t",  # a model parameter
            "__import__('os').system('true')",
            "t if t else 1",
            "max(t, 1)",
            "t**",
            "[t]",
            "sin(t, 2)",
        ):
            with self.subTest(text), self.assertRaises(MathExpressionError):
                compile_time_function(text)

    def test_controller_value(self):
        self.assertAlmostEqual(controller("0.5*t*t").value(2.0), 2.0)

    def test_var_entries_are_refused(self):
        with self.assertRaises(MathExpressionError):
            controller("a*t", var="fem.material[0].E").value(1.0)


class PointFunctionTests(unittest.TestCase):
    """A parameter given as math (FEMathValue): X, Y, Z and t."""

    def test_the_expression_of_suite_problem_mi36(self):
        f = compile_point_function("1.4142*(0.7071 - X*X - (Z-0.5)*(Z-0.5))")
        X = np.array([0.0, 0.5, 1.0])
        Z = np.array([0.5, 0.0, 1.0])
        np.testing.assert_allclose(f(X, 0.0, Z, 0.0), 1.4142 * (0.7071 - X * X - (Z - 0.5) ** 2), rtol=1e-15)

    def test_time_and_functions_on_arrays(self):
        f = compile_point_function("sin(pi*X)*exp(-t) + Y^2 + abs(Z)")
        X, Y, Z = np.array([0.25, 0.5]), np.array([1.0, 2.0]), np.array([-1.0, 3.0])
        expected = np.sin(np.pi * X) * np.exp(-0.5) + Y**2 + abs(Z)
        np.testing.assert_allclose(f(X, Y, Z, 0.5), expected, rtol=1e-15)
        self.assertEqual(f(X, Y, Z, 0.5).shape, (2,))
        self.assertEqual(compile_point_function("2")(X, Y, Z, 0.0).tolist(), [2.0, 2.0])
        self.assertEqual(point_function_names("X + t*Z"), {"X", "Z", "t"})

    def test_other_names_are_refused(self):
        for text in ("x*2", "pmap*X", "__import__('os')"):
            with self.subTest(text), self.assertRaises(MathExpressionError):
                compile_point_function(text)
        with self.assertRaises(MathExpressionError):
            compile_time_function("X*t")


class CoverageTests(unittest.TestCase):
    def test_a_math_controller_is_reported(self):
        import pathlib

        from febio_warp.compiled import inspect
        from febio_warp.io import read_feb

        root = pathlib.Path(__file__).resolve().parents[1]
        model = read_feb(root / "references" / "small_problems" / "inputs" / "bm_spun_arm.feb")
        rows = [e for e in inspect(model).entries if e.category == "load controller"]
        self.assertEqual([(e.febio_name, e.status) for e in rows], [("math", "implemented")])
        model.load_controllers[0].params.child("math").text = "x*t"
        model.load_controllers[0].params.child("math").value = "x*t"
        model.load_controllers[0].__dict__.pop("_math", None)
        rows = [e for e in inspect(model).entries if e.category == "load controller"]
        self.assertEqual(rows[0].status, "not yet supported")
        self.assertIn("'x'", rows[0].note)


if __name__ == "__main__":
    unittest.main()
