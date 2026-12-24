# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Chord switches: a load curve on a chord's stiffness, and a `math` force
function of a nonlinear spring (Handoff AG, piece AG2).

FEBio multiplies a parameter with an `lc` by the curve's value, set once per
time step at the time it solves for (FESolver::InitStep). A curve that goes
to zero and back cuts a chord and restores it. Here the parameter rows keep
the input's values and a row of curve values is the factor beside them
(elements/line2.py, ParameterCurves), so a gradient reaches the input's
value with the curve value as a factor.

Against FEBio develop at a2a2bdac (`febio_dev/`, references/small_problems,
generate_chord_switches.py): FEBio's iterations in every time step and the
logged values within 1e-10 of the largest value of each record (FEBio's log
has 12 digits). Measured December 6, 2026, CPU and cuda:0 (Quadro RTX 8000)
alike: 3.1e-12 at most, iterations equal in every step.

    cs_truss_cut        "linear truss" E on a linear curve to 0 and back
    cs_truss_cut_step   the same on a STEP curve
    cs_spring_cut       "nonlinear spring" scale on a STEP curve to 0 and back
    cs_linear_springs   "linear spring" and "tension-only linear spring" E,
                        each on a curve
    cs_spring_math      "nonlinear spring" with a `math` force function

FEBio's range check E > 0, where a curve brings E to zero: for a truss, E is
an FEParamDouble whose validator reads the input's value without the scale
factor, so FEBio runs on with E = 0 (cs_truss_cut). For the two linear
springs E is a plain double, which the curve sets to the scaled value, and
FEBio validates the materials again at every time step: "Invalid value for
parameter: switched.E" and an error termination at that time step, before
it is solved (checked with the cs_linear_springs input and the curve taken
to 0). This code stops there too (InvalidParameterError).
"""

import json
import pathlib
import tempfile
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.elements.discrete_domain import InvalidParameterError
from febio_warp.io import read_feb
from febio_warp.materials.models.nonlinear_spring import nonlinear_spring_math
from febio_warp.materials.uniaxial import integrate
from febio_warp.model.math_expression import MathExpressionError, MathFunction
from febio_warp.output.logdata import log_records, record_values

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
#: FEBio develop's iterations in each time step (outputs/<case>.log of make_references.py).
FEBIO_ITERATIONS = {
    "cs_truss_cut": [6, 4, 4, 9, 5, 4, 7, 4, 4, 4],
    "cs_truss_cut_step": [6, 4, 8, 4, 4, 15, 4, 4, 4, 4],
    "cs_spring_cut": [4, 6, 11, 1, 1, 14, 3, 3, 3, 3],
    "cs_linear_springs": [4, 4, 4, 5, 4, 4, 5, 3, 3, 3],
    "cs_spring_math": [5, 4, 4, 4, 4, 4, 4, 3, 3, 3],
}


def reference(case):
    return json.loads((CASES / "febio_dev" / f"{case}.json").read_text())


def compare(case, model=None):
    ref = reference(case)
    model = model or read_feb(CASES / ref["input"])
    system = build_system(model, device=DEVICE)
    results = run(system)
    times = np.array([s.time for s in results.states])
    records = [r for r in log_records(model) if r.file is None and not r.problem]
    out = []
    for r, theirs in zip(records, ref["records"], strict=True):
        at = [int(np.argmin(abs(times - t))) for t in theirs["times"]]
        np.testing.assert_allclose(times[at], theirs["times"], rtol=0, atol=1e-9)
        mine = np.array([record_values(model, r, results.states[k]) for k in at])
        out.append((";".join(r.names), mine, np.array(theirs["values"])))
    return results, out


class AgainstFEBioDevelop(unittest.TestCase):
    def check(self, case):
        results, records = compare(case)
        self.assertEqual([s.iterations for s in results.states[1:]], FEBIO_ITERATIONS[case])
        for names, mine, logged in records:
            with self.subTest(case=case, record=names):
                self.assertLessEqual(abs(mine - logged).max(), 1e-10 * abs(logged).max())

    def test_truss_cut_on_a_linear_curve(self):
        self.check("cs_truss_cut")

    def test_truss_cut_on_a_step_curve(self):
        self.check("cs_truss_cut_step")

    def test_nonlinear_spring_scale_cut(self):
        self.check("cs_spring_cut")

    def test_linear_springs_weakened(self):
        self.check("cs_linear_springs")

    def test_math_force_function(self):
        self.check("cs_spring_math")

    def test_the_cut_truss_carries_nothing(self):
        """While the curve is 0 (0.4 <= t <= 0.6) the switched truss has no
        stress, as FEBio logs it."""
        ref = reference("cs_truss_cut")
        switched = next(r for r in ref["records"] if r["items"] == [1])
        cut = [k for k, t in enumerate(switched["times"]) if 0.4 - 1e-9 <= t <= 0.6 + 1e-9]
        self.assertEqual(len(cut), 3)
        self.assertEqual(np.abs(np.array(switched["values"])[cut]).max(), 0.0)


class RangeCheck(unittest.TestCase):
    def test_linear_spring_E_brought_to_zero_stops_the_run(self):
        """FEBio: "Invalid value for parameter: switched.E" at time step 4
        (t = 0.4), and an error termination; time steps 1 to 3 converge."""
        text = (CASES / "inputs" / "cs_linear_springs.feb").read_text()
        text = text.replace("<pt>0.4,0.1</pt>", "<pt>0.4,0</pt>").replace("<pt>0.6,0.1</pt>", "<pt>0.6,0</pt>")
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "zero.feb"
            path.write_text(text)
            model = read_feb(path)
        system = build_system(model, device=DEVICE)
        with self.assertRaisesRegex(InvalidParameterError, r"switched\.E = 0 at time 0\.4"):
            run(system)

    def test_coverage_says_what_each_curve_does(self):
        report = inspect_model(read_feb(CASES / "inputs" / "cs_truss_cut.feb"))
        self.assertTrue(report.runnable, report.table())
        notes = [e for e in report.entries if e.febio_name == "linear truss.E"]
        self.assertEqual(len(notes), 1)
        self.assertEqual(notes[0].status, "implemented")
        self.assertIn("may bring it to zero", notes[0].note)
        report = inspect_model(read_feb(CASES / "inputs" / "cs_linear_springs.feb"))
        self.assertTrue(report.runnable, report.table())
        notes = [e for e in report.entries if e.febio_name in ("linear spring.E", "tension-only linear spring.E")]
        self.assertEqual(len(notes), 2)
        for entry in notes:
            self.assertIn("stops the run", entry.note)

    def test_refused(self):
        """A curve on a parameter that is not a chord's stiffness, or on a
        controller that is not there; a math expression with two names."""
        text = (CASES / "inputs" / "cs_linear_springs.feb").read_text()
        variants = {
            "slack_length": text.replace("<slack_length>0</slack_length>", '<slack_length lc="2">0</slack_length>'),
            "controller": text.replace('<E lc="2">15</E>', '<E lc="9">15</E>'),
        }
        math = (CASES / "inputs" / "cs_spring_math.feb").read_text()
        variants["math"] = math.replace("4*(exp(0.8*x) - 1) + x^3", "a*x")
        for name, variant in variants.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                path = pathlib.Path(folder) / "variant.feb"
                path.write_text(variant)
                report = inspect_model(read_feb(path))
                self.assertFalse(report.runnable, report.table())


class MathFunctions(unittest.TestCase):
    EXPRESSIONS = (
        "4*(exp(0.8*x) - 1) + x^3",
        "2*sin(x) + cos(3*x) - tan(x/4)",
        "sqrt(1 + x^2) + ln(2 + x) + log(3 + x)",
        "atan(x) + asin(x/3) + acos(x/4)",
        "sinh(x) + cosh(x/2) + tanh(2*x)",
        "abs(x - 0.25)*e - pi/x",
        "(1 + x)^(x/2)",
        "-s^2/2",
    )

    def test_derivative_against_differences(self):
        h = 1e-6
        for text in self.EXPRESSIONS:
            f = MathFunction(text)
            for x in (0.3, 0.7, 1.4):
                with self.subTest(text=text, x=x):
                    _, d = f.value_and_derivative(x)
                    fd = (f.value(x + h) - f.value(x - h)) / (2 * h)
                    self.assertAlmostEqual(d, fd, delta=1e-7 * max(1.0, abs(fd)))

    def test_warp_law_is_the_host_function(self):
        """The Warp function of the spring law gives scale f and scale f'."""
        x = np.array([0.3, 0.7, 1.4])
        for text in self.EXPRESSIONS:
            f = MathFunction(text)
            stress, tangent, _ = integrate(nonlinear_spring_math(text), x[:, None], {"scale": 1.5}, device=DEVICE)
            expected = np.array([f.value_and_derivative(v) for v in x]) * 1.5
            with self.subTest(text=text):
                np.testing.assert_allclose(stress[:, 0], expected[:, 0], rtol=1e-13, atol=1e-13)
                np.testing.assert_allclose(tangent[:, 0], expected[:, 1], rtol=1e-13, atol=1e-13)

    def test_warp_law_of_a_chained_power(self):
        """x^2^3 is (x^2)^3: value and slope of FEBio develop (a2a2bdac)."""
        stress, tangent, _ = integrate(nonlinear_spring_math("x^2^3"), np.array([[1.7]]), {"scale": 1.0}, device=DEVICE)
        self.assertAlmostEqual(stress[0, 0], 24.137569, places=6)
        self.assertAlmostEqual(tangent[0, 0], 85.19142, places=4)

    def test_parts_without_a_slope(self):
        """A part that does not depend on x, or x^0, has no slope, also
        where the rule for its function is not finite."""
        for text, value, slope in (
            ("x^0", 1.0, 0.0),
            ("x + 0^0.5", 0.0, 1.0),
            ("x + sqrt(0)", 0.0, 1.0),
            ("x*acos(-1)", 0.0, float(np.pi)),
            ("sqrt(x^2 + 1)", 1.0, 0.0),
            ("x^2", 0.0, 0.0),
            ("x^1", 0.0, 1.0),
        ):
            with self.subTest(text):
                self.assertEqual(MathFunction(text).value_and_derivative(0.0), (value, slope))
                stress, tangent, _ = integrate(
                    nonlinear_spring_math(text), np.zeros((1, 1)), {"scale": 1.5}, device=DEVICE
                )
                self.assertEqual((stress[0, 0], tangent[0, 0]), (1.5 * value, 1.5 * slope))

    def test_refused(self):
        for text in ("a*x", "x +", "max(x, 1)", "x if x else 1", "x + 1/0", "x + sqrt(-1)", "x + (-1)^0.5"):
            with self.subTest(text), self.assertRaises(MathExpressionError):
                MathFunction(text)


class Gradients(unittest.TestCase):
    def test_gradient_with_curves_on_E(self):
        """Adjoint against central differences at the end of cs_linear_springs,
        where curve 3 on the held spring's E is 2 and curve 2 on the
        switched spring's is 1: the gradient with respect to the input's
        values, with the curve value as a factor."""
        from febio_warp.sensitivity.check import check_parameter_gradients

        model = read_feb(CASES / "inputs" / "cs_linear_springs.feb")
        model.steps[0].control.child("solver").set("dtol", 1e-12)
        system = build_system(model, device=DEVICE)
        node = system.fields.entries_of("displacement", model.mesh.node_index([2]))[0]

        def output(u):
            dJ = np.zeros_like(u)
            dJ[node] = (1.0, 2.0, 0.0)
            return float(u[node, 0] + 2.0 * u[node, 1]), dJ

        # E of each set (the first entry of its row). The slack length of
        # the switched spring is 0, at the corner of the law, where a
        # difference is one-sided.
        keys = ["switched.material", "held.material"]
        rows = check_parameter_gradients(system, output, rel_step=1e-5, parameters=keys, entries=1)
        self.assertEqual(len(rows), 2)
        for row in rows:
            with self.subTest(parameter=row.parameter, index=row.index):
                self.assertGreater(abs(row.finite_difference), 1e-6)
                self.assertLess(row.relative_error, 1e-6)

    def test_a_cut_chord_has_no_gradient(self):
        """At t = 0.5 of cs_truss_cut the switched truss is cut (curve value
        0): the output does not depend on its E, and the adjoint says so."""
        from febio_warp.sensitivity.adjoint import parameter_gradient

        model = read_feb(CASES / "inputs" / "cs_truss_cut.feb")
        control = model.steps[0].control
        control.set("time_steps", 5)
        system = build_system(model, device=DEVICE)
        _, states = run(system, keep_states=True)
        self.assertAlmostEqual(states[-1].time, 0.5, places=12)
        node = system.fields.entries_of("displacement", model.mesh.node_index([2]))[0]
        dJ = np.zeros_like(states[-1].u.numpy())
        dJ[node, 1] = 1.0
        gradients, _ = parameter_gradient(system, states[-1], dJ)
        self.assertEqual(gradients["Switched.material"][0, 0], 0.0)
        self.assertNotEqual(gradients["Held.material"][0, 0], 0.0)


if __name__ == "__main__":
    unittest.main()
