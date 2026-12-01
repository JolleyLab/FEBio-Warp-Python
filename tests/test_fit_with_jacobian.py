# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A least-squares fit with the Jacobian of the forward sensitivities
(sensitivity/fit.py, examples/chordae/fit_chord_lengths.py).

DRAFT (fits with a Jacobian, December 2026).

    method    `levenberg_marquardt` on closed-form problems: a nonlinear
              least-squares problem with a known minimum, bounds, and a
              parameter the residuals do not see.
    chords    Four chord rest lengths recovered from a target shape, the
              problem of recover_chord_lengths.py: lengths and tensions to
              the tolerances of that example's test, in fewer runs than the
              adjoint-based fit and than a Jacobian from differences of
              runs.

Counts. Measured on CPU, December 2026: 5 runs and 4 Jacobians for the
fit; 11 evaluations for the adjoint-based fit; 35 runs with a
finite-difference Jacobian. A count is a decision at a threshold and may
move by one or two between machines, so the fit is held at 8 runs, and
below the other two.
"""

import importlib.util
import itertools
import pathlib
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.sensitivity.fit import levenberg_marquardt

ROOT = pathlib.Path(__file__).resolve().parents[1]


def exponential_problem():
    """r_i = a exp(b t_i) - y_i with y from a = 2, b = -1.5."""
    t = np.linspace(0.0, 2.0, 12)
    y = 2.0 * np.exp(-1.5 * t)

    def evaluate(x):
        return x[0] * np.exp(x[1] * t) - y, x

    def jacobian(x):
        e = np.exp(x[1] * t)
        return np.stack([e, x[0] * t * e], axis=1)

    return evaluate, jacobian


class MethodTests(unittest.TestCase):
    def test_a_nonlinear_fit_reaches_its_minimum(self):
        """With damping, and as Gauss-Newton steps (damping 0)."""
        evaluate, jacobian = exponential_problem()
        for damping in (1e-3, 0.0):
            with self.subTest(damping=damping):
                result = levenberg_marquardt(evaluate, jacobian, [1.0, -0.5], damping=damping)
                np.testing.assert_allclose(result.x, [2.0, -1.5], rtol=1e-9)
                self.assertEqual(result.converged, "misfit")
                self.assertEqual(result.jacobians, len(result.history) - 1)
                self.assertLess(result.history[-1][0], 1e-20 * result.history[0][0])

    def test_a_step_is_cut_back_to_the_bounds(self):
        evaluate, jacobian = exponential_problem()
        result = levenberg_marquardt(evaluate, jacobian, [1.0, -0.5], bounds=([0.0, -1.0], [1.8, 0.0]))
        self.assertTrue((result.x <= [1.8, 0.0]).all() and (result.x >= [0.0, -1.0]).all())
        self.assertLess(result.misfit, result.history[0][0])

    def test_a_parameter_the_residuals_do_not_see_stays(self):
        """A zero column of the Jacobian: the fit finds the others and
        leaves that one at its start."""
        evaluate, jacobian = exponential_problem()
        wider = lambda x: (evaluate(x[:2])[0], x)
        with_blind = lambda x: np.column_stack([jacobian(x[:2]), np.zeros(12)])
        result = levenberg_marquardt(wider, with_blind, [1.0, -0.5, 7.0], damping=0.0)
        np.testing.assert_allclose(result.x, [2.0, -1.5, 7.0], rtol=1e-9)

    def test_the_evaluations_allowed_end_the_fit(self):
        """Where an evaluation is a long run, the fit is given a count. It
        ends with the best point so far, also in the middle of refused
        steps (a misfit that cannot be lowered: every trial is refused)."""
        evaluate, jacobian = exponential_problem()
        result = levenberg_marquardt(evaluate, jacobian, [1.0, -0.5], max_evaluations=3)
        self.assertEqual((result.evaluations, result.converged), (3, "the evaluations allowed are spent"))
        self.assertLess(result.misfit, result.history[0][0])
        floor = lambda x: (np.ones(3), x)  # the same residuals wherever x is
        result = levenberg_marquardt(floor, lambda x: np.eye(3, 2), [0.0, 0.0], max_evaluations=6)
        self.assertEqual((result.evaluations, result.converged), (6, "the evaluations allowed are spent"))
        np.testing.assert_array_equal(result.x, [0.0, 0.0])

    def test_a_start_at_the_minimum_takes_no_step(self):
        evaluate, jacobian = exponential_problem()
        result = levenberg_marquardt(evaluate, jacobian, [2.0, -1.5])
        self.assertEqual((result.evaluations, result.jacobians, result.converged), (1, 0, "misfit"))


class ChordFitTests(unittest.TestCase):
    def example(self):
        path = ROOT / "examples" / "chordae" / "fit_chord_lengths.py"
        spec = importlib.util.spec_from_file_location("fit_chord_lengths", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_rest_lengths_and_tensions_are_recovered_with_the_jacobian(self):
        """Lengths to 1e-8 and tensions to 1e-6, the tolerances of the
        adjoint-based example's test; the misfit falls by more than a
        factor of 100 per step from the second step on, as a fit with the
        right Jacobian does near its solution."""
        result, lengths, tensions = self.example().fit(DEVICE)
        self.assertLess(lengths, 1e-8)
        self.assertLess(tensions, 1e-6)
        self.assertLessEqual(result.evaluations, 8)
        misfits = [m for m, _ in result.history]
        for before, after in itertools.pairwise(misfits[1:]):
            self.assertLess(after, 1e-2 * before)

    def test_fewer_runs_than_the_gradient_fit_and_than_differences_of_runs(self):
        try:
            import scipy  # noqa: F401
        except ImportError:
            self.skipTest("SciPy is not installed")
        with_jacobian, with_adjoint, by_differences = self.example().compare(DEVICE, log=lambda *_: None)
        self.assertLess(with_jacobian, with_adjoint)
        self.assertLess(with_jacobian, by_differences)


if __name__ == "__main__":
    unittest.main()
