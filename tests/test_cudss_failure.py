# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A cuDSS solver that has failed is not used again (solvers/linear/cudss.py,
cudss_reuse.py). Needs nvmath-python, CuPy and a CUDA device; skipped
otherwise.

The cuDSS solvers are kept per device and size of system, for the whole
process. With cuDSS's matching on (AUTO, cuDSS 1.0's default; off here,
cudss.MATCHING) their analysis (reordering, symbolic factorization) reads
the values of the matrix it is made with, not only its pattern. An analysis made
on a singular matrix can leave the solver unable to factor a regular matrix
of the same pattern: every later solve on it returns a non-finite solution
(Handoff BH1, December 2026: `ch_truss_rest_length` with every chord slack,
then the same model with its chords taut). A solver whose factorization or
solve fails is therefore dropped, and the next call makes a new one.

    after a singular model   the singular model of `ch_truss_rest_length`
             (every chord slack: SolveError), then the regular model of the
             same size in the same process, with each cuDSS method: the
             same displacements, to 1e-10 relative, as a run with no solver
             kept from before (a fresh process has none)
    retry    in one System, a first attempt whose matrix is singular, then
             the retry with a shorter time step: the same states, to 1e-10
             relative, as a run whose first attempt fails on request before
             it touches anything (`Fault`)
    drops    on the matrices themselves: a failed `back_solve`,
             `back_solve_many` and solve (`solve`, which is
             `PaddedCudssSolver.solve(reuse=False)` for "cudss-padded")
             leave no solver of that size in either cache, factors held
             from before the failure are refused, and the regular matrix is
             then solved as by the host solve
    in Newton  an attempt that fails after its solves succeeded, where the
             cuDSS wrapper sees no failure (here the failure is made on
             request, `Fault` in iteration 1): the retry keeps the analysis
             (no new one: with the matching off an analysis does not depend
             on the values it saw), and gives the states of the run whose
             first attempt fails before it touches anything
    one analysis  the singular matrix analysed and factored (cuDSS perturbs
             its zero pivot and does not fail), then the regular matrix
             factored and solved on that analysis: one analysis, the host
             solution (the failure of Handoff BH1, R11 of restart.md, at the
             level of the matrices)
    in turn  two regular matrices of one pattern, solved one after the
             other on one solver: each gives what a new solver gives

Measured with the matrices of `ch_truss_rest_length` (one 12 x 12 matrix,
December 2026): the analysis's matching (cuDSS's default, AUTO) gives the rows
of an exactly zero block row infinite scale factors, which the plan keeps; a
row scaled by 1e-300 does not, and with the matching off the plan on the
singular matrix serves the regular one.
"""

import importlib.util
import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, run
from febio_warp.assembly.system import SolveError
from febio_warp.io import read_feb
from febio_warp.model import Record
from febio_warp.solvers.linear.warp_linear import factor, solve
from febio_warp.solvers.nonlinear.newton import Fault

wp.config.quiet = True

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
HAVE = importlib.util.find_spec("nvmath") is not None and importlib.util.find_spec("cupy") is not None
needs_cudss = unittest.skipUnless(
    HAVE and DEVICE.startswith("cuda"), "needs nvmath-python, CuPy and FEBIO_WARP_TEST_DEVICE=cuda:N"
)
METHODS = ("cudss", "cudss-padded", "cudss-lazy", "cudss-reuse")
#: Relative to the largest displacement.
TOLERANCE = 1e-10


def model(time_stepper=False):
    ref = json.loads((CASES / "febio" / "ch_truss_rest_length.json").read_text())
    m = read_feb(CASES / ref["input"])
    if time_stepper:
        # Five retries; the first attempt is at 0.1, a retry at a shorter
        # step (FEBio's cutback).
        stepper = Record("time_stepper", {"type": "default"})
        for name, value in (("max_retries", 5), ("opt_iter", 10), ("dtmin", 0.001), ("dtmax", 0.1)):
            stepper.set(name, value)
        m.steps[0].control.children.append(stepper)
    return m


def forget_solvers():
    """No cuDSS solver kept from before: as in a new process."""
    from febio_warp.solvers.linear import cudss, cudss_reuse

    cudss.reset()
    cudss_reuse.reset()


def displacements(results):
    return np.stack([s.displacement for s in results.states])


def close(test, value, reference, what):
    scale = np.abs(reference).max()
    test.assertGreater(scale, 0.0)
    np.testing.assert_allclose(value, reference, rtol=0.0, atol=TOLERANCE * scale, err_msg=what)


@needs_cudss
class AfterASingularModel(unittest.TestCase):
    def test_a_regular_model_after_a_singular_one_of_the_same_size(self):
        for method in METHODS:
            with self.subTest(method=method):
                forget_solvers()
                singular = build_system(model(), device=DEVICE, trusses="tension-only", rest_length={"Chords": 100.0})
                with self.assertRaises(SolveError):
                    run(singular, linear_solver=method)
                after = displacements(
                    run(build_system(model(), device=DEVICE, trusses="tension-only"), linear_solver=method)
                )
                forget_solvers()
                fresh = displacements(
                    run(build_system(model(), device=DEVICE, trusses="tension-only"), linear_solver=method)
                )
                close(self, after, fresh, method)
        forget_solvers()


def junction_of(system):
    return int(system.model.mesh.node_index([4])[0])


def make_singular(A, junction):
    """Zero every block in the junction's block row and column of A, in place:
    the matrix of a junction whose chords are all slack (the constrained
    matrix has no other coupling there, the anchors being fixed)."""
    offsets = A.offsets.numpy()
    columns = A.columns.numpy()
    values = A.values.numpy()
    nnz = int(offsets[A.nrow])
    values[offsets[junction] : offsets[junction + 1]] = 0.0
    values[:nnz][columns[:nnz] == junction] = 0.0
    A.values.assign(values)


def singular_first_matrix(system):
    """The first matrix the system hands out is made singular (`make_singular`)."""
    junction = junction_of(system)
    plain = system.constrained_matrix
    calls = []

    def constrained_matrix():
        A = plain()
        if not calls:
            make_singular(A, junction)
        calls.append(1)
        return A

    system.constrained_matrix = constrained_matrix


@needs_cudss
class RetryAfterASingularAttempt(unittest.TestCase):
    def test_the_retry_gives_the_answer_of_a_retry_after_a_plain_failure(self):
        for method in METHODS:
            with self.subTest(method=method):
                forget_solvers()
                system = build_system(model(time_stepper=True), device=DEVICE, trusses="tension-only")
                singular_first_matrix(system)
                results = run(system, linear_solver=method)
                forget_solvers()
                reference = build_system(model(time_stepper=True), device=DEVICE, trusses="tension-only")
                reference.fault = Fault(1)  # the first attempt fails before it touches anything
                expected = run(reference, linear_solver=method)
                self.assertTrue(reference.fault.fired)
                times = [s.time for s in results.states]
                self.assertEqual(times, [s.time for s in expected.states])
                self.assertLess(times[1], 0.1)  # the retry, at a shorter step than the first attempt
                close(self, displacements(results), displacements(expected), method)
        forget_solvers()


def kept(n):
    """Keys of the cuDSS solvers kept for systems of n block rows, in both caches."""
    from febio_warp.solvers.linear import cudss, cudss_reuse

    return [key for cache in (cudss._SOLVERS, cudss_reuse._SOLVERS) for key in cache if key[1] == n]


class Matrices(unittest.TestCase):
    """The regular and the singular tangent of `ch_truss_rest_length`, one
    pattern, and the host solution of the regular one."""

    def setUp(self):
        import warp.sparse as wps

        forget_solvers()
        system = build_system(model(), device=DEVICE, trusses="tension-only")
        state = system.state()
        state.time = 0.1
        system.update(state)
        system.tangent(state)
        self.regular = wps.bsr_copy(system.constrained_matrix())
        self.singular = wps.bsr_copy(self.regular)
        make_singular(self.singular, junction_of(system))
        self.n = system.n
        rng = np.random.default_rng(1)
        self.b = wp.array(rng.standard_normal((self.n, 3)), dtype=wp.vec3d, device=DEVICE)
        self.B = wp.array(rng.standard_normal((2, self.n, 3)), dtype=wp.vec3d, device=DEVICE)
        self.host = factor(self.regular, "direct").back_solve(self.b).numpy()

    def tearDown(self):
        forget_solvers()


@needs_cudss
class FailedCallsDropTheSolver(Matrices):
    def then_the_regular_matrix_solves(self, method):
        close(self, factor(self.regular, method).back_solve(self.b).numpy(), self.host, method)

    def test_a_failed_back_solve(self):
        for method in ("cudss", "cudss-padded", "cudss-lazy"):
            with self.subTest(method=method):
                forget_solvers()
                held = factor(self.singular, method)
                self.assertEqual(len(kept(self.n)), 1)
                with self.assertRaises(SolveError):
                    held.back_solve(self.b)
                self.assertEqual(kept(self.n), [])
                with self.assertRaisesRegex(RuntimeError, "replaced"):
                    held.back_solve(self.b)
                self.then_the_regular_matrix_solves(method)

    def test_a_failed_back_solve_many(self):
        for method in ("cudss", "cudss-padded", "cudss-lazy"):
            with self.subTest(method=method):
                forget_solvers()
                held = factor(self.singular, method)
                with self.assertRaises(SolveError):
                    held.back_solve_many(self.B)
                self.assertEqual(kept(self.n), [])
                with self.assertRaisesRegex(RuntimeError, "replaced"):
                    held.back_solve_many(self.B)
                self.then_the_regular_matrix_solves(method)

    def test_a_failed_solve(self):
        # "cudss-padded" is PaddedCudssSolver.solve(reuse=False).
        for method in ("cudss", "cudss-padded", "cudss-lazy", "cudss-reuse"):
            with self.subTest(method=method):
                forget_solvers()
                with self.assertRaises(SolveError):
                    solve(self.singular, self.b, method)
                self.assertEqual(kept(self.n), [])
                x, _ = solve(self.regular, self.b, method)
                close(self, x.numpy(), self.host, method)


@needs_cudss
class OneAnalysis(Matrices):
    """With the matching off (cudss.MATCHING) the analysis of a matrix
    serves every matrix of its pattern: one made on the singular matrix
    serves the regular one, and two regular matrices take turns."""

    def other_regular(self):
        """The regular matrix with every stored value changed by up to 10 %."""
        import warp.sparse as wps

        A = wps.bsr_copy(self.regular)
        v = A.values.numpy()
        v *= 1.0 + 0.1 * np.random.default_rng(2).uniform(-1.0, 1.0, v.shape)
        A.values.assign(v)
        return A

    def test_an_analysis_of_the_singular_matrix_serves_the_regular_one(self):
        import warnings

        for method in METHODS:
            with self.subTest(method=method):
                forget_solvers()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # cuDSS perturbs the zero pivot (CudssPivotWarning)
                    factor(self.singular, method)
                self.assertEqual(len(kept(self.n)), 1)
                x = factor(self.regular, method).back_solve(self.b).numpy()
                self.assertEqual(analyses(method), 1)
                close(self, x, self.host, method)

    def test_two_regular_matrices_in_turn_give_what_a_new_solver_gives(self):
        other = self.other_regular()
        for method in METHODS:
            with self.subTest(method=method):
                fresh = []
                for A in (self.regular, other):
                    forget_solvers()
                    fresh.append(solve(A, self.b, method)[0].numpy())
                forget_solvers()
                for _ in range(2):
                    for A, expected in zip((self.regular, other), fresh, strict=True):
                        close(self, solve(A, self.b, method)[0].numpy(), expected, method)
                self.assertEqual(analyses(method), 1)


def analyses(method):
    from febio_warp.solvers.linear import cudss, cudss_reuse

    return (cudss if method == "cudss" else cudss_reuse).STATS["analyses"]


@needs_cudss
class AttemptThatFailsInNewton(unittest.TestCase):
    def test_the_retry_keeps_the_analysis(self):
        for method in METHODS:
            with self.subTest(method=method):
                forget_solvers()
                plain = build_system(model(time_stepper=True), device=DEVICE, trusses="tension-only")
                run(plain, linear_solver=method)
                once = analyses(method)
                forget_solvers()
                system = build_system(model(time_stepper=True), device=DEVICE, trusses="tension-only")
                # After the first solve of the first attempt, which cuDSS
                # finished without an error.
                system.fault = Fault(1, 1, "non-finite")
                results = run(system, linear_solver=method)
                self.assertTrue(system.fault.fired)
                # Until December 2026 the retry made one more (once + 1),
                # when every failed attempt dropped the solvers of its size.
                self.assertEqual(analyses(method), once)
                forget_solvers()
                reference = build_system(model(time_stepper=True), device=DEVICE, trusses="tension-only")
                reference.fault = Fault(1)
                expected = run(reference, linear_solver=method)
                self.assertEqual([s.time for s in results.states], [s.time for s in expected.states])
                close(self, displacements(results), displacements(expected), method)
        forget_solvers()


if __name__ == "__main__":
    unittest.main()
