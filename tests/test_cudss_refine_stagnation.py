# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""refine="stagnation" of the cuDSS solvers on FP32 factors (solvers/linear/cudss.py:
refine_to_stagnation, _solve_stagnation, _redo_fp64, attempt_failed).

    Rule        (any device) the rule on small stand-ins whose "solve" is a
                perturbed inverse: it converges to the row-wise floor; a
                first step that contracts too little stalls ("contraction"),
                as does a solve that is not finite; a refinement that stops
                improving above the acceptance is a "residual" stall; the
                most steps cap it; a row with |M| |x| + |b| = 0 counts its
                residual, not NaN
    Plumbing    (any device) the value is accepted with FP32 factors and a
                cuDSS method only, by the presets, the run file and the
                command line; FP64's test thresholds; the log's labels, with
                those of "auto" unchanged
    Refusals    (any device) several right-hand sides and every gradient
                entry are refused under it, in force or on a solver made
                with it; a failed attempt moves the retries of its time
                step to FP64 factors (once a step, counted) and a converged
                step back to FP32, and nothing under "auto"
    Solves      (cuDSS) a symmetric truss model (LDL^T) and a GENERAL solid
                run on FP32 factors with "stagnation" end within 1e-8 of the
                largest displacement of FP64's, the rule counted
    Redo        (cuDSS) a stall forced by STAGNATION_STALL is redone on FP64
                factors made for that solve: FP64's solution, the FP32
                factors kept, for "cudss" and "cudss-lazy"
    Cache       (cuDSS) a solver of "stagnation" is not one of "auto"
    Attempt     (cuDSS) a failed attempt: its retry on one FP64 solver per
                pattern, the steps after it on FP32 factors again (read from
                each factorization's pinned precision), the end state FP64's,
                for every cuDSS method; with reform_each_time_step 0 and
                max_ups 10 the step after the retry, and a retry after an
                attempt that failed before Newton began it, reform and do
                not meet the dropped solvers' factors

Tolerance 1e-8 of the largest displacement against FP64 (the rule refines
to the row-wise backward error 1e-9 of NEAR_TOL, and Newton's FP64 residual
decides each step). No FEBio reference: FEBio has no FP32 factors
(docs/design/beyond_febio.md, A33).
"""

import contextlib
import io
import math
import pathlib
import tempfile
import unittest
import warnings

import numpy as np
import scipy.sparse as sp
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)
from test_cudss_failure import forget_solvers, model, needs_cudss
from test_cudss_precision import SOLID, solid_matrix

from febio_warp.analysis.choices import LINEAR_PRESETS, LinearSettings, expand, linear_line
from febio_warp.analysis.steps import build_system, run
from febio_warp.io import read_feb
from febio_warp.solvers.linear import cudss
from febio_warp.solvers.linear.warp_linear import (
    check_cudss_factors,
    cudss_attempt_failed,
    cudss_factors,
    cudss_step_converged,
)
from febio_warp.solvers.nonlinear.newton import Fault

wp.config.quiet = True

#: Relative to the largest displacement.
TOLERANCE = 1e-8


def stand_in(n=40, seed=0):
    """A sparse, diagonally dominant M, its |M|, and a right-hand side."""
    rng = np.random.default_rng(seed)
    M = sp.random(n, n, density=0.2, random_state=seed, format="csr") + sp.identity(n, format="csr") * 4.0
    M = M.tocsr()
    return M, abs(M), rng.standard_normal(n)


def perturbed_inverse(M, eps, seed=1):
    """r -> (M^-1 + eps E) r, with E a random matrix of norm about ||M^-1||:
    the residual contracts by about eps a step."""
    inverse = np.linalg.inv(M.toarray())
    E = np.random.default_rng(seed).standard_normal(M.shape) / math.sqrt(M.shape[0])
    P = inverse @ (np.eye(M.shape[0]) + eps * E)
    return lambda r: P @ r


class Rule(unittest.TestCase):
    def test_it_converges_to_the_row_wise_floor(self):
        M, absM, b = stand_in()
        out = cudss.refine_to_stagnation(perturbed_inverse(M, 1e-3), M, absM, b, np)
        self.assertIsNone(out.kind)
        self.assertFalse(out.capped)
        self.assertGreaterEqual(out.steps, 2)
        self.assertLessEqual(out.rowwise, cudss.NEAR_TOL)
        self.assertLess(out.contraction, cudss.STAGNATION_STALL)
        exact = np.linalg.solve(M.toarray(), b)
        np.testing.assert_allclose(out.x, exact, rtol=0, atol=1e-12 * np.abs(exact).max())

    def test_a_dense_matrix(self):
        M, absM, b = stand_in()
        out = cudss.refine_to_stagnation(perturbed_inverse(M, 1e-3), M.toarray(), absM.toarray(), b, np)
        self.assertIsNone(out.kind)
        self.assertLessEqual(out.rowwise, cudss.NEAR_TOL)

    def test_a_first_step_that_contracts_too_little_stalls(self):
        M, absM, b = stand_in()
        out = cudss.refine_to_stagnation(perturbed_inverse(M, 1.0), M, absM, b, np)
        self.assertEqual((out.kind, out.steps), ("contraction", 1))
        self.assertGreater(out.contraction, cudss.STAGNATION_STALL)

    def test_a_solve_that_is_not_finite_stalls(self):
        M, absM, b = stand_in()
        out = cudss.refine_to_stagnation(lambda r: np.full_like(r, np.nan), M, absM, b, np)
        self.assertEqual((out.kind, out.steps, out.contraction), ("contraction", 0, math.inf))

    def test_a_refinement_that_stops_improving_is_a_residual_stall(self):
        """The first step contracts by 0.1; the corrections after it are
        0.95 of what they should be, which halves neither measure: the
        refinement stops, above the acceptance, and keeps that iterate."""
        M, absM, b = stand_in()
        inverse = np.linalg.inv(M.toarray())
        calls = []

        def solve(r):
            calls.append(None)
            if len(calls) == 1:
                return inverse @ r * 0.9  # the first solution: residual 0.1 of b
            if len(calls) == 2:
                return inverse @ r * 0.9  # the first step: contraction 0.1
            return inverse @ r * 0.05  # no step after it halves anything

        out = cudss.refine_to_stagnation(solve, M, absM, b, np)
        self.assertEqual((out.kind, out.capped), ("residual", False))
        self.assertLessEqual(out.contraction, cudss.STAGNATION_STALL)
        self.assertGreater(out.residual, cudss.STAGNATION_ACCEPT)
        self.assertFalse(math.isnan(out.rowwise))

    def test_the_most_steps_cap_it(self):
        M, absM, b = stand_in()
        out = cudss.refine_to_stagnation(perturbed_inverse(M, 0.15), M, absM, b, np, most=2)
        self.assertEqual((out.steps, out.capped, out.kind), (2, True, "residual"))

    def test_a_row_with_a_zero_bound(self):
        """A zero row of M with b_i = 0: |M| |x| + |b| is 0 there, and the
        row counts its residual (0), not 0/0."""
        M, _, b = stand_in()
        M = M.tolil()
        M[0, :] = 0.0
        M[:, 0] = 0.0
        M = M.tocsr()
        M.eliminate_zeros()
        b[0] = 0.0
        inner = np.linalg.inv(M.toarray()[1:, 1:])
        P = np.zeros(M.shape)
        P[1:, 1:] = inner @ (np.eye(M.shape[0] - 1) + 1e-3 * np.random.default_rng(2).standard_normal(inner.shape))
        out = cudss.refine_to_stagnation(lambda r: P @ r, M, abs(M), b, np)
        self.assertIsNone(out.kind)
        self.assertLessEqual(out.rowwise, cudss.NEAR_TOL)

    def test_a_zero_right_hand_side(self):
        M, absM, b = stand_in()
        out = cudss.refine_to_stagnation(lambda r: 0.0 * r, M, absM, 0.0 * b, np)
        self.assertEqual((out.steps, out.kind), (0, None))


class Plumbing(unittest.TestCase):
    def test_fp32_and_cudss_only(self):
        cudss.check_factor_options("float32", "stagnation")
        with self.assertRaisesRegex(ValueError, 'refine "stagnation" is a choice of FP32 factors'):
            cudss.check_factor_options("float64", "stagnation")
        with self.assertRaisesRegex(ValueError, 'refine "auto" is a choice of FP32 factors: factor_dtype "float32"'):
            cudss.check_factor_options("float64", "auto")
        for method in ("cudss", "cudss-lazy", "cudss-padded", "cudss-reuse"):
            check_cudss_factors(method, "float32", "stagnation")
        with self.assertRaisesRegex(ValueError, "are choices of the cuDSS linear solvers"):
            check_cudss_factors("direct", "float32", "stagnation")
        with self.assertRaises(ValueError), cudss_factors("float64", "stagnation"):
            pass

    def test_the_preset(self):
        self.assertIn("fp32-copy-fp64-stagnation-symmetric", LINEAR_PRESETS)
        lp = expand("fp32-copy-fp64-stagnation-symmetric")
        self.assertEqual(
            (lp["factor_dtype"], lp["refine"], lp["linear_solver"], lp["symmetric"]),
            ("float32", "stagnation", "cudss-lazy", True),
        )
        for name, values in LINEAR_PRESETS.items():
            if name != "fp32-copy-fp64-stagnation-symmetric":
                self.assertNotEqual(values["refine"], "stagnation")

    def test_thresholds_and_labels(self):
        self.assertEqual(cudss.guard_thresholds("float32", "stagnation"), cudss.guard_thresholds("float64", 0))
        self.assertEqual(
            cudss.guard_thresholds("float32", "auto"), (cudss.FP32_ROWWISE_TOL, cudss.FP32_ROWWISE_TOL, False)
        )
        self.assertIn('refine "stagnation"', cudss.precision_label("float32", "stagnation"))
        self.assertEqual(
            cudss.precision_label("float32", "auto"),
            "FP32 factors, refinement in FP64 to 1e-06, FP64 factors on a stall",
        )
        settings = LinearSettings(None, "cudss", "pairs", "float32", "stagnation")
        self.assertIn('FP32 factors, refine "stagnation"', linear_line(settings, "cudss", "float32", "stagnation"))
        settings = LinearSettings(None, "cudss", "pairs", "float32", "auto")
        self.assertIn('FP32 factors, refine "auto"', linear_line(settings, "cudss", "float32", "auto"))

    def test_the_command_line_and_the_run_file(self):
        from febio_warp.__main__ import main

        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "r.toml"
            path.write_text(
                f'input = "{SOLID}"\nlinear_solver = "direct"\nfactor_dtype = "float32"\nrefine = "stagnation"\n'
            )
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main(["run", str(path)])
            self.assertEqual(code, 2)
            self.assertIn("refine=stagnation are choices of the cuDSS linear solvers", out.getvalue())
            path.write_text(f'input = "{SOLID}"\nlinear_solver = "direct"\n')
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main(["run", str(path), "--factor-dtype", "float32", "--refine", "stagnation"])
            self.assertEqual(code, 2)
            self.assertIn("refine=stagnation are choices of the cuDSS linear solvers", out.getvalue())


class _Owner:
    """A solver at hand for the refusals: its pivoting and refinement."""

    def __init__(self, refine):
        self.solver = type("S", (), {"pinned": {"pivot": "AUTO"}})()
        self.refine = refine


class Refusals(unittest.TestCase):
    def setUp(self):
        cudss.reset_run_refinement()

    def tearDown(self):
        cudss.reset_run_refinement()

    def test_gradients_and_several_right_hand_sides(self):
        cudss.refuse_gradient_without_pivoting("x")
        cudss.refuse_many_without_pivoting(_Owner("auto"))
        with cudss_factors("float32", "stagnation"):
            with self.assertRaisesRegex(
                cudss.CudssNumericalError, 'the adjoint solve is refused with refine "stagnation"'
            ):
                cudss.refuse_gradient_without_pivoting("the adjoint solve")
        cudss.refuse_gradient_without_pivoting("x")  # the run's choice ends with it
        with self.assertRaisesRegex(cudss.CudssNumericalError, 'refine "stagnation"'):
            cudss.refuse_gradient_without_pivoting("x", _Owner("stagnation"))
        with self.assertRaisesRegex(
            cudss.CudssNumericalError, 'back_solve_many on factors is refused with refine "stagnation"'
        ):
            cudss.refuse_many_without_pivoting(_Owner("stagnation"))

    def test_the_gradient_entries(self):
        """The adjoint, the sweep over steps and the forward sensitivities
        refuse up front under the value in force."""
        from febio_warp.sensitivity.adjoint import adjoint_solve
        from febio_warp.sensitivity.forward import parameter_sensitivity
        from febio_warp.sensitivity.over_steps import run_gradient

        with cudss_factors("float32", "stagnation"):
            for entry in (adjoint_solve, parameter_sensitivity, run_gradient):
                with (
                    self.subTest(entry=entry.__name__),
                    self.assertRaisesRegex(cudss.CudssNumericalError, "stagnation"),
                ):
                    entry(None, None, None)

    def test_a_failed_attempt_moves_its_step_to_fp64(self):
        cudss.reset_stats()
        with cudss_factors("float32", "auto"):
            self.assertFalse(cudss.attempt_failed("x"))
            self.assertFalse(cudss.step_converged())
            self.assertFalse(cudss_attempt_failed("x"))
            self.assertFalse(cudss_step_converged())
            self.assertFalse(cudss.run_refinement()["fallen_back"])
        with cudss_factors("float32", "stagnation"), warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            for _ in range(2):  # two time steps, each failing twice before it converges
                self.assertTrue(cudss_attempt_failed("x"))
                self.assertFalse(cudss.attempt_failed("y"), "once a time step")
                record = cudss.run_refinement()
                self.assertTrue(record["stagnation_fp64_step"])
                self.assertFalse(record["fallen_back"])
                # A solver made while the step retries factors in FP64.
                options = cudss.FactorOptions()
                options._set_factor_options(False, None, None)
                self.assertEqual(
                    (options.factor_dtype, options.refine, options.fell_back), ("float64", "stagnation", True)
                )
                self.assertEqual(options.rowwise_tol, cudss.ROWWISE_TOL)
                self.assertTrue(cudss_step_converged())
                self.assertFalse(cudss.step_converged())
                # ...and one made after the step converged, in FP32 again.
                options = cudss.FactorOptions()
                options._set_factor_options(False, None, None)
                self.assertEqual((options.factor_dtype, options.fell_back), ("float32", False))
            cudss.run_refinement()["stagnation_steps"][1] += 1
            self.assertIn("2 time steps retried on FP64 factors", cudss.refinement_summary())
        self.assertEqual(cudss.STATS["stagnation_attempt_fallbacks"], 2)
        self.assertEqual(sum(issubclass(w.category, cudss.CudssFallbackWarning) for w in said), 1, "once a run")


def end_displacement(results):
    return np.asarray(results.states[-1].displacement)


@needs_cudss
class Solves(unittest.TestCase):
    def setUp(self):
        forget_solvers()

    def tearDown(self):
        forget_solvers()

    def compare(self, make, symmetric):
        reference = run(make(), linear_solver="cudss", symmetric=symmetric)
        lines = []
        cudss.reset_stats()
        results = run(
            make(),
            log=lines.append,
            linear_solver="cudss",
            factor_dtype="float32",
            refine="stagnation",
            symmetric=symmetric,
        )
        text = "\n".join(lines)
        self.assertIn('FP32 factors, refine "stagnation"', text)
        self.assertIn('FP32 refinement "stagnation": solves by steps', text)
        self.assertGreater(cudss.STATS["stagnation_solves"], 0)
        self.assertGreater(cudss.STATS["stagnation_steps"], 0)
        self.assertEqual(cudss.STATS["stagnation_attempt_fallbacks"], 0)
        x64, x = end_displacement(reference), end_displacement(results)
        np.testing.assert_allclose(x, x64, rtol=0, atol=TOLERANCE * np.abs(x64).max())

    def test_a_symmetric_truss_model(self):
        self.compare(lambda: build_system(model(), device=DEVICE, trusses="tension-only"), True)

    def test_a_general_solid(self):
        self.compare(lambda: build_system(read_feb(SOLID), device=DEVICE), False)


@needs_cudss
class Redo(unittest.TestCase):
    def setUp(self):
        forget_solvers()
        self.saved = cudss.STAGNATION_STALL

    def tearDown(self):
        cudss.STAGNATION_STALL = self.saved
        forget_solvers()

    def test_a_stall_is_redone_on_fp64_factors(self):
        from febio_warp.solvers.linear import cudss_reuse

        A, system = solid_matrix(SOLID)
        b = wp.array(np.random.default_rng(3).standard_normal((system.n, 3)), dtype=wp.vec3d, device=DEVICE)
        exact = cudss.CudssSolver(A)
        try:
            exact.factor(A)
            x64 = exact.back_solve(b).numpy().reshape(-1)
        finally:
            exact.close()
        makers = {
            "cudss": lambda: cudss.CudssSolver(A, factor_dtype="float32", refine="stagnation"),
            "cudss-lazy": lambda: cudss_reuse.LazyCudssSolver(
                A.nrow, A.values.device, factor_dtype="float32", refine="stagnation"
            ),
        }
        for name, make in makers.items():
            with self.subTest(solver=name):
                cudss.reset_stats()
                solver = make()
                try:
                    solver.factor(A)
                    cudss.STAGNATION_STALL = -1.0  # every first step stalls
                    x = solver.back_solve(b).numpy().reshape(-1)
                    self.assertEqual(cudss.STATS["stagnation_contraction_stalls"], 1)
                    self.assertEqual(cudss.STATS["stagnation_redo_factorizations"], 1)
                    self.assertGreater(cudss.STATS["stagnation_seconds_redo"], 0.0)
                    np.testing.assert_allclose(x, x64, rtol=0, atol=TOLERANCE * np.abs(x64).max())
                    # The FP32 factors stay, and serve the next solve.
                    self.assertEqual((solver.factor_dtype, solver.solver.pinned["precision"]), ("float32", "float32"))
                    cudss.STAGNATION_STALL = self.saved
                    x = solver.back_solve(b).numpy().reshape(-1)
                    self.assertEqual(cudss.STATS["stagnation_redo_factorizations"], 1)
                    self.assertEqual(cudss.STATS["stagnation_solves"], 2)
                    np.testing.assert_allclose(x, x64, rtol=0, atol=TOLERANCE * np.abs(x64).max())
                    with self.assertRaisesRegex(cudss.CudssNumericalError, "stagnation"):
                        solver.back_solve_many(wp.array(b.numpy()[None], dtype=wp.vec3d, device=DEVICE))
                finally:
                    solver.close()


@needs_cudss
class Cache(unittest.TestCase):
    def setUp(self):
        forget_solvers()

    def tearDown(self):
        forget_solvers()

    def test_stagnation_and_auto_do_not_share_a_solver(self):
        A, _ = solid_matrix(SOLID)
        with cudss_factors("float32", "auto"):
            auto = cudss.solver_for(A)
            self.assertIs(cudss.solver_for(A), auto)
        with cudss_factors("float32", "stagnation"):
            stagnation = cudss.solver_for(A)
        self.assertIsNot(stagnation, auto)
        self.assertEqual((auto.refine, stagnation.refine), ("auto", "stagnation"))
        self.assertEqual(auto.generation, -1, "the ended run's solver of the other setting is dropped")
        self.assertEqual(len(cudss._SOLVERS), 1)


def analyses(method):
    from febio_warp.solvers.linear import cudss_reuse

    return (cudss if method == "cudss" else cudss_reuse).STATS["analyses"]


@contextlib.contextmanager
def factorizations(system):
    """Record (attempt, precision) of every cuDSS factorization in the
    block: the attempt of `system.fault` (Fault.attempts) and the precision
    pinned on the cuDSS solver factored (cudss.pin_settings), read where
    every solver class counts its perturbed pivots (cudss.count_pivots)."""
    records, count = [], cudss.count_pivots

    def spy(solver):
        records.append((system.fault.attempts, solver.pinned["precision"]))
        count(solver)

    cudss.count_pivots = spy
    try:
        yield records
    finally:
        cudss.count_pivots = count


def kept_factors(time_stepper=True):
    """The truss model with BFGS (max_ups 10) and no reformation at the
    start of a time step: Newton keeps its factors from one step to the next."""
    m = model(time_stepper=time_stepper)
    solver = m.steps[0].control.child("solver")
    solver.set("reform_each_time_step", 0)
    solver.child("qn_method").set("max_ups", 10)
    return m


@needs_cudss
class Attempt(unittest.TestCase):
    def setUp(self):
        forget_solvers()

    def tearDown(self):
        forget_solvers()

    def test_a_failed_attempt_retries_on_fp64_then_returns_to_fp32(self):
        for method in ("cudss", "cudss-padded", "cudss-lazy", "cudss-reuse"):
            with self.subTest(method=method):
                forget_solvers()
                reference = build_system(model(time_stepper=True), device=DEVICE, trusses="tension-only")
                reference.fault = Fault(1)
                expected = run(reference, linear_solver=method)
                fp64_analyses = analyses(method)
                forget_solvers()
                system = build_system(model(time_stepper=True), device=DEVICE, trusses="tension-only")
                system.fault = Fault(1, 1, "non-finite")
                lines = []
                with warnings.catch_warnings(record=True) as said, factorizations(system) as made:
                    warnings.simplefilter("always")
                    results = run(
                        system, log=lines.append, linear_solver=method, factor_dtype="float32", refine="stagnation"
                    )
                self.assertTrue(system.fault.fired)
                # The failed attempt on FP32 factors, its retry on FP64
                # factors only, the attempts after it on FP32 factors (an
                # FP64 factorization there is a stalled solve's redo).
                precisions = {a: {p for b, p in made if b == a} for a, _ in made}
                self.assertEqual(precisions[1], {"float32"})
                self.assertEqual(precisions[2], {"float64"})
                later = [p for a, p in made if a > 2]
                self.assertIn("float32", later)
                self.assertLessEqual(later.count("float64"), cudss.STATS["stagnation_redo_factorizations"])
                self.assertGreater(len(results.states), 2, "time steps after the one retried")
                self.assertEqual(cudss.STATS["stagnation_attempt_fallbacks"], 1)
                record = cudss.RUN_REFINEMENT
                self.assertEqual((record["stagnation_fp64_steps"], record["stagnation_fp64_step"]), (1, False))
                self.assertFalse(record["fallen_back"])
                self.assertEqual(sum(issubclass(w.category, cudss.CudssFallbackWarning) for w in said), 1)
                self.assertIn("1 time steps retried on FP64 factors", "\n".join(lines))
                # The FP32 analysis of the failed attempt, one FP64 solver
                # for the pattern through the retry, and FP32 again after it.
                self.assertEqual(analyses(method), fp64_analyses + 2)
                self.assertGreater(cudss.STATS["stagnation_solves"], 1)
                self.assertEqual([s.time for s in results.states], [s.time for s in expected.states])
                x64, x = end_displacement(expected), end_displacement(results)
                np.testing.assert_allclose(x, x64, rtol=0, atol=TOLERANCE * np.abs(x64).max())

    def test_factors_kept_across_time_steps_are_reformed_after_the_fp64_retries(self):
        """BFGS keeps its factors into the next time step; the solvers
        dropped after the retries on FP64 factors, and those dropped after
        an attempt that failed before Newton began it, would leave it
        factors that are refused (RuntimeError, not SolveError). Each
        fault: (attempt, iteration) of Fault."""
        for method in ("cudss", "cudss-lazy"):
            for attempt, iteration in ((1, 1), (2, None)):
                with self.subTest(method=method, attempt=attempt, iteration=iteration):
                    forget_solvers()
                    reference = build_system(kept_factors(), device=DEVICE, trusses="tension-only", nonlinear="input")
                    reference.fault = Fault(attempt, iteration, "non-finite")
                    expected = run(reference, linear_solver=method)
                    forget_solvers()
                    system = build_system(kept_factors(), device=DEVICE, trusses="tension-only", nonlinear="input")
                    system.fault = Fault(attempt, iteration, "non-finite")
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", cudss.CudssFallbackWarning)
                        results = run(system, linear_solver=method, factor_dtype="float32", refine="stagnation")
                    self.assertTrue(system.fault.fired)
                    self.assertEqual(cudss.RUN_REFINEMENT["stagnation_fp64_steps"], 1)
                    self.assertGreater(len(results.states), 3, "time steps after the one retried")
                    self.assertEqual([s.time for s in results.states], [s.time for s in expected.states])
                    x64, x = end_displacement(expected), end_displacement(results)
                    np.testing.assert_allclose(x, x64, rtol=0, atol=TOLERANCE * np.abs(x64).max())


if __name__ == "__main__":
    unittest.main()
