# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""refine="auto" of the cuDSS solvers on FP32 factors (solvers/linear/cudss.py:
_refine_auto, AUTO_TOL, STEP_RATIO_STALL, FactorOptions._fall_back). Needs
nvmath-python, CuPy and a CUDA device; skipped otherwise.

    shell       the thin shell's tangent (sh_cf_cantilever_quad4_t01_h05;
                cond(S M S) 4.8e7): the refinement's step ratio is 0.45, a
                stall, so the solver falls back to FP64 factors, once, for
                one vector and for several columns; the solution is FP64's,
                and the next solve stays on the FP64 factors
    solid       a tangent of moderate condition (bk_traction_hex8): "auto"
                stays on FP32 factors, two steps (AUTO_MIN_STEPS), within
                AUTO_TOL
    pinned      the FP64 solver of a fallback reads back the pinned settings
    rule        on a stand-in (M = I, FP32 factors replaced by a scaling of
                each unknown): a slow mode small in the first correction,
                which one step would accept at a forward error of 2e-5, is
                caught at the second (AUTO_MIN_STEPS); a correction that is
                not finite stalls; AUTO_MAX_STEPS steps above AUTO_TOL stall.
                Through a solver, a NaN correction falls back to FP64
    re-plan     the lazy and grow-only solvers, fallen back on the shell,
                analyse a new pattern in FP64
    runs        a run on the shell logs the precision of "auto" and its end
                line (steps, step ratio, fallbacks) and warns once; the
                next run in the same process starts on FP32 factors again,
                not on the solver the first run left in FP64

The refusals of "auto" with FP64 factors are in test_cudss_precision.py
(Refusals), the run file's in test_runfile.py. The fixed refinements keep
their contraction signal (test_cudss_precision.py, Contraction).

Tolerances: the solution against an FP64 solve of the same matrix,
relative to its largest entry: 1e-8 after a fallback (an FP64 solve,
measured 1e-15), and 10 AUTO_TOL on the solid (measured 1.7e-8: the
estimate was within 0.23 to 2.2 times the forward error where that was
above 1e-7, over the Newton solves of four applications; December 19, 2026,
cuDSS 1.0.0, Quadro RTX 8000). No FEBio reference: FEBio has no FP32
factors (docs/design/beyond_febio.md, A29).
"""

import unittest
import warnings

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)
from test_cudss_failure import forget_solvers, needs_cudss
from test_cudss_precision import SHELL, SOLID, solid_matrix

from febio_warp.analysis.steps import build_system, run
from febio_warp.io import read_feb

wp.config.quiet = True


def flat(x):
    return x.numpy().reshape(-1)


@needs_cudss
class Auto(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {}
        for name, path in (("shell", SHELL), ("solid", SOLID)):
            A, system = solid_matrix(path)
            b = wp.array(np.random.default_rng(3).standard_normal((system.n, 3)), dtype=wp.vec3d, device=DEVICE)
            cls.cases[name] = (A, b)

    def setUp(self):
        from febio_warp.solvers.linear import cudss

        forget_solvers()
        cudss.reset_run_refinement()

    def tearDown(self):
        from febio_warp.solvers.linear import cudss

        forget_solvers()
        cudss.reset_run_refinement()

    def fp64(self, name):
        from febio_warp.solvers.linear import cudss

        A, b = self.cases[name]
        solver = cudss.CudssSolver(A)
        try:
            solver.factor(A)
            return flat(solver.back_solve(b))
        finally:
            solver.close()

    def test_shell_falls_back_once_and_stays(self):
        from febio_warp.solvers.linear import cudss

        x64 = self.fp64("shell")
        scale = np.abs(x64).max()
        A, b = self.cases["shell"]
        for many in (False, True):
            with self.subTest(many=many):
                cudss.reset_stats()
                cudss.reset_run_refinement()
                solver = cudss.CudssSolver(A, factor_dtype="float32", refine="auto")
                try:
                    solver.factor(A)
                    with warnings.catch_warnings(record=True) as said:
                        warnings.simplefilter("always")
                        if many:
                            B = wp.array(np.stack([b.numpy(), -2.0 * b.numpy()]), dtype=wp.vec3d, device=DEVICE)
                            x = solver.back_solve_many(B).numpy()[0].reshape(-1)
                        else:
                            x = flat(solver.back_solve(b))
                        again = flat(solver.back_solve(b))
                    self.assertEqual(cudss.STATS["fallbacks"], 1, "one fallback, and the next solve stays FP64")
                    self.assertEqual((solver.factor_dtype, solver.fell_back), ("float64", True))
                    self.assertEqual(sum(issubclass(w.category, cudss.CudssFallbackWarning) for w in said), 1)
                    np.testing.assert_allclose(x, x64, rtol=0, atol=1e-8 * scale)
                    np.testing.assert_allclose(again, x64, rtol=0, atol=1e-8 * scale)
                    cudss.assert_pinned(solver.solver)
                    self.assertAlmostEqual(cudss._cudss_backend.read_config(solver.solver)["PIVOT_EPSILON"], 1e-13)
                finally:
                    solver.close()

    def test_solid_stays_fp32(self):
        from febio_warp.solvers.linear import cudss

        x64 = self.fp64("solid")
        scale = np.abs(x64).max()
        A, b = self.cases["solid"]
        cudss.reset_stats()
        solver = cudss.CudssSolver(A, factor_dtype="float32", refine="auto")
        try:
            solver.factor(A)
            x = flat(solver.back_solve(b))
            self.assertEqual((solver.factor_dtype, cudss.STATS["fallbacks"]), ("float32", 0))
            # Two steps: the fewest (AUTO_MIN_STEPS), the second measuring the step ratio.
            self.assertEqual((cudss.STATS["auto_solves"], cudss.STATS["auto_steps_max"]), (1, cudss.AUTO_MIN_STEPS))
            self.assertLessEqual(cudss.STATS["step_ratio_max"], cudss.STEP_RATIO_STALL)
            np.testing.assert_allclose(x, x64, rtol=0, atol=10 * cudss.AUTO_TOL * scale)
        finally:
            solver.close()


class _StandIn:
    """An owner for `cudss._refine_auto`: M = I on the device."""

    def __init__(self, n):
        import cupyx.scipy.sparse as csp

        self.M = csp.identity(n, dtype=np.float64, format="csr")

    def held(self):
        return self.M


@needs_cudss
class Rule(unittest.TestCase):
    """The rule of `_refine_auto` on a stand-in whose "factors" scale each
    unknown by f: the error of a component shrinks by 1 - f a step."""

    def setUp(self):
        from febio_warp.solvers.linear import cudss

        cudss.reset_run_refinement()
        self.saved = (cudss.AUTO_MIN_STEPS, cudss.AUTO_MAX_STEPS)

    def tearDown(self):
        from febio_warp.solvers.linear import cudss

        cudss.AUTO_MIN_STEPS, cudss.AUTO_MAX_STEPS = self.saved
        cudss.reset_run_refinement()

    def refine(self, f, b):
        import cupy as cp

        from febio_warp.solvers.linear import cudss

        f, b = cp.asarray(f), cp.asarray(b)
        return cudss._refine_auto(_StandIn(b.shape[0]), b, f * b, lambda r: f * r)

    def test_a_slow_mode_is_caught_at_the_second_step(self):
        from febio_warp.solvers.linear import cudss

        f = np.full(50, 1.0 / (1.0 + 1e-7))
        f[0] = 0.55  # step ratio 0.45 in this unknown
        b = np.ones(50)
        b[0] = 1e-4  # small in the first correction: delta_1 2.5e-5
        cudss.AUTO_MIN_STEPS = 1  # the rule before: accepted after one step
        x = self.refine(f, b).get()
        self.assertGreater(abs(x[0] - b[0]), 1e-5, "one step accepts a forward error of 2e-5")
        cudss.AUTO_MIN_STEPS = self.saved[0]
        with self.assertRaisesRegex(cudss._Stall, "step ratio of the refinement is 0.45 at step 2"):
            self.refine(f, b)

    def test_a_correction_that_is_not_finite_stalls(self):
        import cupy as cp

        from febio_warp.solvers.linear import cudss

        b = cp.ones(20)
        nan = cp.full(20, cp.nan)
        with self.assertRaisesRegex(cudss._Stall, "not finite at step 1"):
            cudss._refine_auto(_StandIn(20), b, 0.9 * b, lambda r: nan)

    def test_the_most_steps_stall(self):
        from febio_warp.solvers.linear import cudss

        cudss.AUTO_MAX_STEPS = 2  # a step ratio of 0.05 needs four steps to 1e-6
        with self.assertRaisesRegex(cudss._Stall, "after 2 steps, above 1e-06"):
            self.refine(np.full(20, 0.95), np.ones(20))

    def test_a_nan_correction_falls_back_through_a_solver(self):
        import cupy as cp

        from febio_warp.solvers.linear import cudss

        A, system = solid_matrix(SOLID)
        b = wp.array(np.random.default_rng(5).standard_normal((system.n, 3)), dtype=wp.vec3d, device=DEVICE)
        exact = cudss.CudssSolver(A)
        solver = cudss.CudssSolver(A, factor_dtype="float32", refine="auto")
        substitute = cudss._substitute_one
        calls = []

        def poisoned(owner, r):
            calls.append(owner.factor_dtype)
            y = substitute(owner, r)
            return cp.full_like(y, cp.nan) if len(calls) == 2 else y  # the first correction

        try:
            exact.factor(A)
            x64 = flat(exact.back_solve(b))
            solver.factor(A)
            cudss.reset_stats()
            cudss._substitute_one = poisoned
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", cudss.CudssFallbackWarning)
                x = flat(solver.back_solve(b))
        finally:
            cudss._substitute_one = substitute
            exact.close()
            solver.close()
        self.assertEqual((cudss.STATS["fallbacks"], calls[-1]), (1, "float64"))
        np.testing.assert_allclose(x, x64, rtol=0, atol=1e-8 * np.abs(x64).max())


@needs_cudss
class Replan(unittest.TestCase):
    """A lazy or grow-only solver that fell back analyses a new pattern in FP64."""

    def setUp(self):
        from febio_warp.solvers.linear import cudss

        forget_solvers()
        cudss.reset_run_refinement()

    def tearDown(self):
        from febio_warp.solvers.linear import cudss

        forget_solvers()
        cudss.reset_run_refinement()

    def test_lazy_and_padded(self):
        import warp.sparse as wps
        from test_cudss_guard import block_rows

        from febio_warp.solvers.linear import cudss, cudss_reuse

        A, system = solid_matrix(SHELL)
        rows, cols, nnz = block_rows(A)
        # A new pattern: two blocks coupling the last block row with the one
        # before it where A has none, small against the diagonal.
        present = set(zip(rows.tolist(), cols.tolist()))
        i = A.nrow - 1
        j = next(j for j in range(i - 2, -1, -1) if (i, j) not in present)
        values = A.values.numpy()[:nnz]
        small = 1e-6 * np.abs(values).max() * np.eye(3)
        B = wps.bsr_from_triplets(
            A.nrow,
            A.ncol,
            wp.array(np.concatenate([rows, [i, j]]).astype(np.int32), dtype=wp.int32, device=DEVICE),
            wp.array(np.concatenate([cols, [j, i]]).astype(np.int32), dtype=wp.int32, device=DEVICE),
            wp.array(np.concatenate([values, [small, small]]), dtype=wp.mat33d, device=DEVICE),
        )
        b = wp.array(np.random.default_rng(9).standard_normal((system.n, 3)), dtype=wp.vec3d, device=DEVICE)
        exact = cudss.CudssSolver(B)
        try:
            exact.factor(B)
            x64 = flat(exact.back_solve(b))
        finally:
            exact.close()
        for kind in (cudss_reuse.LazyCudssSolver, cudss_reuse.PaddedCudssSolver):
            with self.subTest(solver=kind.__name__):
                cudss.reset_stats()
                cudss.reset_run_refinement()
                solver = kind(A.nrow, A.values.device, factor_dtype="float32", refine="auto")
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", cudss.CudssFallbackWarning)
                        solver.factor(A)
                        solver.back_solve(b)
                        self.assertEqual(solver.factor_dtype, "float64")
                        analyses = cudss_reuse.STATS["analyses"]
                        solver.factor(B)  # a block outside the pattern: a new analysis
                        x = flat(solver.back_solve(b))
                    self.assertGreater(cudss_reuse.STATS["analyses"], analyses)
                    self.assertEqual(solver.solver.pinned["precision"], "float64")
                    cudss.assert_pinned(solver.solver)
                    self.assertEqual(cudss.STATS["fallbacks"], 1)
                    np.testing.assert_allclose(x, x64, rtol=0, atol=1e-8 * np.abs(x64).max())
                finally:
                    solver.close()


@needs_cudss
class Runs(unittest.TestCase):
    def setUp(self):
        forget_solvers()

    def tearDown(self):
        forget_solvers()

    def run_shell(self, method):
        from febio_warp.solvers.linear import cudss

        system = build_system(read_feb(SHELL), device=DEVICE)
        lines = []
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            run(system, log=lines.append, linear_solver=method, factor_dtype="float32", refine="auto")
        fallbacks = sum(issubclass(w.category, cudss.CudssFallbackWarning) for w in said)
        return "\n".join(lines), fallbacks, dict(cudss.RUN_REFINEMENT)

    def test_a_run_falls_back_and_the_next_starts_fp32(self):
        for method in ("cudss", "cudss-lazy"):
            with self.subTest(method=method):
                forget_solvers()
                text, warned, first = self.run_shell(method)
                self.assertIn("FP32 factors, refinement in FP64 to 1e-06, FP64 factors on a stall", text)
                self.assertRegex(text, r"FP32 refinement to 1e-06: solves by steps .*; largest step ratio")
                self.assertGreaterEqual(first["fallbacks"], 1)
                self.assertEqual(warned, 1, "the fallback is said once per run")
                # The solver the first run left is FP64 under a key that says
                # FP32: the second run drops it and starts on FP32 factors,
                # which fall back again on this shell.
                _, warned, second = self.run_shell(method)
                self.assertGreaterEqual(second["fallbacks"], 1)
                self.assertEqual(warned, 1)


if __name__ == "__main__":
    unittest.main()
