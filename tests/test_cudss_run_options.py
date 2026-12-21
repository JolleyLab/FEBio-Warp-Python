"""A run's cuDSS factor options and record of refinement are the run's own
(solvers/linear/cudss.py, RunOptions; warp_linear.cudss_factors), held in a
context variable for the run and not in the module: a run in another thread
does not see them, the module's FACTOR_DTYPE and REFINE stay the defaults
outside every run, and a solver kept under other settings of the same size
is dropped when a new one is made (cudss.evict_other_settings).

The CPU tests need no GPU package; the GPU ones need nvmath-python, CuPy and
FEBIO_WARP_TEST_DEVICE=cuda:N. There is no GPU test of two runs in threads:
cuDSS is not thread-safe (its documentation, "Thread safety"), and
nvmath-python 1.1's cuDSS interface fails in a thread other than the one
that imported it (a thread-local made at import).
"""

import threading
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)
from test_cudss_failure import forget_solvers, needs_cudss
from test_cudss_precision import FP32_AGREEMENT, SHELL, SOLID, flat, solid_matrix

from febio_warp.solvers.linear import cudss
from febio_warp.solvers.linear.warp_linear import cudss_factors, factor, sparse_host_solve

#: How long a thread waits at a barrier before the test fails, in seconds.
WAIT = 60.0


class Context(unittest.TestCase):
    """Run anywhere: what a run's block sets, in its thread and outside it."""

    def setUp(self):
        cudss.reset_run_refinement()

    def tearDown(self):
        cudss.reset_run_refinement()

    def test_block_sets_and_ends(self):
        module = (cudss.FACTOR_DTYPE, cudss.REFINE)
        self.assertIsNone(cudss.current_run())
        with cudss_factors("float32", 1) as label:
            self.assertEqual(label, "FP32 factors, 1 refinement in FP64")
            self.assertEqual(cudss.factor_options(), ("float32", 1))
            self.assertEqual(cudss.settings_key()[-2:], ("float32", 1))
            self.assertEqual(cudss.resolve_factor_options(None, None), ("float32", 1))
            self.assertEqual((cudss.FACTOR_DTYPE, cudss.REFINE), module, "the module's settings are not changed")
        self.assertIsNone(cudss.current_run())
        self.assertEqual(cudss.factor_options(), module)

    def test_nested_blocks(self):
        """None inherits the enclosing block's choice; the outer one is back after the inner."""
        with cudss_factors("float32", "auto"):
            with cudss_factors():
                self.assertEqual(cudss.factor_options(), ("float32", "auto"))
            with cudss_factors("float64", 0):
                self.assertEqual(cudss.factor_options(), ("float64", 0))
            self.assertEqual(cudss.factor_options(), ("float32", "auto"))

    def test_module_default_outside_a_block(self):
        """Setting the module's FACTOR_DTYPE still governs outside every run, and is the default of a block."""
        before = (cudss.FACTOR_DTYPE, cudss.REFINE)
        try:
            cudss.FACTOR_DTYPE, cudss.REFINE = "float32", 1
            self.assertEqual(cudss.factor_options(), ("float32", 1))
            with cudss_factors():
                self.assertEqual(cudss.factor_options(), ("float32", 1))
            with cudss_factors("float64"):
                self.assertEqual(cudss.factor_options(), ("float64", 0))
        finally:
            cudss.FACTOR_DTYPE, cudss.REFINE = before

    def test_record_is_the_runs_and_copied_at_the_end(self):
        cudss.RUN_REFINEMENT["slow_refinements"] = 7  # what an earlier run left
        with cudss_factors("float32", 1):
            record = cudss.run_refinement()
            self.assertIsNot(record, cudss.RUN_REFINEMENT)
            self.assertEqual(record["slow_refinements"], 0, "a run starts with a record of its own")
            record["slow_refinements"] = 3
            record["fallen_back"] = True
            self.assertIn("3 solves above", cudss.refinement_summary())
        self.assertEqual(cudss.RUN_REFINEMENT["slow_refinements"], 3)
        self.assertTrue(cudss.RUN_REFINEMENT["fallen_back"])
        self.assertIs(cudss.run_refinement(), cudss.RUN_REFINEMENT)

    def test_threads_do_not_share_a_run(self):
        """A run in one thread is not seen by another, which keeps the module's default
        and makes its own run; the first run's choice and record are as they were."""
        module = (cudss.FACTOR_DTYPE, cudss.REFINE)
        inside = threading.Barrier(2, timeout=WAIT)
        b_done = threading.Event()
        seen, errors = {}, []

        def a():
            try:
                with cudss_factors("float32", "auto"):
                    cudss.run_refinement()["fallen_back"] = True
                    inside.wait()
                    if not b_done.wait(WAIT):
                        raise TimeoutError("thread B did not finish")
                    seen["a"] = (cudss.factor_options(), cudss.run_refinement()["fallen_back"])
            except Exception as err:
                errors.append(err)
                inside.abort()

        def b():
            try:
                inside.wait()
                seen["b_outside"] = (
                    cudss.current_run(),
                    cudss.factor_options(),
                    cudss.resolve_factor_options(None, None),
                    cudss.settings_key()[-2:],
                )
                with cudss_factors("float64", 1):
                    seen["b_inside"] = (cudss.factor_options(), cudss.run_refinement()["fallen_back"])
            except Exception as err:
                errors.append(err)
            finally:
                b_done.set()

        threads = [threading.Thread(target=a), threading.Thread(target=b)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(2 * WAIT)
        self.assertEqual(errors, [])
        self.assertEqual(seen["b_outside"], (None, module, module, module))
        self.assertEqual(seen["b_inside"], (("float64", 1), False), "A's fallback is not B's")
        self.assertEqual(seen["a"], (("float32", "auto"), True), "B's run left A's as it was")
        self.assertEqual((cudss.FACTOR_DTYPE, cudss.REFINE), module)


class _Kept:
    """A stand-in for a kept solver: what `discard` and the eviction read."""

    def __init__(self, run=None, fell_back=False):
        self.run, self.fell_back, self.closed, self.generation = run, fell_back, False, 0

    def close(self):
        self.closed = True


class Eviction(unittest.TestCase):
    """Run anywhere: cudss.evict_other_settings on a cache of stand-ins."""

    def test_other_settings_of_the_size_go(self):
        fp64 = ("cuda:0", 10, "AUTO", "AUTO", False, "float64", 0)
        fp32 = ("cuda:0", 10, "AUTO", "AUTO", False, "float32", 1)
        other_size = ("cuda:0", 11, "AUTO", "AUTO", False, "float32", 1)
        other_device = ("cuda:1", 10, "AUTO", "AUTO", False, "float32", 1)
        lazy = ("cuda:0", 10, True, "AUTO", "AUTO", False, "float32", 1)  # cudss_reuse's key: `lazy` third
        solvers = {k: _Kept() for k in (fp32, other_size, other_device, lazy)}
        kept = dict(solvers)
        cudss.evict_other_settings(solvers, fp64)
        self.assertEqual(set(solvers), {other_size, other_device}, "the same size and device, other settings, go")
        self.assertTrue(kept[fp32].closed and kept[lazy].closed)
        self.assertEqual(kept[fp32].generation, -1)
        self.assertFalse(kept[other_size].closed)

    def test_same_settings_stay(self):
        fp32 = ("cuda:0", 10, "AUTO", "AUTO", False, "float32", 1)
        fp32_lazy = ("cuda:0", 10, True, "AUTO", "AUTO", False, "float32", 1)
        solvers = {fp32: _Kept()}
        cudss.evict_other_settings(solvers, fp32_lazy)
        self.assertIn(fp32, solvers)

    def test_a_live_runs_solvers_stay(self):
        live, ended = cudss.RunOptions("float32", 1), cudss.RunOptions("float32", "auto")
        ended.active = False
        a = ("cuda:0", 10, "AUTO", "AUTO", False, "float32", 1)
        b = ("cuda:0", 10, "AUTO", "AUTO", False, "float32", "auto")
        solvers = {a: _Kept(run=live), b: _Kept(run=ended)}
        cudss.evict_other_settings(solvers, ("cuda:0", 10, "AUTO", "AUTO", False, "float64", 0))
        self.assertEqual(set(solvers), {a})

    def test_a_live_runs_fallen_back_solver_stays_at_another_runs_start(self):
        live, ended = cudss.RunOptions("float32", "auto"), cudss.RunOptions("float32", "auto")
        ended.active = False
        saved = dict(cudss._SOLVERS)
        cudss._SOLVERS.clear()
        try:
            a, b = (
                ("x", 1, "AUTO", "AUTO", False, "float32", "auto"),
                ("y", 1, "AUTO", "AUTO", False, "float32", "auto"),
            )
            cudss._SOLVERS.update({a: _Kept(run=live, fell_back=True), b: _Kept(run=ended, fell_back=True)})
            with cudss_factors("float32", "auto"):
                self.assertEqual(set(cudss._SOLVERS), {a})
        finally:
            cudss._SOLVERS.clear()
            cudss._SOLVERS.update(saved)


@needs_cudss
class Solvers(unittest.TestCase):
    """On a GPU: the caches under runs of different settings."""

    @classmethod
    def setUpClass(cls):
        cls.solid, _ = solid_matrix(SOLID)
        cls.shell, _ = solid_matrix(SHELL)

    def setUp(self):
        forget_solvers()

    def tearDown(self):
        forget_solvers()

    def rhs(self, A, seed=3):
        import warp as wp

        return wp.array(np.random.default_rng(seed).standard_normal((A.nrow, 3)), dtype=wp.vec3d, device=DEVICE)

    def check(self, A, b, x, tol):
        reference = sparse_host_solve(A, b)
        np.testing.assert_allclose(flat(x), reference, atol=tol * np.abs(reference).max(), rtol=0)

    def test_fp64_after_fp32_keeps_one_solver(self):
        from febio_warp.solvers.linear import cudss_reuse

        A, b = self.solid, self.rhs(self.solid)
        for method, cache in (("cudss", cudss._SOLVERS), ("cudss-lazy", cudss_reuse._SOLVERS)):
            with self.subTest(method=method):
                forget_solvers()
                with cudss_factors("float32", 1):
                    self.check(A, b, factor(A, method).back_solve(b), FP32_AGREEMENT[1])
                self.assertEqual([s.factor_dtype for s in cache.values()], ["float32"])
                self.check(A, b, factor(A, method).back_solve(b), 1e-12)
                self.assertEqual([s.factor_dtype for s in cache.values()], ["float64"], "the FP32 solver is dropped")

    def test_runs_of_one_setting_keep_their_analysis(self):
        A, b = self.solid, self.rhs(self.solid)
        with cudss_factors("float32", 1):
            factor(A, "cudss").back_solve(b)
        analyses = cudss.STATS["analyses"]
        with cudss_factors("float32", 1):
            self.check(A, b, factor(A, "cudss").back_solve(b), FP32_AGREEMENT[1])
        self.assertEqual(cudss.STATS["analyses"], analyses)


if __name__ == "__main__":
    unittest.main()
