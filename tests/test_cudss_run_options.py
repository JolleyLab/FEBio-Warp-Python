"""A run's cuDSS factor options and record of refinement are the run's own
(solvers/linear/cudss.py, RunOptions; warp_linear.cudss_factors), held in a
context variable for the run and not in the module: a run in another thread
does not see them, the module's FACTOR_DTYPE and REFINE stay the defaults
outside every run, and a solver kept under other settings of the same size
is dropped when a new one is made (cudss.evict_other_settings). The
pivoting (`pivot`, cudss.pivot_in_force) is the run's in the same way:
under "NONE" the solver reads back PIVOT_TYPE 1, solves, and refuses
several right-hand sides, and the module's PIVOT is unchanged after. A
pivoting other than AUTO is refused with FP32 factors, and every entry of a
gradient is refused while one is in force (refuse_gradient_without_pivoting).

The CPU tests need no GPU package; the GPU ones need nvmath-python, CuPy and
FEBIO_WARP_TEST_DEVICE=cuda:N. There is no GPU test of two runs in threads:
cuDSS is not thread-safe (its documentation, "Thread safety"), and
nvmath-python 1.1's cuDSS interface fails in a thread other than the one
that imported it (a thread-local made at import).
"""

import threading
import unittest
from types import SimpleNamespace

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)
from test_cudss_failure import forget_solvers, needs_cudss
from test_cudss_precision import FP32_AGREEMENT, SHELL, SOLID, flat, solid_matrix

from febio_warp.assembly.system import SolveError
from febio_warp.solvers.linear import cudss, cudss_reuse
from febio_warp.solvers.linear.warp_linear import (
    CudssFactors,
    check_cudss_factors,
    cudss_factors,
    factor,
    sparse_host_solve,
)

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

    def test_the_pivoting_is_the_runs(self):
        """A block's pivot is in force in it (the solvers' key and what they
        pin), None inherits the enclosing one, and the module's PIVOT is the
        default outside and is not changed."""
        self.assertEqual((cudss.PIVOT, cudss.pivot_in_force()), ("AUTO", "AUTO"))
        with cudss_factors(pivot="NONE") as label:
            self.assertEqual(label, "FP64 factors, no refinement, no pivoting")
            self.assertEqual(cudss.pivot_in_force(), "NONE")
            self.assertEqual(cudss.settings_key()[-4], "NONE")
            with cudss_factors("float64", 1):
                self.assertEqual(cudss.pivot_in_force(), "NONE")
            with cudss_factors(pivot="AUTO") as inner:
                self.assertEqual(inner, "FP64 factors, no refinement")
                self.assertEqual(cudss.settings_key()[-4], "AUTO")
            self.assertEqual(cudss.PIVOT, "AUTO")
        self.assertEqual(cudss.pivot_in_force(), "AUTO")
        self.assertEqual(cudss.settings_key()[-4], "AUTO")
        before = cudss.PIVOT
        try:
            cudss.PIVOT = "NONE"
            with cudss_factors():
                self.assertEqual(cudss.pivot_in_force(), "NONE")
            with cudss_factors(pivot="AUTO"):
                self.assertEqual(cudss.pivot_in_force(), "AUTO")
        finally:
            cudss.PIVOT = before
        self.assertEqual(cudss.RunOptions("float64", 0).pivot, None)

    def test_a_pivoting_is_checked(self):
        """A name of cudss.PIVOTS, and other than "AUTO" a cuDSS method only."""
        with self.assertRaisesRegex(ValueError, "pivot is 'PIVOT_NONE'; it is one of AUTO, NONE, "):
            with cudss_factors(pivot="PIVOT_NONE"):
                pass
        self.assertIsNone(cudss.current_run())
        check_cudss_factors("cudss-lazy", None, None, "NONE")
        check_cudss_factors("direct", None, None, "AUTO")
        check_cudss_factors("direct", None, None)
        with self.assertRaisesRegex(ValueError, "pivot='NONE' is a choice of the cuDSS linear solvers"):
            check_cudss_factors("direct", None, None, "NONE")
        with self.assertRaisesRegex(ValueError, "it is one of"):
            check_cudss_factors("cudss", None, None, "none")

    def test_fp32_factors_without_auto_pivoting_are_refused(self):
        """FP32 factors with a pivoting other than "AUTO" are not offered
        (their accuracy is unmeasured): refused by check_cudss_factors,
        cudss_factors and a linear setting, for every refinement."""
        from febio_warp.analysis.choices import linear_settings

        message = "'NONE' with float32 factors is not offered yet: its accuracy is unmeasured"
        for refine in (1, 0, "auto"):
            with self.subTest(refine=refine):
                with self.assertRaisesRegex(ValueError, message):
                    check_cudss_factors("cudss", "float32", refine, "NONE")
                with self.assertRaisesRegex(ValueError, message):
                    with cudss_factors("float32", refine, "NONE"):
                        pass
                check_cudss_factors("cudss", "float32", refine, "AUTO")
        self.assertIsNone(cudss.current_run())
        with self.assertRaisesRegex(ValueError, "'GLOBAL_ROW' with float32 factors"):
            check_cudss_factors("cudss-lazy", "float32", None, "GLOBAL_ROW")
        with self.assertRaisesRegex(ValueError, message):
            linear_settings("fp32-copy-fp64-refine", {"pivot": "NONE"})
        with self.assertRaisesRegex(ValueError, message):
            linear_settings(None, {"factor_dtype": "float32", "pivot": "NONE"})
        # The pivoting in force without one given, and FP32 factors in force.
        before = (cudss.PIVOT, cudss.FACTOR_DTYPE, cudss.REFINE)
        try:
            cudss.PIVOT = "NONE"
            with self.assertRaisesRegex(ValueError, message):
                check_cudss_factors("cudss", "float32", "auto")
            cudss.PIVOT, cudss.FACTOR_DTYPE, cudss.REFINE = "NONE", "float32", 1
            with self.assertRaisesRegex(ValueError, message):
                with cudss_factors():
                    pass
        finally:
            cudss.PIVOT, cudss.FACTOR_DTYPE, cudss.REFINE = before

    def test_several_right_hand_sides_refused_on_stand_ins(self):
        """refuse_many_without_pivoting reads the pivoting a solver was
        pinned with, and fails closed where there is none."""
        owner = lambda pinned: SimpleNamespace(solver=SimpleNamespace(pinned=pinned))
        cudss.refuse_many_without_pivoting(owner({"pivot": "AUTO"}))
        for case in (
            owner({"pivot": "NONE"}),
            owner({"pivot": "GLOBAL_ROW"}),
            owner({}),
            SimpleNamespace(solver=SimpleNamespace()),
            SimpleNamespace(solver=None),
        ):
            with self.subTest(case=case):
                with self.assertRaisesRegex(cudss.CudssNumericalError, "until a gradient check passes"):
                    cudss.refuse_many_without_pivoting(case)

    def test_several_right_hand_sides_refused_through_the_factors(self):
        """Factors.back_solve_many, the entry a user calls, refuses factors
        made without AUTO pivoting as a SolveError, for the solver classes'
        own back_solve_many (on stand-ins of their state, no GPU)."""
        import warp as wp

        B = wp.zeros((2, 3), dtype=wp.vec3d, device="cpu")
        for cls in (cudss.CudssSolver, cudss_reuse.PaddedCudssSolver):
            for pivot in ("NONE", "DIAGONAL"):
                with self.subTest(cls=cls.__name__, pivot=pivot):
                    stand_in = type(
                        "StandIn",
                        (),
                        {"back_solve_many": cls.back_solve_many, "factor": lambda self, A: 1, "generation": 1},
                    )()
                    stand_in.solver = SimpleNamespace(pinned={"pivot": pivot})
                    held = CudssFactors(stand_in, None)
                    with self.assertRaisesRegex(
                        SolveError, f"back_solve_many on factors is refused with pivot '{pivot}'"
                    ):
                        held.back_solve_many(B)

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


class GradientsWithoutPivoting(unittest.TestCase):
    """Run anywhere: every entry of a gradient or a sensitivity is refused
    while a pivoting other than AUTO is in force (cudss.PIVOT, or inside a
    run's block), before it solves; a run's own `pivot` ends with the run,
    so a gradient after it solves."""

    @classmethod
    def setUpClass(cls):
        from test_cudss_failure import model

        from febio_warp.analysis.steps import build_system, run

        cls.system = build_system(model(), device=DEVICE)
        cls.states = run(cls.system, linear_solver="direct", keep_states=True)[1]
        cls.seed = np.ones((cls.system.n, 3))

    def entries(self):
        from febio_warp.sensitivity import adjoint, forward, over_steps

        system, states, seed = self.system, self.states, self.seed
        # (what the refusal names, the call); parameter_gradient and
        # equilibrium_gradient reach it through adjoint_solve.
        return [
            ("the adjoint solve", lambda: adjoint.adjoint_solve(system, states[-1], seed, "direct")),
            ("the adjoint solve", lambda: adjoint.parameter_gradient(system, states[-1], seed, "direct")),
            ("the adjoint solve", lambda: adjoint.equilibrium_gradient(system, states[-1], seed, "direct")),
            ("solve_on_tape", lambda: adjoint.solve_on_tape(system, None, "direct")),
            ("run_gradient", lambda: over_steps.run_gradient(system, states, {-1: seed}, "direct")),
            ("parameter_sensitivity", lambda: forward.parameter_sensitivity(system, states[-1], None, "direct")),
            ("run_sensitivity", lambda: forward.run_sensitivity(system, states, None, "direct")),
        ]

    def test_refused_under_the_module_setting(self):
        before = cudss.PIVOT
        try:
            for pivot in ("NONE", "GLOBAL_COL"):
                cudss.PIVOT = pivot
                for index, (what, call) in enumerate(self.entries()):
                    with self.subTest(entry=index, pivot=pivot):
                        with self.assertRaisesRegex(
                            cudss.CudssNumericalError,
                            f"{what} is refused with pivot '{pivot}'.*until a gradient check passes",
                        ):
                            call()
        finally:
            cudss.PIVOT = before

    def test_refused_inside_a_runs_block_and_solved_after_it(self):
        from febio_warp.sensitivity.adjoint import parameter_gradient

        with cudss_factors(pivot="NONE"):
            with self.assertRaises(cudss.CudssNumericalError):
                parameter_gradient(self.system, self.states[-1], self.seed, "direct")
        gradients, _ = parameter_gradient(self.system, self.states[-1], self.seed, "direct")
        self.assertTrue(gradients)


@needs_cudss
class NoPivoting(unittest.TestCase):
    """On a GPU: a run without pivoting (run(pivot="NONE")) pins it, solves,
    refuses several right-hand sides, and leaves the module's PIVOT."""

    def setUp(self):
        forget_solvers()

    def tearDown(self):
        forget_solvers()

    def test_a_run_without_pivoting(self):
        from test_cudss_failure import model

        from febio_warp.analysis.steps import build_system, run
        from febio_warp.solvers.linear import _cudss_backend

        reference = run(build_system(model(), device=DEVICE), linear_solver="cudss", keep_states=True)[1]
        self.assertEqual(cudss.STATS["unpivoted_factorizations"], 0)
        forget_solvers()
        said = []
        system = build_system(model(), device=DEVICE)
        results, states = run(system, log=said.append, linear_solver="cudss", pivot="NONE", keep_states=True)
        self.assertEqual(cudss.PIVOT, "AUTO", "the module's pivoting is not changed")
        self.assertIsNone(cudss.current_run())
        self.assertIn('linear solver "cudss": FP64 factors, no refinement, no pivoting', said)
        self.assertTrue(any(str(s).endswith("refine 0, no pivoting (no linear preset)") for s in said), said)
        self.assertGreater(cudss.STATS["unpivoted_factorizations"], 0)
        [kept] = cudss._SOLVERS.values()
        self.assertEqual(kept.solver.pinned["pivot"], "NONE")
        self.assertEqual(_cudss_backend.read_config(kept.solver)["PIVOT_TYPE"], 1)
        u, u_ref = states[-1].u.numpy(), reference[-1].u.numpy()
        np.testing.assert_allclose(u, u_ref, atol=1e-10 * np.abs(u_ref).max(), rtol=0)

    def test_several_right_hand_sides_are_refused(self):
        """back_solve_many on factors without pivoting raises, for each
        class; one right-hand side is solved."""
        import warp as wp

        A, _ = solid_matrix(SOLID)
        b = wp.array(np.random.default_rng(3).standard_normal((A.nrow, 3)), dtype=wp.vec3d, device=DEVICE)
        B = wp.array(np.random.default_rng(4).standard_normal((2, A.nrow, 3)), dtype=wp.vec3d, device=DEVICE)
        for method in ("cudss", "cudss-lazy"):
            with self.subTest(method=method):
                forget_solvers()
                with cudss_factors(pivot="NONE"):
                    held = factor(A, method)
                    reference = sparse_host_solve(A, b)
                    np.testing.assert_allclose(
                        flat(held.back_solve(b)), reference, atol=1e-10 * np.abs(reference).max(), rtol=0
                    )
                    with self.assertRaisesRegex(cudss.CudssNumericalError, "until a gradient check passes"):
                        held.solver.back_solve_many(B)
                self.assertEqual(cudss.PIVOT, "AUTO")
                held = factor(A, method)
                self.assertEqual(held.solver.solver.pinned["pivot"], "AUTO", "a new solver after the run")
                held.solver.back_solve_many(B)

    def test_several_right_hand_sides_refused_through_the_factors(self):
        """Factors.back_solve_many, the entry a user calls, raises a
        SolveError on factors without pivoting."""
        import warp as wp

        A, _ = solid_matrix(SOLID)
        B = wp.array(np.random.default_rng(4).standard_normal((2, A.nrow, 3)), dtype=wp.vec3d, device=DEVICE)
        for method in ("cudss", "cudss-lazy"):
            with self.subTest(method=method):
                forget_solvers()
                with cudss_factors(pivot="NONE"):
                    held = factor(A, method, columns=2)
                    with self.assertRaisesRegex(SolveError, "back_solve_many on factors is refused with pivot 'NONE'"):
                        held.back_solve_many(B)
                factor(A, method, columns=2).back_solve_many(B)

    def test_a_run_after_another_pivoting_makes_its_own_solver(self):
        """A run with pivot "NONE", then one with "AUTO", then "NONE"
        again: each is pinned with its own pivoting, not handed the
        solver of the run before."""
        from test_cudss_failure import model

        from febio_warp.analysis.steps import build_system, run

        pinned = []
        for pivot in ("NONE", "AUTO", "NONE"):
            run(build_system(model(), device=DEVICE), linear_solver="cudss", pivot=pivot)
            [kept] = cudss._SOLVERS.values()
            pinned.append((kept.solver.pinned["pivot"], kept.solver))
        self.assertEqual([p for p, _ in pinned], ["NONE", "AUTO", "NONE"])
        self.assertIsNot(pinned[0][1], pinned[1][1])
        self.assertIsNot(pinned[1][1], pinned[2][1])


if __name__ == "__main__":
    unittest.main()
