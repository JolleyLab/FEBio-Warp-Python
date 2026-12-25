"""A run's cuDSS factor options and record of refinement are the run's own
(solvers/linear/cudss.py, RunOptions; warp_linear.cudss_factors), held in a
context variable for the run and not in the module: a run in another thread
does not see them, the module's FACTOR_DTYPE and REFINE stay the defaults
outside every run, and a solver kept under other settings of the same size
is dropped when a new one is made (cudss.evict_other_settings). The
pivoting (`pivot`, cudss.pivot_in_force) is the run's in the same way:
under "NONE" the solver reads back PIVOT_TYPE 1, solves, and refuses
several right-hand sides, and the module's PIVOT is unchanged after. A
pivoting other than AUTO goes with FP32 factors as well, exploration only,
and every entry of a gradient is refused while one is in force, or on a
solver at hand made with one (refuse_gradient_without_pivoting).
The matrix type (`symmetric`, cudss.symmetric_in_force) is the run's as
well: the symmetric type (LDL^T) is part of every solver's key, so a run of
one type is not handed a solver of the other, it is refused without cuDSS,
and on a GPU a symmetric model solves as with GENERAL while a tangent that
is not symmetric ends the run with the symmetry check's ValueError.

The CPU tests need no GPU package; the GPU ones need nvmath-python, CuPy and
FEBIO_WARP_TEST_DEVICE=cuda:N. There is no GPU test of two runs in threads:
cuDSS is not thread-safe (its documentation, "Thread safety"), and
nvmath-python 1.1's cuDSS interface fails in a thread other than the one
that imported it (a thread-local made at import).
"""

import inspect
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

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
            self.assertEqual(label, "FP64 factors, no refinement, no pivoting, exploration only")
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

    def test_fp32_factors_without_auto_pivoting_are_offered(self):
        """FP32 factors with a pivoting other than "AUTO", for every
        refinement: taken by check_cudss_factors, cudss_factors and a linear
        setting, labelled exploration only, and held by the FP32 thresholds
        of the backward error test; still a cuDSS method's only."""
        from febio_warp.analysis.choices import linear_settings

        for refine, steps in ((1, "1 refinement in FP64"), (0, "no refinement")):
            with self.subTest(refine=refine):
                check_cudss_factors("cudss", "float32", refine, "NONE")
                with cudss_factors("float32", refine, "NONE") as label:
                    self.assertEqual(label, f"FP32 factors, {steps}, no pivoting, exploration only")
                    self.assertEqual(cudss.settings_key()[-4:], ("NONE", False, "float32", refine))
        with cudss_factors("float32", "auto", "GLOBAL_ROW") as label:
            self.assertTrue(label.endswith(', pivot "GLOBAL_ROW", exploration only'), label)
        self.assertIsNone(cudss.current_run())
        self.assertEqual(linear_settings("fp32-refine1", {"pivot": "NONE"}).pivot, "NONE")
        self.assertEqual(linear_settings(None, {"factor_dtype": "float32", "pivot": "NONE"}).pivot, "NONE")
        with self.assertRaisesRegex(ValueError, "pivot='NONE' is a choice of the cuDSS linear solvers"):
            check_cudss_factors("direct", "float64", 0, "NONE")
        # The pivoting in force without one given, and FP32 factors in force.
        before = (cudss.PIVOT, cudss.FACTOR_DTYPE, cudss.REFINE)
        try:
            cudss.PIVOT, cudss.FACTOR_DTYPE, cudss.REFINE = "NONE", "float32", 0
            check_cudss_factors("cudss", None, None)
            with cudss_factors() as label:
                self.assertEqual(label, "FP32 factors, no refinement, no pivoting, exploration only")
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


class _Made:
    """A stand-in for a solver class: records the type it was made with."""

    def __init__(self, *args, symmetric=False, **kwargs):
        self.symmetric, self.generation, self.closed, self.run = symmetric, 0, False, cudss.current_run()

    def same_pattern(self, A):
        return True

    def close(self):
        self.closed = True


class SymmetricType(unittest.TestCase):
    """Run anywhere: the run's matrix type (`symmetric`) in its block, in
    the solvers' key and in the solvers the caches make, its refusals, and
    the symmetry check on a stand-in."""

    def setUp(self):
        cudss.reset_run_refinement()

    def test_the_type_is_the_runs(self):
        self.assertFalse(cudss.symmetric_in_force())
        self.assertIs(cudss.settings_key()[-6], False)
        with cudss_factors(symmetric=True) as label:
            self.assertEqual(label, "FP64 factors, no refinement, symmetric LDL^T")
            self.assertTrue(cudss.symmetric_in_force())
            self.assertIs(cudss.settings_key()[-6], True)
            self.assertEqual(cudss.settings_key()[-4], "AUTO")
            with cudss_factors("float32"):
                self.assertTrue(cudss.symmetric_in_force(), "None inherits the enclosing type")
            with cudss_factors(symmetric=False) as inner:
                self.assertEqual(inner, "FP64 factors, no refinement")
                self.assertFalse(cudss.symmetric_in_force())
        self.assertFalse(cudss.symmetric_in_force())
        self.assertFalse(cudss.RunOptions("float64", 0).symmetric)
        with cudss_factors("float32", 1, symmetric=True) as label:
            self.assertEqual(label, "FP32 factors, 1 refinement in FP64, symmetric LDL^T")

    def test_refused(self):
        """Without cuDSS and a value that is not a bool; FP32 factors
        with the symmetric type and no pivoting are taken."""
        check_cudss_factors("cudss", None, None, None, True)
        check_cudss_factors("cudss-lazy", "float32", 1, "AUTO", True)
        check_cudss_factors("direct", None, None, None, False)
        with self.assertRaisesRegex(ValueError, r"symmetric=True \(LDL\^T\) is a choice of the cuDSS linear solvers"):
            check_cudss_factors("direct", None, None, None, True)
        with self.assertRaisesRegex(ValueError, "symmetric is 'yes'; it is true or false"):
            check_cudss_factors("cudss", None, None, None, "yes")
        with self.assertRaisesRegex(ValueError, "symmetric is 1; it is true or false"):
            with cudss_factors(symmetric=1):
                pass
        check_cudss_factors("cudss", "float32", 1, "NONE", True)
        self.assertIsNone(cudss.current_run())

    def test_the_caches_make_the_type_in_force_and_do_not_share(self):
        """cudss.solver_for and cudss_reuse.solver_for make their solvers
        of the type in force; a run of one type after a run of the other
        gets a new solver, and the other is dropped."""
        A = SimpleNamespace(values=SimpleNamespace(device=SimpleNamespace(alias="stand-in")), nrow=7)
        for cache, solver_for, patched in (
            (cudss._SOLVERS, cudss.solver_for, (cudss, "CudssSolver")),
            (cudss_reuse._SOLVERS, lambda A: cudss_reuse.solver_for(A, lazy=True), (cudss_reuse, "LazyCudssSolver")),
        ):
            with self.subTest(cache=patched[1]), mock.patch.object(*patched, _Made):
                saved = dict(cache)
                cache.clear()
                try:
                    made = []
                    for symmetric in (True, False, True):
                        with cudss_factors(symmetric=symmetric):
                            made.append(solver_for(A))
                            self.assertIs(solver_for(A), made[-1], "the same run keeps its solver")
                    self.assertEqual([m.symmetric for m in made], [True, False, True])
                    self.assertIsNot(made[0], made[1])
                    self.assertIsNot(made[1], made[2])
                    self.assertTrue(made[0].closed and made[1].closed, "the other type's solver is dropped")
                    self.assertEqual(list(cache.values()), [made[2]])
                finally:
                    cache.clear()
                    cache.update(saved)

    def test_a_matrix_that_is_not_symmetric_is_refused(self):
        """cudss.check_symmetry on a stand-in with NumPy in place of CuPy:
        a matrix that is not symmetric raises the ValueError that ends a
        run; a symmetric one, and any matrix of GENERAL, pass."""
        import scipy.sparse as sp

        symmetric = sp.csr_matrix(np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 2.0], [0.0, 2.0, 5.0]]))
        other = sp.csr_matrix(np.array([[4.0, 1.0, 0.0], [0.5, 3.0, 2.0], [0.0, 2.0, 5.0]]))
        owner = SimpleNamespace(symmetric=True, cp=np)
        cudss.check_symmetry(owner, symmetric, force=True)
        with self.assertRaisesRegex(ValueError, "symmetric type was given a matrix .* a run's default"):
            cudss.check_symmetry(owner, other, force=True)
        cudss.check_symmetry(SimpleNamespace(symmetric=False, cp=np), other, force=True)


class _Kept:
    """A stand-in for a kept solver: what `discard` and the eviction read."""

    def __init__(self, run=None, fell_back=False):
        self.run, self.fell_back, self.closed, self.generation = run, fell_back, False, 0

    def close(self):
        self.closed = True


class Eviction(unittest.TestCase):
    """Run anywhere: cudss.evict_other_settings on a cache of stand-ins."""

    def test_other_settings_of_the_size_go(self):
        fp64 = ("cuda:0", 10, None, "keep", 0.0, "none", False, "AUTO", "AUTO", False, "float64", 0)
        fp32 = ("cuda:0", 10, None, "keep", 0.0, "none", False, "AUTO", "AUTO", False, "float32", 1)
        other_size = ("cuda:0", 11, None, "keep", 0.0, "none", False, "AUTO", "AUTO", False, "float32", 1)
        other_device = ("cuda:1", 10, None, "keep", 0.0, "none", False, "AUTO", "AUTO", False, "float32", 1)
        lazy = (
            "cuda:0",
            10,
            True,
            None,
            "keep",
            0.0,
            "none",
            False,
            "AUTO",
            "AUTO",
            False,
            "float32",
            1,
        )  # cudss_reuse's key: `lazy` third
        solvers = {k: _Kept() for k in (fp32, other_size, other_device, lazy)}
        kept = dict(solvers)
        cudss.evict_other_settings(solvers, fp64)
        self.assertEqual(set(solvers), {other_size, other_device}, "the same size and device, other settings, go")
        self.assertTrue(kept[fp32].closed and kept[lazy].closed)
        self.assertEqual(kept[fp32].generation, -1)
        self.assertFalse(kept[other_size].closed)

    def test_same_settings_stay(self):
        fp32 = ("cuda:0", 10, None, "keep", 0.0, "none", False, "AUTO", "AUTO", False, "float32", 1)
        fp32_lazy = ("cuda:0", 10, True, None, "keep", 0.0, "none", False, "AUTO", "AUTO", False, "float32", 1)
        solvers = {fp32: _Kept()}
        cudss.evict_other_settings(solvers, fp32_lazy)
        self.assertIn(fp32, solvers)

    def test_a_live_runs_solvers_stay(self):
        live, ended = cudss.RunOptions("float32", 1), cudss.RunOptions("float32", "auto")
        ended.active = False
        a = ("cuda:0", 10, None, "keep", 0.0, "none", False, "AUTO", "AUTO", False, "float32", 1)
        b = ("cuda:0", 10, None, "keep", 0.0, "none", False, "AUTO", "AUTO", False, "float32", "auto")
        solvers = {a: _Kept(run=live), b: _Kept(run=ended)}
        cudss.evict_other_settings(
            solvers, ("cuda:0", 10, None, "keep", 0.0, "none", False, "AUTO", "AUTO", False, "float64", 0)
        )
        self.assertEqual(set(solvers), {a})

    def test_a_live_runs_fallen_back_solver_stays_at_another_runs_start(self):
        live, ended = cudss.RunOptions("float32", "auto"), cudss.RunOptions("float32", "auto")
        ended.active = False
        saved = dict(cudss._SOLVERS)
        cudss._SOLVERS.clear()
        try:
            a, b = (
                ("x", 1, None, "keep", 0.0, "none", False, "AUTO", "AUTO", False, "float32", "auto"),
                ("y", 1, None, "keep", 0.0, "none", False, "AUTO", "AUTO", False, "float32", "auto"),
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

    def test_a_solver_at_hand_is_judged_by_its_own_pivoting(self):
        """With a solver at hand, refuse_gradient_without_pivoting reads the
        pivoting its factors were made with, not the one in force, and
        fails closed without a record; without one, the one in force."""
        owner = lambda pinned: SimpleNamespace(solver=SimpleNamespace(pinned=pinned))
        before = cudss.PIVOT
        try:
            cudss.PIVOT = "NONE"
            cudss.refuse_gradient_without_pivoting("x", owner({"pivot": "AUTO"}))
            with self.assertRaisesRegex(cudss.CudssNumericalError, "x is refused with pivot 'NONE'"):
                cudss.refuse_gradient_without_pivoting("x")
        finally:
            cudss.PIVOT = before
        cudss.refuse_gradient_without_pivoting("x")
        for case in (owner({"pivot": "NONE"}), owner({}), SimpleNamespace(solver=None)):
            with self.subTest(case=case):
                with self.assertRaisesRegex(cudss.CudssNumericalError, "x is refused with pivot"):
                    cudss.refuse_gradient_without_pivoting("x", case)

    def test_fp32_factors_are_refused_for_a_gradient(self):
        """Every gradient entry refuses FP32 factors in force, whatever the
        refinement; a solver at hand is judged by its own factors, so one of
        refine="auto" that fell back to FP64 is allowed; FP64 factors with
        a refinement are allowed."""
        from febio_warp.sensitivity.adjoint import adjoint_solve, solve_on_tape
        from febio_warp.sensitivity.forward import parameter_sensitivity, run_sensitivity
        from febio_warp.sensitivity.over_steps import run_gradient

        entries = (adjoint_solve, solve_on_tape, parameter_sensitivity, run_sensitivity, run_gradient)
        for refine in (0, 1, "auto"):
            with cudss_factors("float32", refine):
                for entry in entries:
                    required = [
                        p for p in inspect.signature(entry).parameters.values() if p.default is inspect.Parameter.empty
                    ]
                    with self.subTest(refine=refine, entry=entry.__name__):
                        with self.assertRaisesRegex(cudss.CudssNumericalError, "is refused with FP32 factors"):
                            entry(*[SimpleNamespace(step=0, time_integration=None)] * len(required))
        with cudss_factors("float64", 1):
            cudss.refuse_gradient_without_pivoting("x")
        cudss.refuse_gradient_without_pivoting("x")  # the run's choice ends with it
        owner = lambda dtype: SimpleNamespace(
            solver=SimpleNamespace(pinned={"pivot": "AUTO"}), refine="auto", factor_dtype=dtype
        )
        with self.assertRaisesRegex(cudss.CudssNumericalError, "x is refused with FP32 factors"):
            cudss.refuse_gradient_without_pivoting("x", owner("float32"))
        with cudss_factors("float32", "auto"):
            cudss.refuse_gradient_without_pivoting("x", owner("float64"))

    def test_a_sensitivity_refuses_the_factors_it_was_handed(self):
        """parameter_sensitivity and run_sensitivity refuse cuDSS factors
        made without AUTO pivoting by the solver's own pivoting, though AUTO
        is in force (a stand-in solver of the factors, no GPU)."""
        import warp as wp

        from febio_warp.sensitivity import forward

        stand_in = SimpleNamespace(factor=lambda A: 1, generation=1, solver=SimpleNamespace(pinned={"pivot": "NONE"}))
        held = CudssFactors(stand_in, None)
        B = wp.zeros((1, self.system.n), dtype=wp.vec3d, device=self.system.device)
        with mock.patch.object(forward, "factor", lambda *args, **kwargs: held):
            with self.assertRaisesRegex(
                cudss.CudssNumericalError, "the sensitivity solve is refused with pivot 'NONE'"
            ):
                forward._solve_columns(self.system, self.states[-1], B, "cudss", True, 1)
            stand_in.solver.pinned["pivot"] = "AUTO"
            self.assertIs(forward._gradient_factors(None, "cudss", 1, "x"), held)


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
        self.assertIn('linear solver "cudss": FP64 factors, no refinement, no pivoting, exploration only', said)
        self.assertTrue(
            any(str(s).endswith("refine 0, no pivoting, exploration only (no linear preset)") for s in said), said
        )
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


#: FP32 factors without pivoting against FP64 with AUTO, the end state
#: relative to its largest displacement: Newton's FP64 residual holds both
#: runs, which converged in the same iterations to round-off (measured
#: 5e-15 without refinement, 9e-16 with one, December 2026, cuDSS 1.0.0).
FP32_UNPIVOTED_END_STATE = 1e-8


@needs_cudss
class Fp32WithoutPivoting(unittest.TestCase):
    """On a GPU: a run with FP32 factors and no pivoting (exploration only),
    with one refinement and without, ends where the FP64 run with AUTO
    pivoting does, every solve passing the backward error test at the FP32
    thresholds, and is not handed the other run's solver."""

    def setUp(self):
        forget_solvers()

    def tearDown(self):
        forget_solvers()

    def test_end_state_against_fp64_auto(self):
        from test_cudss_failure import model

        from febio_warp.analysis.steps import build_system, run

        for method, cache in (("cudss", cudss._SOLVERS), ("cudss-lazy", cudss_reuse._SOLVERS)):
            forget_solvers()
            reference = run(build_system(model(), device=DEVICE), linear_solver=method, keep_states=True)[1]
            [auto] = cache.values()
            u_ref = reference[-1].u.numpy()
            for refine, steps, tol in (
                (1, "1 refinement in FP64", cudss.FP32_ROWWISE_TOL),
                (0, "no refinement", cudss.FP32_ROWWISE_TOL_UNREFINED),
            ):
                with self.subTest(method=method, refine=refine):
                    cudss.reset_stats()
                    said = []
                    states = run(
                        build_system(model(), device=DEVICE),
                        log=said.append,
                        linear_solver=method,
                        factor_dtype="float32",
                        refine=refine,
                        pivot="NONE",
                        keep_states=True,
                    )[1]
                    self.assertIn(
                        f'linear solver "{method}": FP32 factors, {steps}, no pivoting, exploration only', said
                    )
                    [kept] = cache.values()
                    self.assertIsNot(kept, auto, "not the FP64 AUTO run's solver")
                    self.assertEqual((kept.solver.pinned["pivot"], kept.factor_dtype), ("NONE", "float32"))
                    self.assertEqual(kept.rowwise_tol, tol)
                    self.assertEqual(cudss.STATS["check_failures"], 0)
                    self.assertGreater(cudss.STATS["unpivoted_factorizations"], 0)
                    self.assertEqual(len(states), len(reference))
                    u = states[-1].u.numpy()
                    np.testing.assert_allclose(u, u_ref, atol=FP32_UNPIVOTED_END_STATE * np.abs(u_ref).max(), rtol=0)
            # An FP64 AUTO run after them makes its own solver again.
            run(build_system(model(), device=DEVICE), linear_solver=method)
            [after] = cache.values()
            self.assertEqual((after.solver.pinned["pivot"], after.factor_dtype), ("AUTO", "float64"))
            self.assertIsNot(after, kept)


@needs_cudss
class SymmetricRuns(unittest.TestCase):
    """On a GPU: a run of a symmetric model with symmetric=True (LDL^T)
    gives the GENERAL run's solution, a tangent that is not symmetric is
    refused through the run, and runs of the two types do not share a
    solver."""

    def setUp(self):
        forget_solvers()

    def tearDown(self):
        forget_solvers()

    def test_a_symmetric_model_solves_as_with_general(self):
        from test_cudss_failure import model

        from febio_warp.analysis.steps import build_system, run

        for method, cache in (("cudss", cudss._SOLVERS), ("cudss-lazy", cudss_reuse._SOLVERS)):
            with self.subTest(method=method):
                forget_solvers()
                reference = run(build_system(model(), device=DEVICE), linear_solver=method, keep_states=True)[1]
                forget_solvers()
                said = []
                system = build_system(model(), device=DEVICE)
                states = run(system, log=said.append, linear_solver=method, symmetric=True, keep_states=True)[1]
                self.assertIsNone(cudss.current_run())
                self.assertIn(f'linear solver "{method}": FP64 factors, no refinement, symmetric LDL^T', said)
                self.assertTrue(any(str(s).endswith("refine 0, symmetric LDL^T (no linear preset)") for s in said))
                [kept] = cache.values()
                self.assertTrue(kept.solver.pinned["symmetric"])
                u, u_ref = states[-1].u.numpy(), reference[-1].u.numpy()
                np.testing.assert_allclose(u, u_ref, atol=1e-10 * np.abs(u_ref).max(), rtol=0)

    def test_a_tangent_that_is_not_symmetric_is_refused(self):
        """The single hexahedron under a follower pressure with
        symmetric_stiffness 0 (the exact, non-symmetric form): the run
        ends with the symmetry check's ValueError at its first analysis."""
        from test_run_path_pressure import CASE, set_load

        from febio_warp.analysis.steps import build_system, run
        from febio_warp.io import read_feb

        model = read_feb(CASE)
        set_load(model, "symmetric_stiffness", 0)
        for method in ("cudss", "cudss-lazy"):
            with self.subTest(method=method):
                forget_solvers()
                with self.assertRaisesRegex(ValueError, "symmetric type was given a matrix with"):
                    run(build_system(model, device=DEVICE), linear_solver=method, symmetric=True)
                self.assertIsNone(cudss.current_run())
                self.assertEqual(len(cudss._SOLVERS) + len(cudss_reuse._SOLVERS), 0, "the solver is dropped")
                run(build_system(model, device=DEVICE), linear_solver=method)

    def test_a_symmetric_model_under_nonlinear_reuse(self):
        """nonlinear="reuse" (the run solves with "cudss-reuse", reusing
        factors across Newton's iterations) with symmetric=True runs with
        LDL^T and ends where the GENERAL run does."""
        from test_cudss_failure import model

        from febio_warp.analysis.steps import build_system, run

        reference = run(build_system(model(), device=DEVICE, nonlinear="reuse"), keep_states=True)[1]
        forget_solvers()
        said = []
        system = build_system(model(), device=DEVICE, nonlinear="reuse")
        states = run(system, log=said.append, symmetric=True, keep_states=True)[1]
        self.assertIn('linear solver "cudss-reuse": FP64 factors, no refinement, symmetric LDL^T', said)
        [kept] = cudss_reuse._SOLVERS.values()
        self.assertTrue(kept.symmetric and kept.solver.pinned["symmetric"])
        self.assertEqual(len(states), len(reference))
        u, u_ref = states[-1].u.numpy(), reference[-1].u.numpy()
        np.testing.assert_allclose(u, u_ref, atol=1e-10 * np.abs(u_ref).max(), rtol=0)

    def test_runs_of_the_two_types_do_not_share_a_solver(self):
        from test_cudss_failure import model

        from febio_warp.analysis.steps import build_system, run

        kept = []
        for symmetric in (True, False, True):
            run(build_system(model(), device=DEVICE), linear_solver="cudss", symmetric=symmetric)
            [solver] = cudss._SOLVERS.values()
            kept.append(solver)
        self.assertEqual([k.symmetric for k in kept], [True, False, True])
        self.assertEqual([k.solver.pinned["symmetric"] for k in kept[2:]], [True])
        self.assertIsNot(kept[0], kept[1])
        self.assertIsNot(kept[1], kept[2])


if __name__ == "__main__":
    unittest.main()
