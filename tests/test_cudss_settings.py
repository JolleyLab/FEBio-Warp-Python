# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The settings every cuDSS solver of this package is made with
(cudss.pin_settings, solvers/linear/cudss.py). Needs nvmath-python, CuPy and
a CUDA device; skipped otherwise.

A fresh solver of each cuDSS method is factored and solved once, and its
whole configuration, every parameter of cuDSS's ConfigParam read back
through cudssConfigGet (_cudss_backend.read_config), is compared with the
table below: integers exactly, floats to a relative 1e-12. The table was
read back on December 19, 2026, from cuDSS 1.0.0 (nvidia-cudss-cu13
1.0.0.35, the release both GPU extras pin) through nvmath-python 1.1.0; it
holds cuDSS's own defaults but for the matching. A new cuDSS or
nvmath-python release that changes a default, or adds a parameter, fails
here until the table and docs/design/linear_solve.md say what it is.

The same read-back is made for FP32 factors (the pivot epsilon 1e-5) and the
symmetric type (no parameter differs), through `cudss.assert_pinned` as
well, which a class of another package calls on its own solvers; a subclass
of each solver class here stands for such a class. One source test checks
that nvmath-python's constructor is called in `cudss.make_solver` only.

    options  a solver class built on cudss_reuse.PaddedCudssSolver outside
             the package (`Outside`, with a cache of its own), with each of
             its options: LU and LDL^T (symmetric), FP64 and FP32 factors.
             Each solves the thin shell's tangent (symmetric to 5e-17) and
             passes its test; each refuses a zero row with a right-hand side
             that is not zero, and is dropped from its own cache; each
             solves the tangent times 1e-14; each serves the regular matrix
             from an analysis made on the singular one, with one analysis
             (the behaviour checks of docs/design/linear_solve.md, "Rules
             for every cuDSS solver", rule 4; written first on a branch of
             the same date and brought here)
"""

import ast
import pathlib
import unittest
import warnings

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)
from test_cudss_failure import METHODS, Matrices, close, forget_solvers, kept, needs_cudss
from test_cudss_guard import DIRECT, matching, shell_matrix, with_values

from febio_warp.solvers.linear.cudss import CudssNumericalError
from febio_warp.solvers.linear.warp_linear import cudss_factors, factor

SOURCE = pathlib.Path(__file__).resolve().parents[1] / "src" / "febio_warp"

#: The configuration read back from a factored solver. DEVICE_INDICES reads
#: 0 on either card (measured on cuda:0 and cuda:1): one device, the one the
#: solver runs on, not its ordinal. PIVOT_EPSILON is set to 1e-13 before
#: the analysis (cuDSS's default reads -1 until the factorization resolves
#: it to 1e-13).
TABLE = {
    "DETERMINISTIC_MODE": 0,
    "DEVICE_COUNT": 1,
    "DEVICE_INDICES": 0,
    "DOWNCAST_FACTORS": 0,
    "EMULATION_MANTISSA_BIT_COUNT": 0,
    "FACTORIZATION_ALG": 0,
    "FORCE_NONSYMMETRIC_MATCHING": 0,
    "HOST_NTHREADS": -1,
    "HYBRID_DEVICE_MEMORY_LIMIT": -1,
    "HYBRID_EXECUTE_MODE": 0,
    "HYBRID_MEMORY_MODE": 0,
    "IR_N_STEPS": 0,
    "IR_TOL": 0.0,
    "MATCHING_ALG": 0,
    "MAX_LU_NNZ": -1,
    "MEMORY_OPTIMIZATION_SETTING": 0,
    "ND_NLEVELS": 10,
    "ND_UBFACTOR": 20,
    "PIVOT_EPSILON": 1.0e-13,
    "PIVOT_EPSILON_ALG": 0,
    "PIVOT_THRESHOLD": 1.0,
    "PIVOT_TYPE": 0,
    "REORDERING_ALG": 0,
    "SCHUR_MODE": 0,
    "SOLVE_ALG": 0,
    "SOLVE_MODE": 0,
    "UBATCH_INDEX": -1,
    "UBATCH_SIZE": 1,
    "USE_CUDA_REGISTER_MEMORY": 1,
    "USE_SUPERPANELS": 1,
}


def expected(**changes):
    return dict(TABLE, **changes)


@needs_cudss
class PinnedSettings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.A, cls.system = shell_matrix()
        cls.b = wp.array(np.ones((cls.system.n, 3)), dtype=wp.vec3d, device=DEVICE)

    def setUp(self):
        forget_solvers()

    def tearDown(self):
        forget_solvers()

    def read(self, method):
        from febio_warp.solvers.linear import _cudss_backend

        held = factor(self.A, method)
        held.back_solve(self.b)
        return _cudss_backend.read_config(held.solver.solver)

    def compare(self, got, table):
        self.assertEqual(sorted(got), sorted(table), "the parameters cuDSS has")
        for name, value in table.items():
            if isinstance(value, float):
                np.testing.assert_allclose(got[name], value, rtol=1e-12, atol=0.0, err_msg=name)
            else:
                self.assertEqual(got[name], value, name)

    def test_a_fresh_solver_reads_back_the_table(self):
        for method in DIRECT:
            with self.subTest(method=method):
                forget_solvers()
                self.compare(self.read(method), expected())

    def test_fp32_factors_read_back_the_table_with_their_pivot_epsilon(self):
        from febio_warp.solvers.linear import cudss

        for method in DIRECT:
            for refine in (0, 1):
                with self.subTest(method=method, refine=refine), cudss_factors("float32", refine):
                    forget_solvers()
                    held = factor(self.A, method)
                    held.back_solve(self.b)
                    from febio_warp.solvers.linear import _cudss_backend

                    self.compare(_cudss_backend.read_config(held.solver.solver), expected(PIVOT_EPSILON=1.0e-5))
                    cudss.assert_pinned(held.solver.solver)

    def test_a_subclass_of_each_class_reads_back_the_table(self):
        """A class of another package built on these (a subclass with its
        own options) is held by the same table and by cudss.assert_pinned:
        GENERAL and SYMMETRIC, FP64 and FP32."""
        from febio_warp.solvers.linear import _cudss_backend, cudss, cudss_reuse

        class Cudss(cudss.CudssSolver):
            pass

        class Padded(cudss_reuse.PaddedCudssSolver):
            pass

        class Lazy(cudss_reuse.LazyCudssSolver):
            pass

        def made(kind, **options):
            if kind is Cudss:
                return Cudss(self.A, **options)
            return kind(self.A.nrow, self.A.values.device, **options)

        for kind in (Cudss, Padded, Lazy):
            for symmetric in (False, True):
                for factor_dtype, epsilon in (("float64", 1.0e-13), ("float32", 1.0e-5)):
                    with self.subTest(kind=kind.__name__, symmetric=symmetric, factor_dtype=factor_dtype):
                        solver = made(kind, symmetric=symmetric, factor_dtype=factor_dtype)
                        try:
                            solver.factor(self.A)
                            solver.back_solve(self.b)
                            self.compare(_cudss_backend.read_config(solver.solver), expected(PIVOT_EPSILON=epsilon))
                            cudss.assert_pinned(solver.solver)
                            self.assertEqual(solver.solver.pinned["symmetric"], symmetric)
                        finally:
                            solver.close()

    def test_assert_pinned_refuses_a_setting_changed_after_the_pin(self):
        from febio_warp.solvers.linear import _cudss_backend, cudss

        held = factor(self.A, "cudss")
        _cudss_backend.set_config(held.solver.solver, "PIVOT_THRESHOLD", 0.5)
        with self.assertRaisesRegex(AssertionError, "PIVOT_THRESHOLD reads 0.5"):
            cudss.assert_pinned(held.solver.solver)

    def test_a_matching_of_another_name_is_refused_by_name(self):
        from febio_warp.solvers.linear import cudss

        with matching("OFF"), self.assertRaisesRegex(ValueError, r"'OFF'; it is one of NONE, .*AUTO"):
            cudss.pin_settings(None)

    def test_a_pivoting_of_another_name_is_refused_by_name(self):
        from febio_warp.solvers.linear import cudss

        before = cudss.PIVOT
        cudss.PIVOT = "PIVOT_NONE"
        try:
            with self.assertRaisesRegex(ValueError, r"'PIVOT_NONE'; it is one of AUTO, NONE, "):
                cudss.pin_settings(None)
        finally:
            cudss.PIVOT = before

    def test_the_names_of_the_pivoting_are_cudss_own(self):
        """cudss.PIVOTS, which checks a pivoting without a GPU package, is the
        bindings' PivotType without its prefix, in order."""
        from febio_warp.solvers.linear import _cudss_backend, cudss

        bindings = _cudss_backend._bindings()
        self.assertEqual(cudss.PIVOTS, tuple(m.name.removeprefix("PIVOT_") for m in bindings.PivotType))
        self.assertEqual([int(bindings.PivotType["PIVOT_" + name]) for name in cudss.PIVOTS], list(range(7)))

    def test_a_runs_pivoting_changes_only_itself(self):
        """run(pivot="NONE")'s choice (cudss_factors) pins as cudss.PIVOT
        does, and the module's PIVOT is not changed."""
        from febio_warp.solvers.linear import cudss

        for method in DIRECT:
            with self.subTest(method=method, pivot="NONE"):
                forget_solvers()
                with cudss_factors(pivot="NONE"):
                    self.compare(self.read(method), expected(PIVOT_TYPE=1))
                self.assertEqual(cudss.PIVOT, "AUTO")

    def test_no_pivoting_changes_only_itself(self):
        from febio_warp.solvers.linear import cudss

        before = cudss.PIVOT
        for method in DIRECT:
            with self.subTest(method=method, pivot="NONE"):
                forget_solvers()
                cudss.PIVOT = "NONE"
                try:
                    self.compare(self.read(method), expected(PIVOT_TYPE=1))
                finally:
                    cudss.PIVOT = before

    def test_the_matching_and_the_reordering_change_only_themselves(self):
        from febio_warp.solvers.linear import cudss_reuse

        for method in DIRECT:
            with self.subTest(method=method, matching="AUTO"):
                forget_solvers()
                with matching("AUTO"):
                    self.compare(self.read(method), expected(MATCHING_ALG=6))
        before = cudss_reuse.REORDERING
        cudss_reuse.REORDERING = "AMD"
        try:
            with self.subTest(method="cudss-padded", reordering="AMD"):
                forget_solvers()
                self.compare(self.read("cudss-padded"), expected(REORDERING_ALG=3))
        finally:
            cudss_reuse.REORDERING = before

    def test_a_solver_of_other_settings_is_not_handed_out(self):
        """A solver is kept per setting of cudss.settings_key (the matching,
        the pivoting, the deterministic mode, the precision of the factors and the
        refinement) as well as per device and size (cudss.solver_for,
        cudss_reuse.solver_for): changing one gives a new solver, made with
        the new setting, which drops the first (cudss.evict_other_settings:
        no second analysis and set of factors of one size on the card), so
        changing it back gives a new one again."""
        from febio_warp.solvers.linear import _cudss_backend, cudss

        settings = (
            ("MATCHING", "NONE", "AUTO", "MATCHING_ALG", 6),
            ("PIVOT", "AUTO", "NONE", "PIVOT_TYPE", 1),
            ("DETERMINISTIC", False, True, "DETERMINISTIC_MODE", 1),
            ("FACTOR_DTYPE", "float64", "float32", "PIVOT_EPSILON", 1.0e-5),
            ("REFINE", 0, 1, "PIVOT_EPSILON", 1.0e-13),
        )
        for method in DIRECT:
            for name, first, other, parameter, value in settings:
                with self.subTest(method=method, setting=name):
                    forget_solvers()
                    self.assertEqual(getattr(cudss, name), first)
                    held = factor(self.A, method).solver
                    setattr(cudss, name, other)
                    try:
                        changed = factor(self.A, method).solver
                    finally:
                        setattr(cudss, name, first)
                    self.assertIsNot(changed, held)
                    if name in ("FACTOR_DTYPE", "REFINE"):
                        self.assertEqual(getattr(changed, name.lower()), other)
                    np.testing.assert_allclose(_cudss_backend.read_config(changed.solver)[parameter], value, rtol=1e-12)
                    self.assertEqual(held.generation, -1, "the first is dropped when the other is made")
                    again = factor(self.A, method).solver
                    self.assertIsNot(again, held)
                    self.assertEqual(changed.generation, -1)


@needs_cudss
class Registry(unittest.TestCase):
    """A solver is discarded from the registry that keeps it, set on the
    solver (`solver.registry`): the open caches, or one of another package."""

    def test_a_failure_discards_from_the_solvers_own_registry(self):
        from febio_warp.solvers.linear import cudss, cudss_reuse

        A, _ = shell_matrix()
        for kind in ("cudss", "padded"):
            with self.subTest(kind=kind):
                own = {}
                if kind == "cudss":
                    solver = cudss.CudssSolver(A)
                else:
                    solver = cudss_reuse.PaddedCudssSolver(A.nrow, A.values.device)
                solver.registry = own
                own["mine"] = solver
                with self.assertRaises(RuntimeError), cudss.discarded_on_failure(solver):
                    raise RuntimeError("a failed factorization")
                self.assertEqual(own, {})
                self.assertEqual(solver.generation, -1)

    def test_the_open_caches_set_it(self):
        from febio_warp.solvers.linear import cudss, cudss_reuse

        forget_solvers()
        A, _ = shell_matrix()
        self.assertIs(factor(A, "cudss").solver.registry, cudss._SOLVERS)
        self.assertIs(factor(A, "cudss-lazy").solver.registry, cudss_reuse._SOLVERS)
        forget_solvers()


#: The cuDSS solution against the host solve, relative to the largest entry.
FORWARD = 1e-8
#: LU and LDL^T, in FP64 and FP32.
OPTIONS = [(symmetric, dtype) for symmetric in (False, True) for dtype in ("float64", "float32")]


def near(test, value, reference, what):
    scale = np.abs(reference).max()
    np.testing.assert_allclose(value, reference, rtol=0.0, atol=FORWARD * scale, err_msg=what)


@needs_cudss
class SolverOptions(unittest.TestCase):
    """The behaviour checks, for each option of a class built outside the package."""

    @classmethod
    def setUpClass(cls):
        import warp.sparse as wps

        from febio_warp.solvers.linear import cudss_reuse

        cls.A, system = shell_matrix()
        cls.n = cls.A.nrow
        rng = np.random.default_rng(3)
        cls.b = wp.array(rng.standard_normal((cls.n, 3)), dtype=wp.vec3d, device=DEVICE)
        cls.host = factor(cls.A, "direct").back_solve(cls.b).numpy()
        # Node 5's block row and column zeroed: symmetric and singular.
        cls.singular = wps.bsr_copy(cls.A)
        offsets, columns = cls.A.offsets.numpy(), cls.A.columns.numpy()
        values = cls.A.values.numpy()
        nnz = int(offsets[cls.n])
        values[offsets[5] : offsets[6]] = 0.0
        values[:nnz][columns[:nnz] == 5] = 0.0
        cls.singular.values.assign(values)

        class Outside(cudss_reuse.PaddedCudssSolver):
            """A solver class built on the open one, as code outside the
            package builds one: it adds nothing, and keeps its solvers in a
            cache of its own."""

        cls.Outside = Outside

    def setUp(self):
        forget_solvers()
        self.cache = {}

    def tearDown(self):
        for solver in list(self.cache.values()):
            solver.close()
        forget_solvers()

    def make(self, symmetric, dtype):
        # refine=0: the measurements below are of FP32 factors without refinement.
        solver = self.Outside(self.n, self.A.values.device, symmetric=symmetric, factor_dtype=dtype, refine=0)
        solver.registry = self.cache
        self.cache[("outside", symmetric, dtype)] = solver
        return solver

    def solve(self, solver, A):
        solver.factor(A)
        return solver.back_solve(self.b).numpy()

    def test_each_option_solves_and_passes_its_test(self):
        from febio_warp.solvers.linear import cudss

        for symmetric, dtype in OPTIONS:
            with self.subTest(symmetric=symmetric, dtype=dtype):
                cudss.reset_stats()
                x = self.solve(self.make(symmetric, dtype), self.A)
                self.assertEqual(cudss.STATS["check_failures"], 0)
                self.assertEqual(cudss.STATS["refined_solves"], 0)
                if dtype == "float64":
                    near(self, x, self.host, f"symmetric={symmetric}")
                    self.assertLess(cudss.STATS["rowwise_max"], 1e-14)
                else:
                    # Measured 1.4e-7 and 1.7e-7, where the forward error,
                    # which the test does not bound, is 0.45 and 0.27 of the
                    # largest displacement (a condition number near 1e8).
                    self.assertLess(cudss.STATS["rowwise_max"], 1e-6)

    def test_a_zero_row_is_refused_and_the_solver_dropped(self):
        for symmetric, dtype in OPTIONS:
            with self.subTest(symmetric=symmetric, dtype=dtype):
                solver = self.make(symmetric, dtype)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # the perturbed pivots (CudssPivotWarning)
                    with self.assertRaisesRegex(CudssNumericalError, "backward error test"):
                        self.solve(solver, self.singular)
                self.assertEqual(self.cache, {})

    def test_the_matrix_times_1e_minus_14_solves(self):
        from febio_warp.solvers.linear import cudss

        small = with_values(self.A, self.A.values.numpy() * 1e-14)
        for symmetric, dtype in OPTIONS:
            with self.subTest(symmetric=symmetric, dtype=dtype):
                cudss.reset_stats()
                x = self.solve(self.make(symmetric, dtype), small)
                self.assertEqual(cudss.STATS["perturbed_factorizations"], 0)
                self.assertEqual(cudss.STATS["check_failures"], 0)
                if dtype == "float64":
                    near(self, x * 1e-14, self.host, f"symmetric={symmetric}")

    def test_an_analysis_on_the_singular_matrix_serves_the_regular_one(self):
        from febio_warp.solvers.linear import cudss_reuse

        for symmetric, dtype in OPTIONS:
            with self.subTest(symmetric=symmetric, dtype=dtype):
                solver = self.make(symmetric, dtype)
                before = cudss_reuse.STATS["analyses"]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    solver.factor(self.singular)
                x = self.solve(solver, self.A)
                self.assertEqual(cudss_reuse.STATS["analyses"] - before, 1)
                if dtype == "float64":
                    near(self, x, self.host, f"symmetric={symmetric}")

    def test_options_out_of_range_are_refused(self):
        for options in (dict(factor_dtype="float16"), dict(refine=-1), dict(refine=2), dict(refine=0.5)):
            with self.subTest(**options), self.assertRaises(ValueError):
                self.Outside(self.n, self.A.values.device, **options)


def constructor_calls(root):
    """(file, innermost function, line) of every call of a name or an
    attribute `DirectSolver` in the Python files under `root`: for this
    package, and for a package built on it."""

    class Calls(ast.NodeVisitor):
        def __init__(self, where):
            self.where, self.stack, self.found = where, [None], []

        def visit_FunctionDef(self, node):
            self.stack.append(node.name)
            self.generic_visit(node)
            self.stack.pop()

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_Call(self, node):
            if getattr(node.func, "attr", getattr(node.func, "id", None)) == "DirectSolver":
                self.found.append((self.where, self.stack[-1], node.lineno))
            self.generic_visit(node)

    found = []
    for path in sorted(pathlib.Path(root).rglob("*.py")):
        calls = Calls(path.relative_to(root).as_posix())
        calls.visit(ast.parse(path.read_text(encoding="utf-8")))
        found += calls.found
    return found


class OneConstructor(unittest.TestCase):
    """nvmath-python's DirectSolver is made in cudss.make_solver only, so
    that no solver of this package skips the pinned settings. Runs anywhere."""

    def test_direct_solver_is_made_in_make_solver_only(self):
        calls = constructor_calls(SOURCE)
        self.assertEqual(
            [(where, function) for where, function, _ in calls], [("solvers/linear/cudss.py", "make_solver")]
        )


@needs_cudss
class DropOneSize(Matrices):
    """warp_linear.drop_cudss_solvers, for a reference that starts its
    linear solver anew: it drops the solvers of one device and size, in both
    caches and whatever their settings, refuses the factors they handed out,
    and leaves the solvers of other sizes and the counters."""

    def test_only_the_solvers_of_that_size_are_dropped(self):
        from febio_warp.solvers.linear import cudss, cudss_reuse
        from febio_warp.solvers.linear.warp_linear import drop_cudss_solvers

        small = shell_matrix()[0]
        self.assertNotEqual(small.nrow, self.n)
        held = [factor(self.regular, method) for method in METHODS]
        with matching("AUTO"):
            held.append(factor(self.regular, "cudss"))
        other = factor(small, "cudss")
        # "cudss" with the matching AUTO, which dropped the one with NONE
        # (cudss.evict_other_settings), the padded solver (which "cudss-reuse"
        # shares) and the lazy one.
        self.assertEqual(len(kept(self.n)), 3)
        counts = (dict(cudss.STATS), dict(cudss_reuse.STATS))
        drop_cudss_solvers(DEVICE, self.n)
        self.assertEqual(kept(self.n), [])
        self.assertEqual(len(kept(small.nrow)), 1)
        self.assertEqual((dict(cudss.STATS), dict(cudss_reuse.STATS)), counts)
        for factors in held:
            with self.assertRaisesRegex(RuntimeError, "replaced"):
                factors.back_solve(self.b)
        other.back_solve(wp.array(np.ones((small.nrow, 3)), dtype=wp.vec3d, device=DEVICE))
        for method in METHODS:
            close(self, factor(self.regular, method).back_solve(self.b).numpy(), self.host, method)


if __name__ == "__main__":
    unittest.main()
