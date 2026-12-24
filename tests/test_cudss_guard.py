# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The backward error test of every cuDSS back-solve (cudss.check,
solvers/linear/cudss.py and cudss_reuse.py). Needs nvmath-python, CuPy and a
CUDA device; skipped otherwise.

A direct back-solve x of M x = b, with M the matrix whose factors the solver
holds, passes when every row has |M x - b|_i <= 1e-6 (|M| |x| + |b|)_i
(Oettli and Prager), and NaN and infinity fail. A finite solution that
fails is refined once on the held factors and tested again. A failure raises
CudssNumericalError, which the solver wrappers turn into SolveError, and the
solver is dropped (cudss.discard). A Krylov solution of "cudss-reuse" is held
to its normwise backward error against the current matrix instead.

    caught   matrices with an exactly zero row, with cuDSS's matching off:
             cuDSS perturbs the zero pivot and returns a finite x whose
             normwise backward error is that of a healthy solve; the three
             "drops" tests of test_cudss_failure.py, run here with cuDSS's
             own matching (AUTO; with the matching off, this package's
             setting, they run in that module), and a matrix-level case
    held     factors that are not of the matrix the solver holds: the held
             values are rewritten after the factorization (back_solve,
             back_solve_many, and the substitutions of a Krylov solve)
    refinement   held values changed by 1e-4 pass after one step and give
             the host solution; a zero row with b not zero still raises; one
             bad column of several is refined with the others
    edges    NaN and infinity in x, b and M (not refined); rows with 0/0;
             near misses; numbers below the normal range of FP64, where the
             test allows an absolute residual (cudss.UNDERFLOW), and just
             above it, where it does not
    pivots   a factorization with perturbed pivots whose solution passes:
             a warning and a counter, no error
    no false alarm   badly scaled matrices (D M D with D from 1e-4 to 1e4,
             blocks of 4e7 beside 200 with a 1e12 penalty, one row and
             column scaled by 1e-12), b = 0, several columns with a zero one
             and one 1e-12 of another, the mass matrix after the tangent on
             the same solver, and runs of a thin shell and of two nearly
             incompressible shell materials (bulk modulus 5e4 and 5e5): no failure, no near miss, no
             refinement, and the
             solution of the host solve. FEBio's EAS and ANS shells are not
             built here (tests/test_shell_eas_ans.py), so the thin shell is
             the plain one of the same closed-form case.

cuDSS's matching is off (cudss.MATCHING, "NONE") unless a test sets it
(`matching`).
"""

import contextlib
import pathlib
import unittest
import warnings

import numpy as np
import test_cudss_failure as failure
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)
from test_cudss_failure import forget_solvers, needs_cudss

from febio_warp.analysis.steps import build_system, run
from febio_warp.assembly.system import SolveError
from febio_warp.io import read_feb
from febio_warp.solvers.linear.warp_linear import factor, solve

wp.config.quiet = True

INPUTS = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems" / "inputs"
DIRECT = ("cudss", "cudss-padded", "cudss-lazy")
#: The cuDSS solution against the host solve, relative to the largest entry
#: of the host solution.
TOLERANCE = 1e-8


@contextlib.contextmanager
def matching(name):
    """cuDSS's matching `name` (cudss.MATCHING, a name of MatchingAlg) for
    the solvers made in the block."""
    from febio_warp.solvers.linear import cudss

    before = cudss.MATCHING
    cudss.MATCHING = name
    try:
        yield
    finally:
        cudss.MATCHING = before


def stats():
    from febio_warp.solvers.linear import cudss

    return cudss.STATS


def cudss_tol():
    from febio_warp.solvers.linear import cudss

    return cudss.ROWWISE_TOL


def shell_matrix():
    """The constrained tangent of a thin cantilever shell (thickness 0.1,
    mesh 0.5: bending against membrane stiffness), and its System."""
    import warp.sparse as wps

    system = build_system(read_feb(INPUTS / "sh_cf_cantilever_quad4_t01_h05.feb"), device=DEVICE)
    state = system.state()
    system.update(state)
    system.tangent(state)
    return wps.bsr_copy(system.constrained_matrix()), system


def with_values(A, values):
    """A copy of the BSR matrix A with other block values (numpy (nnz, 3, 3))."""
    import warp.sparse as wps

    B = wps.bsr_copy(A)
    B.values.assign(values)
    return B


def block_rows(A):
    offsets = A.offsets.numpy()
    nnz = int(offsets[A.nrow])
    return np.repeat(np.arange(A.nrow), np.diff(offsets[: A.nrow + 1])), A.columns.numpy()[:nnz], nnz


def scaled(A, d):
    """D A D for D = diag(d), d per scalar unknown."""
    rows, cols, nnz = block_rows(A)
    v = A.values.numpy().copy()
    d3 = d.reshape(-1, 3)
    v[:nnz] *= d3[rows][:, :, None] * d3[cols][:, None, :]
    return with_values(A, v)


class Owner:
    """What cudss.check needs of a solver object: a device, its caches, and
    for the refinement the nvmath DirectSolver whose factors it uses."""

    def __init__(self, solver=None):
        self.device = wp.get_device(DEVICE)
        self._check_views, self._check_out = {}, {}
        self.solver = solver


def direct_solver(M, b):
    """An nvmath DirectSolver of the CuPy CSR matrix M, with the settings of
    this package's solvers (cudss.pin_settings), planned and factored."""
    import nvmath.sparse.advanced as nsa

    from febio_warp.solvers.linear import cudss

    s = nsa.DirectSolver(
        M,
        b,
        options=nsa.DirectSolverOptions(sparse_system_type=nsa.DirectSolverMatrixType.GENERAL, blocking=True),
        execution=nsa.ExecutionCUDA(),
    )
    cudss.pin_settings(s)
    s.plan()
    s.factorize()
    return s


@needs_cudss
class Caught(unittest.TestCase):
    """With the matching off, singular solves come back finite; the test
    catches them."""

    def test_a_zero_pivot_perturbed_into_a_finite_wrong_solution(self):
        import cupy as cp
        import cupyx.scipy.sparse as csp
        import scipy.sparse as sp

        from febio_warp.solvers.linear import cudss

        # A decoupled unknown with a pivot of 1e-14 and b = 1 there: cuDSS,
        # with the matching off, perturbs the pivot (npivots 1) and returns a
        # finite x whose row-wise backward error is near 1 (measured 0.82).
        T = np.diag([2.0] * 8) + np.diag([-1.0] * 7, 1) + np.diag([-1.0] * 7, -1)
        T[3, :] = 0.0
        T[:, 3] = 0.0
        T[3, 3] = 1e-14
        with cp.cuda.Device(wp.get_device(DEVICE).ordinal):
            M = csp.csr_matrix(sp.csr_matrix(T))
            b = cp.ones(8)
            s = direct_solver(M, b)
            try:
                x = s.solve()
                self.assertTrue(bool(cp.isfinite(x).all()))  # what a test of finiteness alone lets through
                refined = cudss.STATS["refined_solves"]
                with self.assertRaisesRegex(cudss.CudssNumericalError, "after one step of refinement"):
                    cudss.check(Owner(s), M, x, b)
                self.assertEqual(cudss.STATS["refined_solves"], refined + 1)
            finally:
                s.free()


class DropsWithMatchingAuto(failure.FailedCallsDropTheSolver):
    """The three "drops" tests of test_cudss_failure.py with cuDSS's own
    matching (AUTO): there the singular matrix may raise through a
    non-finite solution, where with the matching off (this package's
    setting, the tests themselves) it raises through the backward error
    test."""

    def setUp(self):
        self._auto = matching("AUTO")
        self._auto.__enter__()
        super().setUp()

    def tearDown(self):
        super().tearDown()
        self._auto.__exit__(None, None, None)


@needs_cudss
class HeldFactors(unittest.TestCase):
    """Factors that are not of the matrix the solver holds are caught: the
    held values are rewritten after the factorization."""

    def setUp(self):
        forget_solvers()
        self.A, system = shell_matrix()
        rng = np.random.default_rng(2)
        self.b = wp.array(rng.standard_normal((system.n, 3)), dtype=wp.vec3d, device=DEVICE)
        self.B = wp.array(rng.standard_normal((3, system.n, 3)), dtype=wp.vec3d, device=DEVICE)

    def tearDown(self):
        forget_solvers()

    def rewrite_held(self, solver):
        import cupy as cp

        held = solver.held()
        with cp.cuda.Device(wp.get_device(DEVICE).ordinal):
            rng = cp.random.default_rng(3)
            held.data[...] *= 1.0 + 0.5 * rng.random(held.data.shape[0])

    def test_back_solve_and_back_solve_many(self):
        for method in DIRECT:
            for call in ("back_solve", "back_solve_many"):
                with self.subTest(method=method, call=call):
                    forget_solvers()
                    held = factor(self.A, method)
                    getattr(held, call)(self.b if call == "back_solve" else self.B)  # passes
                    self.rewrite_held(held.solver)
                    before, refined = stats()["check_failures"], stats()["refined_solves"]
                    with self.assertRaisesRegex(SolveError, "after one step of refinement"):
                        getattr(held, call)(self.b if call == "back_solve" else self.B)
                    self.assertEqual(stats()["check_failures"], before + 1)
                    self.assertEqual(stats()["refined_solves"], refined + 1)
                    self.assertEqual(failure.kept(self.A.nrow), [])

    def test_the_substitutions_of_a_krylov_solve(self):
        """A stale preconditioner whose substitution fails the test is not an
        error: the solve refactors and gives the direct answer, as when GMRES
        does not converge."""
        from febio_warp.solvers.linear import cudss_reuse

        forget_solvers()
        solve(self.A, self.b, "cudss-reuse")
        solver = cudss_reuse.solver_for(self.A)
        self.rewrite_held(solver)
        factorizations, failures = cudss_reuse.STATS["factorizations"], stats()["check_failures"]
        # The next solve reuses the factors through GMRES; its first
        # substitution is tested against the rewritten held matrix and fails.
        x, _ = solve(self.A, self.b, "cudss-reuse")
        self.assertEqual(cudss_reuse.STATS["krylov_refused"], 1)
        self.assertEqual(cudss_reuse.STATS["reused"], 0)
        self.assertEqual(cudss_reuse.STATS["factorizations"], factorizations + 1)
        self.assertEqual(stats()["check_failures"], failures + 1)  # the substitution's, not the direct solve's
        self.assertEqual(len(failure.kept(self.A.nrow)), 1)  # kept, not dropped
        self.assertIs(cudss_reuse.solver_for(self.A), solver)
        host = factor(self.A, "direct").back_solve(self.b).numpy()
        np.testing.assert_allclose(x.numpy(), host, rtol=0.0, atol=TOLERANCE * np.abs(host).max())


@needs_cudss
class Refinement(unittest.TestCase):
    """A finite solution that fails the test is refined once on the held
    factors and tested again (cudss.ROWWISE_TOL): a small change of the held
    values is corrected; a large one, or a zero row with b not zero, still
    raises."""

    def setUp(self):
        from febio_warp.solvers.linear import cudss

        forget_solvers()
        self.near = cudss.NEAR_TOL
        self.A, self.system = shell_matrix()
        rng = np.random.default_rng(10)
        self.b = rng.standard_normal((self.system.n, 3))
        self.B = rng.standard_normal((3, self.system.n, 3))

    def tearDown(self):
        forget_solvers()

    def test_a_near_miss_is_refined(self):
        """Held values changed by 1e-7: every row passes ROWWISE_TOL, some
        are above NEAR_TOL, and the solution is refined once to below it."""
        import cupy as cp

        system = build_system(read_feb(INPUTS / "bk_mass_damping.feb"), device=DEVICE)
        state = system.state()
        system.update(state)
        system.tangent(state)
        import warp.sparse as wps

        A = wps.bsr_copy(system.constrained_matrix())
        b = wp.array(np.random.default_rng(14).standard_normal((system.n, 3)), dtype=wp.vec3d, device=DEVICE)
        for method in DIRECT:
            with self.subTest(method=method):
                forget_solvers()
                held = factor(A, method)
                m = held.solver.held()
                with cp.cuda.Device(wp.get_device(DEVICE).ordinal):
                    m.data[...] *= 1.0 + 1e-7 * cp.random.default_rng(15).random(m.data.shape[0])
                held.back_solve(b)
                self.assertEqual(stats()["refined_solves"], 1)
                self.assertGreater(stats()["refined_rowwise_max"], self.near)
                self.assertLessEqual(stats()["refined_rowwise_max"], cudss_tol())
                self.assertLessEqual(stats()["rowwise_max"], self.near)
                self.assertEqual(stats()["near_misses"], 0)
                self.assertEqual(stats()["check_failures"], 0)

    def test_held_values_changed_by_1e_minus_4_pass_after_one_step(self):
        import cupy as cp
        import scipy.sparse.linalg as sla
        import warp.sparse as wps

        # The tangent of a solid (the thin shell's is too ill-conditioned for
        # one step to correct a change of 1e-4: measured 3e-5 after it).
        system = build_system(read_feb(INPUTS / "bk_mass_damping.feb"), device=DEVICE)
        state = system.state()
        system.update(state)
        system.tangent(state)
        A = wps.bsr_copy(system.constrained_matrix())
        rng = np.random.default_rng(13)
        b, B = rng.standard_normal((system.n, 3)), rng.standard_normal((3, system.n, 3))
        for method in DIRECT:
            for call in ("back_solve", "back_solve_many"):
                with self.subTest(method=method, call=call):
                    forget_solvers()
                    held = factor(A, method)
                    m = held.solver.held()
                    with cp.cuda.Device(wp.get_device(DEVICE).ordinal):
                        m.data[...] *= 1.0 + 1e-4 * cp.random.default_rng(11).random(m.data.shape[0])
                        M = m.get().tocsc()
                    rhs = b[None] if call == "back_solve" else B
                    n = 3 * system.n
                    # The host solution of the held matrix, which is S M S with
                    # its scaling s (cudss.scale_held): x = s y with (S M S) y = s b.
                    # The first 3n unknowns: the padded solver's matrix may have
                    # more rows, all zero in b.
                    s = held.solver.scale.get()
                    host = [
                        (s * sla.spsolve(M, s * np.concatenate([r.ravel(), np.zeros(M.shape[0] - n)])))[:n] for r in rhs
                    ]
                    arg = wp.array(rhs[0] if call == "back_solve" else rhs, dtype=wp.vec3d, device=DEVICE)
                    x = getattr(held, call)(arg).numpy().reshape(len(rhs), n)
                    self.assertEqual(stats()["refined_solves"], 1)
                    self.assertEqual(stats()["refined_columns"], len(rhs))
                    self.assertGreater(stats()["refined_rowwise_max"], cudss_tol())
                    self.assertEqual(stats()["check_failures"], 0)
                    self.assertLessEqual(stats()["rowwise_max"], cudss_tol())
                    # One step leaves an error of the order of the square of
                    # the change, times the conditioning: measured 1.4e-8.
                    for j in range(len(rhs)):
                        np.testing.assert_allclose(x[j], host[j], rtol=0.0, atol=1e-6 * np.abs(host[j]).max())

    def test_a_zero_row_with_b_not_zero_still_raises(self):
        # With the matching off (with AUTO the solution is not finite, and not
        # refined): one node held by nothing, with a load on it.
        rows, cols, nnz = block_rows(self.A)
        v = self.A.values.numpy().copy()
        node = self.A.nrow // 2
        v[:nnz][(rows == node) | (cols == node)] = 0.0
        S = with_values(self.A, v)
        b = self.b.copy()
        b[node] = 1.0
        b = wp.array(b, dtype=wp.vec3d, device=DEVICE)
        for method in DIRECT:
            with self.subTest(method=method):
                forget_solvers()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    held = factor(S, method)
                    with self.assertRaisesRegex(
                        SolveError, r"after one step of refinement.*row-wise error (1|0\.99\d*),"
                    ):
                        held.back_solve(b)
                self.assertEqual(stats()["refined_solves"], 1)
                self.assertEqual(stats()["check_failures"], 1)

    def test_one_bad_column_of_several(self):
        import cupy as cp
        import cupyx.scipy.sparse as csp
        import scipy.sparse as sp

        from febio_warp.solvers.linear import cudss

        with cp.cuda.Device(wp.get_device(DEVICE).ordinal):
            T = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(6, 6)).tocsr()
            T.sort_indices()
            M = csp.csr_matrix(T)
            exact = cp.asfortranarray(cp.asarray(np.random.default_rng(12).standard_normal((6, 3))))
            B = cp.asfortranarray(M @ exact)
            X = exact.copy(order="F")
            X[:, 1] *= 1.0 + 1e-4 * cp.arange(1, 7)  # column 1 fails, 0 and 2 pass
            s = direct_solver(M, cp.ones(6))
            try:
                before = dict(cudss.STATS)
                with self.assertRaises(cudss.CudssNumericalError):
                    cudss.check(Owner(s), M, X.copy(order="F"), B, refine=False)
                cudss.check(Owner(s), M, X, B)  # refined in place, all three columns
                self.assertEqual(cudss.STATS["refined_solves"], before["refined_solves"] + 1)
                self.assertEqual(cudss.STATS["refined_columns"], before["refined_columns"] + 3)
                self.assertEqual(cudss.STATS["check_failures"], before["check_failures"] + 1)  # the unrefined one
                np.testing.assert_allclose(X.get(), exact.get(), rtol=0.0, atol=1e-13)
            finally:
                s.free()


@needs_cudss
class Edges(unittest.TestCase):
    """cudss.check on crafted arrays: NaN and infinity fail, 0/0 passes, a
    near miss is counted and passes."""

    def setUp(self):
        import cupy as cp
        import cupyx.scipy.sparse as csp
        import scipy.sparse as sp

        self.cp = cp
        self.ctx = cp.cuda.Device(wp.get_device(DEVICE).ordinal)
        self.ctx.__enter__()
        T = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(6, 6)).tocsr()
        T.sort_indices()
        self.M = csp.csr_matrix(T)
        self.x = cp.ones(6)
        self.b = self.M @ self.x
        self.owner = Owner()
        from febio_warp.solvers.linear import cudss

        self.cudss = cudss

    def tearDown(self):
        self.ctx.__exit__(None, None, None)

    def raises(self, M, x, b, refine=True):
        refined = self.cudss.STATS["refined_solves"]
        with self.assertRaises(self.cudss.CudssNumericalError):
            self.cudss.check(self.owner, M, x, b, refine=refine)
        # Only a finite x is refined, and these owners have no factors.
        self.assertEqual(self.cudss.STATS["refined_solves"], refined)

    def test_exact_solution_passes(self):
        self.assertEqual(self.cudss.check(self.owner, self.M, self.x, self.b), 0.0)

    def test_nan_and_infinity_in_x(self):
        for bad in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(bad=bad):
                x = self.x.copy()
                x[2] = bad
                self.raises(self.M, x, self.b)

    def test_nan_and_infinity_in_b(self):
        for bad in (float("nan"), float("inf")):
            with self.subTest(bad=bad):
                b = self.b.copy()
                b[4] = bad
                self.raises(self.M, self.x, b)

    def test_nan_in_the_matrix(self):
        M = self.M.copy()
        M.data[3] = float("nan")
        self.raises(M, self.x, self.b)

    def test_nan_in_one_column_of_several(self):
        cp = self.cp
        X = cp.asfortranarray(cp.stack([self.x, self.x, self.x], axis=1))
        B = cp.asfortranarray(cp.stack([self.b, self.b, self.b], axis=1))
        self.assertEqual(self.cudss.check(self.owner, self.M, X, B), 0.0)
        X[5, 1] = float("nan")
        self.raises(self.M, X, B)

    def test_zero_rows_of_zero_pass(self):
        cp = self.cp
        M = self.M.copy()
        M.data[M.indptr[2] : M.indptr[3]] = 0.0  # a zero row, with b and x zero there
        x = self.x.copy()
        x[2] = 0.0
        b = M @ x
        b[2] = 0.0
        self.cudss.check(self.owner, M, x, b)
        self.cudss.check(self.owner, M, cp.zeros(6), cp.zeros(6))

    def test_a_residual_against_a_zero_bound_fails(self):
        M = self.M.copy()
        M.data[M.indptr[2] : M.indptr[3]] = 0.0
        b = M @ self.x
        b[2] = 1.0  # 0 = 1 in row 2
        self.raises(M, self.x, b, refine=False)

    def test_a_near_miss_is_counted_and_passes(self):
        before = self.cudss.STATS["near_misses"]
        b = self.b.copy()
        b[0] *= 1.0 + 1e-8  # row 0: b = 1, |M||x| + |b| = 4: error 2.5e-9, a near miss
        # Without the refinement, which would correct it (`Refinement`).
        self.cudss.check(self.owner, self.M, self.x, b, refine=False)
        self.assertEqual(self.cudss.STATS["near_misses"], before + 1)
        b[0] = self.b[0] * (1.0 + 1e-4)  # 2.5e-5: fails (without the refinement, which would correct it)
        self.raises(self.M, self.x, b, refine=False)

    def test_residuals_below_the_normal_range_pass(self):
        """One smallest number of error where the scale of the row is itself
        subnormal: passes, is not refined (these owners have no factors), and
        leaves the recorded errors at zero."""
        cp = self.cp
        self.cudss.reset_stats()
        x = cp.full(6, 1e-320)
        b = self.M @ x
        b[0] += 5e-324  # 1.2e-4 of the row's scale
        self.assertNotEqual(float((self.M @ x - b)[0]), 0.0)
        self.assertEqual(self.cudss.check(self.owner, self.M, x, b), 0.0)
        self.assertEqual(self.cudss.check(self.owner, self.M, x, b, rowwise=False), 0.0)  # as for a Krylov solution
        # A row with b = 0 and a coupling that small beside rows of order one.
        M = self.M.copy()
        M.data[M.indptr[2] : M.indptr[3]] = cp.asarray([1e-320, 1.0, 0.0])
        x = self.x.copy()
        x[2] = -1.5e-320
        b = M @ x
        b[2] = 0.0
        self.assertNotEqual(float((M @ x)[2]), 0.0)
        self.cudss.check(self.owner, M, x, b)
        for name in ("refined_solves", "near_misses", "check_failures", "rowwise_max", "normwise_max"):
            self.assertEqual(self.cudss.STATS[name], 0, name)

    def test_the_allowance_ends_at_the_normal_range(self):
        """Wrong solutions with tiny numbers are refused as any other: a row
        in error by 2.5e-5 of a scale of 1e-290, and a zero row with b
        1e-300. A zero row with b below the allowance is the one that passes."""
        cp = self.cp
        x = self.x * 1e-290
        b = self.M @ x
        b[0] *= 1.0 + 1e-4
        self.raises(self.M, x, b, refine=False)
        M = self.M.copy()
        M.data[M.indptr[2] : M.indptr[3]] = 0.0
        b = cp.zeros(6)
        b[2] = 1e-300
        self.raises(M, cp.zeros(6), b, refine=False)
        b[2] = 1e-310
        self.cudss.check(self.owner, M, cp.zeros(6), b)


@needs_cudss
class PerturbedPivots(unittest.TestCase):
    """npivots above zero with a solution that passes: a warning and a
    counter, no error (decision P8 of the plan). With the matching off:
    with cuDSS's default (AUTO) this matrix gives a non-finite solution,
    which fails the test as it should."""

    def test_a_free_unknown_with_nothing_on_it(self):
        from febio_warp.solvers.linear import cudss

        forget_solvers()
        A, system = shell_matrix()
        # Zero one block row and column (a node held by nothing), with b zero
        # there: cuDSS perturbs its pivots and the solution, zero there, passes.
        rows, cols, nnz = block_rows(A)
        v = A.values.numpy().copy()
        node = A.nrow // 2
        v[:nnz][(rows == node) | (cols == node)] = 0.0
        S = with_values(A, v)
        rng = np.random.default_rng(4)
        b = rng.standard_normal((system.n, 3))
        b[node] = 0.0
        b = wp.array(b, dtype=wp.vec3d, device=DEVICE)
        regular = with_values(A, A.values.numpy())
        for method in DIRECT:
            with self.subTest(method=method):
                forget_solvers()
                before = cudss.STATS["perturbed_factorizations"]
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    x = factor(S, method).back_solve(b).numpy()
                self.assertGreater(cudss.STATS["perturbed_factorizations"], before)
                self.assertTrue(any(issubclass(w.category, cudss.CudssPivotWarning) for w in caught))
                self.assertEqual(np.abs(x[node]).max(), 0.0)
                host = factor(regular, "direct")  # the rest of the solution: that of the matrix without the node
                del host


@needs_cudss
class NoFalseAlarm(unittest.TestCase):
    """Healthy solves pass with no near miss, and give the host solution."""

    @classmethod
    def setUpClass(cls):
        cls.A, cls.system = shell_matrix()

    def setUp(self):
        forget_solvers()

    def tearDown(self):
        forget_solvers()

    def clean(self, what):
        """No failure, no near miss and no refinement since the last
        forget_solvers (which zeroes the counters)."""
        s = stats()
        self.assertEqual(s["check_failures"], 0, what)
        self.assertEqual(s["near_misses"], 0, what)
        self.assertEqual(s["refined_solves"], 0, what)
        self.assertGreater(s["checked_columns"], 0, what)

    def agrees(self, A, b, what, d=None, tolerance=TOLERANCE):
        """cuDSS against the host solve, and the row-wise backward error of
        cuDSS's solution computed here on the host, apart from the test
        under test. For D M D y = b, the unknowns compared are D y (those of
        M x = D^-1 b); both solves are backward stable, and their forward
        difference is what the scaled matrix's condition allows."""
        import scipy.sparse as sp

        d3 = np.ones((A.nrow, 3)) if d is None else d.reshape(-1, 3)
        host = d3 * factor(A, "direct").back_solve(b).numpy()
        scale = max(np.abs(host).max(), 1e-300)
        rows, cols, nnz = block_rows(A)
        v = A.values.numpy()[:nnz]
        i = np.arange(3)
        r = np.broadcast_to(3 * rows[:, None, None] + i[None, :, None], v.shape).ravel()
        c = np.broadcast_to(3 * cols[:, None, None] + i[None, None, :], v.shape).ravel()
        M = sp.csr_matrix((v.ravel(), (r, c)), shape=(3 * A.nrow, 3 * A.nrow))
        bb = b.numpy().ravel()
        for method in DIRECT:
            y = factor(A, method).back_solve(b).numpy()
            res = np.abs(M @ y.ravel() - bb)
            bound = abs(M) @ np.abs(y.ravel()) + np.abs(bb)
            self.assertLessEqual(np.max(res / np.where(bound > 0, bound, 1.0)), 1e-12, f"{what}, {method}")
            np.testing.assert_allclose(d3 * y, host, rtol=0.0, atol=tolerance * scale, err_msg=f"{what}, {method}")
            self.clean(f"{what}, {method}")
            forget_solvers()

    def rhs(self, seed=5):
        return wp.array(np.random.default_rng(seed).standard_normal((self.system.n, 3)), dtype=wp.vec3d, device=DEVICE)

    def test_d_m_d_from_1e_minus_4_to_1e4(self):
        d = 10.0 ** np.random.default_rng(6).uniform(-4.0, 4.0, 3 * self.A.nrow)
        # Forward agreement measured at 8e-7 of the largest entry of D y.
        self.agrees(scaled(self.A, d), self.rhs(), "D M D", d, tolerance=1e-5)

    def test_blocks_of_4e7_beside_200_with_a_penalty_of_1e12(self):
        rows, cols, nnz = block_rows(self.A)
        v = self.A.values.numpy().copy()
        v[:nnz] /= np.abs(v[:nnz]).max()
        s = np.where(np.arange(self.A.nrow) < self.A.nrow // 2, 4e7, 200.0)
        v[:nnz] *= np.sqrt(s[rows] * s[cols])[:, None, None]
        penalized = np.arange(0, self.A.nrow, 7)
        diagonal = (rows == cols) & np.isin(rows, penalized)
        v[:nnz][diagonal] += 1e12 * np.eye(3)
        self.agrees(with_values(self.A, v), self.rhs(), "4e7 beside 200, penalty 1e12")

    def test_one_row_and_column_scaled_by_1e_minus_12(self):
        d = np.ones(3 * self.A.nrow)
        d[3 * (self.A.nrow // 3) + 1] = 1e-12
        self.agrees(scaled(self.A, d), self.rhs(), "one row and column by 1e-12", d)

    def test_b_zero(self):
        zero = wp.zeros(self.system.n, dtype=wp.vec3d, device=DEVICE)
        for method in DIRECT:
            x = factor(self.A, method).back_solve(zero).numpy()
            self.assertEqual(np.abs(x).max(), 0.0, method)
            self.clean(method)
            forget_solvers()

    def test_several_columns_one_zero_one_tiny(self):
        rng = np.random.default_rng(7)
        b = rng.standard_normal((4, self.system.n, 3))
        b[1] = 0.0
        b[2] = 1e-12 * b[0]
        B = wp.array(b, dtype=wp.vec3d, device=DEVICE)
        host = factor(self.A, "direct").back_solve_many(B).numpy()
        for method in DIRECT:
            X = factor(self.A, method).back_solve_many(B).numpy()
            for j in range(4):
                scale = np.abs(host[j]).max()
                np.testing.assert_allclose(X[j], host[j], rtol=0.0, atol=TOLERANCE * scale, err_msg=f"{method}, {j}")
            self.clean(method)
            self.assertEqual(stats()["checked_columns"], 4)
            forget_solvers()

    def test_the_mass_matrix_after_the_tangent_on_one_solver(self):
        import warp.sparse as wps

        from febio_warp.solvers.linear import cudss

        # A dynamic input (the mass matrix reuses the tangent's pattern).
        system = build_system(read_feb(INPUTS / "bk_mass_damping.feb"), device=DEVICE)
        state = system.state()
        system.update(state)
        system.tangent(state)
        K = wps.bsr_copy(system.constrained_matrix())
        M = wps.bsr_copy(system.mass_matrix())
        b = wp.array(np.random.default_rng(8).standard_normal((system.n, 3)), dtype=wp.vec3d, device=DEVICE)
        for method in DIRECT:
            factor(K, method).back_solve(b)
            analyses = cudss.STATS["analyses"]
            x = factor(M, method).back_solve(b).numpy()
            if method == "cudss":
                self.assertEqual(cudss.STATS["analyses"], analyses)  # the same solver
            host = factor(M, "direct").back_solve(b).numpy()
            np.testing.assert_allclose(x, host, rtol=0.0, atol=TOLERANCE * np.abs(host).max(), err_msg=method)
            self.clean(method)
            forget_solvers()

    def test_runs_of_a_thin_shell_and_a_nearly_incompressible_material(self):
        names = (
            "sh_cf_cantilever_quad4_t01_h05.feb",
            "sm_quad4_bend_three_k500000.feb",
            "sm_patch_mooney_rivlin_three_k50000.feb",
        )
        for name in names:
            for method in ("cudss", "cudss-lazy"):
                with self.subTest(input=name, method=method):
                    forget_solvers()
                    run(build_system(read_feb(INPUTS / name), device=DEVICE), linear_solver=method)
                    self.clean(f"{name}, {method}")


@needs_cudss
class Krylov(unittest.TestCase):
    """ "cudss-reuse": a Krylov solution is held to its normwise backward
    error against the current matrix."""

    def setUp(self):
        forget_solvers()

    def tearDown(self):
        forget_solvers()

    def test_reused_solves_pass_and_a_wrong_solution_does_not(self):
        import cupy as cp

        from febio_warp.solvers.linear import cudss, cudss_reuse

        A, system = shell_matrix()
        rng = np.random.default_rng(9)
        b = wp.array(rng.standard_normal((system.n, 3)), dtype=wp.vec3d, device=DEVICE)
        solve(A, b, "cudss-reuse")
        # A nearby matrix: solved by GMRES on the factors of A.
        v = A.values.numpy()
        v = v * (1.0 + 1e-4 * rng.standard_normal(v.shape))
        A2 = with_values(A, v)
        x, _ = solve(A2, b, "cudss-reuse")
        self.assertGreater(cudss_reuse.STATS["reused"], 0)
        self.assertGreater(cudss_reuse.STATS["krylov_normwise_max"], 0.0)
        self.assertLessEqual(cudss_reuse.STATS["krylov_normwise_max"], cudss_reuse.KRYLOV_NORMWISE_TOL)
        host = factor(A2, "direct").back_solve(b).numpy()
        np.testing.assert_allclose(x.numpy(), host, rtol=0.0, atol=1e-6 * np.abs(host).max())
        solver = cudss_reuse.solver_for(A2)
        with cp.cuda.Device(wp.get_device(DEVICE).ordinal):
            rhs = cp.asarray(b).reshape(-1)
            wrong = cp.asarray(x).reshape(-1) * (1.0 + 1e-3)
            with self.assertRaisesRegex(cudss.CudssNumericalError, "normwise"):
                solver._check_krylov(wrong, rhs)
            bad = wrong.copy()
            bad[0] = float("nan")
            with self.assertRaises(cudss.CudssNumericalError):
                solver._check_krylov(bad, rhs)


if __name__ == "__main__":
    unittest.main()
