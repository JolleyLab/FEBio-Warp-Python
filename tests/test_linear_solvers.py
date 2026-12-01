# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The linear solve call on small matrices: the direct methods agree, a
singular matrix is a failed step, and "direct" changes method with size.
The same in two parts, `factor` and then `back_solve` for several right-hand
sides, as a quasi-Newton strategy uses it.

DRAFT (linear solve template, November 2026). Runs against FEBio references
are in test_run_path.py.
"""

import unittest

import numpy as np
import warp as wp
import warp.sparse
from support import DEVICE, full_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.assembly.system import SolveError
from febio_warp.solvers.linear import warp_linear
from febio_warp.solvers.linear.warp_linear import dense, factor, solve


def block_matrix(n=12, seed=0, symmetric=True, singular=False):
    """A sparse matrix of 3x3 blocks on the test device, and it dense on the host."""
    rng = np.random.default_rng(seed)
    rows, cols, vals = [], [], []
    for i in range(n):
        for j in {i, (i + 1) % n, (i + 5) % n}:
            rows.append(i)
            cols.append(j)
            vals.append(rng.normal(size=(3, 3)) + (8.0 * np.eye(3) if i == j else 0.0))
    if symmetric:
        rows, cols, vals = rows + cols, cols + rows, vals + [v.T for v in vals]
    if singular:
        vals = [0.0 * v if r == 0 or c == 0 else v for r, c, v in zip(rows, cols, vals)]
    A = warp.sparse.bsr_from_triplets(
        n,
        n,
        wp.array(rows, dtype=wp.int32, device=DEVICE),
        wp.array(cols, dtype=wp.int32, device=DEVICE),
        wp.array(np.array(vals), dtype=wp.mat33d, device=DEVICE),
        prune_numerical_zeros=False,
    )
    return A, dense(A)


class Methods(unittest.TestCase):
    def test_methods_agree_with_a_host_solve(self):
        for symmetric in (True, False):
            A, K = block_matrix(symmetric=symmetric)
            b = np.random.default_rng(1).normal(size=(A.nrow, 3))
            expected = np.linalg.solve(K, b.reshape(-1)).reshape(-1, 3)
            for method in ("direct", "sparse", "bicgstab", "gmres") + (("cg",) if symmetric else ()):
                with self.subTest(method=method, symmetric=symmetric):
                    x, _ = solve(A, wp.array(b, dtype=wp.vec3d, device=DEVICE), method)
                    np.testing.assert_allclose(x.numpy(), expected, rtol=0, atol=1e-9 * abs(expected).max())

    def test_unknown_method_is_refused(self):
        A, _ = block_matrix()
        with self.assertRaises(ValueError):
            solve(A, wp.zeros(A.nrow, dtype=wp.vec3d, device=DEVICE), "pardiso")

    def test_a_singular_matrix_is_a_failed_step(self):
        """SolveError, which the time stepper answers by cutting the step,
        and not an error that ends the run."""
        A, _ = block_matrix(singular=True)
        b = wp.array(np.ones((A.nrow, 3)), dtype=wp.vec3d, device=DEVICE)
        for method in ("direct", "sparse"):
            with self.subTest(method=method), self.assertRaises(SolveError):
                solve(A, b, method)

    def test_direct_uses_the_sparse_solve_above_the_limit(self):
        A, K = block_matrix()
        b = np.random.default_rng(2).normal(size=(A.nrow, 3))
        expected = np.linalg.solve(K, b.reshape(-1)).reshape(-1, 3)
        calls = []
        original, limit = warp_linear.sparse_host_solve, warp_linear.DENSE_LIMIT
        warp_linear.sparse_host_solve = lambda *args: calls.append(1) or original(*args)
        try:
            # Where SciPy is installed, "direct" is the sparse LU at every
            # size: the dense solve can take a minute on a small matrix on
            # a machine with many cores and no thread limit (DENSE_LIMIT).
            self.assertEqual(limit, 0)
            x, _ = solve(A, wp.array(b, dtype=wp.vec3d, device=DEVICE), "direct")
            self.assertEqual(calls, [1])
            np.testing.assert_allclose(x.numpy(), expected, rtol=1e-10, atol=1e-12)
            # Below a limit the dense solve is used, as it is without SciPy.
            warp_linear.DENSE_LIMIT = 1000
            x, _ = solve(A, wp.array(b, dtype=wp.vec3d, device=DEVICE), "direct")
            self.assertEqual(calls, [1])  # 36 unknowns: the dense solve, no further sparse call
        finally:
            warp_linear.sparse_host_solve, warp_linear.DENSE_LIMIT = original, limit
        np.testing.assert_allclose(x.numpy(), expected, rtol=0, atol=1e-10 * abs(expected).max())


class FactorThenBackSolve(unittest.TestCase):
    """`factor(A, method)` once, then `back_solve(b)` for each right-hand
    side (FEBio: LinearSolver::Factor and BackSolve). The cuDSS methods are
    in test_cudss_reuse.py, which needs a GPU."""

    def serves_several(self, cases):
        """`cases`: (symmetric matrix or not, methods)."""
        rng = np.random.default_rng(3)
        for symmetric, methods in cases:
            A, K = block_matrix(symmetric=symmetric)
            for method in methods:
                with self.subTest(method=method, symmetric=symmetric):
                    before = dict(warp_linear.STATS)
                    factors = factor(A, method)
                    for _ in range(3):
                        b = rng.normal(size=(A.nrow, 3))
                        expected = np.linalg.solve(K, b.reshape(-1)).reshape(-1, 3)
                        x = factors.back_solve(wp.array(b, dtype=wp.vec3d, device=DEVICE))
                        self.assertEqual(str(x.device), str(wp.get_device(DEVICE)))
                        np.testing.assert_allclose(x.numpy(), expected, rtol=0, atol=1e-9 * abs(expected).max())
                        self.assertGreaterEqual(factors.iterations, 1)
                    self.assertEqual(warp_linear.STATS["factorizations"] - before["factorizations"], 1)
                    self.assertEqual(warp_linear.STATS["back_solves"] - before["back_solves"], 3)

    def test_one_factorization_serves_several_right_hand_sides(self):
        """The host factors and one iterative method, on a symmetric matrix."""
        self.serves_several([(True, ("direct", "sparse", "cg"))])

    @full_tier("every method on a symmetric and a non-symmetric matrix; about 6 s on CPU, most of it kernel loading")
    def test_one_factorization_serves_several_right_hand_sides_with_every_method(self):
        self.serves_several([(True, ("bicgstab", "gmres")), (False, ("direct", "sparse", "bicgstab", "gmres"))])

    def test_the_factors_are_of_the_matrix_as_it_was(self):
        """The system refills its matrix in place at the next tangent; the
        factors, and the copy an iterative method keeps, must not follow."""
        A, K = block_matrix()
        b = np.random.default_rng(4).normal(size=(A.nrow, 3))
        expected = np.linalg.solve(K, b.reshape(-1)).reshape(-1, 3)
        for method in ("sparse", "cg"):
            with self.subTest(method=method):
                A, _ = block_matrix()
                factors = factor(A, method)
                A.values.assign(2.0 * A.values.numpy())
                x = factors.back_solve(wp.array(b, dtype=wp.vec3d, device=DEVICE))
                np.testing.assert_allclose(x.numpy(), expected, rtol=0, atol=1e-9 * abs(expected).max())

    def test_without_scipy_the_dense_solve_stands_in(self):
        A, K = block_matrix()
        b = np.random.default_rng(5).normal(size=(A.nrow, 3))
        expected = np.linalg.solve(K, b.reshape(-1)).reshape(-1, 3)
        limit, warp_linear.DENSE_LIMIT = warp_linear.DENSE_LIMIT, 1000
        try:
            factors = factor(A, "direct")
        finally:
            warp_linear.DENSE_LIMIT = limit
        self.assertIsNone(factors.lu)
        x = factors.back_solve(wp.array(b, dtype=wp.vec3d, device=DEVICE))
        np.testing.assert_allclose(x.numpy(), expected, rtol=0, atol=1e-10 * abs(expected).max())

    def test_a_singular_matrix_is_a_failed_step(self):
        A, _ = block_matrix(singular=True)
        with self.assertRaises(SolveError):
            factor(A, "sparse")

    def many_right_hand_sides(self, cases, count=7):
        """`back_solve_many`: one row per right-hand side, against a dense
        host solve of each, to 1e-9 of the largest entry (the tolerance of
        `back_solve` above; the Krylov methods stop at 1e-13 of |b|)."""
        rng = np.random.default_rng(6)
        for symmetric, methods in cases:
            A, K = block_matrix(symmetric=symmetric)
            B = rng.normal(size=(count, A.nrow, 3))
            expected = np.linalg.solve(K, B.reshape(count, -1).T).T.reshape(B.shape)
            for method in methods:
                with self.subTest(method=method, symmetric=symmetric):
                    before = dict(warp_linear.STATS)
                    factors = factor(A, method)
                    X = factors.back_solve_many(wp.array(B, dtype=wp.vec3d, device=DEVICE))
                    self.assertEqual(X.shape, (count, A.nrow))
                    self.assertEqual(str(X.device), str(wp.get_device(DEVICE)))
                    np.testing.assert_allclose(X.numpy(), expected, rtol=0, atol=1e-9 * abs(expected).max())
                    self.assertEqual(warp_linear.STATS["factorizations"] - before["factorizations"], 1)
                    self.assertEqual(warp_linear.STATS["back_solves"] - before["back_solves"], count)
                    # The same factors still take one vector.
                    x = factors.back_solve(wp.array(B[2], dtype=wp.vec3d, device=DEVICE))
                    np.testing.assert_allclose(x.numpy(), expected[2], rtol=0, atol=1e-9 * abs(expected).max())

    def test_many_right_hand_sides_in_one_call(self):
        """The host LU with a matrix right-hand side, and an iterative
        method, which solves the rows one after the other."""
        self.many_right_hand_sides([(True, ("direct", "sparse", "cg"))])

    @full_tier("every method on a symmetric and a non-symmetric matrix, and the dense solve; about 5 s on CPU")
    def test_many_right_hand_sides_with_every_method(self):
        self.many_right_hand_sides([(True, ("bicgstab", "gmres")), (False, ("direct", "sparse", "bicgstab", "gmres"))])
        limit, warp_linear.DENSE_LIMIT = warp_linear.DENSE_LIMIT, 1000
        try:  # without SciPy: the dense solve takes the matrix right-hand side
            self.many_right_hand_sides([(False, ("direct",))])
        finally:
            warp_linear.DENSE_LIMIT = limit

    def test_many_right_hand_sides_need_one_row_each(self):
        A, _ = block_matrix()
        with self.assertRaises(ValueError):
            factor(A, "sparse").back_solve_many(wp.zeros(A.nrow, dtype=wp.vec3d, device=DEVICE))

    def test_unknown_method_is_refused(self):
        A, _ = block_matrix()
        with self.assertRaises(ValueError):
            factor(A, "pardiso")


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
