# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The symmetric diagonal scaling of every matrix cuDSS factors
(cudss.scale_held, solvers/linear/cudss.py and cudss_reuse.py). Needs
nvmath-python, CuPy and a CUDA device; skipped otherwise.

The solver factors S M S, with s the product of four sweeps of a symmetric
equilibration (each scales row and column i by 1 / sqrt of the row's
largest entry), and returns x = s y for (S M S) y = s b. With cuDSS's
matching off, a pivot below an absolute threshold is perturbed, so without
the scaling a regular matrix whose rows are small is solved wrong; with it,
the rows' largest entries and the diagonal are brought near 1. Each case
runs with this package's matching (off, cudss.MATCHING), where it fails
without the scaling; the first also with cuDSS's own (AUTO):

    scale       the thin shell's tangent times 1e-14, 1e-24 and 1e12: no
                perturbed pivot, no failure or refinement, the host solution
    one unknown an unknown coupled to others scaled by 1e-12, 1e-20 and
                1e12, and every unknown scaled at random between 1e-10 and
                1e10; with one sweep of the scaling, 1e-20, 1e12 and the
                random scaling fail with the matching off
    zero row    a node held by nothing with a load on it still raises
    reuse       the factors of one matrix precondition another of another
                scale ("cudss-reuse")
    many        back_solve_many gives the column-wise back-solves
    lazy        a kept analysis ("cudss-lazy", zero blocks outside its
                pattern) gives a new solver's solution
"""

import unittest

import numpy as np
import test_cudss_failure as failure
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)
from test_cudss_failure import forget_solvers, needs_cudss
from test_cudss_guard import DIRECT, block_rows, matching, scaled, shell_matrix, stats, with_values

from febio_warp.assembly.system import SolveError
from febio_warp.solvers.linear.warp_linear import factor, solve

#: The matchings each case runs with: this package's (cudss.MATCHING, off).
#: The tangent at several scales also runs with cuDSS's own (AUTO).
MATCHINGS = ("NONE",)
#: An unknown of the thin shell's tangent coupled to others.
COUPLED = 318


def times(A, c):
    return with_values(A, A.values.numpy() * c)


@needs_cudss
class Scaling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.A, cls.system = shell_matrix()

    def setUp(self):
        forget_solvers()

    def tearDown(self):
        forget_solvers()

    def rhs(self, seed=5, k=None):
        shape = (self.system.n, 3) if k is None else (k, self.system.n, 3)
        return wp.array(np.random.default_rng(seed).standard_normal(shape), dtype=wp.vec3d, device=DEVICE)

    def clean(self, what):
        """No perturbed pivot, failure or refinement since forget_solvers."""
        s = stats()
        self.assertEqual(s["perturbed_factorizations"], 0, what)
        self.assertEqual(s["check_failures"], 0, what)
        self.assertEqual(s["refined_solves"], 0, what)
        self.assertGreater(s["scalings"], 0, what)

    def agrees(self, A, b, what, d=None, tolerance=1e-8, matchings=MATCHINGS):
        """Each cuDSS method against the host solve (SciPy's SuperLU), under
        each of `matchings`. For A = D M D, with M the thin shell's tangent, the
        unknowns compared are D y, which is M^-1 D^-1 b: the host solves M
        itself (SuperLU on D M D with d from 1e-10 to 1e10 was 6e-5 off)."""
        if d is None:
            d3 = np.ones((A.nrow, 3))
            host = factor(A, "direct").back_solve(b).numpy()
        else:
            d3 = d.reshape(-1, 3)
            unscaled = wp.array(b.numpy() / d3, dtype=wp.vec3d, device=DEVICE)
            host = factor(self.A, "direct").back_solve(unscaled).numpy()
        for name in matchings:
            for method in DIRECT:
                with self.subTest(what=what, matching=name, method=method):
                    forget_solvers()
                    with matching(name):
                        x = factor(A, method).back_solve(b).numpy()
                    np.testing.assert_allclose(d3 * x, host, rtol=0.0, atol=tolerance * np.abs(host).max())
                    self.clean(f"{what}, {name}, {method}")

    def test_a_tangent_times_1e_minus_14_1e_minus_24_and_1e12(self):
        # Without the scaling, with the matching off: 573 of 630 pivots
        # perturbed at 1e-14, every one at 1e-24 (measured). Also with cuDSS's
        # own matching (AUTO), which scales the matrix again after this
        # scaling: the one case kept for that path.
        for c in (1e-14, 1e-24, 1e12):
            self.agrees(times(self.A, c), self.rhs(), f"times {c:g}", matchings=("NONE", "AUTO"))

    def test_a_coupled_unknown_scaled_by_1e_minus_12_1e_minus_20_and_1e12(self):
        # Unknown 318 is coupled to its neighbours (a free node's unknown, not
        # a constrained one with a diagonal of 1 alone in its row). One sweep
        # of the scaling leaves its scaled diagonal near d: with the matching
        # off that failed at 1e-14 and below and at 1e12 and above (measured);
        # the four sweeps of cudss.SCALE_SWEEPS bring it near 1.
        rows, cols, nnz = block_rows(self.A)
        self.assertGreater(int(np.sum((rows == COUPLED // 3) & (cols != COUPLED // 3))), 0)
        for value in (1e-12, 1e-20, 1e12):
            d = np.ones(3 * self.A.nrow)
            d[COUPLED] = value
            self.agrees(scaled(self.A, d), self.rhs(), f"unknown {COUPLED} by {value:g}", d)

    def test_every_unknown_scaled_at_random_from_1e_minus_10_to_1e10(self):
        d = 10.0 ** np.random.default_rng(1).uniform(-10.0, 10.0, 3 * self.A.nrow)
        self.agrees(scaled(self.A, d), self.rhs(), "random scaling", d)

    def test_a_zero_row_with_a_load_still_raises(self):
        rows, cols, nnz = block_rows(self.A)
        v = self.A.values.numpy().copy()
        node = self.A.nrow // 2
        v[:nnz][(rows == node) | (cols == node)] = 0.0
        S = with_values(self.A, v)
        b = np.random.default_rng(6).standard_normal((self.system.n, 3))
        b[node] = 1.0
        b = wp.array(b, dtype=wp.vec3d, device=DEVICE)
        for name in MATCHINGS:
            for method in DIRECT:
                with self.subTest(matching=name, method=method):
                    forget_solvers()
                    with matching(name), self.assertRaises(SolveError):
                        factor(S, method).back_solve(b)
                    self.assertEqual(failure.kept(self.A.nrow), [])

    def test_the_factors_of_one_scale_precondition_another(self):
        from febio_warp.solvers.linear import cudss_reuse

        A1 = times(self.A, 1e-10)
        rng = np.random.default_rng(7)
        v = self.A.values.numpy()
        A2 = with_values(self.A, v * 3e-10 * (1.0 + 1e-4 * rng.standard_normal(v.shape)))
        b = self.rhs()
        host = factor(A2, "direct").back_solve(b).numpy()
        rows, cols, nnz = block_rows(A2)
        M2 = np.zeros((3 * A2.nrow, 3 * A2.ncol))
        for (i, j), block in zip(zip(rows, cols, strict=True), A2.values.numpy()[:nnz], strict=True):
            M2[3 * i : 3 * i + 3, 3 * j : 3 * j + 3] += block
        for name in MATCHINGS:
            with self.subTest(matching=name):
                forget_solvers()
                with matching(name):
                    solve(A1, b, "cudss-reuse")
                    x, _ = solve(A2, b, "cudss-reuse")
                self.assertGreater(cudss_reuse.STATS["reused"], 0)
                self.assertEqual(cudss_reuse.STATS["krylov_refused"], 0)
                # The Krylov solve is held to its normwise backward error
                # against the unscaled A2 (KRYLOV_NORMWISE_TOL); measured here on
                # the host. The forward error is that times the condition of
                # this tangent: up to 1e-7 against SciPy's solve, run to run.
                y = x.numpy().ravel()
                r = M2 @ y - b.numpy().ravel()
                normwise = np.abs(r).max() / (abs(M2).sum(axis=1).max() * np.abs(y).max() + np.abs(b.numpy()).max())
                self.assertLess(normwise, 1e-10, name)
                np.testing.assert_allclose(x.numpy(), host, rtol=0.0, atol=1e-5 * np.abs(host).max())
                self.clean(name)

    def test_back_solve_many_gives_the_column_wise_back_solves(self):
        A = times(self.A, 1e-14)
        B = self.rhs(seed=8, k=4)
        for name in MATCHINGS:
            for method in DIRECT:
                with self.subTest(matching=name, method=method):
                    forget_solvers()
                    with matching(name):
                        held = factor(A, method)
                        X = held.back_solve_many(B).numpy()
                        for j in range(4):
                            column = wp.array(B.numpy()[j], dtype=wp.vec3d, device=DEVICE)
                            x = held.back_solve(column).numpy()
                            np.testing.assert_allclose(X[j], x, rtol=0.0, atol=1e-12 * np.abs(x).max())
                    self.clean(f"{name}, {method}")

    def test_a_kept_lazy_analysis_gives_a_new_solvers_solution(self):
        import warp.sparse as wps

        from febio_warp.solvers.linear import cudss_reuse

        A = times(self.A, 1e-14)
        # The same matrix with explicit zero blocks outside its pattern: a
        # lazy solver keeps its analysis and factors it on the old pattern.
        rows, cols, nnz = block_rows(A)
        present = set(zip(rows.tolist(), cols.tolist(), strict=True))
        extra = [(i, j) for i in range(0, A.nrow, 5) for j in (A.nrow - 1 - i,) if (i, j) not in present][:6]
        self.assertGreater(len(extra), 0)
        r = np.concatenate([rows, [i for i, _ in extra]]).astype(np.int32)
        c = np.concatenate([cols, [j for _, j in extra]]).astype(np.int32)
        v = np.concatenate([A.values.numpy()[:nnz], np.zeros((len(extra), 3, 3))])
        padded = wps.bsr_from_triplets(
            A.nrow,
            A.ncol,
            wp.array(r, dtype=wp.int32, device=DEVICE),
            wp.array(c, dtype=wp.int32, device=DEVICE),
            wp.array(v, dtype=wp.mat33d, device=DEVICE),
            prune_numerical_zeros=False,
        )
        b = self.rhs(seed=9)
        for name in MATCHINGS:
            with self.subTest(matching=name):
                forget_solvers()
                with matching(name):
                    solve(A, b, "cudss-lazy")
                    kept, _ = solve(padded, b, "cudss-lazy")
                    self.assertEqual(cudss_reuse.STATS["lazy_kept"], 1)
                    forget_solvers()
                    fresh, _ = solve(padded, b, "cudss-lazy")
                    self.assertEqual(cudss_reuse.STATS["lazy_kept"], 0)
                # Two analyses order the unknowns differently: measured 2e-10 to 4e-10 apart.
                np.testing.assert_allclose(
                    kept.numpy(), fresh.numpy(), rtol=0.0, atol=1e-8 * np.abs(fresh.numpy()).max()
                )


if __name__ == "__main__":
    unittest.main()
