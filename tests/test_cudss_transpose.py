# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""cuDSS's transpose solve on the factors of A (solvers/linear/cudss.py,
`transposed`), and the adjoint that uses it (sensitivity/adjoint.py,
TRANSPOSE_SOLVE). Needs nvmath-python, CuPy and a CUDA device for all but
`Refusals`; skipped otherwise.

The matrix is the exact tangent of `se_patch_to_target` (sliding-elastic
contact against a fixed target) at a deformed state, which is not
symmetric: the solutions of A^T x = b and A x = b differ by about 1 % of
the largest entry, a million times the tolerance.

    against the transposed matrix   A^T x = b on the factors of A, with each
                cuDSS method, as the host LU of the transposed matrix gives
                it and as cuDSS's factors of the transposed matrix (the path
                the adjoint took before) give it; the settings read back as
                pinned after it (SOLVE_MODE NORMAL again), and the next
                normal solve is of A
    scaling     the same on D A D with D = 10^u per unknown, u in [-4, 4],
                where the FP64 scaling (`scale_held`) does the work
    fp32        FP32 factors (a float32 copy of the scaled matrix), with
                one step of refinement and without
    columns     several right-hand sides in one call of cuDSS's solve phase
                (_cudss_backend.solve_columns), as column-by-column solves
    adjoint     the gradients at the end of se_patch_to_target, and of the
                reverse sweep over six steps of sh_lee_sacks_pressure (a
                shell under pressure, dynamic), with the transpose solve
                and with the transposed matrix
    refusals    the COLAMD reorderings, with which cuDSS has no transpose
                solve, and the methods without it (CPU too)

Tolerances: FP64 against the host solve to 1e-8 of the largest entry
(test_cudss_guard.TOLERANCE). FP32 against the host solve to FP32_TRANSPOSE
of the largest entry, and within FP32_RATIO of the error of the normal
solve on the same factors. Measured on this tangent (December 20, 2026,
cuDSS 1.0.0.35, nvmath-python 1.1.0, Quadro RTX 8000, three right-hand
sides, each cuDSS method): FP64 normal and transpose 4e-15 to 3e-14; FP32
without refinement 2.0e-6 to 1.1e-5 normal and 2.5e-6 to 7.7e-6 transpose;
with one step 2.1e-10 to 3.0e-9 normal and 1.7e-10 to 2.4e-9 transpose.
On this tangent one step of refinement leaves more than the 1e-9 of
test_cudss_precision's solid, for the normal solve as for the transpose.
"""

import json
import pathlib
import unittest

import numpy as np
import warp as wp
import warp.sparse as wps
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)
from test_cudss_failure import forget_solvers, needs_cudss
from test_cudss_guard import DIRECT, TOLERANCE, scaled

from febio_warp.analysis.steps import build_system
from febio_warp.io import read_feb
from febio_warp.solvers.linear.warp_linear import (
    cudss_factors,
    factor,
    solve,
    sparse_host_solve,
    transpose_solvable,
)

wp.config.quiet = True

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
#: FP32 factors: the transpose solve against the host solve, relative to the
#: largest entry, by the steps of refinement; and its error at most this
#: many times that of the normal solve on the same factors.
FP32_TRANSPOSE = {0: 1e-4, 1: 1e-8}
FP32_RATIO = 4.0


def contact_system(device=DEVICE):
    ref = json.loads((CASES / "febio" / "se_patch_to_target.json").read_text())
    return build_system(read_feb(CASES / ref["input"]), device=device)


def nonsymmetric_tangent(device=DEVICE):
    """The exact constrained tangent of se_patch_to_target at a deformed
    state at time 1 (a copy), and its System."""
    system = contact_system(device)
    state = system.state()
    state.time = 1.0
    rng = np.random.default_rng(3)
    state.u.assign(0.01 * rng.standard_normal((system.n, 3)) * system.fields.free)
    system.update(state)
    system.tangent(state, exact=True)
    return wps.bsr_copy(system.constrained_matrix()), system


def flat(x):
    return x.numpy().reshape(-1)


def host(A):
    """A as a SciPy CSR matrix."""
    import scipy.sparse as sp

    nnz = A.nnz_sync()
    return sp.bsr_matrix(
        (A.values.numpy()[:nnz], A.columns.numpy()[:nnz], A.offsets.numpy()[: A.nrow + 1]),
        shape=(3 * A.nrow, 3 * A.ncol),
    ).tocsr()


@needs_cudss
class TransposeSolve(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.A, cls.system = nonsymmetric_tangent()
        cls.AT = wps.bsr_transposed(cls.A)
        rng = np.random.default_rng(11)
        cls.b = wp.array(rng.standard_normal((cls.system.n, 3)), dtype=wp.vec3d, device=DEVICE)
        cls.want = sparse_host_solve(cls.AT, cls.b, "direct")
        # Not symmetric, or the test would not tell A from A^T.
        normal = sparse_host_solve(cls.A, cls.b, "direct")
        assert np.abs(normal - cls.want).max() > 1e-4 * np.abs(cls.want).max()

    def setUp(self):
        forget_solvers()

    def tearDown(self):
        forget_solvers()

    def test_against_the_transposed_matrix(self):
        from febio_warp.solvers.linear import cudss

        scale = np.abs(self.want).max()
        normal = sparse_host_solve(self.A, self.b, "direct")
        for method in DIRECT:
            with self.subTest(method=method):
                forget_solvers()
                held = factor(self.A, method)
                self.assertTrue(held.has_transpose)
                x = flat(held.back_solve_transpose(self.b))
                np.testing.assert_allclose(x, self.want, rtol=0, atol=TOLERANCE * scale)
                self.assertEqual(cudss.STATS["transpose_solves"], 1)
                # The settings are as pinned again, and a normal solve on the
                # same factors is of A.
                cudss.assert_pinned(held.solver.solver)
                np.testing.assert_allclose(
                    flat(held.back_solve(self.b)), normal, rtol=0, atol=TOLERANCE * np.abs(normal).max()
                )
                # The path the adjoint took before: cuDSS's factors of A^T.
                forget_solvers()
                before = flat(solve(self.AT, self.b, method)[0])
                np.testing.assert_allclose(x, before, rtol=0, atol=TOLERANCE * scale)
                self.assertEqual(cudss.STATS["transpose_solves"], 0)

    def test_on_a_badly_scaled_matrix(self):
        """D A D, D = 10^u per unknown, u uniform in [-4, 4]: solved through the
        FP64 scaling, whose transpose is the same scaling."""
        d = 10.0 ** np.random.default_rng(5).uniform(-4.0, 4.0, 3 * self.system.n)
        DAD = scaled(self.A, d)
        want = sparse_host_solve(wps.bsr_transposed(DAD), self.b, "direct")
        for method in DIRECT:
            with self.subTest(method=method):
                forget_solvers()
                x = flat(factor(DAD, method).back_solve_transpose(self.b))
                # Row-wise backward error against D A^T D, as the guard measures it.
                M = host(DAD).T.tocsr()
                b = flat(self.b)
                r = np.abs(M @ x - b) / (abs(M) @ np.abs(x) + np.abs(b))
                self.assertLess(r.max(), 1e-12)
                np.testing.assert_allclose(x, want, rtol=1e-6, atol=0)

    def test_fp32_factors(self):
        """With FP32 factors (a float32 copy of the scaled matrix factored)
        the transpose solve is as accurate as the normal solve on the same
        factors, with one step of refinement and without."""
        scale = np.abs(self.want).max()
        normal = sparse_host_solve(self.A, self.b, "direct")
        for method in DIRECT:
            for refine in (0, 1):
                with self.subTest(method=method, refine=refine):
                    forget_solvers()
                    with cudss_factors("float32", refine):
                        held = factor(self.A, method)
                        x = flat(held.back_solve_transpose(self.b))
                        y = flat(held.back_solve(self.b))
                    error = np.abs(x - self.want).max() / scale
                    error_normal = np.abs(y - normal).max() / np.abs(normal).max()
                    self.assertLess(error, FP32_TRANSPOSE[refine])
                    self.assertLess(error, FP32_RATIO * error_normal)

    def test_several_columns(self):
        """k right-hand sides in one call of cuDSS's solve phase with the
        transpose, as k host solves of A^T."""
        rng = np.random.default_rng(2)
        for k in (1, 8):
            B = rng.standard_normal((k, self.system.n, 3))
            want = np.stack(
                [
                    sparse_host_solve(self.AT, wp.array(B[j], dtype=wp.vec3d, device=DEVICE), "direct")
                    for j in range(k)
                ]
            )
            for refine in (0, 1):
                for factor_dtype in ("float64", "float32"):
                    if factor_dtype == "float64" and refine:
                        continue
                    with self.subTest(k=k, factor_dtype=factor_dtype, refine=refine):
                        forget_solvers()
                        from febio_warp.solvers.linear import cudss

                        with cudss_factors(factor_dtype, refine):
                            solver = cudss.solver_for(self.A)
                            solver.factor(self.A)
                            X = solver.back_solve_many(wp.array(B, dtype=wp.vec3d, device=DEVICE), transpose=True)
                        tol = TOLERANCE if factor_dtype == "float64" else FP32_TRANSPOSE[refine]
                        np.testing.assert_allclose(
                            X.numpy().reshape(k, -1), want, rtol=0, atol=tol * np.abs(want).max()
                        )
                        cudss.assert_pinned(solver.solver)


@needs_cudss
class AdjointWithTheTransposeSolve(unittest.TestCase):
    def tearDown(self):
        forget_solvers()

    def test_gradients_at_the_end_of_a_contact_run(self):
        """parameter_gradient at the last state of se_patch_to_target, whose
        tangent is not symmetric: the gradients of the transposed matrix's
        path to round-off."""
        from febio_warp.analysis.steps import run
        from febio_warp.sensitivity import adjoint
        from febio_warp.solvers.linear import cudss

        system = contact_system()
        _, states = run(system, linear_solver="cudss", keep_states=True)
        u = states[-1].u.numpy()
        dJ = np.zeros_like(u)
        dJ[np.unravel_index(np.argmax(abs(u) * system.fields.free), u.shape)] = 1.0
        got = {}
        for transpose in (True, False):
            forget_solvers()
            kept, adjoint.TRANSPOSE_SOLVE = adjoint.TRANSPOSE_SOLVE, transpose
            try:
                got[transpose], _ = adjoint.parameter_gradient(system, states[-1], dJ, "cudss")
            finally:
                adjoint.TRANSPOSE_SOLVE = kept
            self.assertEqual(cudss.STATS["transpose_solves"], int(transpose))
        for name, value in got[False].items():
            self.assertGreater(np.abs(value).max(), 0.0, name)
            np.testing.assert_allclose(got[True][name], value, rtol=1e-9, atol=1e-12 * np.abs(value).max(), err_msg=name)

    def test_gradients_over_six_steps(self):
        """The reverse sweep of the shell under pressure, a dynamic run, gives
        the gradients of the transposed matrix's path to round-off, with
        every adjoint solve of the sweep on the factors of K."""
        from test_sensitivity_over_steps import largest_displacement, system_of

        from febio_warp.analysis.steps import run
        from febio_warp.sensitivity import adjoint
        from febio_warp.sensitivity.over_steps import run_gradient
        from febio_warp.solvers.linear import cudss

        system = system_of("sh_lee_sacks_pressure", 6)
        _, states = run(system, linear_solver="cudss", keep_states=True)
        output = largest_displacement(system, states[-1].u.numpy())
        _, dJ = output(states[-1].u.numpy())
        seeds = {-1: dJ}
        got = {}
        for transpose in (True, False):
            forget_solvers()
            kept, adjoint.TRANSPOSE_SOLVE = adjoint.TRANSPOSE_SOLVE, transpose
            try:
                got[transpose] = run_gradient(system, states, seeds, linear_solver="cudss")
            finally:
                adjoint.TRANSPOSE_SOLVE = kept
            if transpose:
                self.assertGreaterEqual(cudss.STATS["transpose_solves"], len(states) - 1)
            else:
                self.assertEqual(cudss.STATS["transpose_solves"], 0)
        self.assertEqual(set(got[True]), set(got[False]))
        for name, value in got[False].items():
            np.testing.assert_allclose(
                got[True][name], value, rtol=1e-9, atol=1e-12 * np.abs(value).max(), err_msg=name
            )


class Refusals(unittest.TestCase):
    def test_methods_without_a_transpose_solve(self):
        for method in ("direct", "sparse", "cg", "bicgstab", "gmres"):
            self.assertFalse(transpose_solvable(method, DEVICE), method)
        self.assertFalse(transpose_solvable("auto", "cpu"))
        A, system = nonsymmetric_tangent()
        held = factor(A, "direct")
        self.assertFalse(held.has_transpose)
        with self.assertRaises(NotImplementedError):
            held.back_solve_transpose(wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE))

    @needs_cudss
    def test_colamd(self):
        from febio_warp.solvers.linear import cudss, cudss_reuse

        A, _ = nonsymmetric_tangent()
        for reordering in cudss.NO_TRANSPOSE_REORDERINGS:
            with self.subTest(reordering=reordering):
                forget_solvers()
                kept, cudss_reuse.REORDERING = cudss_reuse.REORDERING, reordering
                try:
                    self.assertFalse(transpose_solvable("cudss-padded", DEVICE))
                    self.assertTrue(transpose_solvable("cudss", DEVICE))
                    held = factor(A, "cudss-padded")
                    self.assertFalse(held.has_transpose)
                    with self.assertRaises(ValueError):
                        with cudss.transposed(held.solver):
                            pass
                finally:
                    cudss_reuse.REORDERING = kept
                    forget_solvers()


if __name__ == "__main__":
    unittest.main()
