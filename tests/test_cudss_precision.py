# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FP32 factors, the refinement and the symmetric type of the cuDSS solvers
(solvers/linear/cudss.py: FACTOR_DTYPE, REFINE, `symmetric`). Needs
nvmath-python, CuPy and a CUDA device; skipped otherwise, but for the
refusals, which run anywhere.

    agreement   an FP32 solve of a solid's tangent passes its own guard
                (row-wise backward error, measured here in FP64 on the
                host, at most cudss.FP32_ROWWISE_TOL) and agrees with the
                FP64 solve to within what that guard allows, for every
                cuDSS method, with and without the refinement
    refinement  on a badly scaled matrix (D K D, D from 1e-4 to 1e4) one
                step of refinement in FP64 lowers both the backward and the
                forward error of an FP32 solve
    contraction on a thin shell's ill-conditioned tangent an FP32 solve
                with one refinement passes the backward error test and is
                more than 5 % from the FP64 one; the contraction of its
                refinement (cudss.CONTRACTION_TOL) says so: a warning and a
                count for one right-hand side, a refusal for several. On
                the solid it says nothing
    choices     `run(factor_dtype=..., refine=...)`, a run file and the
                command line reach the solvers the run makes: their
                precision and refinement, the pivot epsilon cuDSS reads
                back, the line of the log, and the module's settings after
                the run; FP64 without refinement, the default, has no line
                of its own, only the run's line on its linear solve
    symmetric   the symmetric type (LDL^T) solves a symmetric tangent as
                the general one does, and refuses a matrix that is not
                symmetric
    refusals    a factor_dtype or refine that is not one of the values, and
                FP32 factors with a solver that is not cuDSS's

Tolerances: the FP64 solve against the host solve to 1e-8 of the largest
entry (test_cudss_guard.TOLERANCE); the FP32 solve against the FP64 one to
1e-5 of the largest entry without refinement and 1e-9 with one step,
measured 2.7e-7 and 6.8e-14 on this tangent with each method (December 19,
2026, cuDSS 1.0.0, Quadro RTX 8000).
"""

import contextlib
import io
import pathlib
import tempfile
import unittest

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)
from test_cudss_failure import forget_solvers, needs_cudss
from test_cudss_guard import DIRECT, INPUTS, scaled

from febio_warp.analysis.steps import build_system, run
from febio_warp.assembly.system import SolveError
from febio_warp.io import read_feb
from febio_warp.solvers.linear.warp_linear import cudss_factors, factor, solve, sparse_host_solve

wp.config.quiet = True

#: A solid with a traction: a tangent of moderate condition, so that FP32
#: factors give a forward error well below 1.
SOLID = INPUTS / "bk_traction_hex8.feb"
#: The FP32 solution against the FP64 one, relative to the largest entry,
#: by the steps of refinement.
FP32_AGREEMENT = {0: 1e-5, 1: 1e-9}
METHODS = DIRECT + ("cudss-reuse",)


#: A thin shell (thickness 0.1, cantilever): a tangent of condition about
#: 1e8, on which FP32 factors are far from the matrix.
SHELL = INPUTS / "sh_cf_cantilever_quad4_t01_h05.feb"
#: The forward error of the FP32 solve of SHELL with one refinement, above
#: which the test of its signal holds (measured 0.20 with a random
#: right-hand side, December 2026, cuDSS 1.0.0, Quadro RTX 8000).
SHELL_FORWARD = 0.05


def solid_matrix(path=SOLID):
    """The constrained tangent of `path` (SOLID) at its first state, and its System."""
    import warp.sparse as wps

    system = build_system(read_feb(path), device=DEVICE)
    state = system.state()
    system.update(state)
    system.tangent(state)
    return wps.bsr_copy(system.constrained_matrix()), system


def host_csr(A):
    """A as a SciPy CSR matrix (FP64)."""
    import scipy.sparse as sp

    return sp.bsr_matrix(
        (A.values.numpy()[: A.nnz_sync()], A.columns.numpy()[: A.nnz_sync()], A.offsets.numpy()[: A.nrow + 1]),
        shape=(3 * A.nrow, 3 * A.ncol),
    ).tocsr()


def rowwise(M, x, b):
    """The largest row-wise backward error of x for M x = b, in FP64 on the host (0/0 as 0)."""
    r = np.abs(M @ x - b)
    s = abs(M) @ np.abs(x) + np.abs(b)
    ratio = np.divide(r, s, out=np.zeros_like(r), where=s > 0)
    return float(ratio.max())


def flat(x):
    return x.numpy().reshape(-1)


@needs_cudss
class Fp32Agreement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.A, cls.system = solid_matrix()
        cls.M = host_csr(cls.A)
        rng = np.random.default_rng(7)
        cls.b = wp.array(rng.standard_normal((cls.system.n, 3)), dtype=wp.vec3d, device=DEVICE)
        cls.host = sparse_host_solve(cls.A, cls.b, "direct").reshape(-1)

    def setUp(self):
        forget_solvers()

    def tearDown(self):
        forget_solvers()

    def test_fp32_agrees_with_fp64_within_its_guard(self):
        from febio_warp.solvers.linear import cudss

        scale = np.abs(self.host).max()
        for method in METHODS:
            x64 = flat(solve(self.A, self.b, method)[0])
            np.testing.assert_allclose(x64, self.host, rtol=0, atol=1e-8 * scale, err_msg=method)
            for refine in (0, 1):
                with self.subTest(method=method, refine=refine):
                    forget_solvers()
                    with cudss_factors("float32", refine):
                        x32 = flat(solve(self.A, self.b, method)[0])
                    tol = cudss.FP32_ROWWISE_TOL if refine else cudss.FP32_ROWWISE_TOL_UNREFINED
                    self.assertLessEqual(rowwise(self.M, x32, flat(self.b)), tol)
                    self.assertEqual(cudss.STATS["refined_solves"], 0, "FP32 factors are not refined by the test")
                    np.testing.assert_allclose(x32, x64, rtol=0, atol=FP32_AGREEMENT[refine] * scale)

    def test_several_columns_as_one(self):
        """back_solve_many on FP32 factors gives each column's back_solve."""
        B = np.stack([self.b.numpy(), 2.0 * self.b.numpy()])
        for method in DIRECT:
            with self.subTest(method=method), cudss_factors("float32", 1):
                forget_solvers()
                held = factor(self.A, method)
                one = flat(held.back_solve(self.b))
                many = held.back_solve_many(wp.array(B, dtype=wp.vec3d, device=DEVICE)).numpy().reshape(2, -1)
                scale = np.abs(one).max()
                np.testing.assert_allclose(many[0], one, rtol=0, atol=1e-5 * scale)
                np.testing.assert_allclose(many[1], 2.0 * one, rtol=0, atol=1e-5 * scale)


@needs_cudss
class RefinementOnABadlyScaledMatrix(unittest.TestCase):
    """D K D with D = 10^u, u uniform in [-4, 4] per unknown: the scaling
    of cudss.scale_held equilibrates it, and one refinement in FP64 lowers
    the row-wise backward error and the forward error of FP32 factors by an
    order of magnitude or more (measured: about 1e-7 to 1e-10 row-wise,
    1e-5 to 1e-8 forward)."""

    @classmethod
    def setUpClass(cls):
        A, system = solid_matrix()
        rng = np.random.default_rng(3)
        cls.A = scaled(A, 10.0 ** rng.uniform(-4.0, 4.0, 3 * A.nrow))
        cls.M = host_csr(cls.A)
        cls.b = wp.array(rng.standard_normal((system.n, 3)), dtype=wp.vec3d, device=DEVICE)
        cls.host = sparse_host_solve(cls.A, cls.b, "direct").reshape(-1)

    def tearDown(self):
        forget_solvers()

    def test_refine_1_beats_refine_0(self):
        for method in DIRECT:
            errors = {}
            for refine in (0, 1):
                forget_solvers()
                with cudss_factors("float32", refine):
                    x = flat(solve(self.A, self.b, method)[0])
                errors[refine] = (
                    rowwise(self.M, x, flat(self.b)),
                    np.abs(x - self.host).max() / np.abs(self.host).max(),
                )
            with self.subTest(method=method, errors=errors):
                self.assertLess(errors[1][0], errors[0][0] / 10)
                self.assertLess(errors[1][1], errors[0][1] / 10)


@needs_cudss
class Contraction(unittest.TestCase):
    """The contraction of the refinement on FP32 factors (cudss.CONTRACTION_TOL)."""

    def setUp(self):
        forget_solvers()

    def tearDown(self):
        forget_solvers()

    def solve32(self, A, b, method):
        """The FP32 solve with one refinement, the warnings it gave, and the STATS after it."""
        import warnings

        from febio_warp.solvers.linear import cudss

        cudss.reset_stats()
        with cudss_factors("float32", 1), warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            x = flat(solve(A, b, method)[0])
        refinement = [w for w in said if issubclass(w.category, cudss.CudssRefinementWarning)]
        return x, refinement, dict(cudss.STATS)

    def test_the_shell_passes_the_guard_and_is_signalled(self):
        from febio_warp.solvers.linear import cudss

        A, system = solid_matrix(SHELL)
        M = host_csr(A)
        b = wp.array(np.random.default_rng(11).standard_normal((system.n, 3)), dtype=wp.vec3d, device=DEVICE)
        for method in DIRECT:
            with self.subTest(method=method):
                forget_solvers()
                x64 = flat(solve(A, b, method)[0])
                forget_solvers()
                x32, said, stats = self.solve32(A, b, method)
                self.assertLessEqual(rowwise(M, x32, flat(b)), cudss.FP32_ROWWISE_TOL, "the guard passes")
                forward = np.abs(x32 - x64).max() / np.abs(x64).max()
                self.assertGreater(forward, SHELL_FORWARD, "the case the guard does not see")
                self.assertGreater(stats["contraction_max"], cudss.CONTRACTION_TOL)
                self.assertGreaterEqual(stats["slow_refinements"], 1)
                self.assertEqual(len(said), 1, "one warning per run")
                forget_solvers()
                with cudss_factors("float32", 1):
                    held = factor(A, method)
                    with self.assertRaisesRegex(SolveError, "contracted the residual"):
                        held.back_solve_many(wp.array(b.numpy()[None], dtype=wp.vec3d, device=DEVICE))

    def test_fp64_refinement_says_nothing(self):
        """FP64 factors refined once start at round-off, where a ratio of
        residuals means nothing: no contraction is measured, nothing is said,
        and several right-hand sides are solved."""
        import warnings

        from febio_warp.solvers.linear import cudss

        A, system = solid_matrix(SHELL)
        b = wp.array(np.random.default_rng(11).standard_normal((system.n, 3)), dtype=wp.vec3d, device=DEVICE)
        for method in DIRECT:
            with self.subTest(method=method):
                forget_solvers()
                cudss.reset_stats()
                with cudss_factors("float64", 1), warnings.catch_warnings(record=True) as said:
                    warnings.simplefilter("always")
                    held = factor(A, method)
                    one = flat(held.back_solve(b))
                    many = held.back_solve_many(wp.array(np.stack([b.numpy()] * 2), dtype=wp.vec3d, device=DEVICE))
                said = [w for w in said if issubclass(w.category, cudss.CudssRefinementWarning)]
                self.assertEqual((said, cudss.STATS["slow_refinements"], cudss.STATS["contraction_max"]), ([], 0, 0.0))
                # The shell's condition, about 1e8, times FP64's round-off, with room.
                np.testing.assert_allclose(many.numpy().reshape(2, -1)[1], one, rtol=0, atol=1e-6 * np.abs(one).max())

    def test_a_run_warns_once_and_says_so_in_its_log(self):
        """A run on the shell with FP32 factors refined once: one warning for
        the run, and the log's line on its refinement."""
        import warnings

        from febio_warp.solvers.linear import cudss

        lines = []
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            run(
                build_system(read_feb(SHELL), device=DEVICE),
                log=lines.append,
                linear_solver="cudss",
                factor_dtype="float32",
            )
        said = [w for w in said if issubclass(w.category, cudss.CudssRefinementWarning)]
        self.assertEqual(len(said), 1)
        summary = [line for line in lines if "FP32 refinement: largest contraction" in line]
        self.assertEqual(len(summary), 1, lines)
        self.assertGreaterEqual(cudss.RUN_REFINEMENT["slow_refinements"], 1)
        self.assertIn(f"{cudss.RUN_REFINEMENT['slow_refinements']} solves above", summary[0])

    def test_the_solid_says_nothing(self):
        from febio_warp.solvers.linear import cudss

        A, system = solid_matrix()
        b = wp.array(np.random.default_rng(11).standard_normal((system.n, 3)), dtype=wp.vec3d, device=DEVICE)
        for method in DIRECT:
            with self.subTest(method=method):
                forget_solvers()
                _, said, stats = self.solve32(A, b, method)
                self.assertLess(stats["contraction_max"], cudss.CONTRACTION_TOL)
                self.assertEqual((stats["slow_refinements"], said), (0, []))


def call(argv):
    from febio_warp.__main__ import main

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main(argv)
    return code, out.getvalue()


@needs_cudss
class ChoicesReachTheSolver(unittest.TestCase):
    """The run's choices reach the solvers it makes, and are restored after it."""

    def setUp(self):
        forget_solvers()

    def tearDown(self):
        forget_solvers()

    def made(self):
        """Every solver the two caches keep."""
        from febio_warp.solvers.linear import cudss, cudss_reuse

        return list(cudss._SOLVERS.values()) + list(cudss_reuse._SOLVERS.values())

    @comprehensive_tier(
        "every method and precision through run() (19.5 s warm); test_run_file_and_command_line keeps a run's "
        "choices reaching the solver in the lower tiers"
    )
    def test_run(self):
        from febio_warp.solvers.linear import _cudss_backend, cudss

        cases = (
            ("float32", 0, "FP32 factors, no refinement", 1e-5),
            ("float32", 1, "FP32 factors, 1 refinement in FP64", 1e-5),
            ("float64", 1, "FP64 factors, 1 refinement in FP64", 1e-13),
        )
        for method in METHODS:
            for factor_dtype, refine, label, epsilon in cases:
                with self.subTest(method=method, factor_dtype=factor_dtype, refine=refine):
                    forget_solvers()
                    system = build_system(read_feb(SOLID), device=DEVICE)
                    lines = []
                    run(system, log=lines.append, linear_solver=method, factor_dtype=factor_dtype, refine=refine)
                    self.assertIn(f'linear solver "{method}": {label}', lines)
                    self.assertEqual((cudss.FACTOR_DTYPE, cudss.REFINE), ("float64", 0), "restored after the run")
                    solvers = self.made()
                    self.assertEqual(len(solvers), 1)
                    solver = solvers[0]
                    self.assertEqual((solver.factor_dtype, solver.refine), (factor_dtype, refine))
                    self.assertEqual(solver.factor_matrix.dtype, np.dtype(factor_dtype))
                    config = _cudss_backend.read_config(solver.solver)
                    np.testing.assert_allclose(config["PIVOT_EPSILON"], epsilon, rtol=1e-12)
                    cudss.assert_pinned(solver.solver)
        forget_solvers()
        lines = []
        run(build_system(read_feb(SOLID), device=DEVICE), log=lines.append, linear_solver="cudss")
        # The default has no line of its precision ("linear solver ...: FP..."),
        # only the line every run has on its linear solve (choices.linear_line).
        self.assertEqual(
            [line for line in lines if "factors" in line],
            ['linear solve: linear_solver "cudss", contact_pattern "pairs", FP64 factors, refine 0 (no linear preset)'],
        )
        self.assertEqual(self.made()[0].factor_dtype, "float64")

    def test_run_file_and_command_line(self):
        """A run file's keys, and the command line after them."""
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "p.toml"
            path.write_text(
                f'input = "{SOLID.as_posix()}"\ndevice = "{DEVICE}"\nlinear_solver = "cudss-lazy"\n'
                'factor_dtype = "float32"\nrefine = 1\n'
            )
            code, text = call(["run", str(path), "-o", str(pathlib.Path(tmp) / "p.xplt")])
            self.assertEqual(code, 0, text)
            self.assertIn('linear solver "cudss-lazy": FP32 factors, 1 refinement in FP64', text)
            code, text = call(["run", str(path), "--refine", "0", "-o", str(pathlib.Path(tmp) / "q.xplt")])
            self.assertEqual(code, 0, text)
            self.assertIn('linear solver "cudss-lazy": FP32 factors, no refinement', text)
            code, text = call(
                [
                    "run",
                    str(SOLID),
                    "--device",
                    DEVICE,
                    "--factor-dtype",
                    "float32",
                    "-o",
                    str(pathlib.Path(tmp) / "r.xplt"),
                ]
            )
            self.assertEqual(code, 0, text)
            self.assertIn('linear solver "cudss": FP32 factors, 1 refinement in FP64', text, "float32 alone refines")


@needs_cudss
class Symmetric(unittest.TestCase):
    """The symmetric indefinite type (LDL^T, SYMMETRIC, the LOWER view) of
    both solver classes, in FP64 and FP32."""

    @classmethod
    def setUpClass(cls):
        cls.A, cls.system = solid_matrix()
        rng = np.random.default_rng(11)
        cls.b = wp.array(rng.standard_normal((cls.system.n, 3)), dtype=wp.vec3d, device=DEVICE)
        cls.host = sparse_host_solve(cls.A, cls.b, "direct").reshape(-1)

    def solvers(self, **options):
        from febio_warp.solvers.linear import cudss, cudss_reuse

        yield "CudssSolver", cudss.CudssSolver(self.A, symmetric=True, **options)
        yield (
            "PaddedCudssSolver",
            cudss_reuse.PaddedCudssSolver(self.A.nrow, self.A.values.device, symmetric=True, **options),
        )
        yield (
            "LazyCudssSolver",
            cudss_reuse.LazyCudssSolver(self.A.nrow, self.A.values.device, symmetric=True, **options),
        )

    def test_solves_as_the_general_type(self):
        from febio_warp.solvers.linear import cudss

        scale = np.abs(self.host).max()
        for factor_dtype, atol in (("float64", 1e-8), ("float32", FP32_AGREEMENT[1])):
            for name, solver in self.solvers(factor_dtype=factor_dtype, refine=1):
                with self.subTest(solver=name, factor_dtype=factor_dtype):
                    try:
                        solver.factor(self.A)
                        x = flat(solver.back_solve(self.b))
                        self.assertTrue(solver.solver.pinned["symmetric"])
                        cudss.assert_pinned(solver.solver)
                    finally:
                        solver.close()
                    np.testing.assert_allclose(x, self.host, rtol=0, atol=atol * scale)

    def test_a_matrix_that_is_not_symmetric_is_refused(self):
        from test_cudss_guard import block_rows, with_values

        rows, cols, nnz = block_rows(self.A)
        values = self.A.values.numpy().copy()
        off = np.flatnonzero(rows != cols)
        k = int(off[np.argmax(np.abs(values[off]).max(axis=(1, 2)))])
        values[k] *= 1.01  # the largest off-diagonal block, not its mirror
        B = with_values(self.A, values)
        many = wp.array(np.stack([self.b.numpy()] * 2), dtype=wp.vec3d, device=DEVICE)
        from febio_warp.solvers.linear import cudss, cudss_reuse

        with self.subTest(solver="CudssSolver", when="analysis"):
            with self.assertRaisesRegex(ValueError, "symmetric type was given a matrix"):
                cudss.CudssSolver(B, symmetric=True)
        for kind in (cudss_reuse.PaddedCudssSolver, cudss_reuse.LazyCudssSolver):
            solver = kind(self.A.nrow, self.A.values.device, symmetric=True)
            with self.subTest(solver=kind.__name__, when="analysis"):
                try:
                    with self.assertRaisesRegex(ValueError, "symmetric type was given a matrix"):
                        solver.factor(B)
                finally:
                    solver.close()
        for name, solver in self.solvers():
            with self.subTest(solver=name, when="several right-hand sides"):
                try:
                    solver.factor(self.A)  # symmetric: accepted
                    solver.factor(B)  # checked every cudss.SYMMETRY_EVERY factorizations only
                    with self.assertRaisesRegex(ValueError, "symmetric type was given a matrix"):
                        solver.back_solve_many(many)
                finally:
                    solver.close()

    def test_an_asymmetry_between_checks_fails_the_backward_error_test(self):
        """A matrix made not symmetric at a factorization the symmetry check
        does not run at (one soon after the analysis) is factored from its
        lower triangle without a word; the backward error test, against the
        whole matrix, then fails the solve (CudssNumericalError) rather than
        return the solution of another matrix, with FP64 and FP32 factors."""
        from test_cudss_guard import block_rows, with_values

        from febio_warp.solvers.linear import cudss

        rows, cols, _ = block_rows(self.A)
        values = self.A.values.numpy().copy()
        off = np.flatnonzero(rows != cols)
        values[off[np.argmax(np.abs(values[off]).max(axis=(1, 2)))]] *= 1.5  # not its mirror
        B = with_values(self.A, values)
        for factor_dtype in ("float64", "float32"):
            for name, solver in self.solvers(factor_dtype=factor_dtype):
                with self.subTest(solver=name, factor_dtype=factor_dtype):
                    try:
                        solver.factor(self.A)
                        solver.factor(B)  # not checked: within SYMMETRY_EVERY of the analysis
                        self.assertLess(solver._since_symmetry, cudss.SYMMETRY_EVERY)
                        with self.assertRaisesRegex(cudss.CudssNumericalError, "fails the backward error test"):
                            solver.back_solve(self.b)
                    finally:
                        solver.close()

    def test_a_new_analysis_is_checked(self):
        """The padded and lazy solvers analyse anew when a block outside their
        pattern comes: that analysis is checked, here on a matrix with one new
        lower block and no mirror (on the shell, whose pattern has room for
        one; the solid's is full)."""
        import warp.sparse as wps
        from test_cudss_guard import block_rows

        from febio_warp.solvers.linear import cudss_reuse

        A, _ = solid_matrix(SHELL)
        n = A.nrow
        rows, cols, nnz = block_rows(A)
        values = A.values.numpy()[:nnz]
        have = set(zip(rows.tolist(), cols.tolist()))
        i, j = next((i, j) for i in range(n - 1, 0, -1) for j in range(i) if (i, j) not in have)
        extra = 1e-3 * np.abs(values).max() * np.ones((1, 3, 3))
        device = A.values.device
        B = wps.bsr_from_triplets(
            n,
            n,
            wp.array(np.append(rows, i), dtype=int, device=device),
            wp.array(np.append(cols, j), dtype=int, device=device),
            wp.array(np.concatenate([values, extra]), dtype=wp.mat33d, device=device),
        )
        for kind in (cudss_reuse.PaddedCudssSolver, cudss_reuse.LazyCudssSolver):
            solver = kind(n, device, symmetric=True)
            with self.subTest(solver=kind.__name__):
                try:
                    solver.factor(A)
                    with self.assertRaisesRegex(ValueError, "symmetric type was given a matrix"):
                        solver.factor(B)
                finally:
                    solver.close()

    def test_every_twentieth_factorization_is_checked(self):
        """Between analyses the symmetry is checked at the SYMMETRY_EVERY-th
        factorization after the last check, not before."""
        from test_cudss_guard import block_rows, with_values

        from febio_warp.solvers.linear import cudss

        rows, cols, _ = block_rows(self.A)
        values = self.A.values.numpy().copy()
        off = np.flatnonzero(rows != cols)
        values[off[np.argmax(np.abs(values[off]).max(axis=(1, 2)))]] *= 1.0 + 1e-6
        B = with_values(self.A, values)
        for name, solver in self.solvers():
            with self.subTest(solver=name):
                try:
                    solver.factor(self.A)
                    refused = None
                    for count in range(1, cudss.SYMMETRY_EVERY + 2):
                        try:
                            solver.factor(B)
                        except ValueError:
                            refused = count
                            break
                    self.assertEqual(refused, cudss.SYMMETRY_EVERY)
                finally:
                    solver.close()


class Refusals(unittest.TestCase):
    """Run anywhere: the values, and FP32 factors with a solver that is not cuDSS's."""

    def test_values(self):
        from febio_warp.solvers.linear import cudss

        for factor_dtype, refine in (("float16", 0), ("float32", 2), ("float64", True), ("float64", "auto")):
            with self.subTest(factor_dtype=factor_dtype, refine=refine), self.assertRaises(ValueError):
                cudss.check_factor_options(factor_dtype, refine)

    def test_refinement_follows_the_precision(self):
        """A refinement not given is 1 with FP32 factors and 0 with FP64; one
        given, or neither given, is kept."""
        from febio_warp.solvers.linear import cudss

        cases = {
            ("float32", None): ("float32", 1),
            ("float32", 0): ("float32", 0),
            ("float64", None): ("float64", 0),
            (None, None): (cudss.FACTOR_DTYPE, cudss.REFINE),
            (None, 1): (cudss.FACTOR_DTYPE, 1),
        }
        for given, expected in cases.items():
            with self.subTest(given=given):
                self.assertEqual(cudss.resolve_factor_options(*given), expected)

    def test_not_a_cudss_solver(self):
        system = build_system(read_feb(SOLID), device="cpu")
        with self.assertRaisesRegex(ValueError, "choices of the cuDSS linear solvers"):
            run(system, linear_solver="direct", factor_dtype="float32")
        with self.assertRaisesRegex(ValueError, "choices of the cuDSS linear solvers"):
            run(system, linear_solver="direct", refine=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "p.toml"
            path.write_text(f'input = "{SOLID.as_posix()}"\nlinear_solver = "direct"\nfactor_dtype = "float32"\n')
            code, text = call(["run", str(path)])
            self.assertEqual(code, 2)
            self.assertIn("choices of the cuDSS linear solvers", text)


if __name__ == "__main__":
    unittest.main()
