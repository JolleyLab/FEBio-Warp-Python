# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The linear solve call on small matrices: the direct methods agree, a
singular matrix is a failed step, and "direct" is the sparse LU of SciPy,
with a clear error and no dense solve where SciPy is not installed.
The same in two parts, `factor` and then `back_solve` for several right-hand
sides, as a quasi-Newton strategy uses it.

DRAFT (linear solve template, November 2026). Runs against FEBio references
are in test_run_path.py.
"""

import pathlib
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import warp as wp
import warp.sparse
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.assembly.system import SolveError
from febio_warp.io import read_feb
from febio_warp.solvers.linear import warp_linear
from febio_warp.solvers.linear.warp_linear import SolverUnavailable, check_available, dense, factor, solve

HEX_BLOCK = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_meshes" / "hex_block.feb"


def without_scipy():
    """As on a machine where SciPy is not installed: its import fails and
    importlib finds no such package."""
    return mock.patch.dict(sys.modules, {"scipy": None, "scipy.sparse": None, "scipy.sparse.linalg": None})


def without_cudss():
    """As on a machine where nvmath-python and CuPy are not installed."""
    return mock.patch.object(warp_linear, "cudss_installed", return_value=False)


def no_dense_solve():
    """Any dense solve by NumPy fails while this is in force."""
    return mock.patch("numpy.linalg.solve", side_effect=AssertionError("a dense solve was called"))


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

    def test_direct_is_the_sparse_solve_at_every_size(self):
        """Also on a matrix of 36 unknowns, and with no dense solve: the
        expected values are computed before NumPy's is taken away."""
        A, K = block_matrix()
        b = np.random.default_rng(2).normal(size=(A.nrow, 3))
        expected = np.linalg.solve(K, b.reshape(-1)).reshape(-1, 3)
        with no_dense_solve():
            x, _ = solve(A, wp.array(b, dtype=wp.vec3d, device=DEVICE), "direct")
            factors = factor(A, "direct")
            y = factors.back_solve(wp.array(b, dtype=wp.vec3d, device=DEVICE))
            Y = factors.back_solve_many(wp.array(b[None], dtype=wp.vec3d, device=DEVICE))
        self.assertIsNotNone(factors.lu)
        for found in (x.numpy(), y.numpy(), Y.numpy()[0]):
            np.testing.assert_allclose(found, expected, rtol=1e-10, atol=1e-12)

    def test_the_older_static_path_solves_direct_with_the_sparse_solve(self):
        """analysis/static.py, on a scalar matrix: its "direct" was a dense
        solve at every size."""
        from febio_warp.analysis import static

        rng = np.random.default_rng(8)
        n = 30
        K = rng.normal(size=(n, n)) * (rng.random((n, n)) < 0.2) + 10.0 * np.eye(n)
        rows, cols = np.nonzero(K)
        A = warp.sparse.bsr_from_triplets(
            n,
            n,
            wp.array(rows, dtype=int, device=DEVICE),
            wp.array(cols, dtype=int, device=DEVICE),
            wp.array(K[rows, cols], dtype=wp.float64, device=DEVICE),
        )
        b = rng.normal(size=n)
        expected = np.linalg.solve(K, b)
        with no_dense_solve():
            x, iterations = static.solve_linear(A, wp.array(b, dtype=wp.float64, device=DEVICE), "direct")
        self.assertEqual(iterations, 1)
        np.testing.assert_allclose(x.numpy(), expected, rtol=1e-10, atol=1e-12)
        # A singular matrix is a failed step there too.
        A.values.zero_()
        with self.assertRaises(static.SolveError):
            static.solve_linear(A, wp.array(b, dtype=wp.float64, device=DEVICE), "direct")


class WithoutSciPy(unittest.TestCase):
    """ "direct" and "sparse" need SciPy. Without it they stop with an error
    that says what to install or choose, and nothing solves with a dense
    matrix in their place (which for a model of 86,000 unknowns is 59 GB)."""

    def stops(self, call):
        with without_scipy(), no_dense_solve(), mock.patch.object(warp_linear, "dense", side_effect=AssertionError):
            with self.assertRaises(SolverUnavailable) as raised:
                call()
        text = str(raised.exception)
        for part in ("SciPy", "not installed", "pip install scipy", '"cudss"', '"cg"', "no dense solve"):
            self.assertIn(part, text)
        self.assertIsInstance(raised.exception, ImportError)
        self.assertNotIsInstance(raised.exception, SolveError)  # not a failed step: the time stepper must not retry
        return text

    def test_solve_and_factor_stop_with_a_clear_error(self):
        A, _ = block_matrix()
        b = wp.array(np.ones((A.nrow, 3)), dtype=wp.vec3d, device=DEVICE)
        for method in ("direct", "sparse"):
            with self.subTest(method=method):
                self.assertIn(f'the "{method}" linear solver', self.stops(lambda: solve(A, b, method)))
                self.assertIn(f'the "{method}" linear solver', self.stops(lambda: factor(A, method)))

    def test_the_check_before_a_model_is_built(self):
        from febio_warp.analysis.steps import check_linear_solver

        for method in ("direct", "sparse"):
            with self.subTest(method=method):
                self.stops(lambda: check_available(method))
                self.stops(lambda: check_linear_solver(None, method))
        with without_scipy():
            for method in ("cg", "bicgstab", "gmres"):
                check_available(method)  # Warp's own: nothing to install
            with self.assertRaises(ValueError):
                check_available("pardiso")
        # With nonlinear="reuse" the solver is cuDSS whatever was asked, so
        # SciPy is not needed (cuDSS's own packages are, where missing).
        from febio_warp.solvers.linear.cudss import CudssUnavailable

        with without_scipy():
            try:
                check_linear_solver(None, "direct", nonlinear="reuse")
            except CudssUnavailable:
                pass

    def test_a_run_stops_before_it_touches_the_system(self):
        """`run` and `equilibrate` ask first: an object that is no system at
        all is enough to get the error, so nothing was assembled or solved."""
        from febio_warp.analysis import static
        from febio_warp.analysis.restart import equilibrate
        from febio_warp.analysis.steps import run

        self.stops(lambda: run(object(), linear_solver="direct"))
        with without_cudss():  # the default, "auto", is then "direct" on any device
            self.stops(lambda: run(object()))
            self.stops(lambda: equilibrate(object(), object()))
            self.stops(lambda: check_available("auto"))
            self.stops(lambda: check_available("auto", DEVICE))
        self.stops(lambda: run(object(), linear_solver="sparse"))
        self.stops(lambda: equilibrate(object(), object(), linear_solver="direct"))
        self.stops(lambda: static.run(object(), linear_solver="direct"))
        self.stops(lambda: static.check_linear_solver("direct"))

    def test_with_scipy_the_checks_pass(self):
        from febio_warp.analysis import static

        check_available("direct")
        check_available("sparse")
        static.check_linear_solver("direct")
        with self.assertRaises(ValueError):
            static.check_linear_solver("sparse")  # not a method of the older path


class Auto(unittest.TestCase):
    """The default method, "auto": cuDSS on a CUDA device where it is
    installed, the sparse LU of SciPy on the host otherwise, and a warning
    where a CUDA device has no cuDSS."""

    def setUp(self):
        patch = mock.patch.object(warp_linear, "_warned_slow", False)
        patch.start()
        self.addCleanup(patch.stop)

    def test_a_named_method_is_never_replaced(self):
        for method in warp_linear.METHODS[1:]:
            for device in ("cpu", DEVICE):
                self.assertEqual(warp_linear.resolve(method, device), method)

    def test_on_the_cpu_it_is_the_sparse_lu(self):
        for installed in (True, False):
            with mock.patch.object(warp_linear, "cudss_installed", return_value=installed), warnings.catch_warnings():
                warnings.simplefilter("error")  # no warning on the CPU
                self.assertEqual(warp_linear.resolve("auto", "cpu"), "direct")

    def test_on_a_cuda_device_it_is_cudss_where_installed(self):
        # The names only: no CUDA device is needed to ask.
        device = mock.Mock(is_cuda=True)
        with mock.patch.object(wp, "get_device", return_value=device):
            with mock.patch.object(warp_linear, "cudss_installed", return_value=True), warnings.catch_warnings():
                warnings.simplefilter("error")
                self.assertEqual(warp_linear.resolve("auto", "cuda:0"), "cudss")
            with without_cudss():
                with self.assertWarns(warp_linear.SlowSolverWarning) as caught:
                    self.assertEqual(warp_linear.resolve("auto", "cuda:0"), "direct")
                text = str(caught.warning)
                for part in ("cuDSS is not installed", "one CPU core", "febio_warp[gpu]", 'linear_solver="direct"'):
                    self.assertIn(part, text)
                with warnings.catch_warnings():
                    warnings.simplefilter("error")  # said once per process
                    self.assertEqual(warp_linear.resolve("auto", "cuda:0"), "direct")

    def test_the_check_does_not_warn(self):
        device = mock.Mock(is_cuda=True)
        with mock.patch.object(wp, "get_device", return_value=device), without_cudss(), warnings.catch_warnings():
            warnings.simplefilter("error")
            check_available("auto", "cuda:0")
            check_available("auto")

    def test_the_default_solves_on_the_test_device(self):
        """With whatever is installed here, and without cuDSS (the host
        solve, also for a matrix on a CUDA device)."""
        A, K = block_matrix(symmetric=False)
        b = np.random.default_rng(3).normal(size=(A.nrow, 3))
        expected = np.linalg.solve(K, b.reshape(-1)).reshape(-1, 3)
        rhs = wp.array(b, dtype=wp.vec3d, device=DEVICE)

        def check():
            x, _ = solve(A, rhs)
            y = factor(A).back_solve(rhs)
            for found in (x.numpy(), y.numpy()):
                np.testing.assert_allclose(found, expected, rtol=0, atol=1e-9 * abs(expected).max())

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", warp_linear.SlowSolverWarning)
            check()
            with without_cudss():
                check()

    def test_a_run_names_the_solver_it_chose(self):
        from febio_warp.analysis.steps import chosen_linear_solver

        system, lines = mock.Mock(device=wp.get_device(DEVICE), nonlinear="input"), []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", warp_linear.SlowSolverWarning)
            chosen = chosen_linear_solver(system, "auto", lines.append)
        self.assertIn(chosen, ("direct", "cudss"))
        self.assertEqual(chosen == "cudss", wp.get_device(DEVICE).is_cuda and warp_linear.cudss_installed())
        self.assertEqual(len(lines), 1)
        self.assertIn(f'linear solver: "{chosen}"', lines[0])
        lines.clear()
        self.assertEqual(chosen_linear_solver(system, "gmres", lines.append), "gmres")
        self.assertEqual(lines, [])  # a method asked for by name needs no line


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

    @comprehensive_tier(
        "every method on a symmetric and a non-symmetric matrix; about 6 s on CPU, most of it kernel loading"
    )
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

    @comprehensive_tier("every method on a symmetric and a non-symmetric matrix; about 5 s on CPU")
    def test_many_right_hand_sides_with_every_method(self):
        self.many_right_hand_sides([(True, ("bicgstab", "gmres")), (False, ("direct", "sparse", "bicgstab", "gmres"))])

    def test_many_right_hand_sides_need_one_row_each(self):
        A, _ = block_matrix()
        with self.assertRaises(ValueError):
            factor(A, "sparse").back_solve_many(wp.zeros(A.nrow, dtype=wp.vec3d, device=DEVICE))

    def test_unknown_method_is_refused(self):
        A, _ = block_matrix()
        with self.assertRaises(ValueError):
            factor(A, "pardiso")


class _CountingHostFactors(warp_linear.Factors):
    """A user's own solver for the register tests: the sparse LU of SciPy,
    counting the factorizations it makes."""

    made = 0

    def __init__(self, A, columns):
        type(self).made += 1
        self.lu = warp_linear.sparse_host_factor(A, "sparse")

    def _back_solve(self, b):
        x = self.lu.solve(b.numpy().reshape(-1))
        return wp.array(x.reshape(-1, 3), dtype=wp.vec3d, device=b.device)


class Register(unittest.TestCase):
    """`register(name, factory)`: a linear solver added by name from outside
    the package, as FEBio's kernel takes a LinearSolver class by name
    (REGISTER_FECORE_CLASS), and chosen like a built-in one."""

    NAME = "test-own-lu"

    def setUp(self):
        _CountingHostFactors.made = 0
        warp_linear.register(self.NAME, _CountingHostFactors)
        self.addCleanup(warp_linear.unregister, self.NAME)

    def test_a_registered_solver_is_a_method(self):
        self.assertIn(self.NAME, warp_linear.methods())
        self.assertNotIn(self.NAME, warp_linear.METHODS)
        check_available(self.NAME)
        A, K = block_matrix(symmetric=False)
        b = np.random.default_rng(5).normal(size=(A.nrow, 3))
        expected = np.linalg.solve(K, b.reshape(-1)).reshape(-1, 3)
        x, iterations = solve(A, wp.array(b, dtype=wp.vec3d, device=DEVICE), self.NAME)
        np.testing.assert_allclose(x.numpy(), expected, rtol=0, atol=1e-9 * abs(expected).max())
        self.assertEqual(iterations, 1)
        factors = factor(A, self.NAME)
        X = factors.back_solve_many(wp.array(np.stack([b, 2 * b]), dtype=wp.vec3d, device=DEVICE))
        np.testing.assert_allclose(X.numpy()[1], 2 * expected, rtol=0, atol=2e-9 * abs(expected).max())
        self.assertEqual(_CountingHostFactors.made, 2)

    def test_names_are_refused_twice_and_unregister_forgets(self):
        with self.assertRaises(ValueError):
            warp_linear.register("cudss", _CountingHostFactors)
        with self.assertRaises(ValueError):
            warp_linear.register(self.NAME, _CountingHostFactors)
        with self.assertRaises(TypeError):
            warp_linear.register("test-not-callable", object())
        warp_linear.unregister(self.NAME)
        self.assertNotIn(self.NAME, warp_linear.methods())
        with self.assertRaises(ValueError):
            check_available(self.NAME)

    def test_a_factory_must_return_factors(self):
        warp_linear.register("test-returns-nothing", lambda A, columns: None)
        self.addCleanup(warp_linear.unregister, "test-returns-nothing")
        A, _ = block_matrix()
        with self.assertRaises(TypeError):
            factor(A, "test-returns-nothing")

    def test_runs_and_a_gradient_with_a_registered_solver_are_those_of_the_solver_it_wraps(self):
        """The hex block of references/small_meshes (bottom fixed, top moved
        by a prescribed displacement): the registered SciPy LU against
        "direct", the same LU, through full Newton (nonlinear="newton"), the
        input's BFGS (nonlinear="input"), and an adjoint gradient, which
        factors the transpose."""
        from febio_warp.analysis.steps import build_system, run
        from febio_warp.sensitivity.adjoint import parameter_gradient

        ends, gradients = {}, {}
        for nonlinear in ("newton", "input"):
            for method in ("direct", self.NAME):
                system = build_system(read_feb(HEX_BLOCK), device=DEVICE, nonlinear=nonlinear)
                _, states = run(system, keep_states=True, linear_solver=method)
                ends[nonlinear, method] = u = states[-1].u.numpy()
                if nonlinear == "newton":
                    free = system.fields.free
                    gradients[method], _ = parameter_gradient(system, states[-1], u * free, linear_solver=method)
        self.assertGreater(_CountingHostFactors.made, 0)
        for nonlinear in ("newton", "input"):
            with self.subTest(nonlinear=nonlinear):
                self.assertGreater(abs(ends[nonlinear, "direct"]).max(), 0.0)
                np.testing.assert_allclose(ends[nonlinear, self.NAME], ends[nonlinear, "direct"], rtol=0, atol=1e-12)
        for key, value in gradients["direct"].items():
            with self.subTest(parameter=key):
                np.testing.assert_allclose(gradients[self.NAME][key], value, rtol=1e-10, atol=1e-14)

    def test_nonlinear_reuse_refuses_a_registered_solver(self):
        from febio_warp.analysis.steps import check_linear_solver

        with self.assertRaises(ValueError):
            check_linear_solver(None, self.NAME, nonlinear="reuse")


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
