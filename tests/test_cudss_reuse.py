"""cuDSS on a grow-only pattern, and factors reused across solves
(solvers/linear/cudss_reuse.py). Needs nvmath-python, CuPy and a CUDA device;
skipped otherwise.

    padded   a matrix whose blocks lie in the union pattern is solved without
             a new analysis, and to the answer of a fresh solve
    lazy     ("cudss-lazy") zero blocks outside the pattern keep the analysis,
             a nonzero one forces a new analysis on the matrix's own pattern;
             every solve is that of the matrix itself
    reuse    with factors of an earlier matrix, GMRES preconditioned by them
             gives the same solution; a matrix far from the factored one
             falls back to a factorization
    run      two contact cases with each method against the same run with
             the host direct solve; on the fold, where the contact pattern
             changes, far fewer analyses than solves
    factor   `factor` and then `back_solve` for several right-hand sides,
             with "cudss" and on the padded pattern; factors replaced by a
             later factorization are refused
    columns  `back_solve_many`: 1, 8 and 256 right-hand sides in one call
             of cuDSS on the factors of a solver made for one vector, as
             column-by-column solves give them
    deterministic   cuDSS's deterministic mode reaches the solver, and
             `back_solve_many` then solves one column at a time
    non-symmetric   `se_patch_to_target`, whose tangent is not symmetric
             (sliding-elastic against a fixed target), with each method
             against FEBio 4.13.0, as tightly as with the host direct solve
"""

import hashlib
import importlib.util
import json
import pathlib
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, run
from febio_warp.io import read_feb
from febio_warp.solvers.linear.warp_linear import factor, solve

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
HAVE = importlib.util.find_spec("nvmath") is not None and importlib.util.find_spec("cupy") is not None
needs_cudss = unittest.skipUnless(
    HAVE and DEVICE.startswith("cuda"), "needs nvmath-python, CuPy and FEBIO_WARP_TEST_DEVICE=cuda:N"
)


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def tangent_at(system, time, scale, seed):
    state = system.state()
    state.time = time
    rng = np.random.default_rng(seed)
    state.u.assign(scale * rng.standard_normal((system.n, 3)) * system.fields.free)
    system.update(state)
    system.tangent(state)
    A = system.constrained_matrix()
    R = system.residual(state)
    system.mask(R)
    return A, R


@needs_cudss
class SolverTests(unittest.TestCase):
    def setUp(self):
        from febio_warp.solvers.linear import cudss_reuse

        self.module = cudss_reuse
        cudss_reuse.reset()
        _, model = load("bk_contact_potential_patch")
        self.system = build_system(model, device=DEVICE)

    def tearDown(self):
        self.module.reset()

    def check(self, A, R, method):
        x, _ = solve(A, R, method)
        want, _ = solve(A, R, "sparse")
        a, b = x.numpy(), want.numpy()
        self.assertLess(abs(a - b).max(), 1e-8 * abs(b).max())

    def test_padded_solves_without_a_new_analysis(self):
        for k in range(3):
            A, R = tangent_at(self.system, 0.5, 0.002 * (k + 1), seed=k)
            self.check(A, R, "cudss-padded")
        self.assertEqual(self.module.STATS["analyses"], 1)
        self.assertEqual(self.module.STATS["factorizations"], 3)

    def test_reuse_gives_the_same_solution_with_older_factors(self):
        A, R = tangent_at(self.system, 0.5, 0.002, seed=0)
        self.check(A, R, "cudss-reuse")  # the first solve factors
        A, R = tangent_at(self.system, 0.5, 0.0021, seed=0)  # a nearby matrix
        self.check(A, R, "cudss-reuse")
        self.assertEqual(self.module.STATS["factorizations"], 1)
        self.assertEqual(self.module.STATS["reused"], 1)
        self.assertGreater(self.module.STATS["krylov_iterations"], 0)

    def test_reuse_falls_back_to_a_factorization(self):
        # With one Krylov iteration allowed, factors of a matrix at an
        # earlier time and a much smaller displacement are not good enough:
        # the solve factors the new matrix and is still right.
        allowed, self.module.MAX_INNER = self.module.MAX_INNER, 1
        try:
            A, R = tangent_at(self.system, 0.05, 0.002, seed=0)
            self.check(A, R, "cudss-reuse")
            A, R = tangent_at(self.system, 1.0, 0.05, seed=3)
            self.check(A, R, "cudss-reuse")
        finally:
            self.module.MAX_INNER = allowed
        self.assertEqual(self.module.STATS["factorizations"], 2)
        self.assertEqual(self.module.STATS["reused"], 0)

    def test_a_new_pattern_frees_the_old_analysis(self):
        """When the pattern changes, the solver of the old one lets go of its
        arrays and CuPy's pool is emptied, once; while the pattern stays,
        neither. Without it the pool keeps the freed blocks of each pattern,
        which one of another size cannot reuse, and on the TPVR baseline of model
        repository project 152 it took a 16 GB card (docs/design/linear_solve.md,
        "CuPy's pool and a pattern that changes size")."""
        from unittest import mock

        import cupy
        import warp as wp
        import warp.sparse

        from febio_warp.solvers.linear import cudss

        def matrix(coupled):
            # Two 3 x 3 blocks, diagonally dominant; `coupled` adds the two
            # off-diagonal blocks, which changes the pattern, not the size.
            blocks = [(0, 0, 4.0), (1, 1, 5.0)] + ([(0, 1, 1.0), (1, 0, 1.0)] if coupled else [])
            rows = wp.array([r for r, _, _ in blocks], dtype=wp.int32, device=DEVICE)
            cols = wp.array([c for _, c, _ in blocks], dtype=wp.int32, device=DEVICE)
            vals = wp.array([v * np.eye(3) for _, _, v in blocks], dtype=wp.mat33d, device=DEVICE)
            A = warp.sparse.bsr_from_triplets(2, 2, rows, cols, vals)
            dense = np.zeros((6, 6))
            for r, c, v in blocks:
                dense[3 * r : 3 * r + 3, 3 * c : 3 * c + 3] = v * np.eye(3)
            return A, dense

        b = np.arange(1.0, 7.0)
        cudss.reset()
        self.addCleanup(cudss.reset)
        pool = cupy.get_default_memory_pool()
        first = None
        dropped = []  # whether the old arrays were let go when the pool was emptied

        def free_all_blocks():
            dropped.append(first is not None and first.matrix is None)
            pool.free_all_blocks()

        with mock.patch.object(cupy, "get_default_memory_pool", return_value=mock.Mock(wraps=pool)) as get:
            get.return_value.free_all_blocks.side_effect = free_all_blocks
            for coupled, count in ((False, 0), (False, 0), (True, 1)):
                A, dense = matrix(coupled)
                x = cudss.solve(A, wp.array(b.reshape(2, 3), dtype=wp.vec3d, device=DEVICE))
                np.testing.assert_allclose(x.numpy().reshape(-1), np.linalg.solve(dense, b), rtol=1e-12)
                if not coupled:
                    first = cudss.solver_for(A)
                self.assertEqual(get.return_value.free_all_blocks.call_count, count)
        self.assertEqual(cudss.STATS["analyses"], 2)
        # Emptied after the old arrays were dropped, or it would free nothing.
        self.assertEqual(dropped, [True])
        self.assertEqual(first.generation, -1)

    def test_lazy_keeps_the_analysis_only_for_zero_blocks(self):
        """ "cudss-lazy": a matrix with explicit zero blocks outside the
        analysed pattern is factored on it (exact: the zeros change nothing);
        one with a nonzero block outside is analysed again, on its own
        pattern, never solved without that block."""
        import warp as wp
        import warp.sparse

        def matrix(blocks):
            rows = wp.array([r for r, _, _ in blocks], dtype=wp.int32, device=DEVICE)
            cols = wp.array([c for _, c, _ in blocks], dtype=wp.int32, device=DEVICE)
            vals = wp.array([v * np.eye(3) for _, _, v in blocks], dtype=wp.mat33d, device=DEVICE)
            A = warp.sparse.bsr_from_triplets(3, 3, rows, cols, vals, prune_numerical_zeros=False)
            dense = np.zeros((9, 9))
            for r, c, v in blocks:
                dense[3 * r : 3 * r + 3, 3 * c : 3 * c + 3] += v * np.eye(3)
            return A, dense

        diagonal = [(0, 0, 4.0), (1, 1, 5.0), (2, 2, 6.0)]
        cases = (
            (diagonal, 1, 0, 0),  # the first pattern: one analysis
            (diagonal + [(0, 2, 0.0), (2, 0, 0.0)], 1, 1, 0),  # zero blocks outside: kept
            (diagonal + [(0, 1, 1.0), (1, 0, 1.0)], 2, 1, 1),  # a nonzero block outside: analysed again
            (diagonal + [(0, 2, 0.0)], 2, 2, 1),  # zero again, outside the new pattern: kept
        )
        b = np.arange(1.0, 10.0)
        for blocks, analyses, kept, reanalysed in cases:
            A, dense = matrix(blocks)
            x, _ = solve(A, wp.array(b.reshape(3, 3), dtype=wp.vec3d, device=DEVICE), "cudss-lazy")
            np.testing.assert_allclose(x.numpy().reshape(-1), np.linalg.solve(dense, b), rtol=1e-12)
            self.assertEqual(
                (self.module.STATS["analyses"], self.module.STATS["lazy_kept"], self.module.STATS["lazy_reanalysed"]),
                (analyses, kept, reanalysed),
            )
        # The lazy solver is its own, beside the grow-only one of the same size.
        self.assertIsInstance(self.module.solver_for(A, lazy=True), self.module.LazyCudssSolver)
        self.assertNotIsInstance(self.module.solver_for(A), self.module.LazyCudssSolver)

    def test_factor_then_back_solve(self):
        """One factorization, several right-hand sides, against the host
        sparse LU (FEBio: LinearSolver::Factor and BackSolve)."""
        import warp as wp

        rng = np.random.default_rng(7)
        for method in ("cudss", "cudss-padded", "cudss-reuse"):
            with self.subTest(method=method):
                self.module.reset()
                A, R = tangent_at(self.system, 0.5, 0.002, seed=0)
                factors = factor(A, method)
                host = factor(A, "sparse")
                for _ in range(3):
                    b = wp.array(
                        rng.standard_normal((self.system.n, 3)) * self.system.fields.free, dtype=wp.vec3d, device=DEVICE
                    )
                    x, want = factors.back_solve(b).numpy(), host.back_solve(b).numpy()
                    self.assertLess(abs(x - want).max(), 1e-8 * abs(want).max())
                if method != "cudss":
                    self.assertEqual(self.module.STATS["factorizations"], 1)
                    self.assertEqual(self.module.STATS["solves"], 3)
                # A later factorization on the same solver replaces the
                # factors; the earlier ones must not answer for it.
                B, _ = tangent_at(self.system, 0.5, 0.004, seed=1)
                later = factor(B, method)
                with self.assertRaises(RuntimeError):
                    factors.back_solve(R)
                x, _ = solve(B, R, "sparse")
                got = later.back_solve(R).numpy()
                self.assertLess(abs(got - x.numpy()).max(), 1e-8 * abs(x.numpy()).max())

    def test_many_right_hand_sides_in_one_call(self):
        """`back_solve_many` against the host sparse LU, to the 1e-8 of the
        test above. The factors are those of the one solver that also serves
        a vector; `columns` only bounds the right-hand sides per call of
        cuDSS: 5 per call here, so 12 go in three calls, the last of 2."""
        import warp as wp

        from febio_warp.solvers.linear import cudss

        rng = np.random.default_rng(8)
        A, _ = tangent_at(self.system, 0.5, 0.002, seed=0)
        B = wp.array(
            rng.standard_normal((12, self.system.n, 3)) * self.system.fields.free, dtype=wp.vec3d, device=DEVICE
        )
        want = factor(A, "sparse").back_solve_many(B).numpy()
        for method, columns in (("cudss", 5), ("cudss", 16), ("cudss", 0), ("cudss-padded", 0), ("cudss-padded", 5)):
            with self.subTest(method=method, columns=columns):
                self.module.reset()
                cudss.reset()
                factors = factor(A, method, columns=columns)
                X = factors.back_solve_many(B)
                self.assertEqual(X.shape, (12, self.system.n))
                self.assertLess(abs(X.numpy() - want).max(), 1e-8 * abs(want).max())
                # One vector from the same factors.
                x = factors.back_solve(B[3].contiguous()).numpy()
                self.assertLess(abs(x - want[3]).max(), 1e-8 * abs(want).max())
        # A vector and a matrix right-hand side share one solver: one
        # analysis, whatever the number of columns asked for.
        cudss.reset()
        factor(A, "cudss")
        factor(A, "cudss", columns=5)
        factor(A, "cudss", columns=16)
        self.assertEqual(cudss.STATS["analyses"], 1)

    def test_columns_on_factors_of_a_vector_solver(self):
        """1, 8 and 256 right-hand sides in one call of cuDSS's solve phase,
        on the factors of a solver made for one vector, against the same
        factors solving one column at a time; with "cudss" and on the padded
        pattern. Two direct solves on the same factors: 1e-12 of the
        largest entry."""
        import warp as wp

        from febio_warp.solvers.linear import _cudss_backend, cudss

        calls = []
        inner = _cudss_backend.solve_columns

        def counted(solver, B):
            calls.append(B.shape[1])
            return inner(solver, B)

        rng = np.random.default_rng(9)
        A, _ = tangent_at(self.system, 0.5, 0.002, seed=0)
        free = self.system.fields.free
        for method in ("cudss", "cudss-padded"):
            self.module.reset()
            cudss.reset()
            factors = factor(A, method)
            for k in (1, 8, 256):
                with self.subTest(method=method, k=k):
                    B = wp.array(rng.standard_normal((k, self.system.n, 3)) * free, dtype=wp.vec3d, device=DEVICE)
                    one_by_one = np.stack([factors.back_solve(B[j].contiguous()).numpy() for j in range(k)])
                    _cudss_backend.solve_columns, calls[:] = counted, []
                    try:
                        X = factors.back_solve_many(B).numpy()
                    finally:
                        _cudss_backend.solve_columns = inner
                    self.assertEqual(calls, [k])  # all k in one call
                    np.testing.assert_allclose(X, one_by_one, rtol=0, atol=1e-12 * abs(one_by_one).max())

    def test_columns_follow_a_new_factorization(self):
        """After a new `factor` on the same solver, `back_solve_many` of the
        new factors answers for the new matrix (its generation has moved on),
        and the earlier factors are refused."""
        import warp as wp

        from febio_warp.solvers.linear import cudss

        rng = np.random.default_rng(10)
        A, _ = tangent_at(self.system, 0.5, 0.002, seed=0)
        C, _ = tangent_at(self.system, 0.5, 0.004, seed=1)
        B = wp.array(
            rng.standard_normal((8, self.system.n, 3)) * self.system.fields.free, dtype=wp.vec3d, device=DEVICE
        )
        want = factor(C, "sparse").back_solve_many(B).numpy()
        for method in ("cudss", "cudss-padded"):
            with self.subTest(method=method):
                self.module.reset()
                cudss.reset()
                first = factor(A, method, columns=8)
                first.back_solve_many(B)
                later = factor(C, method, columns=3)
                self.assertNotEqual(later.generation, first.generation)
                X = later.back_solve_many(B).numpy()
                self.assertLess(abs(X - want).max(), 1e-8 * abs(want).max())
                with self.assertRaises(RuntimeError):
                    first.back_solve_many(B)

    def test_deterministic_mode_is_set_and_solves(self):
        """cuDSS's deterministic mode (cudss.DETERMINISTIC, off by default)
        reaches the solver's configuration, and the solve with it agrees
        with the host solve; `back_solve_many` then takes the one-column
        path (the mode supports one right-hand side, by the cuDSS
        documentation) and says so once. What the mode buys, the same
        numbers from one factorization to the next, was measured
        (docs/design/linear_solve.md, "Repeatability from run to run") and
        is not asserted: no test here rests on two computed results agreeing
        bit for bit."""
        import warnings

        import warp as wp

        from febio_warp.solvers.linear import _cudss_backend, cudss

        calls = []
        inner = _cudss_backend.solve_columns

        def counted(solver, B):
            calls.append(B.shape[1])
            return inner(solver, B)

        A, R = tangent_at(self.system, 0.5, 0.002, seed=0)
        rng = np.random.default_rng(11)
        B = wp.array(
            rng.standard_normal((4, self.system.n, 3)) * self.system.fields.free, dtype=wp.vec3d, device=DEVICE
        )
        want, _ = solve(A, R, "sparse")
        want_many = factor(A, "sparse").back_solve_many(B).numpy()
        cudss.DETERMINISTIC = True
        try:
            for method in ("cudss", "cudss-padded"):
                with self.subTest(method=method):
                    self.module.reset()
                    cudss.reset()  # so that the solver is made with the mode on
                    factors = factor(A, method)
                    self.assertEqual(_cudss_backend.get_config(factors.solver.solver, "DETERMINISTIC_MODE"), 1)
                    # A direct solve in double precision against another:
                    # 1e-8 of the largest entry, as in the tests above.
                    x = factors.back_solve(R).numpy()
                    self.assertLess(abs(x - want.numpy()).max(), 1e-8 * abs(want.numpy()).max())
                    _cudss_backend.solve_columns, calls[:] = counted, []
                    try:
                        with warnings.catch_warnings(record=True) as said:
                            warnings.simplefilter("always")
                            X = factors.back_solve_many(B).numpy()
                            factors.back_solve_many(B)
                    finally:
                        _cudss_backend.solve_columns = inner
                    self.assertEqual(calls, [1] * 8)
                    self.assertEqual(sum("deterministic" in str(w.message) for w in said), 1)
                    self.assertLess(abs(X - want_many).max(), 1e-8 * abs(want_many).max())
        finally:
            cudss.DETERMINISTIC = False
            self.module.reset()
            cudss.reset()


@needs_cudss
class RunTests(unittest.TestCase):
    def test_contact_cases_against_the_host_direct_solve(self):
        from febio_warp.solvers.linear import cudss_reuse

        for case in ("bk_contact_potential_patch", "sh_self_contact_fold"):
            _, model = load(case)
            want = run(build_system(model, device=DEVICE), linear_solver="sparse")
            u_want = np.stack([s.displacement for s in want.states])
            for method in ("cudss-padded", "cudss-reuse"):
                with self.subTest(case=case, method=method):
                    cudss_reuse.reset()
                    results = run(build_system(model, device=DEVICE, nonlinear="newton"), linear_solver=method)
                    u = np.stack([s.displacement for s in results.states])
                    self.assertEqual(u.shape, u_want.shape)
                    self.assertLess(abs(u - u_want).max() / abs(u_want).max(), 1e-8)
                    stats = cudss_reuse.STATS
                    # The union pattern: a handful of analyses for a run of
                    # many solves, although contact pairs come and go.
                    self.assertLessEqual(stats["analyses"], 5)
                    self.assertGreater(stats["solves"], 10 * stats["analyses"])
                    if method == "cudss-reuse":
                        self.assertGreater(stats["reused"], 0)
                        self.assertLess(stats["factorizations"], stats["solves"])
        cudss_reuse.reset()

    def test_lazy_runs_as_the_host_direct_solve(self):
        """ "cudss-lazy" on the two contact cases: the run of the host direct
        solve, with fewer analyses than factorizations."""
        from febio_warp.solvers.linear import cudss_reuse

        for case in ("bk_contact_potential_patch", "sh_self_contact_fold"):
            with self.subTest(case=case):
                _, model = load(case)
                want = run(build_system(model, device=DEVICE), linear_solver="sparse")
                cudss_reuse.reset()
                results = run(build_system(model, device=DEVICE), linear_solver="cudss-lazy")
                u = np.stack([s.displacement for s in results.states])
                u_want = np.stack([s.displacement for s in want.states])
                self.assertEqual(u.shape, u_want.shape)
                self.assertLess(abs(u - u_want).max() / abs(u_want).max(), 1e-8)
                self.assertLess(cudss_reuse.STATS["analyses"], cudss_reuse.STATS["factorizations"])
        cudss_reuse.reset()

    def test_non_symmetric_tangent_against_febio(self):
        from febio_warp.solvers.linear import cudss_reuse

        ref, model = load("se_patch_to_target")
        rec = next(r for r in ref["records"] if "ux" in r["data"])
        logged = np.array(rec["values"])
        nodes = model.mesh.node_index(rec["items"])
        for method in ("cudss-padded", "cudss-reuse"):
            with self.subTest(method=method):
                cudss_reuse.reset()
                results = run(build_system(model, device=DEVICE, nonlinear="newton"), linear_solver=method)
                u = np.stack([s.displacement[nodes] for s in results.states])
                self.assertLess(abs(u - logged).max() / abs(logged).max(), 1e-8)
        self.assertGreater(cudss_reuse.STATS["reused"], 0)
        cudss_reuse.reset()


if __name__ == "__main__":
    unittest.main()
