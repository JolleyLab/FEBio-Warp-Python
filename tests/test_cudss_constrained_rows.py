"""The rows of constrained nodes left out of what cuDSS factors
(`constrained_rows`; cudss_reuse.LazyCudssSolver) and the levels of cuDSS's
nested dissection (`nd_nlevels`), as keys of a run.

What is covered:

    values      out-of-range values refused, and each key with a solver that
                has no use for it; the defaults are those before the keys
    a run       the block of a run sets them for the run only; they are in
                the solvers' key; the log says them, and nothing for the
                defaults; a run file, the command line and a registered
                preset take them
    the solve   (GPU) with rows left out the solution is that of a dense
                solve, for one and several right-hand sides, with values in
                the constrained rows of the right-hand side, LU and LDL^T,
                FP64 and FP32 with every refinement; cuDSS gets the smaller
                matrix; a node constrained in part stays
    changes     (GPU) a constraint released, a value beside a row left out
                (in its row or its column, or NaN) and a diagonal that is not
                1 each bring a new analysis with the row in it; zero blocks
                beside it do not; a row constrained later stays in until the
                next analysis; zero blocks a matrix carries ("near") do not
                bring rows back; no row left out where every row is one
    the gate    (GPU) an analysis gate measures against the same first
                pattern with rows left out as without
    levels      (GPU) the levels reach cuDSS, and read back
    not finite  (GPU) a right-hand side that is not finite in a row left out
                is refused, as in any other
    random      (GPU) load after load of random constraints, contact pairs
                and transposes, against dense solves; the FP64 factors that
                replace FP32 ones
    a run       (GPU) two inputs with constrained nodes, one with contact,
                end where they do with every row kept, with the same counts,
                and so do the adjoint and several right-hand sides

The CPU tests need no GPU package; the GPU ones need nvmath-python, CuPy and
FEBIO_WARP_TEST_DEVICE=cuda:N.
"""

import pathlib
import tempfile
import unittest
import warnings

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)
from test_cudss_failure import forget_solvers, needs_cudss
from test_cudss_lazy_gate import bsr, dense, rhs, structural, with_contact

from febio_warp.analysis.choices import (
    LINEAR_PRESETS,
    _unregister_linear_preset,
    expand,
    linear_line,
    linear_settings,
    register_linear_preset,
)
from febio_warp.contact.pattern import with_zero_blocks
from febio_warp.runfile import RunFileError, load
from febio_warp.solvers.linear import cudss
from febio_warp.solvers.linear.warp_linear import check_cudss_factors, cudss_factors

ROOT = pathlib.Path(__file__).resolve().parents[1]
HEX_BLOCK = ROOT / "references" / "small_meshes" / "hex_block.feb"
SLID_BEAM = ROOT / "references" / "small_problems" / "inputs" / "es_e5_beam_slid_tol_0p3.feb"
wp.config.quiet = True


class Values(unittest.TestCase):
    def test_out_of_range_values_are_refused(self):
        for levels in (0, 1, -1, 21, 12.0, True, "12"):
            with self.subTest(levels=levels), self.assertRaises(ValueError):
                cudss.check_nd_nlevels(levels)
        for rows in ("drop", None, True):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                cudss.check_constrained_rows(rows)

    def test_a_solver_without_a_use_for_them_is_refused(self):
        for method in ("direct", "cg"):
            with self.subTest(method=method), self.assertRaisesRegex(ValueError, "nd_nlevels"):
                check_cudss_factors(method, None, None, nd_nlevels=12)
        for method in ("cudss", "cudss-padded", "cudss-reuse", "direct"):
            with self.subTest(method=method), self.assertRaisesRegex(ValueError, "constrained_rows"):
                check_cudss_factors(method, None, None, constrained_rows="leave_out")
            check_cudss_factors(method, None, None, constrained_rows="keep")
        for method in ("cudss", "cudss-padded", "cudss-reuse", "cudss-lazy"):
            check_cudss_factors(method, None, None, nd_nlevels=12)
        check_cudss_factors("cudss-lazy", None, None, nd_nlevels=12, constrained_rows="leave_out")

    def test_the_block_of_a_run_sets_them(self):
        outside = cudss.settings_key()
        self.assertEqual(outside[:2], (None, "keep"))
        with cudss_factors(nd_nlevels=12, constrained_rows="leave_out") as label:
            self.assertEqual(cudss.settings_key()[:2], (12, "leave_out"))
            self.assertEqual(cudss.settings_key()[2:], outside[2:])
            with cudss_factors() as inner:  # a block inside keeps what is in force
                self.assertEqual(cudss.settings_key()[:2], (12, "leave_out"))
            self.assertEqual(inner, label)
        self.assertEqual(cudss.settings_key(), outside)
        self.assertEqual(label, "FP64 factors, no refinement, 12 dissection levels, constrained rows left out")
        for bad in (dict(nd_nlevels=0), dict(constrained_rows="drop")):
            with self.subTest(bad=bad), self.assertRaises(ValueError), cudss_factors(**bad):
                pass

    def test_presets_and_the_line_of_a_run(self):
        for name in LINEAR_PRESETS:
            values = expand(name)
            self.assertEqual((values["nd_nlevels"], values["constrained_rows"]), (None, None), name)
        settings = linear_settings("fp64-lazy", {"nd_nlevels": 13, "constrained_rows": "leave_out"})
        settings.check_factors("newton")
        self.assertEqual(settings.run_arguments()["nd_nlevels"], 13)
        self.assertEqual(settings.run_arguments()["constrained_rows"], "leave_out")
        line = linear_line(settings, "cudss-lazy", "float64", 0, nd_nlevels=13, constrained_rows="leave_out")
        self.assertIn("13 dissection levels, constrained rows left out", line)
        self.assertNotIn("exploration only", line)
        self.assertNotIn("dissection", linear_line(linear_settings("fp64-lazy"), "cudss-lazy", "float64", 0))
        with self.assertRaisesRegex(ValueError, "constrained_rows"):
            linear_settings("fp64", {"constrained_rows": "leave_out"}).check_factors("newton")
        register_linear_preset(
            "testpkg-rows",
            "fp64-lazy",
            {"nd_nlevels": 12, "constrained_rows": "leave_out"},
            status="supported",
            when="a test",
        )
        try:
            self.assertEqual(expand("testpkg-rows")["constrained_rows"], "leave_out")
        finally:
            _unregister_linear_preset("testpkg-rows")

    def test_a_run_file(self):
        head = f'input = "{HEX_BLOCK.as_posix()}"\n'
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "run.toml"

            def read(text):
                path.write_text(head + text)
                return load(path)

            run = read('linear_preset = "fp64-lazy"\nnd_nlevels = 12\nconstrained_rows = "leave_out"\n')
            self.assertEqual((run.nd_nlevels, run.constrained_rows), (12, "leave_out"))
            run = read("")
            self.assertEqual((run.nd_nlevels, run.constrained_rows), (None, None))
            for bad in (
                "nd_nlevels = 0\n",
                'constrained_rows = "drop"\n',
                'linear_solver = "cudss"\nconstrained_rows = "leave_out"\n',
                'linear_solver = "direct"\nnd_nlevels = 12\n',
            ):
                with self.subTest(bad=bad), self.assertRaises(RunFileError):
                    read(bad)


def constrain(triplets, nodes, components=(0, 1, 2)):
    """The matrix with the rows and columns of `components` of `nodes`
    zeroed and 1 on their diagonal, as System.constrained_matrix makes it."""
    rows, cols, vals = (np.array(a) for a in triplets)
    vals = vals.astype(float).copy()
    seen = set()
    for k, (r, c) in enumerate(zip(rows, cols)):
        for i in components:
            if r in nodes:
                vals[k, i, :] = 0.0
            if c in nodes:
                vals[k, :, i] = 0.0
            if r == c and r in nodes and (r, i) not in seen:  # duplicates are summed
                vals[k, i, i] = 1.0
                seen.add((r, i))
    return rows, cols, vals


def both_ways(triplets):
    """M + M^T, for the symmetric type."""
    rows, cols, vals = triplets
    turned = np.transpose(vals, (0, 2, 1))
    return np.concatenate([rows, cols]), np.concatenate([cols, rows]), np.concatenate([vals, turned])


def set_block(triplets, row, col, block):
    """The matrix with `block` added at (row, col), as an entry of its own."""
    rows, cols, vals = triplets
    return np.append(rows, row), np.append(cols, col), np.concatenate([vals, np.asarray(block, float)[None]])


@needs_cudss
class LeftOut(unittest.TestCase):
    n = 12
    nodes = (0, 3, 4, 11)

    def setUp(self):
        from febio_warp.solvers.linear import cudss_reuse

        self.reuse = cudss_reuse
        forget_solvers()
        cudss_reuse.reset()
        cudss.reset_run_refinement()
        self.free = structural(self.n)
        self.fixed = constrain(self.free, self.nodes)

    def tearDown(self):
        forget_solvers()
        cudss.reset_run_refinement()

    def solver(self, **options):
        options.setdefault("constrained_rows", "leave_out")
        return self.reuse.LazyCudssSolver(self.n, wp.get_device(DEVICE), **options)

    def error(self, solver, triplets, many: int = 0):
        """The largest relative difference from a dense solve."""
        b = np.stack([rhs(self.n) * (j + 1) + j for j in range(max(many, 1))])
        solver.factor(bsr(*triplets, self.n))
        if many:
            x = solver.back_solve_many(wp.array(b, dtype=wp.vec3d, device=DEVICE)).numpy()
        else:
            x = solver.back_solve(wp.array(b[0], dtype=wp.vec3d, device=DEVICE)).numpy()[None]
        expected = np.linalg.solve(dense(*triplets, self.n), b.reshape(len(b), -1).T).T.reshape(b.shape)
        return np.abs(x - expected).max() / np.abs(expected).max()

    def test_the_solution_is_that_of_the_whole_matrix(self):
        kept = self.n - len(self.nodes)
        for symmetric in (False, True):
            for dtype, refine, tol in (
                ("float64", 0, 1e-12),
                ("float32", 0, 1e-4),
                ("float32", 1, 1e-9),
                ("float32", "auto", 1e-9),
                ("float32", "stagnation", 1e-9),
            ):
                with self.subTest(symmetric=symmetric, dtype=dtype, refine=refine):
                    fixed = constrain(both_ways(self.free), self.nodes) if symmetric else self.fixed
                    s = self.solver(symmetric=symmetric, factor_dtype=dtype, refine=refine)
                    self.assertLess(self.error(s, fixed), tol)
                    self.assertEqual(s.held().shape, (3 * kept, 3 * kept))
                    self.assertEqual(s.rows_left_out, len(self.nodes))
                    if refine != "stagnation":  # which refuses several right-hand sides
                        self.assertLess(self.error(s, fixed, many=3), tol)
                    s.close()

    def test_keep_factors_every_row(self):
        s = self.solver(constrained_rows="keep")
        self.assertLess(self.error(s, self.fixed), 1e-12)
        self.assertEqual(s.held().shape, (3 * self.n, 3 * self.n))
        self.assertEqual(s.rows_left_out, 0)

    def test_a_node_constrained_in_part_stays(self):
        s = self.solver()
        self.assertLess(self.error(s, constrain(self.fixed, (6,), (0, 2))), 1e-12)
        self.assertEqual(s.rows_left_out, len(self.nodes))

    def test_every_row_an_identity_row(self):
        s = self.solver()
        self.assertLess(self.error(s, constrain(self.free, range(self.n))), 1e-14)
        self.assertEqual(s.rows_left_out, 0)

    def test_a_row_released_brings_an_analysis(self):
        s = self.solver()
        self.assertLess(self.error(s, self.fixed), 1e-12)
        self.assertLess(self.error(s, constrain(self.free, self.nodes[1:])), 1e-12)
        self.assertEqual((self.reuse.STATS["analyses"], self.reuse.STATS["freed_reanalysed"]), (2, 1))
        self.assertEqual(s.rows_left_out, len(self.nodes) - 1)
        self.assertLess(self.error(s, self.free), 1e-12)
        self.assertEqual((self.reuse.STATS["analyses"], s.rows_left_out), (3, 0))
        # Constrained again: the rows stay in until the next analysis.
        self.assertLess(self.error(s, self.fixed), 1e-12)
        self.assertEqual((self.reuse.STATS["analyses"], s.rows_left_out), (3, 0))

    def test_anything_but_an_identity_row_brings_an_analysis(self):
        one = np.zeros((3, 3))
        one[1, 2] = 1e-9
        for name, triplets in {
            "in its row": set_block(self.fixed, 3, 7, one),
            "in its column": set_block(self.fixed, 7, 3, one),
            "on its diagonal block": set_block(self.fixed, 3, 3, one),
            "a diagonal that is not 1": set_block(self.fixed, 3, 3, np.eye(3)),
        }.items():
            with self.subTest(name):
                self.reuse.reset()
                s = self.solver()
                self.error(s, self.fixed)
                self.assertLess(self.error(s, triplets), 1e-12)
                self.assertEqual((self.reuse.STATS["analyses"], self.reuse.STATS["freed_reanalysed"]), (2, 1))
                self.assertEqual(s.rows_left_out, len(self.nodes) - 1)
                s.close()

    def test_a_nan_beside_a_row_left_out_is_not_lost(self):
        s = self.solver()
        self.error(s, self.fixed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with self.assertRaises(cudss.CudssNumericalError):
                self.error(s, set_block(self.fixed, 3, 7, np.full((3, 3), np.nan)))

    def test_zero_blocks_beside_it_do_not(self):
        s = self.solver()
        self.error(s, self.fixed)
        self.assertLess(self.error(s, set_block(self.fixed, 3, 9, np.zeros((3, 3)))), 1e-12)
        self.assertEqual(self.reuse.STATS["analyses"], 1)

    def test_contact_changes_with_rows_left_out(self):
        """A pair of a free and a constrained node, whose off-diagonal blocks
        are zeroed, and one of two free nodes outside the pattern."""
        s = self.solver()
        self.error(s, self.fixed)
        near_fixed = constrain(with_contact(self.free, [(3, 8)], 1.0), self.nodes)
        self.assertLess(self.error(s, near_fixed), 1e-12)
        self.assertEqual(self.reuse.STATS["analyses"], 1)
        free_pair = constrain(with_contact(self.free, [(2, 9)], 1.0), self.nodes)
        self.assertLess(self.error(s, free_pair), 1e-12)
        self.assertEqual((self.reuse.STATS["analyses"], self.reuse.STATS["freed_reanalysed"]), (2, 0))

    def test_carried_zero_blocks_do_not_bring_rows_back(self):
        s = self.solver()
        A = bsr(*self.fixed, self.n)
        carried = lambda: tuple(wp.array(a, dtype=wp.int32, device=DEVICE) for a in ([3, 2], [9, 9]))
        s.factor(with_zero_blocks(A, (carried,)))
        kept = self.n - len(self.nodes)
        self.assertEqual(s.held().shape, (3 * kept, 3 * kept))
        keys = s.keys.get()
        self.assertIn(2 * self.n + 9, keys)
        self.assertNotIn(3 * self.n + 9, keys)
        self.assertLess(self.error(s, constrain(with_contact(self.free, [(2, 9)], 1.0), self.nodes)), 1e-12)
        self.assertEqual(self.reuse.STATS["analyses"], 1, "the carried blocks took the pair in")

    def test_a_right_hand_side_not_finite_in_a_row_left_out(self):
        for rows in ("keep", "leave_out"):
            for bad in (np.nan, np.inf):
                for many in (False, True):
                    with self.subTest(rows=rows, bad=bad, many=many):
                        s = self.solver(constrained_rows=rows)
                        s.factor(bsr(*self.fixed, self.n))
                        b = np.stack([rhs(self.n)] * 2)
                        b[1, 3, 1] = bad
                        with self.assertRaises(cudss.CudssNumericalError):
                            if many:
                                s.back_solve_many(wp.array(b, dtype=wp.vec3d, device=DEVICE))
                            else:
                                s.back_solve(wp.array(b[1], dtype=wp.vec3d, device=DEVICE))

    def test_random_loads_with_every_kind_of_change(self):
        """Rows constrained and released, contact pairs, and the transpose,
        load after load on one solver, against dense solves."""
        rng = np.random.default_rng(0)
        for options in (dict(), dict(pattern_pad="keep_last"), dict(factor_dtype="float32", refine="auto")):
            with self.subTest(options=options):
                self.reuse.reset()
                s = self.solver(**options)
                for _ in range(15):
                    a, b = rng.choice(self.n, 2, replace=False)
                    pair = with_contact(self.free, [(int(a), int(b))], float(rng.choice([0.0, 1e-9, 1.0])))
                    nodes = set(rng.choice(self.n, rng.integers(0, 6), replace=False).tolist())
                    rows, cols, vals = constrain(pair, nodes)
                    if rng.random() < 0.5:
                        rows, cols, vals = cols, rows, np.transpose(vals, (0, 2, 1))
                    self.assertLess(self.error(s, (rows, cols, vals), many=int(rng.integers(0, 3))), 1e-9)
                self.assertGreater(self.reuse.STATS["freed_reanalysed"], 0)
                s.close()

    def test_fp64_factors_after_a_stall(self):
        """The two ways to FP64 factors of an FP32 solver, forced."""
        s = self.solver(factor_dtype="float32", refine="auto")
        self.error(s, self.fixed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", cudss.CudssFallbackWarning)
            s._fall_back("forced by a test")
        self.assertLess(self.error(s, self.fixed), 1e-12)
        self.assertLess(self.error(s, constrain(self.free, self.nodes[1:])), 1e-12)
        s.close()
        s = self.solver(factor_dtype="float32", refine="stagnation")
        self.error(s, self.fixed)
        M = s.held()
        b = s.cp.asarray(np.random.default_rng(1).standard_normal(M.shape[0]))
        y = cudss._redo_fp64(s, M, b)
        self.assertLess(float(abs(M @ y - b).max()), 1e-10)

    def test_the_gate_keeps_the_same_loads(self):
        record = {}
        for rows in ("keep", "leave_out"):
            self.reuse.reset()
            s = self.solver(constrained_rows=rows, analysis_gate=0.1, pattern_pad="keep_last")
            self.error(s, self.fixed)
            for pairs, size in (([(2, 9)], 1.0), ([(2, 9), (5, 10)], 1.0), ([(2, 9), (1, 8)], 1e-3)):
                small = with_contact(self.free, pairs[:1], 1.0)
                s.factor(bsr(*constrain(with_contact(small, pairs[1:], size), self.nodes), self.n))
            record[rows] = {k: self.reuse.STATS[k] for k in ("analyses", "gate_kept", "lazy_reanalysed")}
            self.assertGreater(record[rows]["gate_kept"], 0, "the gate acted")
            s.close()
        self.assertEqual(record["keep"], record["leave_out"])

    def test_the_levels_reach_cudss(self):
        for levels, read in ((None, 10), (cudss.ND_NLEVELS_MIN, 2), (12, 12), (cudss.ND_NLEVELS_MAX, 20)):
            with self.subTest(levels=levels), cudss_factors(nd_nlevels=levels):
                s = self.solver()
                self.assertLess(self.error(s, self.fixed), 1e-12)
                cudss.assert_pinned(s.solver)
                self.assertEqual(cudss.expected_config(s.solver)["ND_NLEVELS"], read)
                s.close()


@needs_cudss
class ARun(unittest.TestCase):
    def setUp(self):
        forget_solvers()

    def tearDown(self):
        forget_solvers()

    def solve(self, path, **options):
        from febio_warp.analysis.steps import build_system, run
        from febio_warp.io import read_feb
        from febio_warp.sensitivity.adjoint import parameter_gradient
        from febio_warp.solvers.linear import cudss_reuse

        forget_solvers()
        cudss_reuse.reset()
        contact = dict(beams="invariant", edge_contact="closest", contact_pattern="near") if path == SLID_BEAM else {}
        system = build_system(read_feb(path), device=DEVICE, **contact)
        results, states = run(system, keep_states=True, linear_solver="cudss-lazy", **options)
        left = max(s.rows_left_out for s in cudss_reuse._SOLVERS.values())
        rng = np.random.default_rng(0)
        weights = rng.standard_normal((system.n, 3))
        B = wp.array(rng.standard_normal((2, system.n, 3)), dtype=wp.vec3d, device=DEVICE)
        with cudss_factors(**options):
            gradients, _ = parameter_gradient(system, states[-1], weights, linear_solver="cudss-lazy")
            system.tangent(states[-1])
            A = system.constrained_matrix()
            many = cudss_reuse.solver_for(A, lazy=True)
            many.factor(A)
            X = many.back_solve_many(B).numpy()
        u = states[-1].u.numpy()
        return u, {k: np.asarray(v) for k, v in gradients.items()}, X, results.iterations, left

    def test_the_run_and_the_gradient_are_those_of_every_row(self):
        for path in (HEX_BLOCK, SLID_BEAM):
            with self.subTest(path.stem):
                u, gradients, X, iterations, none = self.solve(path)
                u1, gradients1, X1, iterations1, left = self.solve(path, constrained_rows="leave_out", nd_nlevels=11)
                self.assertEqual(none, 0)
                self.assertGreater(left, 0, "the input has nodes constrained in all three components")
                self.assertEqual(iterations1, iterations)
                np.testing.assert_allclose(u1, u, rtol=0.0, atol=1e-10 * abs(u).max())
                np.testing.assert_allclose(X1, X, rtol=0.0, atol=1e-9 * abs(X).max())
                self.assertTrue(any(abs(v).max() > 0.0 for v in gradients.values()))
                for key, want in gradients.items():
                    scale = max(abs(want).max(), 1e-300)
                    np.testing.assert_allclose(gradients1[key], want, rtol=0.0, atol=1e-8 * scale, err_msg=key)


if __name__ == "__main__":
    unittest.main()
