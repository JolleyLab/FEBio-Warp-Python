"""The analysis gate and padding of "cudss-lazy" (cudss.ANALYSIS_GATE,
cudss.PATTERN_PAD; cudss_reuse.LazyCudssSolver) and the count of
refine="stagnation" (cudss.STAGNATION_FP64_AFTER), as keys of a run:
`analysis_gate`, `pattern_pad` and `stagnation_fp64_after`.

What is covered:

    values      out-of-range values refused; a gate or a padding other than
                the defaults refused with a solver other than "cudss-lazy",
                a count with a refinement other than "stagnation"
    a run       the block of a run sets them for the run only; they are
                the first entries of the solvers' key; the log says them,
                and nothing for the defaults; the count moves a step to FP64
                factors after that many failed attempts
    gradients   refused while a gate above 0 is in force, and several
                right-hand sides on factors made with one; a padding alone
                is not refused, and (GPU) gives the adjoint and several
                right-hand sides of no padding
    presets     fp32-refine0-gated and its symmetric form expand to their
                keys; a key given over a preset, a registered preset and
                the command line are checked as the others are
    gate 0      (GPU) the defaults load the same pattern and the same
                matrix as the lazy rule did before the gate, to the last
                bit, and solve to the same bits in cuDSS's deterministic
                mode
    the gate    (GPU) a block outside the pattern under the gate times the
                contact is left out with no new analysis; one over it brings
                a new analysis and an exact solve; "keep_last" keeps the
                pattern before in the new one
    a failure   (GPU) a solver dropped after a failure is replaced by one
                that gates against the same first pattern
    a run       (GPU) the hex block with fp32-refine0-gated ends where
                fp64-lazy does, to FP32's accuracy, and says so in its log

The CPU tests need no GPU package; the GPU ones need nvmath-python, CuPy and
FEBIO_WARP_TEST_DEVICE=cuda:N.
"""

import contextlib
import io
import pathlib
import unittest
import warnings
from types import SimpleNamespace

import numpy as np
import warp as wp
import warp.sparse
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)
from test_cudss_failure import forget_solvers, needs_cudss

from febio_warp.__main__ import main
from febio_warp.analysis.choices import (
    _unregister_linear_preset,
    expand,
    linear_line,
    linear_settings,
    register_linear_preset,
)
from febio_warp.solvers.linear import cudss, warp_linear
from febio_warp.solvers.linear.warp_linear import check_cudss_factors, cudss_factors

ROOT = pathlib.Path(__file__).resolve().parents[1]
PRESSURE = ROOT / "references" / "single_element" / "hex8_pressure.feb"
HEX_BLOCK = ROOT / "references" / "small_meshes" / "hex_block.feb"
wp.config.quiet = True


class Values(unittest.TestCase):
    """Run anywhere: the checks of the three keys."""

    def test_out_of_range_values_are_refused(self):
        for gate, pad in ((-0.1, "none"), (float("nan"), "none"), (float("inf"), "none"), (True, "none")):
            with self.subTest(gate=gate), self.assertRaises(ValueError):
                cudss.check_gate(gate, pad)
        with self.assertRaisesRegex(ValueError, "pattern_pad"):
            cudss.check_gate(0.0, "keep_all")
        for count in (0, -1, 1.5, True, "2"):
            with self.subTest(count=count), self.assertRaises(ValueError):
                cudss.check_stagnation_fp64_after(count)
        cudss.check_gate(0, "none")
        cudss.check_gate(0.25, "keep_last")
        cudss.check_stagnation_fp64_after(1)

    def test_a_gate_needs_cudss_lazy(self):
        for method in ("cudss", "cudss-padded", "cudss-reuse", "direct", "auto"):
            with self.subTest(method=method):
                with self.assertRaisesRegex(ValueError, '"cudss-lazy"'):
                    check_cudss_factors(method, "float64", 0, analysis_gate=0.1)
                with self.assertRaisesRegex(ValueError, '"cudss-lazy"'):
                    cudss.check_lazy_options(method, 0, pattern_pad="keep_last")
                # The defaults, given, are not refused anywhere.
                cudss.check_lazy_options(method, 0, 0.0, "none")
        check_cudss_factors("cudss-lazy", "float32", 0, analysis_gate=0.1, pattern_pad="keep_last")

    def test_a_count_needs_refine_stagnation(self):
        for refine in (0, 1, "auto"):
            with self.subTest(refine=refine), self.assertRaisesRegex(ValueError, "stagnation"):
                check_cudss_factors("cudss-lazy", "float32", refine, stagnation_fp64_after=3)
        check_cudss_factors("cudss-lazy", "float32", "stagnation", stagnation_fp64_after=3)


class ARunsBlock(unittest.TestCase):
    """Run anywhere: what the block of a run sets, and what it refuses."""

    def setUp(self):
        cudss.reset_run_refinement()

    def tearDown(self):
        cudss.reset_run_refinement()

    def test_the_defaults_change_nothing(self):
        outside = cudss.settings_key()
        self.assertEqual(outside[:4], (None, "keep", 0.0, "none"))
        self.assertEqual(len(outside), cudss.SETTINGS_KEY_LENGTH)
        with cudss_factors() as label:
            self.assertEqual(cudss.gate_in_force(), (0.0, "none"))
            self.assertEqual(cudss.stagnation_fp64_after_in_force(), cudss.STAGNATION_FP64_AFTER)
            self.assertEqual(cudss.settings_key(), outside)
        self.assertEqual(label, "FP64 factors, no refinement")
        with cudss_factors("float32", 0, analysis_gate=0.0, pattern_pad="none") as label:
            self.assertEqual(cudss.settings_key()[2:4], (0.0, "none"))
        self.assertEqual(label, "FP32 factors, no refinement")

    def test_the_block_sets_them_for_the_run(self):
        with cudss_factors("float32", 0, analysis_gate=0.1, pattern_pad="keep_last") as label:
            self.assertEqual(cudss.gate_in_force(), (0.1, "keep_last"))
            self.assertEqual(cudss.settings_key()[2:4], (0.1, "keep_last"))
            self.assertEqual(cudss.settings_key()[-2:], ("float32", 0))
        self.assertEqual(cudss.gate_in_force(), (cudss.ANALYSIS_GATE, cudss.PATTERN_PAD))
        self.assertEqual(
            label, 'FP32 factors, no refinement, analysis gate 0.1, pattern pad "keep_last", exploration only'
        )
        with cudss_factors("float32", "stagnation", stagnation_fp64_after=3) as label:
            self.assertEqual(cudss.stagnation_fp64_after_in_force(), 3)
        self.assertTrue(label.endswith(", FP64 retries after 3 failed attempts"))
        self.assertEqual(cudss.stagnation_fp64_after_in_force(), cudss.STAGNATION_FP64_AFTER)
        with self.assertRaises(ValueError), cudss_factors(analysis_gate=-1.0):
            pass

    def test_the_count_moves_a_step_after_that_many_failures(self):
        for count in (1, 2, 3):
            with self.subTest(count=count), cudss_factors("float32", "stagnation", stagnation_fp64_after=count):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", cudss.CudssFallbackWarning)
                    moved = [cudss.attempt_failed("a test") for _ in range(4)]
                self.assertEqual(moved, [k == count for k in range(1, 5)])
                cudss.step_converged()
        with cudss_factors("float32", "stagnation", stagnation_fp64_after=10):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", cudss.CudssFallbackWarning)
                self.assertFalse(cudss.attempt_failed("a test"))
                self.assertTrue(cudss.attempt_failed("a test", last_retry=True), "the last retry always moves")

    def test_gradients_are_refused_while_a_gate_is_in_force(self):
        """A gate above 0 is refused, with or without the padding; the
        padding alone adds zero blocks only and is not."""
        cudss.refuse_gradient_without_pivoting("the adjoint solve")
        for options in (dict(analysis_gate=0.1), dict(analysis_gate=0.1, pattern_pad="keep_last")):
            with self.subTest(**options), cudss_factors("float64", 0, **options):
                with self.assertRaisesRegex(cudss.CudssNumericalError, "analysis_gate 0.1"):
                    cudss.refuse_gradient_without_pivoting("the adjoint solve")
        for options in (dict(analysis_gate=0.0, pattern_pad="none"), dict(pattern_pad="keep_last")):
            with self.subTest(**options), cudss_factors("float64", 0, **options):
                cudss.refuse_gradient_without_pivoting("the adjoint solve")

    def test_several_right_hand_sides_are_refused_on_gated_factors(self):
        def owner(gate, pad):
            return SimpleNamespace(
                solver=SimpleNamespace(pinned={"pivot": "AUTO"}), refine=0, analysis_gate=gate, pattern_pad=pad
            )

        for gate, pad in ((0.0, "none"), (0.0, "keep_last")):
            cudss.refuse_many_without_pivoting(owner(gate, pad))
            cudss.refuse_gradient_without_pivoting("a sensitivity", owner(gate, pad))
        for gate, pad in ((0.1, "none"), (0.1, "keep_last")):
            with self.subTest(gate=gate, pad=pad), self.assertRaisesRegex(cudss.CudssNumericalError, "analysis_gate"):
                cudss.refuse_many_without_pivoting(owner(gate, pad))
            with self.assertRaises(cudss.CudssNumericalError):
                cudss.refuse_gradient_without_pivoting("a sensitivity", owner(gate, pad))


class Presets(unittest.TestCase):
    """Run anywhere: the gated presets and the keys beside a preset."""

    def test_the_gated_presets(self):
        gated = expand("fp32-refine0-gated")
        self.assertEqual(
            {k: gated[k] for k in ("linear_solver", "factor_dtype", "refine", "analysis_gate", "pattern_pad")},
            {
                "linear_solver": "cudss-lazy",
                "factor_dtype": "float32",
                "refine": 0,
                "analysis_gate": 0.1,
                "pattern_pad": "keep_last",
            },
        )
        self.assertEqual(expand("fp32-refine0-gated-symmetric"), {**gated, "symmetric": True})
        for name in ("fp64", "fp64-lazy"):
            values = expand(name)
            self.assertEqual(
                (values["analysis_gate"], values["pattern_pad"], values["stagnation_fp64_after"]), (None, None, None)
            )
        settings = linear_settings("fp32-refine0-gated")
        settings.check_factors("newton")
        self.assertEqual(settings.run_arguments()["analysis_gate"], 0.1)

    def test_a_key_over_a_preset(self):
        settings = linear_settings("fp64-lazy", {"analysis_gate": 0.05})
        self.assertEqual(settings.overrides, (("analysis_gate", 0.05),))
        settings.check_factors("newton")
        with self.assertRaisesRegex(ValueError, '"cudss-lazy"'):
            linear_settings("fp64", {"analysis_gate": 0.05}).check_factors("newton")
        with self.assertRaisesRegex(ValueError, '"cudss-lazy"'):
            linear_settings("fp32-refine0-gated", {"linear_solver": "cudss"}).check_factors("newton")
        with self.assertRaisesRegex(ValueError, '"cudss-lazy"'):
            linear_settings("fp32-refine0-gated").check_factors("reuse")
        with self.assertRaisesRegex(ValueError, "stagnation"):
            linear_settings("fp32-refine1", {"stagnation_fp64_after": 3}).check_factors("newton")
        linear_settings("fp32-stagnation-symmetric", {"stagnation_fp64_after": 3}).check_factors("newton")
        with self.assertRaises(ValueError):
            linear_settings("fp64-lazy", {"pattern_pad": "all"})
        with self.assertRaises(ValueError):
            linear_settings(None, {"stagnation_fp64_after": 0})

    def test_a_registered_preset_is_checked(self):
        self.addCleanup(_unregister_linear_preset, "gatetest-screen")
        with self.assertRaisesRegex(ValueError, '"cudss-lazy"'):
            register_linear_preset(
                "gatetest-screen", "fp64", {"analysis_gate": 0.2}, status="exploration only", when="a test"
            )
        register_linear_preset(
            "gatetest-screen", "fp64-lazy", {"analysis_gate": 0.2}, status="exploration only", when="a test"
        )
        self.assertEqual(expand("gatetest-screen")["analysis_gate"], 0.2)

    def test_the_line_of_the_log(self):
        settings = linear_settings("fp32-refine0-gated")
        line = linear_line(settings, "cudss-lazy", "float32", 0, analysis_gate=0.1, pattern_pad="keep_last")
        self.assertIn('analysis gate 0.1, pattern pad "keep_last"', line)
        self.assertTrue(line.startswith("linear preset: fp32-refine0-gated, exploration only"))
        self.assertEqual(line.count("exploration only"), 1, "said once, by the preset's label")
        line = linear_line(linear_settings(None), "cudss-lazy", "float64", 0, analysis_gate=0.1)
        self.assertIn("analysis gate 0.1, exploration only", line)
        # The defaults add nothing: the line of fp64-lazy is as before.
        lazy = linear_settings("fp64-lazy")
        self.assertEqual(
            linear_line(lazy, "cudss-lazy", "float64", 0, analysis_gate=0.0, pattern_pad="none"),
            linear_line(lazy, "cudss-lazy", "float64", 0),
        )
        self.assertNotIn("gate", linear_line(lazy, "cudss-lazy", "float64", 0))

    def test_the_command_line_refuses_a_gate_without_cudss_lazy(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["run", str(PRESSURE), "--linear-solver", "direct", "--analysis-gate", "0.1"])
        self.assertEqual(code, 2)
        self.assertIn('"cudss-lazy"', out.getvalue())
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["run", str(PRESSURE), "--linear-preset", "fp64", "--stagnation-fp64-after", "3"])
        self.assertEqual(code, 2)
        self.assertIn("stagnation", out.getvalue())


# -- on a GPU ------------------------------------------------------------------


def bsr(rows, cols, vals, n):
    return warp.sparse.bsr_from_triplets(
        n,
        n,
        wp.array(rows, dtype=wp.int32, device=DEVICE),
        wp.array(cols, dtype=wp.int32, device=DEVICE),
        wp.array(np.array(vals), dtype=wp.mat33d, device=DEVICE),
        prune_numerical_zeros=False,
    )


def structural(n=12, seed=0):
    """Triplets of a non-symmetric, diagonally dominant block matrix: the
    pattern every later matrix keeps."""
    rng = np.random.default_rng(seed)
    rows, cols, vals = [], [], []
    for i in range(n):
        for j in sorted({i, (i + 1) % n, (i + 5) % n}):
            rows.append(i)
            cols.append(j)
            vals.append(rng.normal(size=(3, 3)) + (10.0 * np.eye(3) if i == j else 0.0))
    return rows, cols, vals


def with_contact(base, pairs, scale):
    """The structural triplets plus blocks at `pairs`, times `scale`."""
    rows, cols, vals = (list(x) for x in base)
    rng = np.random.default_rng(7)
    for i, j in pairs:
        rows.append(i)
        cols.append(j)
        vals.append(scale * rng.normal(size=(3, 3)))
    return rows, cols, vals


def dense(rows, cols, vals, n):
    K = np.zeros((3 * n, 3 * n))
    for r, c, v in zip(rows, cols, vals):
        K[3 * r : 3 * r + 3, 3 * c : 3 * c + 3] += v
    return K


def rhs(n, seed=1):
    return np.random.default_rng(seed).normal(size=(n, 3))


def lazy_before_the_gate():
    """LazyCudssSolver as it was before the gate, its `_load` word for word:
    the reference of "gate 0 is the lazy rule, to the last bit"."""
    from febio_warp.solvers.linear.cudss_reuse import STATS, PaddedCudssSolver

    class Before(PaddedCudssSolver):
        def _load(self, A) -> None:
            cp = self.cp
            keys, nnz = self._block_keys(A)
            values = cp.asarray(A.values)[:nnz]
            if self.keys is None:
                self._plan(cp.unique(keys))
            position = cp.searchsorted(self.keys, keys)
            inside = position < self.keys.shape[0]
            inside &= self.keys[cp.minimum(position, self.keys.shape[0] - 1)] == keys
            keep = None
            if not bool(inside.all()):
                if bool(cp.any(values[~inside] != 0.0)):
                    self._plan(cp.unique(keys))
                    position = cp.searchsorted(self.keys, keys)
                    STATS["lazy_reanalysed"] += 1
                else:
                    keep = inside
                    STATS["lazy_kept"] += 1
            self.blocks[...] = 0.0
            if keep is None:
                self.blocks[position] = values
            else:
                self.blocks[position[keep]] = values[keep]
            self._finish_load()

    return Before


@needs_cudss
class GateZero(unittest.TestCase):
    """Gate 0 and no padding: the lazy rule, to the last bit."""

    n = 12

    def setUp(self):
        forget_solvers()
        self.saved = cudss.DETERMINISTIC
        cudss.DETERMINISTIC = True  # so that two solvers' solves can be compared bit for bit

    def tearDown(self):
        cudss.DETERMINISTIC = self.saved
        forget_solvers()

    def test_gate_zero_is_the_lazy_rule_bit_for_bit(self):
        from febio_warp.solvers.linear import cudss_reuse

        base = structural(self.n)
        sequence = [
            base,
            with_contact(base, [(0, 7)], 0.0),  # zero blocks outside: kept
            with_contact(base, [(0, 7), (3, 9)], 1.0),  # nonzero: a new analysis
            with_contact(base, [(0, 7), (3, 9)], 1.0e-6),  # small, inside the pattern now
            with_contact(base, [(2, 10)], 1.0e-6),  # small, outside: a new analysis with gate 0
            base,  # back to the structure: kept (inside the pattern)
        ]
        device = wp.get_device(DEVICE)
        b = wp.array(rhs(self.n), dtype=wp.vec3d, device=DEVICE)
        made = {
            "before": lambda: lazy_before_the_gate()(self.n, device),
            "default": lambda: cudss_reuse.LazyCudssSolver(self.n, device),
            "gate 0": lambda: cudss_reuse.LazyCudssSolver(self.n, device, analysis_gate=0.0, pattern_pad="none"),
        }
        record = {}
        for name, make in made.items():
            cudss_reuse.reset()
            solver = make()
            steps = []
            for triplets in sequence:
                solver.factor(bsr(*triplets, self.n))
                x = solver.back_solve(b).numpy()
                steps.append((solver.keys.get(), solver.factored_matrix.data.get(), x))
            record[name] = (steps, cudss_reuse.STATS["analyses"], cudss_reuse.STATS["lazy_kept"])
            self.assertEqual(cudss_reuse.STATS["gate_kept"], 0)
            solver.close()
        before_steps, before_analyses, before_kept = record["before"]
        self.assertEqual(before_analyses, 3)
        for name in ("default", "gate 0"):
            steps, analyses, kept = record[name]
            self.assertEqual((analyses, kept), (before_analyses, before_kept), name)
            for k, (step, reference) in enumerate(zip(steps, before_steps)):
                for what, a, r in zip(("pattern", "matrix", "solution"), step, reference):
                    with self.subTest(solver=name, matrix=k, what=what):
                        self.assertEqual(a.dtype, r.dtype)
                        self.assertTrue(np.array_equal(a, r), f"{what} differs from the lazy rule's")


@needs_cudss
class TheGate(unittest.TestCase):
    n = 12

    def setUp(self):
        forget_solvers()
        cudss.reset_run_refinement()
        self.base = structural(self.n)

    def tearDown(self):
        forget_solvers()
        cudss.reset_run_refinement()

    def solver(self, **options):
        from febio_warp.solvers.linear import cudss_reuse

        return cudss_reuse.LazyCudssSolver(self.n, wp.get_device(DEVICE), **options)

    def solve(self, solver, triplets):
        b = rhs(self.n)
        solver.factor(bsr(*triplets, self.n))
        x = solver.back_solve(wp.array(b, dtype=wp.vec3d, device=DEVICE)).numpy()
        expected = np.linalg.solve(dense(*triplets, self.n), b.reshape(-1)).reshape(-1, 3)
        return np.abs(x - expected).max() / np.abs(expected).max()

    def test_the_gate_keeps_and_redoes_the_analysis(self):
        from febio_warp.solvers.linear import cudss_reuse

        contact = with_contact(self.base, [(0, 7), (3, 9)], 1.0)
        s = self.solver(analysis_gate=0.1, pattern_pad="keep_last")
        # The first matrix has no contact: its pattern is the structure, and
        # what lies outside it is contact. Contact then brings an analysis.
        self.solve(s, self.base)
        self.assertLess(self.solve(s, contact), 1e-12)
        self.assertEqual((cudss_reuse.STATS["gate_kept"], cudss_reuse.STATS["lazy_reanalysed"]), (0, 1))
        # A small block at a new place, under the gate times the contact: left out.
        error = self.solve(s, with_contact(contact, [(2, 10)], 1e-3))
        self.assertEqual((cudss_reuse.STATS["gate_kept"], cudss_reuse.STATS["lazy_reanalysed"]), (1, 1))
        self.assertGreater(error, 1e-12)  # the matrix factored is not A ...
        self.assertLess(error, 1e-2)  # ... but close to it
        record = cudss.run_refinement()
        self.assertEqual(record["gate_kept"], 1)
        self.assertGreater(record["gate_ratio_max"], 0.0)
        self.assertLessEqual(record["gate_ratio_max"], 0.1)
        self.assertIn("1 loads kept their analysis", cudss.gate_summary())
        # A large one: a new analysis, exact again; keep_last holds the old pattern.
        before = s.keys.copy()
        self.assertLess(self.solve(s, with_contact(contact, [(4, 11)], 5.0)), 1e-12)
        self.assertEqual(cudss_reuse.STATS["lazy_reanalysed"], 2)
        self.assertTrue(bool(s.cp.isin(before, s.keys).all()))

    def test_keep_last_unites_once(self):
        s = self.solver(pattern_pad="keep_last")
        first = with_contact(self.base, [(0, 7)], 1.0)
        second = with_contact(self.base, [(3, 9)], 1.0)
        third = with_contact(self.base, [(4, 11)], 1.0)
        key = lambda i, j: i * self.n + j
        self.solve(s, self.base)
        for triplets in (first, second, third):
            self.assertLess(self.solve(s, triplets), 1e-12)
        keys = set(s.keys.get().tolist())
        # The third pattern with the second's own, not the first's: once, not accumulated.
        self.assertIn(key(4, 11), keys)
        self.assertIn(key(3, 9), keys)
        self.assertNotIn(key(0, 7), keys)

    def test_without_padding_the_new_pattern_is_the_matrix_own(self):
        s = self.solver(analysis_gate=0.1)
        self.solve(s, self.base)
        self.solve(s, with_contact(self.base, [(0, 7)], 1.0))
        self.solve(s, with_contact(self.base, [(3, 9)], 1.0))
        keys = set(s.keys.get().tolist())
        self.assertNotIn(0 * self.n + 7, keys)

    def test_several_right_hand_sides(self):
        B = wp.array(np.stack([rhs(self.n, 2), rhs(self.n, 3)]), dtype=wp.vec3d, device=DEVICE)
        for options, allowed in (
            (dict(), True),
            (dict(analysis_gate=0.0, pattern_pad="none"), True),
            (dict(analysis_gate=0.1), False),
            (dict(pattern_pad="keep_last"), True),
            (dict(analysis_gate=0.1, pattern_pad="keep_last"), False),
        ):
            with self.subTest(**options):
                s = self.solver(**options)
                s.factor(bsr(*self.base, self.n))
                if allowed:
                    self.assertEqual(s.back_solve_many(B).shape, (2, self.n))
                else:
                    with self.assertRaisesRegex(cudss.CudssNumericalError, "analysis_gate"):
                        s.back_solve_many(B)
                s.close()

    def test_the_cache_keys_and_a_replacement_after_a_failure(self):
        from febio_warp.solvers.linear import cudss_reuse

        rows, cols, vals = self.base
        singular = (rows, cols, [np.zeros((3, 3)) if r == 3 or c == 3 else v for r, c, v in zip(rows, cols, vals)])
        b = wp.array(rhs(self.n), dtype=wp.vec3d, device=DEVICE)
        with cudss_factors("float32", 0, analysis_gate=0.1, pattern_pad="keep_last"):
            A = bsr(*self.base, self.n)
            first = cudss_reuse.solver_for(A, lazy=True)
            self.assertEqual((first.analysis_gate, first.pattern_pad), (0.1, "keep_last"))
            key = next(k for k, v in cudss_reuse._SOLVERS.items() if v is first)
            self.assertEqual(key[3:7], (None, "keep", 0.1, "keep_last"))
            first.factor(A)
            first.back_solve(b)
            first_keys = first.first_keys.copy()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # the perturbed pivots (cudss.CudssPivotWarning)
                with self.assertRaises(cudss.CudssNumericalError):
                    zero_row = bsr(*singular, self.n)
                    solver = cudss_reuse.solver_for(zero_row, lazy=True)
                    solver.factor(zero_row)
                    solver.back_solve(b)
            self.assertNotIn(first, cudss_reuse._SOLVERS.values())
            second = cudss_reuse.solver_for(A, lazy=True)
            self.assertIsNot(second, first)
            self.assertTrue(bool((second.first_keys == first_keys).all()), "the gate's reference as before")
        with cudss_factors("float32", 0, analysis_gate=0.2, pattern_pad="keep_last"):
            other = cudss_reuse.solver_for(A, lazy=True)
            self.assertIsNot(other, second, "another gate, another solver")
            self.assertEqual(other.analysis_gate, 0.2)
        with cudss_factors("float32", 0):
            plain = cudss_reuse.solver_for(A, lazy=True)
            self.assertEqual((plain.analysis_gate, plain.pattern_pad, plain.first_keys), (0.0, "none", None))


@needs_cudss
class PaddingKeepsGradients(unittest.TestCase):
    """pattern_pad="keep_last" with a gate of 0 adds zero blocks only: on E5
    (a beam sliding over a plate, edge contact on the pairs' pattern, which
    changes as it slides: three analyses) the adjoint gradient of a fixed weighting of the
    end displacement and several right-hand sides on the end tangent are
    those of no padding to round-off. That the gradient itself is right is
    checked against differences elsewhere (test_contact_pattern.py,
    Gradients, and the tests it names)."""

    CASE = ROOT / "references" / "small_problems" / "inputs" / "es_e5_beam_slid_tol_0p3.feb"

    def setUp(self):
        forget_solvers()

    def tearDown(self):
        forget_solvers()

    def solve(self, pad):
        from febio_warp.analysis.steps import build_system, run
        from febio_warp.io import read_feb
        from febio_warp.sensitivity.adjoint import parameter_gradient
        from febio_warp.solvers.linear import cudss_reuse

        forget_solvers()
        system = build_system(
            read_feb(self.CASE), device=DEVICE, beams="invariant", edge_contact="closest", contact_pattern="pairs"
        )
        rng = np.random.default_rng(0)
        weights = rng.standard_normal((system.n, 3))
        B = wp.array(rng.standard_normal((2, system.n, 3)), dtype=wp.vec3d, device=DEVICE)
        with cudss_factors("float64", 0, pattern_pad=pad):
            _, states = run(system, keep_states=True, linear_solver="cudss-lazy")
            (solver,) = [s for s in cudss_reuse._SOLVERS.values() if getattr(s, "pattern_pad", None) == pad]
            blocks = int(solver.keys.shape[0])
            gradients, _ = parameter_gradient(system, states[-1], weights, linear_solver="cudss-lazy")
            system.tangent(states[-1])
            A = system.constrained_matrix()
            many = cudss_reuse.solver_for(A, lazy=True)
            many.factor(A)
            X = many.back_solve_many(B).numpy()
        return {key: np.asarray(value) for key, value in gradients.items()}, X, blocks

    def test_the_adjoint_and_several_right_hand_sides_of_no_padding(self):
        want, X_want, blocks_want = self.solve("none")
        got, X_got, blocks_got = self.solve("keep_last")
        self.assertGreater(blocks_got, blocks_want, "the padding added blocks: the pattern changed in the run")
        self.assertEqual(set(got), set(want))
        self.assertTrue(any(abs(v).max() > 0.0 for v in want.values()), "a gradient that is not zero")
        for key in want:
            scale = max(abs(want[key]).max(), 1e-300)
            np.testing.assert_allclose(got[key], want[key], rtol=0.0, atol=1e-9 * scale, err_msg=key)
        np.testing.assert_allclose(X_got, X_want, rtol=0.0, atol=1e-9 * abs(X_want).max())


@needs_cudss
class ARun(unittest.TestCase):
    def setUp(self):
        forget_solvers()

    def tearDown(self):
        forget_solvers()

    def test_the_hex_block_with_the_gated_preset(self):
        from febio_warp.analysis.steps import build_system, run
        from febio_warp.io import read_feb

        ends, logs = {}, {}
        for preset in ("fp64-lazy", "fp32-refine0-gated"):
            settings = linear_settings(preset)
            system = build_system(read_feb(HEX_BLOCK), device=DEVICE, contact_pattern=settings.contact_pattern)
            system.linear_settings = settings
            lines = []
            _, states = run(system, keep_states=True, log=lines.append, **settings.run_arguments())
            ends[preset], logs[preset] = states[-1].u.numpy(), lines
        reference = ends["fp64-lazy"]
        self.assertGreater(np.abs(reference).max(), 0.0)
        np.testing.assert_allclose(ends["fp32-refine0-gated"], reference, rtol=0, atol=1e-5 * np.abs(reference).max())
        said = "\n".join(str(line) for line in logs["fp32-refine0-gated"])
        self.assertIn('analysis gate 0.1, pattern pad "keep_last", exploration only', said)
        self.assertNotIn("analysis gate", "\n".join(str(line) for line in logs["fp64-lazy"]))
        self.assertTrue(warp_linear.cudss_installed())


if __name__ == "__main__":
    unittest.main()
