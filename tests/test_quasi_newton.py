# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FEBio's quasi-Newton strategy (solvers/nonlinear/newton.py) on small
systems, apart from any model.

    solve     the two loops around a back substitution give the solve with
              the explicitly updated inverse, and the update satisfies the
              secant equation
    broyden   the same for FEBio's Broyden strategy on a matrix that is not
              symmetric: Broyden's update of the inverse, and FEBio's
              buffer
    buffer    the update pairs are stored, cycled and counted as in FEBio's
              BFGSSolver (a transcription of its loops is the reference)
    rules     when an update is refused so that the stiffness is reformed:
              max_ups 0, the count at max_ups - 1, cmax
    step      what a strategy carries from one time step to the next: the
              reformation at the start of a step, and after a failed step
    settings  the strategy and its settings as read from an input
    febio     small inputs of references/small_problems with BFGS and with
              Broyden, ten updates between reformations, and with modified
              Newton: FEBio's iterations and reformations step by step

Runs against the FEBio test suite's stored counts are in test_febio_suite.py.
"""

import json
import pathlib
import unittest

import numpy as np
import warp as wp
import warp.sparse
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import FEBIO_4_13
from febio_warp.analysis.steps import build_system, run
from febio_warp.assembly.system import SolveError
from febio_warp.io import read_feb
from febio_warp.model.model import Record
from febio_warp.solvers.linear.warp_linear import dense, factor
from febio_warp.solvers.nonlinear import newton
from febio_warp.solvers.nonlinear.newton import (
    BFGS,
    Broyden,
    FullNewton,
    ModifiedNewton,
    NewtonSettings,
    solve_step,
    strategy_from_settings,
)

N = 8  # entries of three components each


def spd_matrix(seed=0, shift=8.0):
    """A symmetric positive definite matrix of 3x3 blocks on the test device."""
    rng = np.random.default_rng(seed)
    rows, cols, vals = [], [], []
    for i in range(N):
        for j in (i, (i + 1) % N, (i + 3) % N):
            block = 0.5 * rng.normal(size=(3, 3))
            if i == j:
                block = block + block.T + shift * np.eye(3)
                rows.append(i), cols.append(j), vals.append(block)
            else:
                rows.extend((i, j)), cols.extend((j, i)), vals.extend((block, block.T))
    A = warp.sparse.bsr_from_triplets(
        N,
        N,
        wp.array(rows, dtype=wp.int32, device=DEVICE),
        wp.array(cols, dtype=wp.int32, device=DEVICE),
        wp.array(np.array(vals), dtype=wp.mat33d, device=DEVICE),
        prune_numerical_zeros=False,
    )
    K = dense(A)
    assert np.linalg.eigvalsh(K).min() > 1.0
    return A, K


def nearby(K, seed=1, size=0.1):
    """K with a symmetric change of a few percent, still positive definite."""
    P = np.random.default_rng(seed).normal(size=K.shape)
    return K + size * (P + P.T)


def vec(x):
    return wp.array(np.asarray(x).reshape(N, 3), dtype=wp.vec3d, device=DEVICE)


def settings(**values):
    s = NewtonSettings()
    for k, v in values.items():
        setattr(s, k, v)
    return s


class FebioBfgs:
    """BFGSSolver::Update and SolveEquations, transcribed loop for loop from
    FEBio (FECore/BFGSSolver.cpp at e4df3f8) with a dense inverse standing
    in for the linear solver. The reference the device version is held to."""

    def __init__(self, Kinv, max_ups, buffer, cycle, cmax):
        self.Kinv, self.maxups, self.cycle, self.cmax = Kinv, max_ups, cycle, cmax
        self.buf = buffer if buffer > 0 else max_ups
        self.V = np.zeros((self.buf, Kinv.shape[0]))
        self.W = np.zeros((self.buf, Kinv.shape[0]))
        self.nups = 0

    def update(self, s, ui, R0, R1):
        if self.maxups == 0:
            return False
        if self.nups >= self.maxups - 1:
            return False
        D, G, H = s * ui, R0 - R1, R0 * s
        dg, dh = D @ G, D @ H
        c = np.sqrt(abs(dg / dh))
        if c > self.cmax:
            return False
        n = self.nups % self.buf
        if self.nups < self.buf or self.cycle:
            self.V[n] = -H * c - G
            self.W[n] = D / dg
        self.nups += 1
        return True

    def solve(self, b):
        tmp = b.copy()
        nups = min(self.nups, self.buf)
        n0 = self.nups % self.buf if (self.nups > self.buf and self.cycle) else 0
        for i in range(nups - 1, -1, -1):
            n = (n0 + i) % self.buf
            tmp += self.V[n] * (self.W[n] @ tmp)
        x = self.Kinv @ tmp
        for i in range(nups):
            n = (n0 + i) % self.buf
            x += self.W[n] * (self.V[n] @ x)
        return x


class FebioBroyden:
    """FEBroydenStrategy::Update and SolveEquations, transcribed loop for
    loop from FEBio (FECore/FEBroydenStrategy.cpp at e4df3f8), with a dense
    inverse standing in for the linear solver."""

    def __init__(self, Kinv, max_ups, buffer, cycle):
        self.Kinv, self.maxups, self.cycle = Kinv, max_ups, cycle
        self.buf = buffer if buffer > 0 else max_ups
        n = Kinv.shape[0]
        self.R, self.D, self.rho = np.zeros((self.buf, n)), np.zeros((self.buf, n)), np.zeros(self.buf)
        self.q = np.zeros(n)
        self.nups = 0
        self.new_step = True

    def update(self, s, ui, R0, R1):
        if self.maxups == 0:
            return False
        if self.nups >= self.maxups - 1:
            return False
        self.q = self.Kinv @ R1
        if self.nups < self.buf or self.cycle:
            nups = self.buf - 1 if self.nups >= self.buf else self.nups
            n0 = (self.nups + 1) % self.buf if self.nups >= self.buf else 0
            n1 = self.nups % self.buf if self.nups >= self.buf else self.nups
            for j in range(nups):
                n = (n0 + j) % self.buf
                g = self.rho[n] * (self.D[n] @ self.q)
                self.q += g * (self.D[n] - self.R[n])
            self.R[n1] = self.q - ui
            self.D[n1] = -s * ui
            self.rho[n1] = 1.0 / (self.D[n1] @ self.R[n1])
        self.nups += 1
        return True

    def solve(self, b):
        if self.nups == 0:
            self.new_step = False
            return self.Kinv @ b
        nups = min(self.nups, self.buf)
        n0, n1 = 0, nups - 1
        if self.nups > self.buf and self.cycle:
            n0, n1 = self.nups % self.buf, (self.nups - 1) % self.buf
        if self.new_step:
            self.q = self.Kinv @ b
            for j in range(nups - 1):
                n = (n0 + j) % self.buf
                g = self.rho[n] * (self.D[n] @ self.q)
                self.q += g * (self.D[n] - self.R[n])
            self.new_step = False
        rho = (self.D[n1] @ self.q) * self.rho[n1]
        return self.q + rho * (self.D[n1] - self.R[n1])


def iterate(strategy, reference, K_true, b, count):
    """Quasi-Newton iterations on the linear problem R(u) = b - K_true u with
    the factors the strategy holds, the same in the reference. Yields, after
    each update, (accepted here, accepted in the reference, D, G)."""
    u = np.zeros(3 * N)
    R0 = b - K_true @ u
    for k in range(count):
        du, _ = strategy.solve(vec(R0))
        du = du.numpy().reshape(-1)
        np.testing.assert_allclose(du, reference.solve(R0), rtol=1e-9, atol=1e-12 * abs(du).max())
        s = 1.0 if k % 2 == 0 else 0.6  # a line search that sometimes shortens the step
        u = u + s * du
        R1 = b - K_true @ u
        mine = strategy.update(s, vec(s * du), vec(R0), vec(R1), vec(du))
        theirs = reference.update(s, du, R0, R1)
        yield mine, theirs, s * du, R0 - R1
        R0 = R1


class Solve(unittest.TestCase):
    def setUp(self):
        self.A, self.K = spd_matrix()
        # The matrix of the problem is a nearby one: the factors are those
        # of an older tangent, which is what the updates correct.
        self.K_true = nearby(self.K)
        self.b = np.random.default_rng(2).normal(size=3 * N)

    def strategy(self, **values):
        s = settings(**values)
        strategy = BFGS(s, "direct")
        strategy.factors = factor(self.A, "direct")
        reference = FebioBfgs(np.linalg.inv(self.K), s.max_ups, s.max_buffer_size, s.cycle_buffer, s.cmax)
        return strategy, reference

    def test_the_two_loops_are_the_solve_with_the_updated_inverse(self):
        strategy, reference = self.strategy()
        Kinv = np.linalg.inv(self.K)
        H = Kinv.copy()  # the inverse, updated explicitly in product form
        eye = np.eye(3 * N)
        for mine, theirs, D, G in iterate(strategy, reference, self.K_true, self.b, 6):
            self.assertTrue(mine and theirs)
            k = strategy.nups - 1
            v, w = strategy.V.numpy()[k].reshape(-1), strategy.W.numpy()[k].reshape(-1)
            H = (eye + np.outer(w, v)) @ H @ (eye + np.outer(v, w))
            # The secant equation of a quasi-Newton update: the updated
            # inverse maps the change of the residual to the step taken.
            # (With D . G / D . H negative it would map to minus the step:
            # FEBio takes the absolute value under the root. Not so here.)
            self.assertGreater(D @ G, 0.0)
            np.testing.assert_allclose(H @ G, D, rtol=1e-9, atol=1e-12 * abs(D).max())
            # And the two loops apply exactly that inverse.
            probe = np.random.default_rng(10 + k).normal(size=3 * N)
            x, _ = strategy.solve(vec(probe))
            np.testing.assert_allclose(x.numpy().reshape(-1), H @ probe, rtol=1e-9, atol=1e-12)
        self.assertEqual(strategy.nups, 6)

    def test_the_inner_products_of_a_solve_are_kept_on_the_device(self):
        """A solve writes each inner product into the strategy's device
        array and reads it there. After a solve the array holds, pair by
        pair, the numbers of FEBio's two loops: (w . tmp) on the way in,
        (v . x) on the way out."""
        strategy, reference = self.strategy()
        for _ in iterate(strategy, reference, self.K_true, self.b, 5):
            pass
        self.assertEqual(strategy.coefficients.device, wp.get_device(DEVICE))
        x, _ = strategy.solve(vec(self.b))
        V, W = strategy.V.numpy().reshape(strategy.buffer, -1), strategy.W.numpy().reshape(strategy.buffer, -1)
        pairs, expected, tmp = strategy._pairs(), [], self.b.copy()
        for k in reversed(pairs):
            expected.append(W[k] @ tmp)
            tmp = tmp + expected[-1] * V[k]
        y = np.linalg.solve(self.K, tmp)
        for k in pairs:
            expected.append(V[k] @ y)
            y = y + expected[-1] * W[k]
        self.assertEqual(len(pairs), 5)
        scale = abs(np.array(expected)).max()
        np.testing.assert_allclose(
            strategy.coefficients.numpy()[: len(expected)], expected, rtol=1e-9, atol=1e-12 * scale
        )
        np.testing.assert_allclose(x.numpy().reshape(-1), y, rtol=1e-9, atol=1e-12 * abs(y).max())

    def test_without_updates_it_is_the_back_substitution(self):
        strategy, _ = self.strategy()
        x, iterations = strategy.solve(vec(self.b))
        np.testing.assert_allclose(x.numpy().reshape(-1), np.linalg.solve(self.K, self.b), rtol=1e-10)
        self.assertEqual(iterations, 1)

    def test_the_buffer_cycles_as_febio_does(self):
        """A buffer of 3 with max_ups 9: from the fourth update on, the
        oldest pair is overwritten and the loops start at the oldest left."""
        strategy, reference = self.strategy(max_ups=9, max_buffer_size=3)
        for mine, theirs, _, _ in iterate(strategy, reference, self.K_true, self.b, 8):
            self.assertEqual(mine, theirs)
            self.assertEqual(strategy.nups, reference.nups)
            # A dozen operations on numbers of order one, on the device and
            # in NumPy: 1e-9 relative, with a floor for entries near zero.
            np.testing.assert_allclose(strategy.V.numpy().reshape(3, -1), reference.V, rtol=1e-9, atol=1e-12)
            np.testing.assert_allclose(strategy.W.numpy().reshape(3, -1), reference.W, rtol=1e-9, atol=1e-12)
        self.assertEqual(strategy.nups, 8)
        self.assertEqual(strategy._pairs(), [2, 0, 1])  # oldest first: update 6, 7, 8

    def test_without_cycling_later_updates_are_counted_and_not_stored(self):
        strategy, reference = self.strategy(max_ups=9, max_buffer_size=3, cycle_buffer=False)
        kept = None
        for mine, theirs, _, _ in iterate(strategy, reference, self.K_true, self.b, 6):
            self.assertEqual(mine, theirs)
            if strategy.nups == 3:
                kept = strategy.V.numpy().copy()
        self.assertEqual(strategy.nups, 6)
        # Exact: the buffer was not written to, so this compares stored
        # numbers with a copy of themselves, not two computations.
        np.testing.assert_array_equal(strategy.V.numpy(), kept)
        self.assertEqual(strategy._pairs(), [0, 1, 2])


class BroydenSolve(unittest.TestCase):
    def setUp(self):
        # Not symmetric, as the stiffness of the inputs that ask for Broyden.
        self.A, K = spd_matrix()
        skew = np.random.default_rng(5).normal(size=K.shape)
        self.K = K  # the matrix the factors are of
        self.K_true = K + 0.1 * (skew - skew.T) + 0.05 * (skew + skew.T)
        self.b = np.random.default_rng(2).normal(size=3 * N)

    def strategy(self, **values):
        s = settings(qn_method="Broyden", **values)
        strategy = strategy_from_settings(s, "direct")
        self.assertIsInstance(strategy, Broyden)
        strategy.factors = factor(self.A, "direct")
        strategy.begin_step(s)
        strategy.new_step = False  # as after the first solve of a step, which `iterate` makes
        reference = FebioBroyden(np.linalg.inv(self.K), s.max_ups, s.max_buffer_size, s.cycle_buffer)
        return strategy, reference

    def test_the_solve_is_broydens_update_of_the_inverse(self):
        """With H the inverse before an update, d the step taken and G the
        change of the residual: H_new = H + (d - H G) d^T H / (d^T H G),
        which maps G to d. The solve after an update is H_new R1."""
        strategy, reference = self.strategy()
        H = np.linalg.inv(self.K)
        u = np.zeros(3 * N)
        R0 = self.b - self.K_true @ u
        for k in range(6):
            du, _ = strategy.solve(vec(R0))
            du = du.numpy().reshape(-1)
            np.testing.assert_allclose(du, H @ R0, rtol=1e-9, atol=1e-12 * abs(du).max())
            np.testing.assert_allclose(du, reference.solve(R0), rtol=1e-9, atol=1e-12 * abs(du).max())
            s = 1.0 if k % 2 == 0 else 0.6
            d = s * du
            u = u + d
            R1 = self.b - self.K_true @ u
            G = R0 - R1
            self.assertTrue(strategy.update(s, vec(d), vec(R0), vec(R1), vec(du)))
            self.assertTrue(reference.update(s, du, R0, R1))
            H = H + np.outer(d - H @ G, d @ H) / (d @ H @ G)
            np.testing.assert_allclose(H @ G, d, rtol=1e-9, atol=1e-12 * abs(d).max())  # the secant equation
            R0 = R1
        self.assertEqual(strategy.nups, 6)
        # The linear problem is solved by then far better than by the old factors alone.
        self.assertLess(np.linalg.norm(R0), 1e-3 * np.linalg.norm(self.b))

    def test_the_buffer_cycles_as_febio_does(self):
        strategy, reference = self.strategy(max_ups=9, max_buffer_size=3)
        for mine, theirs, _, _ in iterate(strategy, reference, self.K_true, self.b, 8):
            self.assertEqual(mine, theirs)
            self.assertEqual(strategy.nups, reference.nups)
            np.testing.assert_allclose(strategy.R.numpy().reshape(3, -1), reference.R, rtol=1e-8, atol=1e-12)
            np.testing.assert_allclose(strategy.D.numpy().reshape(3, -1), reference.D, rtol=1e-8, atol=1e-12)
            np.testing.assert_allclose(strategy.rho.numpy(), reference.rho, rtol=1e-8)
        self.assertEqual(strategy.nups, 8)

    def test_a_new_step_with_updates_in_store_builds_q_from_the_right_hand_side(self):
        """FEBio's m_bnewStep: the one case in which a solve applies all
        stored updates to a new back substitution."""
        strategy, reference = self.strategy()
        for _ in iterate(strategy, reference, self.K_true, self.b, 4):
            pass
        strategy.new_step = reference.new_step = True
        probe = np.random.default_rng(9).normal(size=3 * N)
        x, _ = strategy.solve(vec(probe))
        np.testing.assert_allclose(x.numpy().reshape(-1), reference.solve(probe), rtol=1e-9, atol=1e-12)
        self.assertFalse(strategy.new_step)

    def test_refusals(self):
        """max_ups 0, and the count at max_ups - 1. There is no test on cmax."""
        strategy, reference = self.strategy(max_ups=4, cmax=1e-30)
        accepted = [(a, b) for a, b, _, _ in iterate(strategy, reference, self.K_true, self.b, 4)]
        self.assertEqual(accepted, [(True, True)] * 3 + [(False, False)])
        full, _ = self.strategy(max_ups=0, max_buffer_size=1)
        self.assertFalse(full.update(1.0, vec(self.b), vec(self.b), vec(self.b), vec(self.b)))


class Rules(unittest.TestCase):
    def setUp(self):
        self.A, self.K = spd_matrix()
        self.K_true = nearby(self.K)
        self.b = np.random.default_rng(2).normal(size=3 * N)

    def run_updates(self, count, **values):
        s = settings(**values)
        strategy = BFGS(s, "direct")
        strategy.factors = factor(self.A, "direct")
        reference = FebioBfgs(np.linalg.inv(self.K), s.max_ups, s.max_buffer_size, s.cycle_buffer, s.cmax)
        return strategy, [(a, b) for a, b, _, _ in iterate(strategy, reference, self.K_true, self.b, count)]

    def test_an_update_is_refused_at_max_ups_less_one(self):
        """FEBio: `m_nups >= m_maxups - 1`. With max_ups 4, three updates
        are taken and the fourth is refused, so the stiffness is reformed."""
        strategy, accepted = self.run_updates(4, max_ups=4)
        self.assertEqual(accepted, [(True, True)] * 3 + [(False, False)])
        self.assertEqual(strategy.nups, 3)

    def test_max_ups_zero_is_full_newton(self):
        strategy, accepted = self.run_updates(2, max_ups=0, max_buffer_size=1)
        self.assertEqual(accepted, [(False, False)] * 2)
        self.assertEqual(strategy.nups, 0)

    def test_an_update_above_cmax_is_refused(self):
        # The condition number c of these updates is of order 1: a limit
        # below it refuses them, as FEBio's `c > m_cmax` does.
        strategy, accepted = self.run_updates(2, cmax=1e-3)
        self.assertEqual(accepted, [(False, False)] * 2)
        self.assertEqual(strategy.nups, 0)

    def test_an_update_from_no_step_is_refused(self):
        """D . G and D . H both zero: FEBio would store a pair of NaN, and
        the update is refused here instead."""
        strategy = BFGS(settings(), "direct")
        zero = vec(np.zeros(3 * N))
        self.assertFalse(strategy.update(1.0, zero, vec(self.b), vec(self.b)))

    def test_an_update_with_no_curvature_along_the_step_is_refused(self):
        """D . G zero and D . H not: c is zero, which passes cmax, and
        w = D / (D . G) would not be a number. Refused, and nothing stored."""
        strategy = BFGS(settings(), "direct")
        D = np.zeros(3 * N)
        D[0] = 1.0
        R0 = np.zeros(3 * N)
        R0[0] = 1.0
        R1 = R0.copy()  # G = R0 - R1 = 0 along D; H = G - s R0 is not
        self.assertFalse(strategy.update(0.5, vec(D), vec(R0), vec(R1)))
        self.assertEqual(strategy.nups, 0)


class AcrossSteps(unittest.TestCase):
    def test_reformation_at_the_start_of_a_step(self):
        """QNInit: reform if reform_each_time_step, if max_ups is 0, or if a
        reformation is forced (the first step, or the step before failed)."""
        s = settings(reform_each_time_step=False)
        strategy = BFGS(s, "direct")
        self.assertTrue(strategy.begin_step(s))  # the first step of a run
        strategy.nups = 4
        strategy.end_step()
        self.assertFalse(strategy.begin_step(s))  # the factors are kept
        # ... and so are the updates and their count: FESolidSolver2::Quasin
        # does not zero m_nups, only a reformation does.
        self.assertEqual(strategy.nups, 4)
        # This step is left without end_step: it failed.
        self.assertTrue(strategy.begin_step(s))
        strategy.end_step()
        self.assertFalse(strategy.begin_step(s))
        strategy.end_step()
        self.assertTrue(strategy.begin_step(settings()))  # reform_each_time_step, the default
        strategy.end_step()
        full = BFGS(settings(max_ups=0, reform_each_time_step=False), "direct")
        full.begin_step(s), full.end_step()
        self.assertTrue(full.begin_step(s))

    def test_modified_newton_never_asks_for_a_reformation(self):
        strategy = ModifiedNewton("direct")
        self.assertTrue(strategy.update(1.0, None, None, None))
        self.assertTrue(strategy.begin_step(settings(reform_each_time_step=False)))  # max_ups 0

    def test_full_newton_factors_and_back_solves_with_a_direct_method(self):
        """Full Newton solves through `factor` and `back_solve`
        where the method has factors, so the two are counted apart; an
        iterative method and "cudss-reuse" go through `solve` in one call."""
        from febio_warp.solvers.linear import warp_linear

        A, K = spd_matrix()
        b = np.random.default_rng(3).normal(size=3 * N)
        expected = np.linalg.solve(K, b)
        for method, factored in (("sparse", True), ("direct", True), ("cg", False)):
            with self.subTest(method=method):
                strategy = FullNewton(method)
                before = dict(warp_linear.STATS)
                strategy._take(A)
                x, _ = strategy.solve(vec(b))
                np.testing.assert_allclose(x.numpy().reshape(-1), expected, rtol=1e-9, atol=1e-12)
                self.assertEqual(warp_linear.STATS["factorizations"] - before["factorizations"], int(factored))
                self.assertEqual(warp_linear.STATS["back_solves"] - before["back_solves"], int(factored))
        self.assertNotIn("cudss-reuse", FullNewton.FACTORED)

    def test_the_default_strategy_is_not_febios_loop(self):
        self.assertFalse(FullNewton("direct").febio_rules)
        self.assertTrue(BFGS(settings(), "direct").febio_rules)


class Settings(unittest.TestCase):
    def solver(self, qn_type=None, **values):
        solver = Record("solver", {"type": "solid"})
        for k, v in values.items():
            solver.set(k, v)
        if qn_type is not None:
            qn = Record("qn_method", {"type": qn_type})
            solver.children.append(qn)
        return solver

    def test_febio_defaults(self):
        """The constructors of FENewtonSolver and FENewtonStrategy."""
        s = NewtonSettings.from_record(None)
        self.assertEqual(
            (s.qn_method, s.max_ups, s.max_buffer_size, s.cycle_buffer, s.cmax), ("BFGS", 10, 0, True, 1e5)
        )
        self.assertEqual((s.reform_each_time_step, s.diverge_reform, s.max_residual, s.max_refs), (True, True, 0.0, 15))
        strategy = strategy_from_settings(s)
        self.assertIsInstance(strategy, BFGS)
        self.assertEqual((strategy.max_ups, strategy.buffer), (10, 10))

    def test_read_from_the_input(self):
        solver = self.solver("BFGS", reform_each_time_step=0, diverge_reform=0, max_residual=1e8)
        qn = solver.child("qn_method")
        qn.set("max_ups", 25), qn.set("max_buffer_size", 5), qn.set("cycle_buffer", 0), qn.set("cmax", 50.0)
        s = NewtonSettings.from_record(solver)
        self.assertEqual((s.max_ups, s.max_buffer_size, s.cycle_buffer, s.cmax), (25, 5, False, 50.0))
        self.assertEqual((s.reform_each_time_step, s.diverge_reform, s.max_residual), (False, False, 1e8))
        strategy = strategy_from_settings(s)
        self.assertEqual((strategy.max_ups, strategy.buffer, strategy.cycle, strategy.cmax), (25, 5, False, 50.0))

    def test_broyden(self):
        strategy = strategy_from_settings(NewtonSettings.from_record(self.solver("Broyden")))
        self.assertIsInstance(strategy, Broyden)
        self.assertEqual((strategy.max_ups, strategy.buffer, strategy.cycle), (10, 10, True))
        self.assertTrue(strategy.needs_direction)
        self.assertIn("Broyden", newton.QN_METHODS)  # so that build_system accepts it

    def test_full_and_modified_newton(self):
        full = strategy_from_settings(NewtonSettings.from_record(self.solver("full Newton")))
        self.assertEqual((full.name, full.max_ups), ("full Newton", 0))
        modified = strategy_from_settings(NewtonSettings.from_record(self.solver("modified Newton")))
        self.assertIsInstance(modified, ModifiedNewton)

    def test_a_method_that_is_not_built_says_so(self):
        with self.assertRaises(NotImplementedError) as caught:
            strategy_from_settings(NewtonSettings.from_record(self.solver("JFNK")))
        self.assertIn("JFNK", str(caught.exception))
        self.assertTrue(all(name in str(caught.exception) for name in newton.QN_METHODS))


CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"

# FEBio 4.13.0 at commit e4df3f8 (source build without MKL, skyline solver),
# November 28 and 29, 2026, on inputs of references/small_problems with the
# solver block changed: the qn_method named, with max_ups 10 where the stored
# input has 0 (modified Newton has no max_ups). Per case and method:
# iterations of each step (the first ten of the 100 steps of the shell
# patch), reformations of each step, and for the shell patch the totals over
# the whole run.
FEBIO_COUNTS = {
    ("ch_spring_chords", "BFGS"): ([4, 10, 4, 4, 4, 4, 4, 4, 4, 4], [1] * 10),
    ("ch_spring_chords", "Broyden"): ([4, 8, 4, 4, 4, 4, 4, 4, 4, 4], [1] * 10),
    ("ch_truss_chords", "BFGS"): ([4] * 10, [1] * 10),
    ("ch_truss_chords", "Broyden"): ([5] * 10, [1] * 10),
    ("sh_lee_sacks_pressure", "BFGS"): ([8, 9, 11, 14, 15, 14, 14, 14, 11, 8], [1, 1, 2, 2, 2, 2, 2, 2, 2, 1]),
    ("sh_lee_sacks_pressure", "Broyden"): ([8, 9, 11, 13, 15, 15, 15, 15, 11, 8], [1, 1, 2, 2, 2, 2, 2, 2, 2, 1]),
    ("sh_lee_sacks_pressure", "modified Newton"): ([25, 29, 54, 26, 35, 42, 40, 30, 52, 20], [1] * 10),
}
# The same build on inputs with one more solver setting changed, so that a
# rule of FEBio's loop acts that the settings above never reach (November 29,
# 2026). Per case, method and settings: iterations and reformations of the
# first steps.
#   lstol 0            no line search: the energy norm grows in steps 6 and 7
#                      of the shell patch, which forces a third reformation
#   diverge_reform 0   the same without that rule
#   lsmin 0.9          a line search step below lsmin forces a reformation
#                      and holds back convergence (steps 6 and 7)
#   reform_each_time_step 0   the factors, the update vectors and their count
#                      are kept from step to step, so the reformation at
#                      max_ups falls inside a step. On ch_spring_chords, which
#                      has prescribed displacements, FEBio's m_Fd of the last
#                      reformation enters the first right-hand side of a
#                      step, and the energy rule then forces a second
#                      reformation in most steps. On the shell patch only the
#                      first four steps are compared: after them FEBio and
#                      this code differ in the fifth digit and the counts
#                      part by one, as on the suite's di03.
FEBIO_RULES = {
    ("sh_lee_sacks_pressure", "BFGS", (("lstol", 0),)): (
        [8, 9, 11, 14, 15, 13, 13, 14, 11, 8],
        [1, 1, 2, 2, 2, 3, 3, 2, 2, 1],
    ),
    ("sh_lee_sacks_pressure", "BFGS", (("lstol", 0), ("diverge_reform", 0))): (
        [8, 9, 11, 14, 15, 15, 15, 14, 11, 8],
        [1, 1, 2, 2, 2, 2, 2, 2, 2, 1],
    ),
    ("sh_lee_sacks_pressure", "BFGS", (("lsmin", 0.9),)): (
        [8, 9, 11, 14, 15, 9, 9, 14, 11, 8],
        [1, 1, 2, 2, 2, 2, 2, 2, 2, 1],
    ),
    ("sh_lee_sacks_pressure", "BFGS", (("reform_each_time_step", 0),)): ([8, 9, 10, 12], [1, 1, 1, 1]),
    ("ch_spring_chords", "BFGS", (("reform_each_time_step", 0),)): (
        [4, 8, 5, 5, 5, 5, 5, 5, 5, 5],
        [1, 1, 2, 2, 2, 2, 2, 2, 2, 2],
    ),
    ("ch_truss_chords", "BFGS", (("reform_each_time_step", 0),)): (
        [4, 5, 4, 4, 4, 5, 4, 5, 4, 4],
        [1, 0, 1, 0, 0, 1, 0, 0, 1, 0],
    ),
    ("bk_mass_damping", "BFGS", (("reform_each_time_step", 0),)): (
        [4, 5, 5, 4, 5, 4, 5, 5, 5, 5],
        [1, 0, 1, 0, 0, 1, 0, 0, 1, 0],
    ),
    # Broyden under the same settings. With the factors kept its update
    # vectors and their count are kept as well, and the first solve of a
    # step rebuilds q from its right-hand side (FEBroydenStrategy's
    # m_bnewStep). The shell patch: six steps, as above.
    ("sh_lee_sacks_pressure", "Broyden", (("lstol", 0),)): (
        [8, 9, 11, 13, 15, 13, 13, 15, 11, 8],
        [1, 1, 2, 2, 2, 3, 3, 2, 2, 1],
    ),
    ("sh_lee_sacks_pressure", "Broyden", (("lsmin", 0.9),)): (
        [8, 9, 11, 13, 15, 10, 10, 15, 11, 8],
        [1, 1, 2, 2, 2, 2, 2, 2, 2, 1],
    ),
    ("sh_lee_sacks_pressure", "Broyden", (("reform_each_time_step", 0),)): ([8, 9, 10, 11, 13, 12], [1] * 6),
    ("ch_spring_chords", "Broyden", (("reform_each_time_step", 0),)): (
        [4, 8, 5, 5, 5, 5, 5, 5, 5, 5],
        [1, 1, 2, 2, 2, 2, 2, 2, 2, 2],
    ),
    ("ch_truss_chords", "Broyden", (("reform_each_time_step", 0),)): (
        [5, 5, 4, 5, 5, 4, 5, 5, 5, 5],
        [1, 0, 1, 0, 0, 1, 0, 1, 0, 0],
    ),
}
FEBIO_PATCH_TOTALS = {"BFGS": (779, 107), "Broyden": (762, 107), "modified Newton": (1569, 100)}
QUICK_STEPS = 3  # of the ten steps, in the quick tier


class AgainstFebio(unittest.TestCase):
    """FEBio's value in every area (analysis/choices.py), so that the tangent
    of every term is FEBio's and the path can be compared."""

    def counts(self, case, method, steps=None, solver=()):
        ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
        model = read_feb(CASES / ref["input"])
        control = model.steps[0].control
        if steps is not None:
            control.set("time_steps", steps)
        qn = control.child("solver").child("qn_method")
        qn.attrs["type"] = method
        if method == "modified Newton":
            qn.children.clear()  # FEBio's modified Newton has no settings
        else:
            qn.set("max_ups", 10)
        for tag, value in solver:
            control.child("solver").set(tag, value)
        system = build_system(model, device=DEVICE, **FEBIO_4_13)
        lines = []
        run(system, log=lines.append)
        self.log = lines
        iterations, reformations, last = [], [], 0
        for line in lines:
            if " reformations " in line:
                last = int(line.rsplit(" reformations ", 1)[1])
            if line.startswith("converged at time"):
                iterations.append(int(line.split(" in ")[1].split()[0]))
                reformations.append(last)
        return iterations, reformations

    def step_by_step(self, steps):
        for (case, method), (iterations, reformations) in FEBIO_COUNTS.items():
            with self.subTest(case=case, method=method):
                mine = self.counts(case, method, steps=steps)
                self.assertEqual(len(mine[0]), steps)
                # Exact on CPU. On CUDA, where sums are rounded in an order
                # that varies, the last iteration of a step can fall on the
                # other side of a tolerance, and a reformation with it.
                slack = 0 if DEVICE == "cpu" else 1
                self.assertLessEqual(max(abs(a - b) for a, b in zip(mine[0], iterations)), slack)
                self.assertLessEqual(max(abs(a - b) for a, b in zip(mine[1], reformations)), slack)

    def test_reformation_rules_step_by_step(self):
        for (case, method, solver), (iterations, reformations) in FEBIO_RULES.items():
            with self.subTest(case=case, method=method, solver=solver):
                mine = self.counts(case, method, steps=len(iterations), solver=solver)
                slack = 0 if DEVICE == "cpu" else 1  # as in step_by_step
                self.assertEqual(len(mine[0]), len(iterations))
                self.assertLessEqual(max(abs(a - b) for a, b in zip(mine[0], iterations)), slack)
                self.assertLessEqual(max(abs(a - b) for a, b in zip(mine[1], reformations)), slack)
                # The rule the case is here for did act.
                said = "\n".join(self.log)
                if dict(solver).get("lsmin"):
                    self.assertIn("zero linestep size", said)
                grows = "the energy norm grows" in said
                if solver == (("lstol", 0),):
                    self.assertTrue(grows)
                if dict(solver).get("diverge_reform") == 0:
                    self.assertFalse(grows)

    def test_iterations_and_reformations_of_the_first_steps(self):
        self.step_by_step(QUICK_STEPS)

    @comprehensive_tier("ten steps of each small input with BFGS, Broyden and modified Newton; about 3 s")
    def test_iterations_and_reformations_step_by_step(self):
        self.step_by_step(10)

    @comprehensive_tier(
        "all 100 steps of the shell patch with BFGS, Broyden and modified Newton, 3,100 iterations; about 7 s"
    )
    def test_the_whole_run_of_the_shell_patch(self):
        for method, (iterations, reformations) in FEBIO_PATCH_TOTALS.items():
            with self.subTest(method=method):
                mine = self.counts("sh_lee_sacks_pressure", method)
                self.assertEqual(len(mine[0]), 100)
                # Hundreds to thousands of iterations, each step ending on a
                # threshold: five in all are allowed on every device. On an
                # Intel Core i9-9940X the totals were observed equal to
                # FEBio's on CPU, and within 5 on a Quadro RTX 8000.
                slack = 5
                self.assertLessEqual(abs(sum(mine[0]) - iterations), slack)
                self.assertLessEqual(abs(sum(mine[1]) - reformations), slack)


class Limits(unittest.TestCase):
    """max_refs and max_residual end a step (FENewtonSolver::ReformStiffness
    and FESolidSolver2::Quasin). One step of ch_truss_chords with BFGS."""

    def step(self, strategy_of=strategy_from_settings, **solver):
        ref = json.loads((CASES / "febio" / "ch_truss_chords.json").read_text())
        model = read_feb(CASES / ref["input"])
        record = model.steps[0].control.child("solver")
        record.child("qn_method").set("max_ups", 10)
        for tag, value in solver.items():
            record.set(tag, value)
        system = build_system(model, device=DEVICE, **FEBIO_4_13)
        s = NewtonSettings.from_record(record)
        return solve_step(system, system.state(), 0.1, s, strategy=strategy_of(s))

    def test_the_step_converges_as_set_up(self):
        _, iterations = self.step()
        self.assertEqual(iterations, 4)  # FEBio's count (FEBIO_COUNTS)

    def test_max_refs_ends_the_step(self):
        """lsmin above 1: every iteration is held back and forces a
        reformation, so the step ends at max_refs."""
        with self.assertRaisesRegex(SolveError, "in 3 reformations"):
            self.step(lsmin=1.5, max_refs=3)

    def test_a_step_below_lsmin_is_not_converged(self):
        """The same with max_refs far above what the step needs: every
        iteration reforms, so the step would converge like full Newton in a
        few iterations; it does not, because an iteration whose line search
        step is below lsmin does not count as converged."""
        with self.assertRaisesRegex(SolveError, "in 25 reformations"):
            self.step(lsmin=1.5, max_refs=25)

    def test_max_residual_ends_the_step(self):
        with self.assertRaisesRegex(SolveError, "exceeds max_residual"):
            self.step(max_residual=1e-30)
        # Full Newton whatever the input asks keeps the check it had before:
        # no such limit.
        _, iterations = self.step(strategy_of=lambda s: FullNewton("direct"), max_residual=1e-30)
        self.assertGreater(iterations, 0)


class CurrentDevice(unittest.TestCase):
    def test_a_run_does_not_depend_on_the_current_device(self):
        """The reductions of the strategy and of the convergence norms take
        no device argument. A run on the test device with another device
        current takes the same iterations to the same state."""
        others = [str(d) for d in wp.get_devices() if d != wp.get_device(DEVICE)]
        if not others:
            self.skipTest("one device only: needs the test device and another one")
        ref = json.loads((CASES / "febio" / "ch_truss_chords.json").read_text())
        results = []
        for current in (DEVICE, *others):
            model = read_feb(CASES / ref["input"])
            control = model.steps[0].control
            control.set("time_steps", 3)
            control.child("solver").child("qn_method").set("max_ups", 10)
            system = build_system(model, device=DEVICE, **FEBIO_4_13)
            with wp.ScopedDevice(current):
                out = run(system)
            results.append(([s.iterations for s in out.states[1:]], out.states[-1].displacement))
        scale = abs(results[0][1]).max()
        for iterations, displacement in results[1:]:
            self.assertEqual(iterations, results[0][0])
            np.testing.assert_allclose(displacement, results[0][1], rtol=0, atol=1e-10 * scale)


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
