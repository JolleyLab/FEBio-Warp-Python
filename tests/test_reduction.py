# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Dependent entries and their elimination (assembly/reduction.py).

The mechanism by which a node of a rigid body, or the parent of a linear
constraint, follows other unknowns: its residual and its stiffness blocks
are carried to its masters after the terms have assembled. No rigid body and
no constraint is involved here; the table is built by hand on
`bk_body_force` of references/small_problems (two hex8, 12 nodes), so that
the three operations are checked on their own:

    matrix      the matrix the linear solve gets against the product
                L K T formed densely on the host, masked as the system masks
                it, for a table in which a dependent entry has two masters
                (one of them prescribed), another keeps two components of
                its own, and the row matrices are not the transposes of the
                column matrices (as for a rigid node with alpha_f below 1)
    residual    the carried residual against L R
    product     `System.apply_tangent` against L K T x
    tape        on a wp.Tape, the gradient of `carry_residual` is L^T w and
                that of `spread` is T^T w at the entries that are not
                dependent: the link terms carry the adjoint from the entries
                summed into to the entries read (a residual taped for a
                gradient or a tangent passes through `carry_residual`)
    run         a run of the block with the table, a term of the test
                writing the dependent entries after every update: the
                constraints hold, the carried residual is zero at the free
                components, and Newton converges as fast as without the
                table, which it would not with a wrong tangent
    rules       a master that is dependent, a dependent entry listed twice,
                a table given after the pattern is built, and gradients,
                which are refused

Nothing here is compared with FEBio: the reduced matrix is defined by the
product, and FEBio's use of it is compared where the rigid bodies and the
linear constraints are (docs/design/rigid_bodies.md, section 5.2).

Tolerances. Matrix, residual and product: sums of a few products of numbers
of order 1, compared at 1e-12 of the largest value. Run: the constraints are
written, not solved, so they hold to round-off (1e-14); the residual is
compared with the first residual of the last time step at 1e-8, far inside
what full Newton leaves after its last iterate.
"""

import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, run
from febio_warp.assembly.reduction import Reduction
from febio_warp.assembly.system import Term
from febio_warp.discretization.fields import DEPENDENT
from febio_warp.io import read_feb
from febio_warp.sensitivity.adjoint import adjoint_solve


def dense(A) -> np.ndarray:
    """Host dense copy of a matrix of 3x3 blocks, over (entry, component)."""
    n = A.nrow
    nnz = A.nnz_sync()
    offsets = A.offsets.numpy()[: n + 1]
    rows = np.repeat(np.arange(n), np.diff(offsets))
    cols = A.columns.numpy()[:nnz]
    vals = A.values.numpy()[:nnz]
    K = np.zeros((n, 3, A.ncol, 3))
    np.add.at(K, (rows, slice(None), cols, slice(None)), vals)
    return K.reshape(3 * n, 3 * A.ncol)


CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems" / "inputs"

EXACT = 1e-12

# Nodes of bk_body_force, from zero: 0 to 3 at z = 0 (z fixed), 4 to 7 in the
# middle, 8 to 11 on top (z prescribed). Even nodes are on x = 0 (x fixed),
# nodes 0, 1, 4, 5, 8, 9 on y = 0 (y fixed). Node 7 is free in all three.
FULL, PARTIAL = 7, 5
MASTER, MOVED = 3, 11


def table(rng):
    """The hand-built table: node 7 follows node 3 and node 11 (which the
    input moves in z) in all three components; node 5 follows node 3 in x
    only and keeps y and z. Returns (dependent nodes, own, link position,
    master nodes, T, A, components marked dependent)."""
    dependent = np.array([FULL, PARTIAL])
    own = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    position = np.array([0, 0, 1])
    masters = np.array([MASTER, MOVED, MASTER])
    T = 0.4 * rng.standard_normal((3, 3, 3))
    A = 0.4 * rng.standard_normal((3, 3, 3))
    # Node 5 follows in x only: the rows of T for y and z are zero, and A
    # carries only the x component of its residual.
    T[2, 1:, :] = 0.0
    A[2, :, 1:] = 0.0
    return dependent, own, position, masters, T, A


def build(same_transpose=False, seed=7):
    """The system with the table, and what the host needs to form L K T."""
    system = build_system(read_feb(CASES / "bk_body_force.feb"), device=DEVICE)
    fields = system.fields
    dependent, own, position, masters, T, A = table(np.random.default_rng(seed))
    if same_transpose:
        A = np.transpose(T, (0, 2, 1)).copy()
    entry = fields.entries_of("displacement")
    for step in fields.steps:
        step.bc[entry[dependent]] = np.where(own == 0.0, DEPENDENT, step.bc[entry[dependent]])
    system.set_step(0)
    reduction = Reduction(system.n, entry[dependent], own, position, entry[masters], DEVICE)
    reduction.set_matrices(T, A)
    system.set_reduction(reduction)
    # Dense operators over (entry, component): u = Tm q and R_reduced = Lm R.
    n = system.n
    Tm, Lm = np.eye(3 * n), np.eye(3 * n)
    for k, e in enumerate(entry[dependent]):
        Tm[3 * e : 3 * e + 3, 3 * e : 3 * e + 3] = np.diag(own[k])
    for link in range(len(masters)):
        i, m = entry[dependent[position[link]]], entry[masters[link]]
        Tm[3 * i : 3 * i + 3, 3 * m : 3 * m + 3] += T[link]
        Lm[3 * m : 3 * m + 3, 3 * i : 3 * i + 3] += A[link]
    return system, Tm, Lm, (entry[dependent], own, position, entry[masters], T)


def random_state(system, seed=11):
    state = system.state()
    state.time = 0.5
    state.dt = 0.1
    state.u.assign(0.02 * np.random.default_rng(seed).standard_normal((system.n, 3)))
    return state


class OperationTests(unittest.TestCase):
    def test_the_matrix_is_the_product(self):
        system, Tm, Lm, _ = build()
        state = random_state(system)
        system.update(state)
        system.tangent(state)
        K = dense(system.matrix())
        F = np.diag(system.fields.free.ravel())
        expected = F @ Lm @ K @ Tm @ F + (np.eye(len(F)) - F)
        found = dense(system.constrained_matrix())
        np.testing.assert_allclose(found, expected, atol=EXACT * abs(expected).max())
        # The table is not a no-op: the carried blocks are a visible part.
        self.assertGreater(abs(expected - (F @ K @ F + np.eye(len(F)) - F)).max(), 1e-3 * abs(K).max())
        # A second assembly refills the values through the map of the first.
        system.tangent(state)
        np.testing.assert_allclose(dense(system.constrained_matrix()), expected, atol=EXACT * abs(expected).max())

    def test_the_residual_is_carried(self):
        system, _, Lm, _ = build()
        state = random_state(system)
        system.update(state)
        reduction, system.reduction = system.reduction, None
        R = system.residual(state).numpy().ravel()
        system.reduction = reduction
        found = system.residual(state).numpy().ravel()
        np.testing.assert_allclose(found, Lm @ R, atol=EXACT * abs(R).max())
        self.assertGreater(abs(found - R).max(), 1e-3 * abs(R).max())

    def test_the_product_is_that_of_the_reduced_matrix(self):
        system, Tm, Lm, _ = build()
        state = random_state(system)
        system.update(state)
        system.tangent(state)
        K = dense(system.matrix())
        x = np.random.default_rng(5).standard_normal((system.n, 3))
        y0 = np.random.default_rng(6).standard_normal((system.n, 3))
        y = wp.array(y0, dtype=wp.vec3d, device=DEVICE)
        system.apply_tangent(wp.array(x, dtype=wp.vec3d, device=DEVICE), y, alpha=-0.7)
        expected = y0.ravel() - 0.7 * (Lm @ K @ Tm @ x.ravel())
        np.testing.assert_allclose(y.numpy().ravel(), expected, atol=EXACT * abs(expected).max())

    def test_a_matrix_outside_the_block_buffer(self):
        """`Reduction.transform`: a matrix a term keeps for itself (contact)
        comes back as L K T with the constrained components of the masters
        zeroed, when the term has masked it with the mask that keeps the
        dependent components."""
        import warp.sparse

        system, Tm, Lm, _ = build()
        n = system.n
        rng = np.random.default_rng(9)
        count = 40
        rows, cols = rng.integers(0, n, count), rng.integers(0, n, count)
        blocks = rng.standard_normal((count, 3, 3))
        keep = system.reduction.keep_mask(system.fields.free)
        # Not the mask of the system: the dependent components are kept.
        self.assertEqual(int((keep != system.fields.free).sum()), 4)
        masked = keep[rows][:, :, None] * blocks * keep[cols][:, None, :]
        on = dict(device=DEVICE)
        K = warp.sparse.bsr_from_triplets(
            n,
            n,
            wp.array(rows.astype(np.int32), dtype=wp.int32, **on),
            wp.array(cols.astype(np.int32), dtype=wp.int32, **on),
            wp.array(masked, dtype=wp.mat33d, **on),
            prune_numerical_zeros=False,
        )
        F = np.diag(system.fields.free.ravel())
        expected = F @ Lm @ dense(K) @ Tm @ F
        found = dense(system.reduction.transform(K, system.free))
        np.testing.assert_allclose(found, expected, atol=EXACT * abs(expected).max())
        self.assertGreater(abs(expected - F @ dense(K) @ F).max(), 1e-2)

    def test_spread(self):
        system, Tm, _, _ = build()
        x = np.random.default_rng(2).standard_normal((system.n, 3))
        spread = wp.array(x, dtype=wp.vec3d, device=DEVICE)
        system.reduction.spread(spread)
        np.testing.assert_allclose(spread.numpy().ravel(), Tm @ x.ravel(), atol=EXACT)


class TapeTests(unittest.TestCase):
    """The two operations that sum over the links, recorded on a tape."""

    def gradient(self, operation):
        """The gradient of w . op(v) with respect to v, by the tape, with the
        dense operators of `build`."""
        system, Tm, Lm, (dependent, *_) = build()
        rng = np.random.default_rng(3)
        n = system.n
        source = wp.array(rng.standard_normal((n, 3)), dtype=wp.vec3d, device=DEVICE, requires_grad=True)
        v = wp.zeros(n, dtype=wp.vec3d, device=DEVICE, requires_grad=True)
        w = rng.standard_normal((n, 3))
        tape = wp.Tape()
        with tape:
            wp.copy(v, source)
            operation(system.reduction, v)
        tape.backward(grads={v: wp.array(w, dtype=wp.vec3d, device=DEVICE)})
        return source.grad.numpy().ravel(), w.ravel(), Tm, Lm, dependent

    def test_carry_residual(self):
        found, w, _, Lm, _ = self.gradient(Reduction.carry_residual)
        expected = Lm.T @ w
        np.testing.assert_allclose(found, expected, atol=EXACT * abs(expected).max())
        # The links are a visible part of it.
        self.assertGreater(abs(expected - w).max(), 1e-2)

    def test_spread_at_the_entries_that_are_not_dependent(self):
        """At a dependent entry `keep_own` overwrites the value in place,
        whose adjoint is not what this checks; the link terms reach the
        masters."""
        found, w, Tm, _, dependent = self.gradient(Reduction.spread)
        expected = Tm.T @ w
        keep = np.ones(len(w), dtype=bool)
        for e in dependent:
            keep[3 * e : 3 * e + 3] = False
        np.testing.assert_allclose(found[keep], expected[keep], atol=EXACT * abs(expected).max())
        self.assertGreater(abs(expected - w)[keep].max(), 1e-2)


class _Follow(Term):
    """The owner of the test's table: writes the dependent components from
    their masters after every update of the solution, through the hook of
    the Newton loop that the beam uses."""

    name = "follow"
    adjoint_ready = False

    def __init__(self, dependent, own, position, masters, T):
        self.table = dependent, own, position, masters, T

    def residual(self, state, history, out):
        pass

    def incremental_update(self, du, s, final, first, free, u_start, u):
        dependent, own, position, masters, T = self.table
        host = u.numpy()
        value = host[dependent] * own
        for link in range(len(masters)):
            value[position[link]] += T[link] @ host[masters[link]]
        host[dependent] = value
        u.assign(host)


class RunTests(unittest.TestCase):
    def test_a_run_with_dependent_entries(self):
        plain = run(build_system(read_feb(CASES / "bk_body_force.feb"), device=DEVICE))
        system, _, _, tied = build(same_transpose=True)
        system.all_terms.append(_Follow(*tied))
        system.set_step(0)
        results, states = run(system, keep_states=True)
        dependent, own, position, masters, T = tied
        u = states[-1].u.numpy()
        value = u[dependent] * own
        for link in range(len(masters)):
            value[position[link]] += T[link] @ u[masters[link]]
        np.testing.assert_allclose(u[dependent], value, atol=1e-14)
        self.assertGreater(abs(u[dependent[0]]).max(), 1e-3)  # the tie moves the node
        # Equilibrium of the reduced system at the free components. The
        # reference is the residual with the solution of the plain run.
        system.update(states[-1])
        R = system.residual(states[-1]).numpy() * system.fields.free
        start = system.state()
        start.time, start.dt = states[-1].time, states[-1].dt
        system.update(start)
        reference = abs(system.residual(start).numpy() * system.fields.free).max()
        self.assertLess(abs(R).max(), 1e-8 * reference)
        # The same number of iterations as without the table, within one per
        # time step: the tangent is that of the residual.
        mine = [s.iterations for s in results.states[1:]]
        theirs = [s.iterations for s in plain.states[1:]]
        self.assertEqual(len(mine), len(theirs))
        self.assertLessEqual(max(abs(a - b) for a, b in zip(mine, theirs)), 1)
        self.assertEqual(int((system.fields.bc == DEPENDENT).sum()), 4)
        self.assertFalse((system.fields.free[dependent[0]] != 0.0).any())


class RuleTests(unittest.TestCase):
    def test_what_is_refused(self):
        with self.assertRaisesRegex(ValueError, "a parent may not be a child"):
            Reduction(10, [1, 2], np.zeros((2, 3)), [0, 1], [2, 5], DEVICE)
        with self.assertRaisesRegex(ValueError, "listed twice"):
            Reduction(10, [1, 1], np.zeros((2, 3)), [0, 1], [3, 5], DEVICE)
        system, _, _, _ = build()
        state = random_state(system)
        system.update(state)
        system.tangent(state)
        system.constrained_matrix()
        with self.assertRaisesRegex(RuntimeError, "pattern is already built"):
            system.set_reduction(system.reduction)
        with self.assertRaisesRegex(NotImplementedError, "dependent entries"):
            adjoint_solve(system, state, np.zeros((system.n, 3)))


if __name__ == "__main__":
    unittest.main()
