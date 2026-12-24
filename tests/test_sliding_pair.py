# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Sliding-elastic contact between two surfaces that both move (contact/sliding_pair.py).

FEBio's `sliding-elastic` interface in its penalty form, with the secondary
surface on a deformable body: forces on both surfaces, FEBio's stiffness,
two passes, `auto_penalty`, `tension` 0 and 1, `offset`, and friction
(`fric_coeff`, `slip_tol`, `knmult`; contact/sliding_friction.py).
The case of a fixed rigid target is tests/test_sliding_elastic.py. What is
covered:

    suite       co41, co07 and sh28 of FEBio's test suite against its stored
                steps, iterations and solution norm. sh28 (all tier): quad4
                shells against a rigid body that the input moves, two passes. co41: two blocks of
                hex8 pressed on a third, two interfaces of one pass with
                `auto_penalty`, a non-symmetric solver. co07 (all tier, a
                minute on CPU): 1,980 nodes, two passes, `auto_penalty`, and
                a solver that asks for a symmetric stiffness
    one pass    `sd_blocks_one_pass` of references/small_problems against
                FEBio 4.13.0: a block with a convex face pressed onto a
                block with a flat one and slid along it; points come into
                contact, leave it in tension and pass from facet to facet
    two passes  `sd_blocks_two_pass`: the same with two passes and
                `auto_penalty` on facets that are not aligned with an axis,
                under a solver that asks for a symmetric stiffness, where
                FEBio keeps the lower triangle of the interface's stiffness
    tension     `sd_blocks_tension`: `tension` 1 and an `offset`; the points
                act from the start and hold on as the blocks are pulled apart
    friction    `sd_blocks_friction` (one pass, `fric_coeff` 0.3) and
                `sd_blocks_friction_two_pass` (two passes, `auto_penalty`,
                0.5), both with `slip_tol`: the points stick while the block
                is pressed down, each held to where it was at the end of the
                time step before, and slip when it is dragged. co47 of the
                suite (comprehensive tier): friction 0.5 without `slip_tol`, two
                passes, Broyden; the stored 51 steps, 292 iterations and norm
    knmult      `sd_blocks_knmult`: no friction and `knmult` 1, the
                higher-order terms of FEBio's stiffness; FEBio's iterations,
                which are fewer, and the result of `sd_blocks_one_pass`
    the term    forces of a point and its facet sum to zero; the auto penalty
                written out, for a facet along an axis and an oblique one;
                the lower triangle mirrored; the facets of the last
                converged state restored when a time step is tried again,
                and kept for a restart; a point released in tension
    coverage    the inputs are runnable, and which class reads a record;
                refused with the reason: friction with `tension`, augmented
                Lagrangian, shell bottoms, facets other than quad4 and tri3,
                `auto_penalty` on a material that is not built; the adjoint
                refuses the term

Tolerances. FEBio's log has 12 digits. The facet of a point is chosen in the
update after an iterate, so agreement at round-off needs FEBio's iterates,
which needs FEBio's stiffness and, under a symmetric solver, FEBio's storage
of it: the references are from the build with MKL Pardiso, whose symmetric
format keeps the lower triangle (FEBio's skyline solver keeps the upper one
and takes other iterates: on co07 188 iterations against the stored 182).
Observed on CPU and on a Tesla P100 (December 2, 2026): 5.3e-13 of the
largest displacement on the three cases with FEBio's iterations in every
time step; compared at 1e-9. co41: the stored 10 steps and 46 iterations and
the norm to 1.7e-12. co07: the stored 40 and 182 and the norm to 2.7e-13.
With friction: 5.6e-13 and 2.7e-12 of the largest stress on the two cases,
with FEBio's iterations in every time step; co47: the stored 51 and 292, the
same iterations as FEBio in each of the 51 steps, and the norm to 2.2e-12.
Which branch a point takes, stick or slip, is decided in every residual, so
this agreement too needs FEBio's iterates.
"""

import ast
import copy
import hashlib
import json
import os
import pathlib
import re
import unittest

import numpy as np
import warp as wp
from support import (  # noqa: F401  (device for the module)
    DEVICE,
    all_tier,
    comprehensive_tier,
    setUpModule,
    tearDownModule,
)

from febio_warp.analysis.choices import FEBIO_4_13
from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.assembly.system import State
from febio_warp.contact import sliding_elastic, sliding_pair
from febio_warp.discretization.fields import FREE
from febio_warp.io import read_feb
from febio_warp.sensitivity.adjoint import adjoint_solve

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
SUITE = os.environ.get("FEBIO_TEST_SUITE")

AGREE = 1e-9
# Iterations per time step in FEBio 4.13.0's log of each case (the build with MKL Pardiso).
FEBIO_ITERATIONS = {
    "sd_blocks_one_pass": [1, 1, 5, 3, 5, 5, 6, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 5, 5],
    "sd_blocks_two_pass": [1, 1, 6, 6, 6, 6, 7, 7, 8, 8, 8, 7, 8, 8, 8, 7, 9, 9, 8, 8],
    "sd_blocks_tension": [8, 6, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 7, 7],
    "sd_blocks_friction": [1, 1, 7, 3, 5, 3, 6, 3, 3, 3, 4, 6, 5, 6, 6, 5, 5, 5, 5, 5],
    "sd_blocks_friction_two_pass": [1, 1, 6, 3, 4, 3, 8, 3, 3, 3, 3, 5, 5, 6, 6, 6, 6, 6, 5, 5],
    "sd_blocks_knmult": [1, 1, 5, 3, 4, 3, 4, 3, 3, 3, 3, 3, 3, 4, 3, 3, 3, 4, 4, 3],
}


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    if hashlib.sha256(deck.read_bytes()).hexdigest() != ref["input_sha256"]:
        raise ValueError(f"{deck.name} is not the input its FEBio reference was made from")
    return ref, read_feb(deck)


def against_febio(case, ref, model, results):
    """Largest difference from FEBio's log over all states, relative to the
    largest logged value: (displacement of every node, stress of every element)."""
    nodes_rec = next(r for r in ref["records"] if "ux" in r["data"])
    stress_rec = next(r for r in ref["records"] if "sx" in r["data"])
    logged_u, logged_s = np.array(nodes_rec["values"]), np.array(stress_rec["values"])
    nodes = model.mesh.node_index(nodes_rec["items"])
    u = np.stack([s.displacement[nodes] for s in results.states])
    stress = np.stack([np.concatenate([s.stress[b.name] for b in model.mesh.blocks]) for s in results.states])
    case.assertEqual(u.shape, logged_u.shape)
    case.assertEqual(stress.shape, logged_s.shape)
    return abs(u - logged_u).max() / abs(logged_u).max(), abs(stress - logged_s).max() / abs(logged_s).max()


def term_of(system):
    return next(t for t in system.all_terms if isinstance(t, sliding_pair.SlidingElasticPair))


def pressed(system, model, depth=0.2, time=1.0):
    """A state with the upper block moved down by `depth` as a whole, into
    the lower block: its convex face starts 0.05 above along its middle
    line and 0.12 more at its edges."""
    u = np.zeros((system.n, 3))
    upper = np.unique(next(b for b in model.mesh.blocks if b.name == "Upper").connectivity)
    u[system.fields.entries_of("displacement")[upper], 2] = -depth
    return State(time, wp.array(u, dtype=wp.vec3d, device=DEVICE))


class FebioAgreementTests(unittest.TestCase):
    def agree(self, name):
        ref, model = load(name)
        system = build_system(model, device=DEVICE)
        results = run(system)
        du, ds = against_febio(self, ref, model, results)
        self.assertLess(du, AGREE)
        self.assertLess(ds, AGREE)
        # Each facet is chosen at an iterate; with FEBio's stiffness the
        # iterates are FEBio's. One iteration of allowance per time step for
        # a count decided at the convergence threshold on another machine.
        ours = np.array([s.iterations for s in results.states[1:]])
        self.assertLessEqual(int(abs(ours - np.array(FEBIO_ITERATIONS[name])).max()), 1)
        return system, results

    def test_one_pass(self):
        system, results = self.agree("sd_blocks_one_pass")
        term = term_of(system)
        self.assertEqual(len(term.passes), 1)
        counts = [s.contact["slide"]["active points"] for s in results.states]
        # No point in contact at the start, some at the end of the press,
        # and the set changes while the block slides.
        self.assertEqual(counts[0], 0)
        self.assertGreater(counts[10], 0)
        self.assertGreater(term.pattern_changes, 0)

    def test_two_passes_auto_penalty_and_a_symmetric_solver(self):
        system, _ = self.agree("sd_blocks_two_pass")
        term = term_of(system)
        self.assertEqual(len(term.passes), 2)
        self.assertTrue(term._symmetric_by_step[0])

    def test_two_passes_need_febios_storage_for_febios_iterations(self):
        """With the stiffness as computed, not as FEBio's symmetric format
        holds it, the run converges to the same states within the
        tolerances of the input and takes other iterations."""
        ref, model = load("sd_blocks_two_pass")
        system = build_system(model, device=DEVICE)
        term_of(system).febio_symmetric_storage = False
        results = run(system)
        du, _ = against_febio(self, ref, model, results)
        self.assertLess(du, 1e-5)
        self.assertNotEqual([s.iterations for s in results.states[1:]], FEBIO_ITERATIONS["sd_blocks_two_pass"])

    def test_tension_and_offset(self):
        system, results = self.agree("sd_blocks_tension")
        # With tension every point that projects within the search radius
        # acts from the activation on, and none is released: 6 facets of 4.
        counts = [s.contact["slide"]["active points"] for s in results.states]
        self.assertEqual(counts, [24] * 21)
        self.assertEqual(term_of(system).pattern_changes, 0)

    def test_friction_stick_then_slip(self):
        system, results = self.agree("sd_blocks_friction")
        term = term_of(system)
        self.assertEqual((term.fric_coeff, term.knmult, term.slip_tol), (0.3, 1.0, 0.001))
        stick = [s.contact["slide"]["stick points"] for s in results.states]
        active = [s.contact["slide"]["active points"] for s in results.states]
        # A point slips in the time step in which it first touches (it has
        # no anchor yet) and sticks from the next: while the block is pressed
        # down every point that was in contact a time step before sticks.
        self.assertEqual(stick[:11], [0] + active[:10])
        self.assertEqual(stick[10], 24)
        # Dragged along, the points let go within three time steps and slip.
        self.assertEqual(stick[13:], [0] * 8)
        self.assertEqual(active[13:], [24] * 8)

    def test_friction_with_two_passes(self):
        system, results = self.agree("sd_blocks_friction_two_pass")
        self.assertEqual(len(term_of(system).passes), 2)
        stick = [s.contact["slide"]["stick points"] for s in results.states]
        self.assertEqual(max(stick), 40)
        self.assertEqual(stick[-1], 0)

    def test_friction_changes_the_result(self):
        """FEBio's own results with and without friction differ by 15
        percent of the largest displacement, so the agreement tests the
        friction force and not only that it is small."""
        with_friction, without = (
            np.array(next(r for r in load(n)[0]["records"] if "ux" in r["data"])["values"])
            for n in ("sd_blocks_friction", "sd_blocks_one_pass")
        )
        self.assertGreater(abs(with_friction - without).max() / abs(without).max(), 0.1)

    def test_knmult_without_friction(self):
        system, _ = self.agree("sd_blocks_knmult")
        term = term_of(system)
        self.assertEqual((term.fric_coeff, term.knmult), (0.0, 1.0))
        # The same forces, so the same result as without knmult, to the
        # convergence tolerance of the inputs, by other iterations.
        a, b = (
            np.array(next(r for r in load(n)[0]["records"] if "ux" in r["data"])["values"])
            for n in ("sd_blocks_knmult", "sd_blocks_one_pass")
        )
        self.assertLess(abs(a - b).max() / abs(a).max(), 1e-8)
        self.assertNotEqual(FEBIO_ITERATIONS["sd_blocks_knmult"], FEBIO_ITERATIONS["sd_blocks_one_pass"])

    def suite(self, name, tolerance=AGREE):
        text = (pathlib.Path(SUITE) / "code" / "linuxGoldStandards.py").read_text()
        row = ast.literal_eval(re.search(rf"'{name}':\s*(\[[^\]]*\])", text).group(1))
        steps, iterations, norm = int(row[1]), int(row[2]), float(row[6])
        model = read_feb(pathlib.Path(SUITE) / "Verify" / f"{name}.feb")
        report = inspect_model(model)
        self.assertTrue(report.runnable, report.table())
        system = build_system(model, device=DEVICE, **FEBIO_4_13)
        results, states = run(system, keep_states=True)
        self.assertEqual(len(results.states) - 1, steps)
        # Observed equal on CPU and on a Tesla P100. A count is a sum of
        # decisions at thresholds; two of allowance, as for the other suite
        # problems (tests/test_febio_suite.py, ITERATION_SLACK_WITH_UPDATES).
        mine = sum(s.iterations for s in results.states[1:])
        self.assertLessEqual(abs(mine - iterations), 2)
        ours = float(np.linalg.norm(states[-1].u.numpy()[system.fields.bc == FREE]))
        self.assertLess(abs(ours - norm) / norm, tolerance if mine == iterations else 1e-6)
        return system

    @unittest.skipUnless(SUITE, "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite")
    def test_suite_co41(self):
        """Two interfaces of one pass with `auto_penalty`, a non-symmetric solver."""
        system = self.suite("co41")
        pairs = [t for t in system.all_terms if isinstance(t, sliding_pair.SlidingElasticPair)]
        self.assertEqual(len(pairs), 2)

    @unittest.skipUnless(SUITE, "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite")
    @all_tier(
        "co07 of the suite: 1,980 nodes, 40 steps, two passes under a symmetric solver; 63 s on CPU, 15 s on a P100 (warm)"
    )
    def test_suite_co07(self):
        self.suite("co07")

    @unittest.skipUnless(SUITE, "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite")
    @all_tier(
        "sh28 of the suite: quad4 shells against a rigid body the input moves, two passes; 51 s on CPU, 1 s on a P100 (warm)"
    )
    def test_suite_sh28_shells_against_a_moved_rigid_body(self):
        """The secondary surface is on a rigid body that the input moves:
        its nodes are prescribed, so the forces on them are masked, and the
        primary is the front face of quad4 shells. Observed on CPU and on a
        Tesla P100: the stored 10 steps and 32 iterations, the norm to 3e-13."""
        self.suite("sh28")

    @unittest.skipUnless(SUITE, "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite")
    @comprehensive_tier("co34 of the suite: knmult 1 without friction, two passes, auto_penalty; about 8 s on CPU")
    def test_suite_co34_knmult(self):
        """`knmult` 1 without friction, on an input of the suite: the
        stored 20 steps and 42 iterations, the norm to 1.2e-12 (CPU and a
        Tesla P100)."""
        system = self.suite("co34")
        self.assertEqual((term_of(system).fric_coeff, term_of(system).knmult), (0.0, 1.0))

    @unittest.skipUnless(SUITE, "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite")
    @comprehensive_tier("co47 of the suite: friction, 2,016 nodes, 51 steps, Broyden; about half a minute on CPU")
    def test_suite_co47_with_friction(self):
        system = self.suite("co47")
        self.assertEqual(term_of(system).fric_coeff, 0.5)


class TermTests(unittest.TestCase):
    def system(self, case="sd_blocks_one_pass"):
        _, model = load(case)
        system = build_system(model, device=DEVICE)
        return model, system, term_of(system)

    def test_forces_sum_to_zero(self):
        for case in ("sd_blocks_one_pass", "sd_blocks_two_pass"):
            with self.subTest(case):
                model, system, term = self.system(case)
                state = pressed(system, model)
                term.update(state)
                self.assertGreater(term.active_points, 0)
                R = wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE)
                term.residual(state, None, R)
                R = R.numpy()
                self.assertGreater(abs(R).max(), 1e-3)
                # Action and reaction at every point: the forces on a primary
                # facet and on the facet it projects on are opposite.
                np.testing.assert_allclose(R.sum(axis=0), 0.0, atol=1e-12 * abs(R).max())
                # Compression only: the lower block is pushed down.
                lower = model.mesh.blocks[0].connectivity
                self.assertLess(R[np.unique(lower)][:, 2].sum(), 0.0)

    def test_stiffness_and_its_product(self):
        """`contact_matrix` and `apply_own_tangent` are the same matrix
        (in a step with a non-symmetric solver), and it is FEBio's, which is
        close to the derivative of the force and not equal to it."""
        model, system, term = self.system()
        self.assertFalse(term._symmetric_by_step[0])
        state = pressed(system, model)
        term.update(state)
        term.linearize(state, None)
        n = system.n
        rng = np.random.default_rng(2)
        du = 1e-6 * rng.standard_normal((n, 3))
        x = wp.array(du, dtype=wp.vec3d, device=DEVICE)
        K = term.contact_matrix(wp.array(np.ones((n, 3)), dtype=wp.vec3d, device=DEVICE))
        Kx = wp.zeros(n, dtype=wp.vec3d, device=DEVICE)
        wp.sparse.bsr_mv(K, x, Kx, alpha=1.0, beta=0.0)
        own = wp.zeros(n, dtype=wp.vec3d, device=DEVICE)
        term.apply_own_tangent(x, own, 1.0)
        np.testing.assert_allclose(own.numpy(), Kx.numpy(), atol=1e-12 * abs(Kx.numpy()).max())
        # Against a difference of the forces with the facets of each point
        # held (the update at the moved state keeps a facet the ray still meets).
        forces = []
        for sign in (-1.0, 1.0):
            moved = State(1.0, wp.array(state.u.numpy() + sign * du, dtype=wp.vec3d, device=DEVICE))
            term.update(moved)
            R = wp.zeros(n, dtype=wp.vec3d, device=DEVICE)
            term.residual(moved, None, R)
            forces.append(R.numpy())
        difference = -(forces[1] - forces[0]) / 2.0
        error = abs(difference - Kx.numpy()).max() / abs(Kx.numpy()).max()
        self.assertLess(error, 0.5)
        self.assertGreater(error, 1e-6)  # not the exact derivative: the adjoint refuses the term

    def test_lower_triangle_mirrored(self):
        """Under a symmetric solver the matrix Newton gets is L + L^T - D of
        the stiffness as computed (FEBio's CompactSymmMatrix::Assemble)."""
        model, system, term = self.system("sd_blocks_two_pass")
        state = pressed(system, model)
        term.update(state)
        n = system.n
        ones = wp.array(np.ones((n, 3)), dtype=wp.vec3d, device=DEVICE)

        def dense(matrix):
            out = np.zeros((3 * n, 3 * n))
            count = matrix.nnz_sync()
            rows = matrix.uncompress_rows()[:count].numpy()
            for r, c, block in zip(rows, matrix.columns[:count].numpy(), matrix.values[:count].numpy()):
                out[3 * r : 3 * r + 3, 3 * c : 3 * c + 3] += block
            return out

        term.linearize(state, None)
        self.assertTrue(term._symmetric)
        stored = dense(term.contact_matrix(ones))
        term.febio_symmetric_storage = False
        term.linearize(state, None)
        full = dense(term.contact_matrix(ones))
        self.assertGreater(abs(full - full.T).max(), 1e-3 * abs(full).max())
        lower = np.tril(full)
        np.testing.assert_allclose(stored, lower + lower.T - np.diag(np.diag(full)), atol=1e-13 * abs(full).max())
        # The exact tangent is never asked of FEBio's storage.
        term.febio_symmetric_storage = True
        term.linearize(state, None, exact=True)
        self.assertFalse(term._symmetric)

    def test_friction_kernels_reduce_to_the_frictionless_ones(self):
        """With `fric_coeff` 0 and `knmult` 0 the kernels of
        contact/sliding_friction.py give the forces and the stiffness of
        this module's: FEBio's slip branch without its terms in mu and in
        the gap."""
        model, system, term = self.system()
        state = pressed(system, model)
        n = system.n
        ones = wp.array(np.ones((n, 3)), dtype=wp.vec3d, device=DEVICE)
        rng = np.random.default_rng(4)
        x = wp.array(rng.standard_normal((n, 3)), dtype=wp.vec3d, device=DEVICE)
        out = []
        for general in (False, True):
            term._general = general
            term.update(state)
            R = wp.zeros(n, dtype=wp.vec3d, device=DEVICE)
            term.residual(state, None, R)
            term.linearize(state, None)
            Kx = wp.zeros(n, dtype=wp.vec3d, device=DEVICE)
            wp.sparse.bsr_mv(term.contact_matrix(ones), x, Kx, alpha=1.0, beta=0.0)
            out.append((R.numpy(), Kx.numpy()))
        np.testing.assert_allclose(out[1][0], out[0][0], atol=1e-13 * abs(out[0][0]).max())
        np.testing.assert_allclose(out[1][1], out[0][1], atol=1e-12 * abs(out[0][1]).max())

    def test_stick_and_its_anchor(self):
        """A point with an anchor sticks while the shear part of the trial
        traction is below `fric_coeff` times its pressure, and is then held
        to the anchor; the anchor of the next time step is the projection of
        the converged state, not the anchor it had."""
        model, system, term = self.system("sd_blocks_friction")
        rest = State(0.0, wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE))
        term.update(rest)  # activation
        down = pressed(system, model, time=0.1)
        n = system.n
        R = wp.zeros(n, dtype=wp.vec3d, device=DEVICE)
        term.update(down)
        term.residual(down, None, R)
        # First contact: no anchors, every point slips.
        self.assertGreater(term.active_points, 0)
        self.assertEqual(term.stick_points, 0)
        term.commit(None)
        anchors = term.passes[0].kept[1].numpy().copy()
        # The next time step, moved sideways by a little: the anchors hold.
        u = down.u.numpy().copy()
        upper = np.unique(next(b for b in model.mesh.blocks if b.name == "Upper").connectivity)
        u[system.fields.entries_of("displacement")[upper], 0] += 1e-3
        aside = State(0.2, wp.array(u, dtype=wp.vec3d, device=DEVICE))
        term.update(aside)
        R = wp.zeros(n, dtype=wp.vec3d, device=DEVICE)
        term.residual(aside, None, R)
        self.assertEqual(term.stick_points, term.active_points)
        held = term.passes[0].hit.numpy() >= 0
        np.testing.assert_array_equal(term.passes[0].where.numpy()[held], anchors[held])
        # A shear force on the upper block against its motion, in balance with the lower.
        R = R.numpy()
        self.assertLess(R[system.fields.entries_of("displacement")[upper], 0].sum(), 0.0)
        np.testing.assert_allclose(R.sum(axis=0), 0.0, atol=1e-12 * abs(R).max())
        # Converged there: the next anchors are where the points are now.
        term.commit(None)
        moved = term.passes[0].kept[1].numpy()[held]
        self.assertGreater(abs(moved - anchors[held]).max(), 1e-5)
        # Far aside in one time step: the shear exceeds the limit and every point slips.
        u[system.fields.entries_of("displacement")[upper], 0] += 0.3
        far = State(0.3, wp.array(u, dtype=wp.vec3d, device=DEVICE))
        term.update(far)
        term.residual(far, None, wp.zeros(n, dtype=wp.vec3d, device=DEVICE))
        self.assertEqual(term.stick_points, 0)

    def test_auto_penalty_written_out(self):
        """FEContactInterface::AutoPenalty: E A / V for a facet along an
        axis; for an oblique facet the modulus as FEBio computes it."""
        _, model = load("sd_blocks_two_pass")
        lower, upper = model.mesh.surfaces["lower_top"], model.mesh.surfaces["upper_bottom"]
        values, problem = sliding_pair.auto_penalty(model, lower)
        self.assertIsNone(problem)
        # The lower block: 4 x 3 x 1 elements of 1 x 1 x 1, E = 1, facets normal to z.
        np.testing.assert_allclose(values, 1.0, rtol=1e-13)
        values, _ = sliding_pair.auto_penalty(model, upper)
        # The convex face: the two outer columns of facets are tilted, and
        # FEBio's modulus there is below E.
        n = np.array([np.sin(0.3), 0.0, np.cos(0.3)])
        E, v = 1.0, 0.3
        G = 0.5 * E / (1 + v)
        closed_form = 1.0 / ((n[0] ** 4 + n[2] ** 4) / E - 2 * v / E * (n[0] * n[2]) ** 2 + 4 / G * (n[0] * n[2]) ** 2)
        material = model.material(model.domain_of("Upper").material)
        self.assertAlmostEqual(sliding_pair._isotropic_modulus(material.params, n), closed_form, places=13)
        self.assertLess(closed_form, E)
        self.assertAlmostEqual(
            sliding_pair._isotropic_modulus(material.params, np.array([0.0, 0.0, 1.0])), E, places=13
        )
        self.assertEqual(len(values), 6)
        self.assertLess(values[0], values[1])  # an outer facet against a middle one

    def test_facets_are_restored_and_kept(self):
        model, system, term = self.system()
        rest = lambda time: State(time, wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE))
        term.update(rest(0.0))  # activation: apart, nothing in contact
        self.assertEqual(term.active_points, 0)
        down = pressed(system, model)
        term.update(down)
        in_contact = term.active_points
        self.assertGreater(in_contact, 0)
        # The step fails and is tried again to another time: the facets are
        # those of the last converged state, none.
        term.update(rest(0.5))
        self.assertEqual(term.active_points, 0)
        # It converges: the facets are kept for a restart, in the layout of
        # the anchored-point term.
        term.update(down)
        term.commit(None)
        data = term.restart_data()
        self.assertEqual(sorted(data), ["facet", "where"])
        self.assertEqual(data["facet"].shape, (4 * term.passes[0].count,))
        self.assertEqual(int((data["facet"] >= 0).sum()), in_contact)
        _, other, again = self.system()
        again.set_restart_data(data, down)
        self.assertEqual(again.active_points, in_contact)
        again.set_restart_data(None, rest(0.0))
        self.assertEqual(again.active_points, 0)

    def test_released_in_tension_unless_asked(self):
        """A point whose gap is negative (the surfaces apart) has a tensile
        traction: released with `tension` 0, kept with 1."""
        model, system, term = self.system("sd_blocks_tension")
        self.assertEqual(term.tension, 1)
        apart = State(0.0, wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE))
        term.update(apart)
        self.assertEqual(term.active_points, 24)
        self.assertLess(term.passes[0].gap.numpy().max(), 0.0)
        _, _, plain = self.system("sd_blocks_one_pass")
        plain.update(apart)
        self.assertEqual(plain.active_points, 0)
        # FEBio keeps the gap of a released point (ProjectSurface).
        self.assertLess(plain.passes[0].gap.numpy().min(), 0.0)

    def test_facet_kept_at_zero_traction(self):
        """With a normal traction of exactly zero (here a penalty of zero) a
        point has no force and keeps its facet, through the residual and the
        next update. FEBio's ContactTraction releases it (deviations.md, row 9)."""
        model, system, term = self.system()
        down = pressed(system, model)
        term.update(down)
        term.commit(None)
        before = term.passes[0].hit.numpy().copy()
        self.assertGreater(int((before >= 0).sum()), 0)
        term.penalty.zero_()
        R = wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE)
        for _ in range(2):
            term.update(down)
            term.residual(down, None, R)
            np.testing.assert_array_equal(term.passes[0].hit.numpy()[before >= 0], before[before >= 0])
        self.assertEqual(abs(R.numpy()).max(), 0.0)


class CoverageTests(unittest.TestCase):
    def test_the_cases_are_runnable(self):
        for case in FEBIO_ITERATIONS:
            with self.subTest(case):
                _, model = load(case)
                report = inspect_model(model)
                self.assertTrue(report.runnable, report.table())
                row = next(e for e in report.entries if e.febio_name == "sliding-elastic")
                self.assertIn("between two surfaces that move", row.note)

    def test_which_class_reads_a_record(self):
        """A fixed rigid target is read by the term of shape enforcement,
        any other secondary surface by this one."""
        _, model = load("sd_blocks_one_pass")
        system = build_system(model, device=DEVICE)
        self.assertIsInstance(term_of(system), sliding_pair.SlidingElasticPair)
        ref = json.loads((CASES / "febio" / "se_patch_to_target.json").read_text())
        target = build_system(read_feb(CASES / ref["input"]), device=DEVICE)
        kinds = [type(t) for t in target.all_terms if getattr(t, "element_type", "") == "contact"]
        self.assertEqual(kinds, [sliding_elastic.SlidingElastic])

    def test_what_is_refused(self):
        _, model = load("sd_blocks_one_pass")

        def refused(change, reason):
            changed = copy.deepcopy(model)
            change(changed)
            report = inspect_model(changed)
            self.assertFalse(report.runnable, reason)
            row = next(e for e in report.entries if e.febio_name == "sliding-elastic")
            self.assertIn(reason, row.note)

        def setting(tag, value):
            return lambda m: setattr(m.contact[0].child(tag), "value", value)

        # Friction is read; FEBio stops an input that has it with tension.
        def friction_and_tension(m):
            m.contact[0].child("fric_coeff").value = 0.5
            m.contact[0].child("tension").value = 1

        refused(friction_and_tension, "fric_coeff with tension 1")
        refused(setting("knmult", 2), "knmult = 2")
        refused(setting("laugon", "AUGLAG"), "augmented Lagrangian")
        refused(setting("seg_up", 2), "seg_up = 2")
        refused(setting("node_reloc", 1), "node_reloc = 1")
        refused(setting("shell_bottom_secondary", 1), "shell_bottom_secondary = 1")

        def tri6(m):
            m.mesh.surfaces["lower_top"].facet_types[0] = "tri6"

        refused(tri6, "secondary facets other than quad4 and tri3")
        refused(lambda m: m.contact[0].child("offset").attrs.update(lc="1"), "a load curve on 'offset'")

        # auto_penalty asks for the tangent of the material under each facet
        # at F = I, of any material this code reads (Handoff AG, piece 4d);
        # a material that is not read has none.
        def other_material(m):
            m.contact[0].child("auto_penalty").value = 1
            m.materials[0].type = "no such material"
            m.materials[0].params.attrs["type"] = "no such material"

        refused(other_material, "auto_penalty on material 'no such material': the material is not read")

    def test_the_adjoint_refuses_the_term(self):
        _, model = load("sd_blocks_one_pass")
        system = build_system(model, device=DEVICE)
        with self.assertRaisesRegex(NotImplementedError, "gradients through this term"):
            adjoint_solve(system, pressed(system, model, 0.0, 0.0), np.zeros((system.n, 3)))


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
