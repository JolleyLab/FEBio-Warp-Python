# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Tied-elastic contact in its penalty form (contact/tied_elastic.py).

FEBio's `tied-elastic` interface: every integration point of the primary
surface that projects on the secondary surface along its normal is tied to
the point it meets when the interface is activated, and the vector between
the two is kept. What is covered:

    one pass    `te_blocks` of references/small_problems against FEBio
                4.13.0: two blocks whose faces do not match, 0.1 apart, tied
                at that separation and then sheared and pulled; the
                interface's non-symmetric stiffness, which is exact
    two passes  `te_blocks_two_pass`: two passes and the interface's
                symmetric stiffness, FEBio's default for it
    stored      `te_blocks_stored`: the non-symmetric stiffness under a
                solver that asks for a symmetric matrix, in which FEBio
                keeps the lower triangle; FEBio then takes 5 to 14
                iterations per time step where the first case takes 3, and
                so does this code
    in a step   `te_blocks_in_step`: the interface declared in the second
                of two steps; the separation kept is that of the step's start
    the term    forces sum to zero; the stiffness against a difference of
                the forces, exact with `symmetric_stiffness` 0 and its
                symmetric part with 1; the anchors are found once and kept
                for a restart; the separation at activation gives no force
    coverage    the inputs are runnable; refused with the reason: augmented
                Lagrangian, `auto_penalty`, facets other than quad4, a
                setting that is not known; the adjoint refuses the term;
                what keeps the suite's inputs from running

FEBio's suite has six inputs with this interface. co52 and co53 need a
rigid body with free components and augmented Lagrangian, two have a fluid
and two join shells to solids, so none runs yet.

Tolerances. FEBio's log has 12 digits; the references are from the build
with MKL Pardiso (the first case has a non-symmetric matrix, which FEBio's
skyline solver does not take). The anchors are chosen before the first
iterate, so the result does not depend on the iterates. Observed on CPU and
on a Tesla P100 (December 2, 2026): 1.7e-12 of the largest displacement and
3e-12 of the largest stress, with FEBio's iterations in every time step;
compared at 1e-9.
"""

import copy
import hashlib
import json
import os
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.assembly.system import State
from febio_warp.contact import tied_elastic
from febio_warp.io import read_feb
from febio_warp.model import Record
from febio_warp.sensitivity.adjoint import adjoint_solve

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
SUITE = os.environ.get("FEBIO_TEST_SUITE")

AGREE = 1e-9
# Per case: iterations per time step in FEBio 4.13.0's log (the build with
# MKL Pardiso), and the number of tied integration points over all passes.
FEBIO_CASES = {
    "te_blocks": ([3] * 10, 36),
    "te_blocks_two_pass": ([4, 4, 4, 5, 5, 5, 5, 5, 5, 5], 45),
    "te_blocks_stored": ([5, 6, 7, 8, 9, 10, 11, 12, 13, 14], 36),
    "te_blocks_in_step": ([1] * 5 + [3] * 5, 36),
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
    return next(t for t in system.all_terms if isinstance(t, tied_elastic.TiedElastic))


def at_rest(system, time=0.0):
    return State(time, wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE))


def moved(system, scale=0.05, time=0.3, seed=5):
    rng = np.random.default_rng(seed)
    return State(time, wp.array(scale * rng.standard_normal((system.n, 3)), dtype=wp.vec3d, device=DEVICE))


class FebioAgreementTests(unittest.TestCase):
    def agree(self, name):
        ref, model = load(name)
        system = build_system(model, device=DEVICE)
        results = run(system)
        du, ds = against_febio(self, ref, model, results)
        self.assertLess(du, AGREE)
        self.assertLess(ds, AGREE)
        iterations, tied_points = FEBIO_CASES[name]
        # The anchors do not depend on the iterates, and the stiffness is
        # FEBio's, as stored: FEBio's count in every time step. One of
        # allowance where a count is decided at the convergence threshold.
        ours = np.array([s.iterations for s in results.states[1:]])
        self.assertLessEqual(int(abs(ours - np.array(iterations)).max()), 1)
        self.assertEqual(term_of(system).tied_points, tied_points)
        return system, results

    def test_one_pass(self):
        system, results = self.agree("te_blocks")
        # The faces stay at the separation they started with: the gap
        # vector of each tied point is what it was, to the penalty.
        term = term_of(system)
        traction = results.states[-1].contact["tie"]["contact traction"]
        self.assertLess(abs(traction).max() / float(term.penalty.numpy()[0]), 0.05)

    def test_two_passes_and_the_symmetric_stiffness(self):
        system, _ = self.agree("te_blocks_two_pass")
        term = term_of(system)
        self.assertEqual((len(term.passes), term.symmetric), (2, 1))

    def test_non_symmetric_stiffness_in_a_symmetric_matrix(self):
        system, _ = self.agree("te_blocks_stored")
        self.assertTrue(term_of(system)._symmetric_by_step[0])

    def test_the_stored_triangle_decides_the_iterations(self):
        """With the stiffness as computed, the same input converges in the
        3 iterations per time step of `te_blocks`, to the same states:
        FEBio's 5 to 14 come from the triangle its symmetric format keeps."""
        ref, model = load("te_blocks_stored")
        system = build_system(model, device=DEVICE)
        term_of(system).febio_symmetric_storage = False
        results = run(system)
        du, _ = against_febio(self, ref, model, results)
        self.assertLess(du, 1e-6)
        self.assertEqual([s.iterations for s in results.states[1:]], [3] * 10)

    def test_interface_declared_in_a_step(self):
        system, results = self.agree("te_blocks_in_step")
        self.assertNotIn("tie", results.states[3].contact)
        # The separation kept is that of the start of step 2: 0.1 and half
        # of the 0.25 by which the top is lifted.
        gap = term_of(system).passes[0].gap0.numpy()
        np.testing.assert_allclose(gap[:, 2], -0.225, rtol=1e-12)


class TermTests(unittest.TestCase):
    def system(self, case="te_blocks"):
        _, model = load(case)
        system = build_system(model, device=DEVICE)
        return system, term_of(system)

    def test_anchors_and_the_gap_at_activation(self):
        system, term = self.system()
        term.update(at_rest(system))
        each = term.passes[0]
        # 9 facets of 4 points, all over the lower block: all tied, each to
        # the point straight below it, 0.1 away.
        self.assertEqual(term.tied_points, 36)
        np.testing.assert_allclose(each.gap0.numpy(), [[0.0, 0.0, -0.1]] * 36, atol=1e-14)
        self.assertLessEqual(abs(each.where.numpy()).max(), 1.0 + term.search_tol)
        # No force at activation: the separation is kept, not closed.
        out = wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE)
        term.residual(at_rest(system), None, out)
        np.testing.assert_allclose(out.numpy(), 0.0, atol=1e-14)
        # Later updates project nothing anew.
        before = each.hit.numpy().copy(), each.where.numpy().copy()
        term.update(moved(system, scale=0.3))
        np.testing.assert_array_equal(each.hit.numpy(), before[0])
        np.testing.assert_array_equal(each.where.numpy(), before[1])

    def stiffness(self, case, symmetric_storage=False):
        """(K dx from `contact_matrix`, from `apply_own_tangent`, and minus
        a central difference of the forces), at a moved state."""
        system, term = self.system(case)
        term.febio_symmetric_storage = symmetric_storage
        term.update(at_rest(system))
        state = moved(system)
        n = system.n
        rng = np.random.default_rng(9)
        dx = 1e-6 * rng.standard_normal((n, 3))
        forces = []
        for sign in (-1.0, 1.0):
            there = State(0.3, wp.array(state.u.numpy() + sign * dx, dtype=wp.vec3d, device=DEVICE))
            out = wp.zeros(n, dtype=wp.vec3d, device=DEVICE)
            term.residual(there, None, out)
            forces.append(out.numpy())
        # Action and reaction.
        np.testing.assert_allclose(forces[0].sum(axis=0), 0.0, atol=1e-12 * abs(forces[0]).max())
        term.linearize(state, None)
        x = wp.array(dx, dtype=wp.vec3d, device=DEVICE)
        K = term.contact_matrix(wp.array(np.ones((n, 3)), dtype=wp.vec3d, device=DEVICE))
        Kx = wp.zeros(n, dtype=wp.vec3d, device=DEVICE)
        wp.sparse.bsr_mv(K, x, Kx, alpha=1.0, beta=0.0)
        own = wp.zeros(n, dtype=wp.vec3d, device=DEVICE)
        term.apply_own_tangent(x, own, 1.0)
        return Kx.numpy(), own.numpy(), -(forces[1] - forces[0]) / 2.0

    def test_non_symmetric_stiffness_is_exact(self):
        """FETiedElasticInterface::StiffnessMatrix with `symmetric_stiffness`
        0 is the derivative of the force: the force is linear in the
        positions but for the area J, whose derivative the A term is."""
        Kx, own, difference = self.stiffness("te_blocks")
        scale = abs(Kx).max()
        np.testing.assert_allclose(own, Kx, atol=1e-12 * scale)
        np.testing.assert_allclose(difference, Kx, atol=1e-7 * scale)

    def test_symmetric_stiffness_is_its_symmetric_part(self):
        Kx, own, difference = self.stiffness("te_blocks_two_pass")
        scale = abs(Kx).max()
        np.testing.assert_allclose(own, Kx, atol=1e-12 * scale)
        error = abs(difference - Kx).max() / scale
        self.assertGreater(error, 1e-5)  # not the derivative
        self.assertLess(error, 0.2)  # and near it: the A term is small against the I term

    def test_anchors_in_the_restart_record(self):
        system, term = self.system("te_blocks_two_pass")
        self.assertIsNone(term.restart_data())  # not activated yet
        term.update(at_rest(system))
        data = term.restart_data()
        self.assertEqual(sorted(data), ["facet", "gap", "where"])
        points = sum(4 * p.count for p in term.passes)
        self.assertEqual(
            (data["facet"].shape, data["where"].shape, data["gap"].shape), ((points,), (points, 2), (points, 3))
        )
        self.assertEqual(int((data["facet"] >= 0).sum()), 45)
        other, again = self.system("te_blocks_two_pass")
        again.set_restart_data(data, at_rest(other, 0.4))
        self.assertEqual(again.tied_points, 45)
        # Not projected anew at a moved state.
        again.update(moved(other, scale=0.3, time=0.5))
        np.testing.assert_array_equal(again.restart_data()["facet"], data["facet"])
        np.testing.assert_allclose(again.restart_data()["gap"], data["gap"], rtol=0, atol=0)
        again.set_restart_data(None, at_rest(other))
        self.assertEqual(again.tied_points, 0)

    def test_search_radius(self):
        """A point projects only within `search_radius` (FENormalProjection::Project2)."""
        _, model = load("te_blocks")
        changed = copy.deepcopy(model)
        changed.contact[0].child("search_radius").value = 0.05  # the faces are 0.1 apart
        term = term_of(build_system(changed, device=DEVICE))
        term.update(State(0.0, wp.zeros(term.n, dtype=wp.vec3d, device=DEVICE)))
        self.assertEqual(term.tied_points, 0)


class CoverageTests(unittest.TestCase):
    def test_the_cases_are_runnable(self):
        for case in FEBIO_CASES:
            with self.subTest(case):
                _, model = load(case)
                report = inspect_model(model)
                self.assertTrue(report.runnable, report.table())
                row = next(e for e in report.entries if e.febio_name == "tied-elastic")
                self.assertIn("at the separation it has then", row.note)

    def test_what_is_refused(self):
        _, model = load("te_blocks")

        def refused(change, reason):
            changed = copy.deepcopy(model)
            change(changed)
            report = inspect_model(changed)
            self.assertFalse(report.runnable, reason)
            row = next(e for e in report.entries if e.febio_name == "tied-elastic")
            self.assertIn(reason, row.note)

        def setting(tag, value):
            return lambda m: setattr(m.contact[0].child(tag), "value", value)

        refused(setting("laugon", "AUGLAG"), "augmented Lagrangian")
        refused(setting("auto_penalty", 1), "auto_penalty = 1")
        refused(lambda m: m.contact[0].children.append(Record("knee", value=1)), "setting 'knee'")
        refused(lambda m: m.contact[0].child("search_radius").attrs.update(lc="1"), "a load curve on 'search_radius'")

        def tri3(m):
            m.mesh.surfaces["upper_bottom"].facet_types[0] = "tri3"

        refused(tri3, "primary facets other than quad4")
        # knmult is declared by FEBio's class and not used by it.
        changed = copy.deepcopy(model)
        changed.contact[0].child("knmult").value = 0
        self.assertTrue(inspect_model(changed).runnable)

    def test_the_adjoint_refuses_the_term(self):
        _, model = load("te_blocks")
        system = build_system(model, device=DEVICE)
        with self.assertRaisesRegex(NotImplementedError, "gradients through this term"):
            adjoint_solve(system, at_rest(system), np.zeros((system.n, 3)))

    @unittest.skipUnless(SUITE, "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite")
    def test_suite_inputs(self):
        """co52 and co53 of the FEBio test suite (commit 986005f): the
        interface is read but for its augmented Lagrangian form, and each
        has a rigid body with free components."""
        for name in ("co52", "co53"):
            with self.subTest(name):
                report = inspect_model(read_feb(pathlib.Path(SUITE) / "Verify" / f"{name}.feb"))
                self.assertFalse(report.runnable)
                row = next(e for e in report.entries if e.febio_name == "tied-elastic")
                self.assertIn("augmented Lagrangian", row.note)


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
