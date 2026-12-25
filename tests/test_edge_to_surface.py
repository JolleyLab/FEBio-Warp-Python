# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FEBio's `edge-to-surface contact potential` (contact/edge_to_surface.py).

FEBio counterpart: FEEdgeToSurfaceContactPotential. An edge element has its
two integration points at its nodes, each with half its current length; a
facet of the surface has nodal integration too (the surface of a surface
constraint), a quad4 its four nodes with weight 1 and the Jacobian there.
Every pair of an edge point and a facet point within R_out adds the force
of the contact potential's law along the line between them.

Here: the force of one edge against one facet against FEBio's sum written
out on the host, and against central differences of the energy; the tangent
against central differences of the force at fixed weights; the coverage
report. Against FEBio on `bk_edge_on_plate` of references/small_problems:
the edge of a bar pressed onto a plate.
"""

import hashlib
import json
import pathlib
import unittest
from unittest import mock

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.assembly.system import State
from febio_warp.contact import edge_to_surface
from febio_warp.io import read_feb
from febio_warp.materials.status import NEGATIVE_JACOBIAN, OK
from febio_warp.sensitivity import adjoint
from febio_warp.solvers.linear.warp_linear import dense

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
CASE = "bk_edge_on_plate"
KC, P, R_IN, R_OUT = 1e-2, 4.0, 0.3, 0.5  # of the input


def load():
    ref = json.loads((CASES / "febio" / f"{CASE}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def term_of(system):
    return next(t for t in system.terms if isinstance(t, edge_to_surface.EdgeToSurfacePotential))


def one_edge_one_facet():
    """The model of the input cut down to one segment of the edge and one
    facet of the plate, with the edge moved to within R_in of the facet."""
    _, model = load()
    edge = next(r for r in model.mesh.other if r.tag == "Edge")
    edge.children = edge.children[1:2]
    surface = model.mesh.surfaces["plate_top"]
    keep = 4  # a facet under the segment
    surface.facets, surface.facet_types, surface.ids = (
        [surface.facets[keep]],
        [surface.facet_types[keep]],
        surface.ids[keep : keep + 1],
    )
    return model


def febio_force(X, segment, quad, X0=None):
    """FEEdgeToSurfaceContactPotential::ElementForce for one edge element
    and one quad4 facet, both with nodal integration, on the host. The
    weights (half the segment length, the facet Jacobian at its nodes) are
    those of X, the current configuration, as FEBio 4.13.0 has them; or of
    X0, the reference one, as FEBio develop since a2a2bdac (m_J0)."""
    W = X if X0 is None else X0
    c1 = 0.5 * P * KC / ((R_OUT - R_IN) * R_IN ** (P + 1.0))
    c2 = KC / R_IN**P - c1 * (R_IN - R_OUT) ** 2

    def derive(r):
        if r < R_IN:
            return KC / r**P - c2
        return c1 * (r - R_OUT) ** 2 if r < R_OUT else 0.0

    force = np.zeros_like(X)
    half = 0.5 * np.linalg.norm(W[segment[1]] - W[segment[0]])
    corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    for a in range(2):
        r1 = X[segment[a]]
        for b, (r, s) in enumerate(corners):
            dNr = 0.25 * np.array([-(1 - s), (1 - s), (1 + s), -(1 + s)])
            dNs = 0.25 * np.array([-(1 - r), -(1 + r), (1 + r), (1 - r)])
            J2 = np.linalg.norm(np.cross(dNr @ W[quad], dNs @ W[quad]))
            d = r1 - X[quad[b]]
            dist = np.linalg.norm(d)
            F = d / dist * derive(dist) * half * J2
            force[segment[a]] += F
            force[quad[b]] -= F
    return force


class OnePairOfElementsTests(unittest.TestCase):
    """FEBio's law of 4.13.0, with current weights (contact="febio-4.13")."""

    contact = "febio-4.13"

    def setUp(self):
        self.model = one_edge_one_facet()
        self.system = build_system(self.model, device=DEVICE, contact=self.contact)
        self.term = term_of(self.system)
        edge = self.model.mesh.edge("wire")[0]
        self.segment = self.system.fields.entries_of("displacement", edge)
        self.quad = self.system.fields.entries_of("displacement", self.model.mesh.surfaces["plate_top"].facets[0])
        rng = np.random.default_rng(0)
        # The segment lowered to about 0.18 above the facet (inside R_in for
        # some point pairs, between R_in and R_out for others), and every
        # node moved a little so that nothing is symmetric.
        u = 0.02 * rng.normal(size=(self.system.n, 3))
        u[self.segment, 2] -= 0.42
        self.u = u

    def force(self, u):
        state = State(0.0, wp.array(u, dtype=wp.vec3d, device=DEVICE))
        self.term.update(state)
        out = wp.zeros(self.system.n, dtype=wp.vec3d, device=DEVICE)
        self.term.residual(state, None, out)
        return out.numpy().copy(), state

    def test_points_are_at_the_nodes(self):
        """Two points of the edge at its two nodes, four of the facet at its
        four: nodal integration on both (FE_LINE2NI, FE_QUAD4NI)."""
        points = self.term.potential.points
        self.assertEqual(points.count, 6)
        self.assertEqual(self.term.edge_points, 2)
        np.testing.assert_array_equal(np.sort(points.pt_w, axis=1)[:, -1], 1.0)  # one node carries each point

    def test_force_is_febio_sum_over_the_point_pairs(self):
        force, _ = self.force(self.u)
        X = self.term.X.numpy() + self.u
        expected = febio_force(
            X, self.segment, self.quad, X0=None if self.contact == "febio-4.13" else self.term.X.numpy()
        )
        self.assertGreater(abs(expected).max(), 1e-4)
        np.testing.assert_allclose(force, expected, rtol=0, atol=1e-13 * abs(expected).max())
        # Action and reaction, and a pair inside R_in and one outside it.
        np.testing.assert_allclose(force.sum(axis=0), 0.0, atol=1e-16)
        distances = np.linalg.norm(X[self.segment][:, None] - X[self.quad][None], axis=2)
        self.assertLess(distances.min(), R_IN)
        self.assertGreater(distances.max(), R_IN)

    def test_tangent_is_the_derivative_of_the_force_at_fixed_weights(self):
        """The tangent is the second derivative of the pair energy with the
        integration weights held, which is FEBio's stiffness too
        (ElementStiffness differentiates the law and not the Jacobians):
        against central differences of the force with the weights of the
        state held."""
        _, state = self.force(self.u)
        everything_free = wp.array(np.ones((self.system.n, 3)), dtype=wp.vec3d, device=DEVICE)
        K = dense(self.term.contact_matrix(everything_free))
        potential = self.term.potential
        held = wp.clone(potential.search.cur_weight)

        def force_at(u):
            x = wp.array(self.term.X.numpy() + u, dtype=wp.vec3d, device=DEVICE)
            out = wp.zeros(self.system.n, dtype=wp.vec3d, device=DEVICE)
            saved, potential.weight_mode = potential.weight, "reference"
            potential.weight = wp.clone(held)
            potential.energy_force(x, out)
            potential.weight, potential.weight_mode = saved, "current"
            return out.numpy().reshape(-1)

        n = self.system.n
        h = 1e-6
        touched = np.concatenate([self.segment, self.quad])
        for entry in touched:
            for c in range(3):
                du = np.zeros((n, 3))
                du[entry, c] = h
                column = -(force_at(self.u + du) - force_at(self.u - du)) / (2 * h)
                np.testing.assert_allclose(K[:, 3 * entry + c], column, rtol=0, atol=1e-6 * abs(K).max())
        self.assertGreater(abs(K).max(), 1e-3)


class OnePairOfElementsDevTests(OnePairOfElementsTests):
    """FEBio's law since its commit a2a2bdac, with reference weights
    (contact="febio-dev", the default): the force with FEBio's m_J0, and a
    tangent that is the derivative of the force itself, the weights being
    constants."""

    contact = "febio-dev"

    def test_the_default_is_the_dev_law(self):
        self.assertEqual(build_system(self.model, device=DEVICE).choices["contact"], "febio-dev")
        self.assertEqual((self.term.tier, self.term.potential.weight_mode), ("febio-dev", "reference"))

    def test_tangent_is_the_derivative_of_the_force_at_fixed_weights(self):
        """The weights are fixed by construction here: the test of the
        tangent is the next one, on the force itself."""
        self.test_tangent_is_the_derivative_of_the_force()

    def test_tangent_is_the_derivative_of_the_force(self):
        self.force(self.u)
        everything_free = wp.array(np.ones((self.system.n, 3)), dtype=wp.vec3d, device=DEVICE)
        K = dense(self.term.contact_matrix(everything_free))
        n, h = self.system.n, 1e-6
        for entry in np.concatenate([self.segment, self.quad]):
            for c in range(3):
                du = np.zeros((n, 3))
                du[entry, c] = h
                column = -(self.force(self.u + du)[0] - self.force(self.u - du)[0]).reshape(-1) / (2 * h)
                np.testing.assert_allclose(K[:, 3 * entry + c], column, rtol=0, atol=1e-6 * abs(K).max())
        self.assertGreater(abs(K).max(), 1e-3)

    def test_a_pair_at_zero_distance_cuts_the_step(self):
        """FEBio develop throws NegativeJacobianDetected where a point pair
        of an active element pair is at zero distance; here `update` says
        so. With the law of 4.13.0 the pair adds nothing, as before."""
        X = self.term.X.numpy()
        u = np.zeros((self.system.n, 3))
        u[self.segment[0]] = X[self.quad[0]] - X[self.segment[0]]  # an edge node on a facet node
        state = State(0.0, wp.array(u, dtype=wp.vec3d, device=DEVICE))
        self.assertEqual(self.term.update(state), NEGATIVE_JACOBIAN)
        earlier = term_of(build_system(self.model, device=DEVICE, contact="febio-4.13"))
        self.assertEqual(earlier.update(state), OK)
        self.assertEqual(self.term.update(State(0.0, wp.array(self.u, dtype=wp.vec3d, device=DEVICE))), OK)


class CoverageTests(unittest.TestCase):
    def test_the_input_is_supported(self):
        _, model = load()
        report = inspect_model(model)
        self.assertTrue(report.runnable, msg=report.table())
        row = next(e for e in report.entries if e.febio_name == edge_to_surface.TYPE)
        self.assertEqual(row.status, "implemented")

    def test_what_is_not_read_is_refused(self):
        def note(change):
            _, model = load()
            record = next(c for s in model.other_sections if s.tag == "Constraints" for c in s.children)
            change(record)
            report = inspect_model(model)
            self.assertFalse(report.runnable)
            return next(e.note for e in report.missing() if e.febio_name == edge_to_surface.TYPE)

        self.assertIn("must not be negative", note(lambda r: r.set("R0_min", -0.1)))
        self.assertIn("not resolved", note(lambda r: r.attrs.update(surface="nowhere")))
        self.assertIn("edgelist", note(lambda r: r.set("edgelist", "nowhere")))
        self.assertIn("not read", note(lambda r: r.set("laugon", 1)))

    def test_a_load_curve_on_a_setting_is_refused(self):
        """No setting of this interface follows one, in either form."""
        for kind, tags in (
            (edge_to_surface.TYPE, edge_to_surface._SETTINGS),
            (edge_to_surface.SMOOTH_TYPE, edge_to_surface._SETTINGS + edge_to_surface._SMOOTH_SETTINGS),
        ):
            for tag in tags:
                with self.subTest(kind=kind, tag=tag):
                    _, model = load()
                    record = next(c for s in model.other_sections if s.tag == "Constraints" for c in s.children)
                    record.attrs["type"] = kind
                    # 1 where the input does not have the setting: a valid
                    # radius and number of points.
                    value = 0.0 if tag in ("R0_min", "w_tol") else record.get(tag, 1)
                    record.set(tag, value)
                    self.assertTrue(inspect_model(model).runnable)
                    record.child(tag).attrs["lc"] = "1"
                    report = inspect_model(model)
                    self.assertFalse(report.runnable)
                    note = next(e.note for e in report.missing() if e.febio_name == kind)
                    self.assertIn(f"load curve on {tag} is not followed: give a constant", note)

    def test_r0_min_with_the_dev_law_only(self):
        """R0_min above zero: a reference distance, per element pair, as
        FEBio develop since a2a2bdac. Refused with
        the law of 4.13.0, which compared the squared distance with it."""
        _, model = load()
        record = next(c for s in model.other_sections if s.tag == "Constraints" for c in s.children)
        record.set("R0_min", 0.1)
        report = inspect_model(model)
        self.assertTrue(report.runnable)
        row = next(e for e in report.entries if e.febio_name == edge_to_surface.TYPE)
        self.assertIn("R0_min a reference distance per element pair", row.note)
        term = term_of(build_system(model, device=DEVICE))
        self.assertTrue(term.element_pairs)
        with self.assertRaises(ValueError) as caught:
            build_system(model, device=DEVICE, contact="febio-4.13")
        self.assertIn("R0_min", str(caught.exception))

    def test_w_tol_is_said_to_have_no_effect(self):
        _, model = load()
        record = next(c for s in model.other_sections if s.tag == "Constraints" for c in s.children)
        record.set("w_tol", 0.6)
        report = inspect_model(model)
        self.assertTrue(report.runnable)
        row = next(e for e in report.entries if e.febio_name == edge_to_surface.TYPE)
        self.assertIn("w_tol has no effect", row.note)


class FebioAgreementTests(unittest.TestCase):
    def test_edge_of_a_bar_pressed_onto_a_plate(self):
        """Displacement of every node and stress of every element at every
        state against FEBio (4.13.0 at e4df3f8, contact="febio-4.13"), to
        1e-9 of the largest value (measured 1e-12 and 2e-12). The four free nodes of the edge
        show how the contact force is shared between them: they are pushed
        back by a tenth to a fifth of what the bar is lowered by, each by
        another amount, since the bar is off the middle of the plate."""
        ref, model = load()
        system = build_system(model, device=DEVICE, contact="febio-4.13")
        results = run(system)
        logged = np.array(ref["records"][0]["values"])
        mine = np.stack([s.displacement for s in results.states])
        self.assertEqual(mine.shape, logged.shape)
        np.testing.assert_allclose(mine, logged, rtol=0, atol=1e-9 * abs(logged).max())
        stress_ref = np.array(ref["records"][1]["values"])
        stress = np.stack([np.concatenate([s.stress[b.name] for b in model.mesh.blocks]) for s in results.states])
        np.testing.assert_allclose(stress, stress_ref, rtol=0, atol=1e-9 * abs(stress_ref).max())
        edge = model.mesh.edge("wire")
        nodes = np.unique(edge)
        pushed_back = logged[-1][nodes, 2] + 0.45
        self.assertGreater(pushed_back.min(), 0.02)
        self.assertGreater(np.ptp(pushed_back), 0.01)
        self.assertGreater(results.states[-1].contact[term_of(system).name]["pairs"], 0)

    def gradient(self, contact):
        from febio_warp.sensitivity.check import check_parameter_gradients

        _, model = load()
        model.steps[0].control.child("solver").set("dtol", 1e-11)
        system = build_system(model, device=DEVICE, contact=contact)
        name = f"{term_of(system).name}.kc"
        node = system.fields.entries_of("displacement", model.mesh.surfaces["plate_top"].facets[4])[0]

        def output(u):
            dJ = np.zeros_like(u)
            dJ[node, 2] = 1.0
            return float(u[node, 2]), dJ

        (row,) = check_parameter_gradients(system, output, rel_step=1e-4, parameters=[name])
        self.assertGreater(abs(row.finite_difference), 1e-3)
        return row

    def test_gradient_with_respect_to_kc_dev(self):
        """With reference weights the adjoint's tangent is the derivative of
        the residual for the pairs held, and the gradient agrees with
        central differences."""
        row = self.gradient("febio-dev")
        self.assertLess(row.relative_error, 1e-5)

    def test_gradient_with_respect_to_kc(self):
        """`kc` is a parameter of the system. Adjoint against central
        differences on a displacement of the plate.

        The gradient is approximate, by 2 percent here (measured 1.6), and
        the test holds 5: FEBio's law has the current lengths and areas as
        its integration weights and does not differentiate them, in its
        stiffness or here, so the tangent the adjoint solves with is not
        the derivative of the residual. The contact potential between
        surfaces has the same with FEBio's form of the law, and a smooth
        form with reference weights beside it, whose gradient is exact;
        this interface has FEBio's form only. That is the law of 4.13.0
        (contact="febio-4.13"); with FEBio's law since a2a2bdac the weights
        are constants (`test_gradient_with_respect_to_kc_dev`)."""
        from febio_warp.sensitivity.check import check_parameter_gradients

        _, model = load()
        model.steps[0].control.child("solver").set("dtol", 1e-11)
        system = build_system(model, device=DEVICE, contact="febio-4.13")
        name = f"{term_of(system).name}.kc"
        self.assertIn(name, system.parameters())
        node = system.fields.entries_of("displacement", model.mesh.surfaces["plate_top"].facets[4])[0]

        def output(u):
            dJ = np.zeros_like(u)
            dJ[node, 2] = 1.0
            return float(u[node, 2]), dJ

        with self.assertRaisesRegex(NotImplementedError, "febio-dev"):
            check_parameter_gradients(system, output, rel_step=1e-4, parameters=[name])
        with mock.patch.object(adjoint, "refuse_current_weights", lambda system: None):
            (row,) = check_parameter_gradients(system, output, rel_step=1e-4, parameters=[name])
        self.assertGreater(abs(row.finite_difference), 1e-3)
        self.assertLess(row.relative_error, 5e-2)
        self.assertEqual(np.sign(row.adjoint), np.sign(row.finite_difference))


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
