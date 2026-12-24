# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FEBio's rule for `w_tol` and `R0_min` of a contact potential: they decide
which element pairs are active (contact/search.py, `flag_pairs_by_element`).

FEBio counterpart: FEContactPotential::Update and ElementForce. Element e2 is
an active element of the primary element e1 when one integration point n of
e1 and one m of e2 have

    |x_n - x_m| < R_out,  |e . n_n| >= w_tol,  |X_n - X_m| >= R0_min,

with e the unit vector between them and n_n the current normal at the point
of e1. Every point pair of an active element pair is then summed, in FEBio
4.13.0 with no test of its own; FEBio develop since its commit f1a2b86 leaves
out a point pair with |X_n - X_m| < R0_min (`gate_points`).

Here: a pair of facets built by hand, where some point pairs pass the normal
test and others fail, so that the rule per element pair and the rule per
point pair (what this code had until November 30, 2026, and still has
without the element tables) give different active sets; the counts 0, 1 and
2 where one surface is in contact with itself; and forces against FEBio's
two loops written out on the host. The comparisons with FEBio runs are in
tests/test_contact_in_run.py, tests/test_truss_chordae.py and
tests/test_valve_outputs.py.
"""

import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.contact import ContactPoints, ContactPotential, PotentialParams, quad_facet_points

R_OUT, R_IN, KC, P = 1.0, 0.4, 0.7, 4.0


def facet_tables(points):
    """Facet of each point, numbered over the bodies, and the points of each
    facet, as contact/in_run.py builds them."""
    first = np.concatenate(
        [[0], np.cumsum([points.element[points.body == b].max() + 1 for b in np.unique(points.body)])]
    )
    facet = (first[points.body] + points.element).astype(np.int32)
    count = np.bincount(facet)
    table = np.full((len(count), count.max()), -1, dtype=np.int32)
    filled = np.zeros(len(count), dtype=int)
    for i, f in enumerate(facet):
        table[f, filled[f]] = i
        filled[f] += 1
    return facet, table


def potential(nodes, points, same, w_tol, r0_min=0.0, element_pairs=True, exclusion="neighbors", gate_points=False):
    """The law with FEBio's current weights, with or without the element rule."""
    pair_class = np.array([[0]]) if same else np.array([[-1, 0], [0, -1]])
    by_element = dict(scale=1.0) if element_pairs else dict(scale=2.0 if same else 1.0)
    params = PotentialParams(kc=KC, p=P, r_in=R_IN, r_out=R_OUT, r_self=r0_min, **by_element)
    extra = {}
    if element_pairs:
        facet, table = facet_tables(points)
        extra["element_gate"] = (facet, table, r0_min, 0)
        extra["gate_points"] = gate_points
    else:
        extra["r_cross"] = r0_min
    return ContactPotential(
        points, params, pair_class, nodes, len(nodes), exclusion=exclusion, w_tol=w_tol, weight_mode="current",
        device=DEVICE, **extra,
    )  # fmt: skip


def pairs_and_counts(contact, nodes):
    x = wp.array(nodes, dtype=wp.vec3d, device=DEVICE)
    contact.build_pairs(x)
    s = contact.search
    pairs = s.pair_array()
    return {tuple(p): int(on) for p, on in zip(pairs.tolist(), s.pair_on.numpy()[: len(pairs)])}


def febio_forces(nodes, points, same, w_tol, r0_min, neighbors=True, gate_points=False, reference=None):
    """Nodal forces by FEBio's loops, on the host: Update (the active
    elements of every primary element), then LoadVector with ElementForce,
    which skips a point pair within R0_min with `gate_points`. R0_min is
    compared in the configuration `reference`, `nodes` without it."""
    facet, table = facet_tables(points)
    X = nodes[points.pt_nodes]  # (points, 4, 3)
    x = np.einsum("pa,pai->pi", points.pt_w, X)
    x0 = x if reference is None else np.einsum("pa,pai->pi", points.pt_w, reference[points.pt_nodes])
    t1 = np.einsum("pa,pai->pi", points.pt_dw1, X)
    t2 = np.einsum("pa,pai->pi", points.pt_dw2, X)
    normal = np.cross(t1, t2)
    J = np.linalg.norm(normal, axis=1)
    normal /= J[:, None]
    Jw = points.rule_weight * J
    c1 = 0.5 * P * KC / ((R_OUT - R_IN) * R_IN ** (P + 1.0))
    c2 = KC / R_IN**P - c1 * (R_IN - R_OUT) ** 2

    def derive(r):
        if r < R_IN:
            return KC / r**P - c2
        return c1 * (r - R_OUT) ** 2 if r < R_OUT else 0.0

    primary = [f for f in range(len(table)) if points.body[table[f, 0]] == 0]
    secondary = primary if same else [f for f in range(len(table)) if points.body[table[f, 0]] == 1]
    nodes_of = lambda f: set(points.pt_nodes[table[f, 0]].tolist())
    forces = np.zeros_like(nodes)
    active = {}
    for e1 in primary:
        active[e1] = set()
        for e2 in secondary:
            shared = nodes_of(e1) & nodes_of(e2)
            if (shared if neighbors else nodes_of(e1) == nodes_of(e2)) and same:
                continue
            for n in table[e1]:
                for m in table[e2]:
                    d = x[n] - x[m]
                    dist = np.linalg.norm(d)
                    apart = np.linalg.norm(x0[n] - x0[m]) >= r0_min
                    if dist < R_OUT and abs(d @ normal[n]) / dist >= w_tol and apart:
                        active[e1].add(e2)
        for e2 in active[e1]:
            for n in table[e1]:
                for m in table[e2]:
                    d = x[n] - x[m]
                    r = np.linalg.norm(d)
                    if gate_points and np.linalg.norm(x0[n] - x0[m]) < r0_min:
                        continue
                    F = d / r * derive(r) * Jw[n] * Jw[m]
                    np.add.at(forces, points.pt_nodes[n], points.pt_w[n][:, None] * F)
                    np.add.at(forces, points.pt_nodes[m], -points.pt_w[m][:, None] * F)
    return forces, active


def our_forces(contact, nodes):
    x = wp.array(nodes, dtype=wp.vec3d, device=DEVICE)
    contact.build_pairs(x)
    f = wp.zeros(len(nodes), dtype=wp.vec3d, device=DEVICE)
    contact.energy_force(x, f)
    return f.numpy()


def quad(corner, a, b):
    """Four nodes of a parallelogram: corner, then along a, a + b, b."""
    corner, a, b = (np.asarray(v, dtype=float) for v in (corner, a, b))
    return np.array([corner, corner + a, corner + a + b, corner + b])


def two_bodies(first, second):
    nodes = np.concatenate([first, second])
    points = ContactPoints.concatenate(
        [
            quad_facet_points(np.array([[0, 1, 2, 3]]), nodes, body=0),
            quad_facet_points(np.array([[4, 5, 6, 7]]), nodes, body=1),
        ]
    )
    return nodes, points


class HandBuiltPairTests(unittest.TestCase):
    """One primary facet in the plane z = 0 and one secondary facet above
    it, shifted sideways, so that the direction between two points is steep
    for some point pairs and shallow for others."""

    def setUp(self):
        self.nodes, self.points = two_bodies(
            quad((0, 0, 0), (1, 0, 0), (0, 1, 0)), quad((0.75, 0, 0.3), (1, 0, 0), (0, 1, 0))
        )
        self.w_tol = 0.6

    def passing(self):
        """Point pairs that pass the normal test by the primary's normal, z."""
        x = np.einsum("pa,pai->pi", self.points.pt_w, self.nodes[self.points.pt_nodes])
        out = {}
        for i in range(4):
            for j in range(4, 8):
                d = x[j] - x[i]
                dist = np.linalg.norm(d)
                if dist < R_OUT:
                    out[i, j] = abs(d[2]) / dist >= self.w_tol
        return out

    def test_the_two_rules_give_different_active_sets(self):
        passing = self.passing()
        # The case is what it is meant to be: pairs in range of both kinds.
        self.assertGreater(sum(passing.values()), 0)
        self.assertGreater(sum(not v for v in passing.values()), 0)
        by_point = pairs_and_counts(
            potential(self.nodes, self.points, False, self.w_tol, element_pairs=False), self.nodes
        )
        by_element = pairs_and_counts(potential(self.nodes, self.points, False, self.w_tol), self.nodes)
        # Per point pair: the pairs that pass, and no others.
        self.assertEqual(set(by_point), {pair for pair, ok in passing.items() if ok})
        # Per element pair: one pair passes, so every pair in range is summed.
        self.assertEqual({pair for pair, on in by_element.items() if on}, set(passing))
        self.assertTrue(all(on == 1 for on in by_element.values()))
        self.assertGreater(len(passing), len(by_point))

    def test_no_point_pair_passes_no_pair_is_summed(self):
        # Far enough sideways that every direction is shallow.
        nodes, points = two_bodies(quad((0, 0, 0), (1, 0, 0), (0, 1, 0)), quad((1.3, 0, 0.2), (1, 0, 0), (0, 1, 0)))
        by_element = pairs_and_counts(potential(nodes, points, False, self.w_tol), nodes)
        self.assertGreater(len(by_element), 0)  # pairs in range, all switched off
        self.assertTrue(all(on == 0 for on in by_element.values()))
        np.testing.assert_array_equal(our_forces(potential(nodes, points, False, self.w_tol), nodes), 0.0)

    def test_only_the_normal_of_the_primary_counts(self):
        """A secondary facet standing on edge over the primary one: the
        directions are along the primary's normal and across the
        secondary's. With the surfaces as given every pair is summed; with
        the facet on edge as the primary, none is. The rule per point pair
        took either normal and kept the pairs both ways."""
        flat = quad((0, 0, 0), (1, 0, 0), (0, 1, 0))
        on_edge = quad((0.5, 0.3, 0.6), (0, 0.4, 0), (0, 0, 0.3))  # normal along x
        for first, second, summed in ((flat, on_edge, True), (on_edge, flat, False)):
            with self.subTest(primary_is_flat=summed):
                nodes, points = two_bodies(first, second)
                counts = pairs_and_counts(potential(nodes, points, False, 0.6), nodes)
                self.assertEqual(len(counts), 16)
                self.assertEqual(set(counts.values()), {1 if summed else 0})
                either = pairs_and_counts(potential(nodes, points, False, 0.6, element_pairs=False), nodes)
                self.assertEqual(len(either), 16)

    def test_reference_distance_is_a_test_of_the_element_pair(self):
        """R0_min above the distance of the nearest point pairs and below
        that of the farthest: one point pair passes, so the element pair is
        active and the near pairs are summed too. Per point pair they were
        left out."""
        nodes, points = two_bodies(quad((0, 0, 0), (1, 0, 0), (0, 1, 0)), quad((0.3, 0, 0.5), (1, 0, 0), (0, 1, 0)))
        by_element = pairs_and_counts(potential(nodes, points, False, 0.0, r0_min=0.7), nodes)
        by_point = pairs_and_counts(potential(nodes, points, False, 0.0, r0_min=0.7, element_pairs=False), nodes)
        self.assertGreater(len(by_point), 0)
        self.assertGreater(len(by_element), len(by_point))
        self.assertTrue(all(on == 1 for on in by_element.values()))
        # FEBio develop: the element pair is active and the near pairs are left out.
        both = pairs_and_counts(potential(nodes, points, False, 0.0, r0_min=0.7, gate_points=True), nodes)
        self.assertEqual({pair for pair, on in both.items() if on}, set(by_point))


class SelfContactCountTests(unittest.TestCase):
    def test_a_point_pair_is_summed_once_for_each_active_ordered_element_pair(self):
        """One surface of four facets that share no node: A flat with B flat
        above it, and, away from them, C on edge above a flat facet. A and B
        see each other by both normals (2); the flat facet sees C by its
        normal and C does not see it by its own (1)."""
        A = quad((0, 0, 0), (1, 0, 0), (0, 1, 0))
        B = quad((0, 0, 0.35), (1, 0, 0), (0, 1, 0))
        C = quad((3.5, 0.3, 0.6), (0, 0.4, 0), (0, 0, 0.3))  # on edge, away from A and B
        A2 = quad((3.0, 0, 0), (1, 0, 0), (0, 1, 0))  # a flat facet under C
        nodes = np.concatenate([A, B, C, A2])
        points = quad_facet_points(np.arange(16).reshape(4, 4), nodes, body=0)
        counts = pairs_and_counts(potential(nodes, points, True, 0.6), nodes)
        facet = points.element
        seen = {}
        for (i, j), on in counts.items():
            seen.setdefault(tuple(sorted((int(facet[i]), int(facet[j])))), set()).add(on)
        self.assertEqual(seen[0, 1], {2})  # A and B
        self.assertEqual(seen[2, 3], {1})  # C and the facet under it


class ForceTests(unittest.TestCase):
    """Nodal forces against FEBio's two loops written out on the host."""

    def random_facets(self, seed, count, same):
        rng = np.random.default_rng(seed)
        quads = []
        for _ in range(count):
            center = rng.uniform(0.0, 1.4, size=3)
            a = rng.normal(size=3)
            a /= np.linalg.norm(a)
            b = np.cross(a, rng.normal(size=3))
            b /= np.linalg.norm(b)
            quads.append(quad(center, 0.6 * a + 0.1 * b, 0.6 * b))
        nodes = np.concatenate(quads)
        index = np.arange(4 * count).reshape(count, 4)
        if same:
            return nodes, quad_facet_points(index, nodes, body=0)
        half = count // 2
        return nodes, ContactPoints.concatenate(
            [quad_facet_points(index[:half], nodes, body=0), quad_facet_points(index[half:], nodes, body=1)]
        )

    def check(self, same, w_tol, r0_min, gate_points=False):
        for seed in range(3):
            with self.subTest(seed=seed):
                nodes, points = self.random_facets(seed, 8, same)
                expected, active = febio_forces(nodes, points, same, w_tol, r0_min, gate_points=gate_points)
                ours = our_forces(potential(nodes, points, same, w_tol, r0_min, gate_points=gate_points), nodes)
                self.assertGreater(abs(expected).max(), 0.0)
                np.testing.assert_allclose(ours, expected, rtol=0, atol=1e-12 * abs(expected).max())
                if w_tol > 0.0:
                    # The rule per point pair gives other forces on the same facets.
                    other = our_forces(potential(nodes, points, same, w_tol, r0_min, element_pairs=False), nodes)
                    self.assertGreater(abs(other - expected).max(), 1e-6 * abs(expected).max())

    def test_two_surfaces(self):
        self.check(False, 0.6, 0.0)

    def test_one_surface_against_itself(self):
        self.check(True, 0.6, 0.0)

    def test_with_a_reference_distance(self):
        self.check(True, 0.3, 0.45)

    def test_with_a_reference_distance_per_point_pair_too(self):
        """FEBio develop since f1a2b86, on two surfaces and on one, and not
        the forces of 4.13.0 on the same facets."""
        self.check(True, 0.3, 0.45, gate_points=True)
        self.check(False, 0.3, 0.45, gate_points=True)
        nodes, points = self.random_facets(0, 8, True)
        with_points = our_forces(potential(nodes, points, True, 0.3, 0.45, gate_points=True), nodes)
        without = our_forces(potential(nodes, points, True, 0.3, 0.45), nodes)
        self.assertGreater(abs(with_points - without).max(), 1e-3 * abs(without).max())

    def test_the_reference_distance_is_not_the_current_one(self):
        """The facets moved apart from where they were built: R0_min is
        compared where they were built, and comparing it in the current
        configuration gives other forces."""
        for same in (True, False):
            with self.subTest(same=same):
                reference, points = self.random_facets(0, 8, same)
                shift = np.random.default_rng(7).uniform(-0.25, 0.25, size=(8, 3))
                nodes = reference + np.repeat(shift, 4, axis=0)
                contact = potential(reference, points, same, 0.3, 0.45, gate_points=True)
                ours = our_forces(contact, nodes)
                expected, _ = febio_forces(nodes, points, same, 0.3, 0.45, gate_points=True, reference=reference)
                scale = abs(expected).max()
                np.testing.assert_allclose(ours, expected, rtol=0, atol=1e-12 * scale)
                current, _ = febio_forces(nodes, points, same, 0.3, 0.45, gate_points=True)
                self.assertGreater(abs(current - expected).max(), 1e-3 * scale)

    def test_without_the_tests_the_two_rules_are_one(self):
        """w_tol 0 and R0_min 0: every element pair with a point pair in
        range is active, both ways, so the rule per point pair with the
        factor 2 of self-contact is the same sum."""
        for same in (False, True):
            with self.subTest(same=same):
                nodes, points = self.random_facets(5, 8, same)
                a = our_forces(potential(nodes, points, same, 0.0), nodes)
                b = our_forces(potential(nodes, points, same, 0.0, element_pairs=False), nodes)
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-13 * abs(b).max())
                np.testing.assert_allclose(
                    a, febio_forces(nodes, points, same, 0.0, 0.0)[0], rtol=0, atol=1e-12 * abs(b).max()
                )

    def test_tangent_is_the_derivative_of_the_force_at_fixed_pairs(self):
        """The tangent blocks carry the same counts as the forces: against
        central differences of the force with the pairs and their counts
        held (the active set is a switch, and FEBio does not differentiate
        the current weights either)."""
        nodes, points = self.random_facets(1, 8, True)
        contact = potential(nodes, points, True, 0.6)
        x = wp.array(nodes, dtype=wp.vec3d, device=DEVICE)
        contact.build_pairs(x)
        contact.search.update_points(x)
        K = contact.hessian_bsr()
        from febio_warp.solvers.linear.warp_linear import dense

        K = dense(K)
        rng = np.random.default_rng(2)
        v = rng.normal(size=nodes.shape)

        def force_at(positions):
            # Forces of the listed pairs with reference weights frozen at
            # `nodes`: move the points only.
            f = wp.zeros(len(nodes), dtype=wp.vec3d, device=DEVICE)
            contact.weight_mode = "reference"
            saved = contact.weight
            contact.weight = wp.clone(self._weights)
            contact.energy_force(wp.array(positions, dtype=wp.vec3d, device=DEVICE), f)
            contact.weight, contact.weight_mode = saved, "current"
            return f.numpy()

        contact.search.update_points(x)
        self._weights = wp.clone(contact.search.cur_weight)
        h = 1e-6
        dF = (force_at(nodes + h * v) - force_at(nodes - h * v)) / (2 * h)
        np.testing.assert_allclose(-(K @ v.reshape(-1)).reshape(-1, 3), dF, rtol=0, atol=1e-6 * abs(dF).max())


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
