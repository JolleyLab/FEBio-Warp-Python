# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Contact points by facet size (contact/points.py) and the check for facets
that pass through each other (contact/intersections.py).

DRAFT (contact in a run, November 2026). Closed forms and made-up geometry;
the measurement on a valve is in docs/design/contact_in_run.md.
"""

import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, run
from febio_warp.contact import in_run
from febio_warp.contact.intersections import FacetIntersections
from febio_warp.contact.points import quad_facet_points, quad_facet_points_by_size, quad_points_per_edge
from febio_warp.io import read_feb

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"


def strip(lengths):
    """Flat quads of height 1 in a row along x, with the given lengths."""
    xs = np.concatenate([[0.0], np.cumsum(lengths)])
    nodes = np.array([[x, y, 0.0] for x in xs for y in (0.0, 1.0)])
    quads = np.array([[2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1] for i in range(len(lengths))], dtype=np.int32)
    return nodes, quads


class PointsBySizeTests(unittest.TestCase):
    def test_points_per_edge(self):
        nodes, quads = strip([1.0, 2.0, 3.5])
        np.testing.assert_array_equal(quad_points_per_edge(quads, nodes, 1.0), [1, 2, 4])
        np.testing.assert_array_equal(quad_points_per_edge(quads, nodes, 0.5), [2, 4, 7])

    def test_small_facets_keep_the_default_rule_and_large_ones_get_a_lattice(self):
        nodes, quads = strip([1.0, 2.0, 3.5])  # longest edges 1, 2 and 3.5
        points = quad_facet_points_by_size(quads, nodes, body=0, max_spacing=1.0)
        per_facet = np.bincount(points.element)
        np.testing.assert_array_equal(per_facet, [4, 4, 16])  # 2 x 2 Gauss twice, then a 4 x 4 lattice
        # The weights of a facet sum to its area under either rule.
        area = np.array([points.weight[points.element == e].sum() for e in range(3)])
        np.testing.assert_allclose(area, [1.0, 2.0, 3.5], rtol=1e-13)
        # The facets that keep the rule have FEBio's points exactly.
        default = quad_facet_points(quads[:2], nodes, body=0)
        kept = points.element < 2
        np.testing.assert_array_equal(points.pt_nodes[kept], default.pt_nodes)
        np.testing.assert_array_equal(points.pt_w[kept], default.pt_w)
        np.testing.assert_array_equal(points.weight[kept], default.weight)
        # On the large facet neighboring points are no farther apart than asked.
        x = points.positions(nodes)[points.element == 2]
        nearest = np.array([np.sort(np.linalg.norm(x - p, axis=1))[1] for p in x])
        self.assertLessEqual(nearest.max(), 1.0)

    def test_nothing_large_gives_the_default_rule(self):
        nodes, quads = strip([1.0, 1.0])
        a = quad_facet_points_by_size(quads, nodes, body=0, max_spacing=1.0)
        b = quad_facet_points(quads, nodes, body=0)
        np.testing.assert_array_equal(a.pt_w, b.pt_w)
        np.testing.assert_array_equal(a.element, b.element)


class FacetIntersectionTests(unittest.TestCase):
    def count(self, nodes, triangles):
        check = FacetIntersections(np.array(triangles), DEVICE)
        return check.count(wp.array(np.array(nodes, dtype=np.float64), dtype=wp.vec3d, device=DEVICE))

    def test_two_triangles(self):
        flat = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
        through = [[0.2, 0.2, -0.5], [0.3, 0.2, 0.5], [0.2, 0.3, 0.5]]  # pierces the first
        above = [[0.2, 0.2, 0.1], [0.3, 0.2, 0.5], [0.2, 0.3, 0.5]]
        self.assertEqual(self.count(flat + through, [[0, 1, 2], [3, 4, 5]]), 1)
        self.assertEqual(self.count(flat + above, [[0, 1, 2], [3, 4, 5]]), 0)

    def test_nearly_coplanar_triangles_beside_each_other_do_not_count(self):
        """Two triangles of neighboring quads on one face of a fine mesh,
        sharing no node: nearly in one plane, about 0.009 apart, edges of
        0.1 to 0.2. They do not pass through each other. A test with a
        tolerance for the coplanar case reports them (it did, on FEBio's own
        result for a public FINESSE input)."""
        a = [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.15, 0.0]]
        b = [[0.21, 0.01, 6.9e-5], [0.4, 0.0, -4.1e-5], [0.21, 0.16, 6.2e-6]]
        self.assertEqual(self.count(a + b, [[0, 1, 2], [3, 4, 5]]), 0)
        # exactly in one plane and overlapping: still not a pass-through
        c = [[0.05, 0.02, 0.0], [0.3, 0.02, 0.0], [0.05, 0.2, 0.0]]
        self.assertEqual(self.count(a + c, [[0, 1, 2], [3, 4, 5]]), 0)
        # touching at a point of an edge, from one side: not a pass-through
        d = [[0.1, 0.0, 0.0], [0.1, 0.05, 0.1], [0.12, 0.05, 0.1]]
        self.assertEqual(self.count(a + d, [[0, 1, 2], [3, 4, 5]]), 0)

    def test_a_facet_listed_twice_is_tested_once(self):
        flat = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
        through = [[0.2, 0.2, -0.5], [0.3, 0.2, 0.5], [0.2, 0.3, 0.5]]
        once = [[0, 1, 2], [3, 4, 5]]
        self.assertEqual(self.count(flat + through, once + once), 1)
        self.assertEqual(self.count(flat + through, [*once, [2, 0, 1], [5, 3, 4]]), 1)  # the same facets, renumbered

    def test_triangles_that_share_a_node_are_not_tested(self):
        """Neighbors on a surface touch along an edge or at a corner; that is
        not a pass-through."""
        nodes = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.3]]
        self.assertEqual(self.count(nodes, [[0, 1, 2], [1, 3, 2]]), 0)

    def test_a_plate_pushed_through_another(self):
        """Two plates of quads, each quad as two triangles. Apart: none.
        One tilted through the other: the facets along the line of crossing."""
        n = 6
        grid = np.array([[i, j, 0.0] for i in range(n + 1) for j in range(n + 1)], dtype=float)
        quads = np.array(
            [
                [i * (n + 1) + j, (i + 1) * (n + 1) + j, (i + 1) * (n + 1) + j + 1, i * (n + 1) + j + 1]
                for i in range(n)
                for j in range(n)
            ]
        )
        triangles = np.concatenate([quads[:, :3], quads[:, [0, 2, 3]]])
        both = np.concatenate([triangles, triangles + len(grid)])
        upper = grid + [0.13, 0.17, 0.5]
        self.assertEqual(self.count(np.concatenate([grid, upper]), both), 0)
        tilted = upper.copy()
        # Crosses z = 0 along the line x = 2.87, which is no grid line of the
        # lower plate: a crossing that runs exactly along edges of the other
        # mesh is a touch, and is not counted.
        tilted[:, 2] = (upper[:, 0] - 2.87) * 0.4
        crossing = self.count(np.concatenate([grid, tilted]), both)
        self.assertGreater(crossing, n)


class InRunTests(unittest.TestCase):
    def model(self, case="sh_self_contact_fold"):
        ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
        return read_feb(CASES / ref["input"])

    def test_results_carry_the_count_and_it_is_zero_on_the_fold(self):
        for tier in ("febio", "smooth"):
            with self.subTest(tier=tier):
                results = run(build_system(self.model(), device=DEVICE, contact=tier))
                counts = [next(iter(s.contact.values()))["intersecting facet pairs"] for s in results.states]
                self.assertEqual(max(counts), 0)

    def test_smooth_tier_places_points_by_facet_size(self):
        """With a spacing far below the facet size every facet is refined;
        FEBio's form of the law keeps FEBio's rule whatever the setting."""
        kept = in_run.SMOOTH_POINT_SPACING
        in_run.SMOOTH_POINT_SPACING = 0.1
        try:
            fine = build_system(self.model(), device=DEVICE, contact="smooth")
            febio = build_system(self.model(), device=DEVICE, contact="febio")
        finally:
            in_run.SMOOTH_POINT_SPACING = kept
        default = build_system(
            self.model(),
            device=DEVICE,
        )  # the default: the smooth form at its own spacing
        count = lambda system: next(t for t in system.terms if t.element_type == "contact").potential.points.count
        self.assertEqual(count(febio), 4 * 54)  # 54 quad4 facets, 2 x 2 each
        self.assertGreater(count(fine), 4 * count(febio))
        self.assertGreaterEqual(count(default), count(febio))


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
