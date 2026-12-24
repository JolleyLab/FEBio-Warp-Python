# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Sliding-elastic contact onto a target beyond `search_radius` (contact/octree.py).

FEBio draws a point to a facet farther away than `search_radius` where a box
of its octree reaches both (references/small_problems/generate_search_radius.py).

Measured on CPU against FEBio develop at a2a2bdac: displacement 3e-10 of the
largest or better, but for state 2 of `se_short_radius`, 4.4e-6: one
point meets two neighbouring triangles there, both inside the band of
`search_tol`, and FEBio's gap is that of the triangle not chosen here; the gap of every facet at the end 3e-11 mm.
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, run
from febio_warp.contact.octree import MAX_FACETS, leaves
from febio_warp.contact.sliding_elastic import SlidingElastic
from febio_warp.io import read_feb

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
NAMES = ("se_short_radius", "se_short_radius_quad", "se_short_radius_flipped")


def load(case):
    ref = json.loads((CASES / "febio_dev" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def logged(ref, name):
    rec = next(r for r in ref["records"] if name in r["data"])
    return rec["items"], np.array(rec["values"]), rec["data"]


def interface(system):
    return next(t for t in system.terms if isinstance(t, SlidingElastic))


class LeavesTests(unittest.TestCase):
    def test_every_facet_is_in_the_leaves_its_box_overlaps(self):
        _, model = load("se_short_radius")
        term = interface(build_system(model, device="cpu"))
        nodes, facets = term.X.numpy(), term.targets.numpy()
        lower, upper, first, members = leaves(nodes, facets, term.search_tol)
        self.assertGreater(len(lower), 8)
        corners = nodes[facets[:, :3]]
        low, high = corners.min(axis=1), corners.max(axis=1)
        for i in range(len(lower)):
            held = np.flatnonzero(((high >= lower[i]) & (low <= upper[i])).all(axis=1))
            np.testing.assert_array_equal(np.sort(members[first[i] : first[i + 1]]), held)
            self.assertLessEqual(len(held), MAX_FACETS)


class AgainstFEBio(unittest.TestCase):
    def compare(self, case, tolerance):
        ref, model = load(case)
        system = build_system(model, device=DEVICE)
        results = run(system)
        items, want, _ = logged(ref, "ux")
        nodes = model.mesh.node_index(items)
        u = np.stack([s.displacement[nodes] for s in results.states])
        self.assertEqual(u.shape, want.shape)
        self.assertGreater(abs(want).max(), 1.0)
        self.assertLess(abs(u - want).max() / abs(want).max(), tolerance)
        self.assertLess(abs(u[-1] - want[-1]).max() / abs(want).max(), 1e-8)
        _, want, names = logged(ref, "contact gap")
        term = interface(system)
        np.testing.assert_allclose(
            term.results()["contact gap"], want[-1][:, names.index("contact gap")], rtol=0, atol=1e-8
        )
        return term

    def test_points_are_drawn_from_beyond_the_radius(self):
        # 4.4e-6 in one state (module docstring).
        term = self.compare("se_short_radius", 2e-5)
        self.assertGreater((term.gap.numpy() < -term.search_radius).sum(), 10)
        self.assertGreater((term.hit.numpy() < 0).sum(), 0)  # and some points find nothing

    def test_quad4_target(self):
        term = self.compare("se_short_radius_quad", 1e-8)
        self.assertGreater((term.gap.numpy() < -term.search_radius).sum(), 10)

    def test_the_radius_limits_the_other_side(self):
        # A control: the octree does not decide this case.
        term = self.compare("se_short_radius_flipped", 1e-8)
        self.assertGreater((term.hit.numpy() < 0).sum(), 0)
        self.assertLessEqual(term.gap.numpy().max(), term.search_radius)


class SearchTests(unittest.TestCase):
    def test_the_hierarchy_proposes_every_leaf_the_loop_finds(self):
        rng = np.random.default_rng(3)
        for case in NAMES:
            _, model = load(case)
            system = build_system(model, device=DEVICE)
            term = interface(system)
            entry = system.fields.entries_of("displacement")
            leaflet = entry[np.unique(model.mesh.block("Leaflet").connectivity)]
            for lift in (-0.3, 0.0, 0.4):
                state = system.state()
                u = np.zeros((system.n, 3))
                u[leaflet] = 0.05 * rng.standard_normal((len(leaflet), 3))
                u[leaflet, 2] += lift
                state.u.assign(u)
                found = {}
                for search in ("all", "bvh"):
                    term.search = search
                    term.hit.fill_(-1)
                    term.update(state)
                    found[search] = term.hit.numpy().copy()
                np.testing.assert_array_equal(found["bvh"], found["all"], err_msg=case)


if __name__ == "__main__":
    unittest.main()
