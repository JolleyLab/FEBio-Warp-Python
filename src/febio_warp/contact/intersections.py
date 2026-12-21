# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A check for facets that pass through each other.

Design note: docs/design/contact_in_run.md, "Do facets pass through each other?".

FEBio counterpart
    `check_intersections` of FEContactPotential: an edge against facet test
    over the contact surfaces that fails the step (FEBio then cuts it). Here
    only the detection exists: a count per state, reported with the results.
    It does not act on the solution, and `check_intersections` in an input
    is still refused by the coverage report.

Why it is needed
    The contact potential acts between contact points and does not know the
    facets. Where facets are larger than R_out, part of one can pass between
    the points of another without a force arising. A count of intersecting
    facet pairs says whether that happened.

What counts
    A pair of triangles that share no node, where an edge of one passes
    through the inside of the other: its two ends lie strictly on opposite
    sides of the other's plane, and the point where it meets that plane is
    strictly inside the triangle. Triangles that only touch, or lie in one
    plane beside each other, do not count: on a fine mesh two triangles of
    one leaflet that are two apart are nearly coplanar and close, and a test
    with a tolerance for the coplanar case (`wp.intersect_tri_tri` has one)
    reports them. That gave false counts on the fine public FINESSE inputs,
    and on FEBio's own result for them, which is how it was found.

    A facet listed twice (an input that names one set of facets as two
    surfaces) is tested once.

How Warp is used
    Each facet is one or two triangles. A `wp.HashGrid` in double precision
    on the triangle centroids gives the candidates (two triangles can only
    intersect if their centroids are closer than the sum of their reaches),
    and a kernel in double precision tests the six edges of each pair that
    is close enough. One host read per call.
"""

from __future__ import annotations

import numpy as np
import warp as wp

f64 = wp.float64
vec3d = wp.vec3d


@wp.kernel
def _centroids(
    x: wp.array(dtype=vec3d),
    tri: wp.array(dtype=wp.vec3i),
    centroid: wp.array(dtype=vec3d),
    own: wp.array(dtype=f64),
    reach: wp.array(dtype=f64),
):
    """Centroid of each triangle and its reach, the largest distance of a
    corner from the centroid, and the largest reach over all triangles."""
    t = wp.tid()
    a = x[tri[t][0]]
    b = x[tri[t][1]]
    c = x[tri[t][2]]
    m = (a + b + c) / f64(3.0)
    centroid[t] = m
    r = wp.max(wp.length(a - m), wp.max(wp.length(b - m), wp.length(c - m)))
    own[t] = r
    wp.atomic_max(reach, 0, r)


@wp.func
def edge_pierces(p: vec3d, q: vec3d, a: vec3d, b: vec3d, c: vec3d) -> bool:
    """Whether the segment p q passes through the inside of triangle a b c:
    p and q strictly on opposite sides of its plane, and the crossing point
    strictly inside. A segment in the plane, or one that only touches an
    edge or a corner, does not."""
    n = wp.cross(b - a, c - a)
    dp = wp.dot(n, p - a)
    dq = wp.dot(n, q - a)
    if dp * dq >= f64(0.0):
        return False
    x = p + (dp / (dp - dq)) * (q - p)
    # x is inside if it is on the inner side of all three edges.
    if wp.dot(wp.cross(b - a, x - a), n) <= f64(0.0):
        return False
    if wp.dot(wp.cross(c - b, x - b), n) <= f64(0.0):
        return False
    if wp.dot(wp.cross(a - c, x - c), n) <= f64(0.0):
        return False
    return True


@wp.func
def triangles_cross(a0: vec3d, a1: vec3d, a2: vec3d, b0: vec3d, b1: vec3d, b2: vec3d) -> bool:
    """An edge of one triangle passes through the inside of the other."""
    if edge_pierces(a0, a1, b0, b1, b2) or edge_pierces(a1, a2, b0, b1, b2) or edge_pierces(a2, a0, b0, b1, b2):
        return True
    if edge_pierces(b0, b1, a0, a1, a2) or edge_pierces(b1, b2, a0, a1, a2) or edge_pierces(b2, b0, a0, a1, a2):
        return True
    return False


@wp.kernel
def _count(
    grid: wp.uint64,
    x: wp.array(dtype=vec3d),
    tri: wp.array(dtype=wp.vec3i),
    centroid: wp.array(dtype=vec3d),
    own: wp.array(dtype=f64),
    reach: wp.array(dtype=f64),
    hits: wp.array(dtype=int),
    total: wp.array(dtype=int),
):
    """hits[i] = triangles j > i that share no node with i and intersect it;
    total[0] += their sum.

    Every point of a triangle is within its reach of its centroid, so two
    triangles that intersect have centroids no farther apart than the sum of
    their reaches. The query of triangle i covers its reach plus the largest
    one, and a pair farther apart than its two reaches (with a margin far
    above rounding) is skipped before the edge tests: both are necessary
    conditions, so the count is the same as testing every pair."""
    i = wp.tid()
    ti = tri[i]
    ci = centroid[i]
    ri = own[i]
    n = int(0)
    q = wp.hash_grid_query(grid, ci, ri + reach[0])
    j = int(0)
    while wp.hash_grid_query_next(q, j):
        if j <= i:
            continue
        bound = (ri + own[j]) * f64(1.0 + 1.0e-9)
        d = centroid[j] - ci
        if wp.dot(d, d) > bound * bound:
            continue
        tj = tri[j]
        shared = False
        for a in range(3):
            for b in range(3):
                if ti[a] == tj[b]:
                    shared = True
        if not shared:
            if triangles_cross(x[ti[0]], x[ti[1]], x[ti[2]], x[tj[0]], x[tj[1]], x[tj[2]]):
                n += 1
    hits[i] = n
    if n > 0:
        wp.atomic_add(total, 0, n)


class FacetIntersections:
    """Counts the pairs of triangles of a surface that intersect.

    Args:
        triangles: (n, 3) node indices (entries of the position array the
            calls are given). A quad facet is given as two triangles; the two
            share nodes and are never tested against each other.
        device: The Warp device.
    """

    def __init__(self, triangles: np.ndarray, device, grid_dim: int = 64):
        triangles = np.asarray(triangles, dtype=np.int32).reshape(-1, 3)
        # One facet under two names gives each triangle twice: test it once.
        _, first = np.unique(np.sort(triangles, axis=1), axis=0, return_index=True)
        triangles = np.ascontiguousarray(triangles[np.sort(first)])
        self.n = len(triangles)
        self.device = device
        self.tri = wp.array(triangles, dtype=wp.vec3i, device=device)
        self.centroid = wp.zeros(self.n, dtype=vec3d, device=device)
        self.own = wp.zeros(self.n, dtype=f64, device=device)
        self.reach = wp.zeros(1, dtype=f64, device=device)
        self.hits = wp.zeros(self.n, dtype=int, device=device)
        self.total = wp.zeros(1, dtype=int, device=device)
        self.grid = wp.HashGrid(grid_dim, grid_dim, grid_dim, device=device, dtype=f64)
        # The grid's cell size, set from the triangles at the first call and
        # kept: the queries carry their own radius, so a cell size that no
        # longer fits the deformed surface only costs time.
        self.cell = 0.0

    def _search(self, x: wp.array):
        """Count into `hits` and `total` at positions `x`."""
        self.reach.zero_()
        self.total.zero_()
        wp.launch(
            _centroids,
            dim=self.n,
            inputs=[x, self.tri],
            outputs=[self.centroid, self.own, self.reach],
            device=self.device,
        )
        if self.cell <= 0.0:
            self.cell = 2.0 * float(self.reach.numpy()[0])
            if self.cell <= 0.0:  # every triangle a point: none can cross
                self.hits.zero_()
                self.cell = 0.0
                return
        self.grid.build(self.centroid, self.cell)
        wp.launch(
            _count,
            dim=self.n,
            inputs=[self.grid.id, x, self.tri, self.centroid, self.own, self.reach],
            outputs=[self.hits, self.total],
            device=self.device,
        )

    def per_triangle(self, x: wp.array) -> np.ndarray:
        """For each triangle, how many triangles after it in the list
        intersect it at positions `x` (host array)."""
        self._search(x)
        return self.hits.numpy()

    def count(self, x: wp.array) -> int:
        """The number of intersecting triangle pairs at positions `x`: one
        host read."""
        self._search(x)
        return int(self.total.numpy()[0])
