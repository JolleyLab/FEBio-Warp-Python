# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FEBio's octree of a surface: which facets a projection may choose from.

FENormalProjection::Project does not try every facet of a surface. It asks an
octree of the surface for candidates and keeps, of the facets the ray meets
above -`search_radius`, the one with the smallest ray parameter. The octree
decides the result wherever a facet lies farther than `search_radius` ahead
of the point: FEBio has no test of the distance on that side, so such a facet
is chosen if it is in a box near the point and is not if it is in a box
farther away. The boxes are therefore part of the model, not of the speed.

Formulation (FECore/FEOctree.cpp)
    boxes        the root is the bounding box of the surface's nodes, grown on
                 every side by `search_tol` times its diagonal. A box with more
                 than 32 facets is cut into eight halves, down to level 5. A
                 facet belongs to every box its own bounding box overlaps
    candidates   the facets of each uncut box (leaf) that holds the point when
                 grown by `search_radius` on every side, and with a face that
                 the line through the point along the normal meets, in either
                 direction

Reference
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FECore/FEOctree.cpp
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FECore/FENormalProjection.cpp

Same as FEBio
    The boxes, their facets and the two tests of a leaf, in double precision.

Different, and why
    FEBio walks down from the root and tests every box on the way; here the
    leaves are tested directly. A line that meets a box, or a point near it,
    is also so for every box that contains it, so the leaves are the same up
    to the rounding of a line along a face. The tree is built once: the
    surfaces it is used for do not move (contact/sliding_elastic.py). FEBio
    builds it again in every update.
"""

from __future__ import annotations

import numpy as np
import warp as wp

vec3d = wp.vec3d

#: FEOctree's constructor: the deepest level, and the facets a box may hold uncut.
MAX_LEVEL = 5
MAX_FACETS = 32


def leaves(nodes: np.ndarray, facets: np.ndarray, tolerance: float) -> tuple:
    """The leaves of FEBio's octree: (lower, upper, first, members).

    Args:
        nodes: Positions, (n, 3).
        facets: Node indices, (m, 4), -1 in the fourth place of a triangle.
        tolerance: `search_tol`, by which the root box is grown.

    Returns:
        The corners of each leaf, (k, 3) each, and its facets: those of leaf i
        are members[first[i]:first[i + 1]]. Leaves without facets are left out.
    """
    corners = nodes[np.where(facets >= 0, facets, facets[:, :1])]
    lower, upper = corners.min(axis=1), corners.max(axis=1)
    low, high = lower.min(axis=0), upper.max(axis=0)
    grow = np.linalg.norm(high - low) * tolerance
    found = []
    waiting = [(low - grow, high + grow, 0, np.arange(len(facets)))]
    while waiting:
        a, b, level, held = waiting.pop()
        if level >= MAX_LEVEL or len(held) <= MAX_FACETS:
            if len(held):
                found.append((a, b, held))
            continue
        half = (b - a) / 2
        for corner in np.ndindex(2, 2, 2):
            at = np.array(corner)
            c, d = a + at * half, b - (1 - at) * half
            inside = ((upper[held] >= c) & (lower[held] <= d)).all(axis=1)
            waiting.append((c, d, level + 1, held[inside]))
    return (
        np.array([f[0] for f in found]),
        np.array([f[1] for f in found]),
        np.concatenate([[0], np.cumsum([len(f[2]) for f in found])]).astype(np.int32),
        np.concatenate([f[2] for f in found]).astype(np.int32),
    )


@wp.func
def leaf_is_near(lower: vec3d, upper: vec3d, p: vec3d, radius: wp.float64):
    """Whether the leaf, grown by `radius` on every side, holds p."""
    for a in range(3):
        if lower[a] - radius > p[a] or upper[a] + radius < p[a]:
            return False
    return True


@wp.func
def leaf_is_met(lower: vec3d, upper: vec3d, p: vec3d, n: vec3d):
    """Whether the line through p along n meets a face of the leaf
    (OTnode::RayIntersectsNode)."""
    for a in range(3):
        if n[a] != wp.float64(0.0):
            b = (a + 1) % 3
            c = (a + 2) % 3
            for side in range(2):
                face = lower[a]
                if side == 1:
                    face = upper[a]
                t = (face - p[a]) / n[a]
                y = p[b] + t * n[b]
                z = p[c] + t * n[c]
                if y >= lower[b] and y <= upper[b] and z >= lower[c] and z <= upper[c]:
                    return True
    return False


class Leaves:
    """The leaves on a device, with a hierarchy of them grown by the search
    radius. The hierarchy is in single precision and only proposes leaves:
    `leaf_is_near` decides in double precision."""

    def __init__(self, nodes: np.ndarray, facets: np.ndarray, tolerance: float, radius: float, device):
        lower, upper, first, members = leaves(nodes, facets, tolerance)
        self.count = len(lower)
        self.lower = wp.array(lower, dtype=vec3d, device=device)
        self.upper = wp.array(upper, dtype=vec3d, device=device)
        self.first = wp.array(first, dtype=wp.int32, device=device)
        self.members = wp.array(members, dtype=wp.int32, device=device)
        # Room for the rounding of the boxes and of a point beside them.
        grow = radius + 1e-5 * (radius + abs(lower).max() + abs(upper).max())
        self._bvh = wp.Bvh(
            wp.array((lower - grow).astype(np.float32), dtype=wp.vec3, device=device),
            wp.array((upper + grow).astype(np.float32), dtype=wp.vec3, device=device),
        )
        self.id = self._bvh.id
