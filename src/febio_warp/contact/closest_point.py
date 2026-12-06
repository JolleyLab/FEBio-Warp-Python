# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FEBio's closest point projection on a surface of tri3 and quad4 facets,
as Warp functions.

Design note: docs/design/contact.md, "FEBio's closest point projection",
and "The anchored-point term".

FEBio counterpart
    FECore/FESurface.cpp at `e4df3f8`: `project2tri`, `project2quad`,
    `FESurface::ProjectToSurface`, `FESurface::IsInsideElement`; and
    FECore/FEClosestPointProjection.cpp: `projectToPatch`, `Project` and
    `ProjectSpecial`, the search over a surface with its special cases.

Facets
    A facet is four node indices numbered within the surface, with -1 in
    the fourth for a tri3. FEBio's facet coordinates: a tri3 has its nodes at
    (0, 0), (1, 0), (0, 1) and H = (1 - r - s, r, s); a quad4 has its nodes
    at (-1, -1), (1, -1), (1, 1), (-1, 1) and the bilinear H. Edge k of a
    facet joins its nodes k and k + 1 (FESurfaceElement::facet_edge).

The search
    `search` is FEClosestPointProjection::Project with the special cases on
    and the boundary not projected on, in both of FEBio's forms: the form
    for a point (`Project(x, q, r)`, used by `sticky` and `tied`) with
    `exclude` -1 and `radius` 0; and the form for a node of the model
    (`Project(nodeIndex, q, r)`, used by `edge-to-surface sliding contact`),
    which skips a surface node that is that node or whose facets contain it,
    and only takes nodes within `radius` when it is above zero. The point
    form is called with `radius` 0 only: FEBio's `Project(x)` compares the
    squared distance with the radius unsquared, which is not followed. The nearest
    node is found by a loop over all surface nodes; the first of two equally
    near wins. Selection only: never differentiated.
"""

from __future__ import annotations

import numpy as np
import warp as wp

vec3d = wp.vec3d


# ---------------------------------------------------------------------------
# geometry of a facet


@wp.func
def quad_shape(r: wp.float64, s: wp.float64):
    """The shape functions of FEBio's quad4 at (r, s)."""
    one = wp.float64(1.0)
    q = wp.float64(0.25)
    return wp.vec4d(
        q * (one - r) * (one - s), q * (one + r) * (one - s), q * (one + r) * (one + s), q * (one - r) * (one + s)
    )


@wp.func
def quad_tangents(y0: vec3d, y1: vec3d, y2: vec3d, y3: vec3d, r: wp.float64, s: wp.float64):
    """dy/dr and dy/ds of the bilinear patch."""
    one = wp.float64(1.0)
    q = wp.float64(0.25)
    yr = q * (-(one - s) * y0 + (one - s) * y1 + (one + s) * y2 - (one + s) * y3)
    ys = q * (-(one - r) * y0 - (one + r) * y1 + (one + r) * y2 + (one - r) * y3)
    return yr, ys


@wp.func
def shape(c: wp.vec4i, r: wp.float64, s: wp.float64):
    """The shape functions of facet `c` at (r, s), with 0 in the fourth slot
    of a tri3."""
    if c[3] < 0:
        zero = wp.float64(0.0)
        return wp.vec4d(wp.float64(1.0) - r - s, r, s, zero)
    return quad_shape(r, s)


@wp.func
def tangents(c: wp.vec4i, y0: vec3d, y1: vec3d, y2: vec3d, y3: vec3d, r: wp.float64, s: wp.float64):
    """The covariant base vectors y_r, y_s of facet `c` at (r, s)
    (FESurface::CoBaseVectors). Constant on a tri3."""
    if c[3] < 0:
        return y1 - y0, y2 - y0
    return quad_tangents(y0, y1, y2, y3, r, s)


@wp.func
def shape_derivatives(c: wp.vec4i, r: wp.float64, s: wp.float64):
    """dH/dr and dH/ds of facet `c` at (r, s) (FESurfaceElement::shape_deriv)."""
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    if c[3] < 0:
        return wp.vec4d(-one, one, zero, zero), wp.vec4d(-one, zero, one, zero)
    q = wp.float64(0.25)
    Hr = wp.vec4d(-q * (one - s), q * (one - s), q * (one + s), -q * (one + s))
    Hs = wp.vec4d(-q * (one - r), -q * (one + r), q * (one + r), q * (one - r))
    return Hr, Hs


@wp.func
def project_to_tri(y0: vec3d, y1: vec3d, y2: vec3d, x: vec3d):
    """project2tri of FECore/FESurface.cpp: x dropped onto the plane of the
    facet, and its facet coordinates there by the dual base vectors.
    Returns (q, r, s)."""
    e1 = y1 - y0
    e2 = y2 - y0
    n = wp.normalize(wp.cross(e1, e2))
    q = x - n * wp.dot(x - y0, n)
    G00 = wp.dot(e1, e1)
    G01 = wp.dot(e1, e2)
    G11 = wp.dot(e2, e2)
    D = G00 * G11 - G01 * G01
    E1 = e1 * (G11 / D) + e2 * (-G01 / D)
    E2 = e1 * (-G01 / D) + e2 * (G00 / D)
    t = q - y0
    return q, wp.dot(t, E1), wp.dot(t, E2)


@wp.func
def closest_on_quad(y0: vec3d, y1: vec3d, y2: vec3d, y3: vec3d, x: vec3d, r0: wp.float64, s0: wp.float64):
    """project2quad of FECore/FESurface.cpp: Newton iterations, from (r0, s0),
    for the point of the bilinear patch nearest to x. Returns (1 if they
    converged, r, s, the point at (r, s)).

    FEBio writes the system with scalar products of the node positions; with
    f = x - y(r, s) it is: residual R = -(f . y_r, f . y_s), matrix
    A = [[-y_r . y_r, f . y_rs - y_r . y_s], [the same, -y_s . y_s]], and
    the increment A^-1 R. At most 51 increments; converged when the squared
    increment is below 1e-10, in which case it is not applied."""
    r = r0
    s = s0
    yrs = wp.float64(0.25) * (y0 - y1 + y2 - y3)
    converged = int(0)
    count = int(0)
    go = int(1)
    q = y0
    while go == 1:
        H = quad_shape(r, s)
        q = H[0] * y0 + H[1] * y1 + H[2] * y2 + H[3] * y3
        yr, ys = quad_tangents(y0, y1, y2, y3, r, s)
        f = x - q
        R0 = -wp.dot(f, yr)
        R1 = -wp.dot(f, ys)
        A00 = -wp.dot(yr, yr)
        A11 = -wp.dot(ys, ys)
        A01 = wp.dot(f, yrs) - wp.dot(yr, ys)
        D = A00 * A11 - A01 * A01
        u0 = (A11 * R0 - A01 * R1) / D
        u1 = (A00 * R1 - A01 * R0) / D
        if u0 * u0 + u1 * u1 < wp.float64(1.0e-10):
            converged = int(1)
            go = int(0)
        elif count <= 50:
            r += u0
            s += u1
            count += 1
        else:
            go = int(0)
    return converged, r, s, q


@wp.func
def project_to_quad(y0: vec3d, y1: vec3d, y2: vec3d, y3: vec3d, x: vec3d, r0: wp.float64, s0: wp.float64):
    """FESurface::ProjectToSurface for a quad4, from (r0, s0): (q, r, s).

    If the iterations for x do not converge, FEBio walks from the centroid of
    the facet toward x, from (0, 0), projecting points on the way, each from
    the coordinates of the one before."""
    zero = wp.float64(0.0)
    converged, r, s, q = closest_on_quad(y0, y1, y2, y3, x, r0, s0)
    if converged == 0:
        x0 = wp.float64(0.25) * (y0 + y1 + y2 + y3)
        converged, r, s, q = closest_on_quad(y0, y1, y2, y3, x0, zero, zero)
        w = wp.float64(0.5)
        level = int(1)
        count = int(0)
        go = int(1)
        while go == 1:
            xi = x0 * (wp.float64(1.0) - w) + x * w
            converged, r, s, q = closest_on_quad(y0, y1, y2, y3, xi, r, s)
            if converged == 1:
                level -= 1
                if level == 0:
                    x0 = xi
                    w = wp.float64(1.0)
                else:
                    w = w * wp.float64(2.0)
            else:
                level += 1
                w = w * wp.float64(0.5)
            count += 1
            if level < 0 or count > 20 or w <= wp.float64(0.1):
                go = int(0)
    return q, r, s


@wp.func
def project_to_facet(c: wp.vec4i, y0: vec3d, y1: vec3d, y2: vec3d, y3: vec3d, x: vec3d, r0: wp.float64, s0: wp.float64):
    """FESurface::ProjectToSurface: (q, r, s). A quad4 starts from (r0, s0);
    a tri3 does not use them."""
    if c[3] < 0:
        return project_to_tri(y0, y1, y2, x)
    return project_to_quad(y0, y1, y2, y3, x, r0, s0)


@wp.func
def inside(c: wp.vec4i, r: wp.float64, s: wp.float64, tol: wp.float64):
    """FESurface::IsInsideElement."""
    one = wp.float64(1.0)
    if c[3] < 0:
        return r >= -tol and s >= -tol and r + s <= one + tol
    return r >= -one - tol and r <= one + tol and s >= -one - tol and s <= one + tol


@wp.func
def corner_count(c: wp.vec4i):
    if c[3] < 0:
        return 3
    return 4


@wp.func
def position(X: wp.array(dtype=vec3d), u: wp.array(dtype=vec3d), entry: int):
    return X[entry] + u[entry]


@wp.func
def facet_corners(X: wp.array(dtype=vec3d), u: wp.array(dtype=vec3d), nodes: wp.array(dtype=wp.int32), c: wp.vec4i):
    """The current positions of the corners of facet `c`; the fourth is the
    first again for a tri3 (never used with weight)."""
    y0 = position(X, u, nodes[c[0]])
    y1 = position(X, u, nodes[c[1]])
    y2 = position(X, u, nodes[c[2]])
    y3 = y0
    if c[3] >= 0:
        y3 = position(X, u, nodes[c[3]])
    return y0, y1, y2, y3


@wp.func
def project_on(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    nodes: wp.array(dtype=wp.int32),
    c: wp.vec4i,
    x: vec3d,
    r0: wp.float64,
    s0: wp.float64,
):
    """x projected on facet `c` at the current positions: (q, r, s)."""
    y0, y1, y2, y3 = facet_corners(X, u, nodes, c)
    return project_to_facet(c, y0, y1, y2, y3, x, r0, s0)


@wp.func
def search(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    x: vec3d,
    exclude: int,  # entry of the node being projected, or -1 (FEBio's Project(x, ...))
    radius: wp.float64,  # only nodes within it; 0 for any
    nodes: wp.array(dtype=wp.int32),  # (N,) entry of each surface node
    facets: wp.array(dtype=wp.vec4i),  # (F,) surface nodes of each facet, -1 fourth for a tri3
    star_start: wp.array(dtype=wp.int32),  # (N + 1,) the facets at each node: offsets ...
    star_facet: wp.array(dtype=wp.int32),  # ... and facet indices, in facet order
    interior_edge: wp.array(dtype=wp.vec4i),  # (F,) 1 where edge k is shared with another facet
    on_boundary: wp.array(dtype=wp.int32),  # (N,) 1 for a node on a boundary edge
    tol: wp.float64,
    special: int,  # 1: the special cases (ProjectSpecial)
):
    """FEClosestPointProjection::Project: (facet or -1, q, r, s).

    The steps are those of the module docstring: the nearest node, the
    facets at it (projectToPatch), and with `special` the facets at the
    nodes of those facets, an interior edge at the nearest node, and the
    nearest node itself unless it is on the boundary (ProjectSpecial)."""
    zero = wp.float64(0.0)
    # The nearest surface node. Project(nodeIndex, ...) skips the node
    # itself and any node whose facets contain it, and takes only nodes
    # within the search radius (d2 <= R2).
    nearest = int(-1)
    nearest_d2 = zero
    R2 = radius * radius
    for k in range(nodes.shape[0]):
        if exclude >= 0:
            if nodes[k] == exclude:
                continue
        d = position(X, u, nodes[k]) - x
        d2 = wp.dot(d, d)
        if radius > zero and d2 > R2:
            continue
        if nearest >= 0 and not (d2 < nearest_d2):
            continue
        if exclude >= 0:
            in_star = int(0)
            for a in range(star_start[k], star_start[k + 1]):
                c = facets[star_facet[a]]
                for j in range(corner_count(c)):
                    if nodes[c[j]] == exclude:
                        in_star = 1
            if in_star == 1:
                continue
        nearest = k
        nearest_d2 = d2
    if nearest < 0:
        return int(-1), x, zero, zero
    rm = position(X, u, nodes[nearest])
    best = int(-1)
    best_d2 = zero
    best_q = rm
    best_r = zero
    best_s = zero
    # projectToPatch: the facets at the nearest node, each from (0, 0).
    for a in range(star_start[nearest], star_start[nearest + 1]):
        f = star_facet[a]
        c = facets[f]
        q, r, s = project_on(X, u, nodes, c, x, zero, zero)
        if inside(c, r, s, tol):
            d2 = wp.dot(q - x, q - x)
            if best < 0 or d2 < best_d2:
                best = f
                best_d2 = d2
                best_q = q
                best_r = r
                best_s = s
    if best >= 0 or special == 0:
        return best, best_q, best_r, best_s
    # ProjectSpecial. First the facets at the nodes of those facets; a
    # projection counts only if it is nearer than the nearest node.
    best_d2 = nearest_d2
    for a in range(star_start[nearest], star_start[nearest + 1]):
        ca = facets[star_facet[a]]
        for j in range(corner_count(ca)):
            mj = ca[j]
            for b in range(star_start[mj], star_start[mj + 1]):
                f = star_facet[b]
                c = facets[f]
                q, r, s = project_on(X, u, nodes, c, x, zero, zero)
                if inside(c, r, s, tol):
                    d2 = wp.dot(q - x, q - x)
                    if d2 < best_d2:
                        best = f
                        best_d2 = d2
                        best_q = q
                        best_r = r
                        best_s = s
    if best >= 0:
        return best, best_q, best_r, best_s
    # Then an interior edge at the nearest node: the projection of x on the
    # edge (Project2Edge, between its ends), projected on the facet.
    for a in range(star_start[nearest], star_start[nearest + 1]):
        f = star_facet[a]
        c = facets[f]
        count = corner_count(c)
        for k in range(count):
            n1 = c[k]
            n2 = c[(k + 1) % count]
            if interior_edge[f][k] == 1 and (n1 == nearest or n2 == nearest):
                p0 = position(X, u, nodes[n1])
                e = position(X, u, nodes[n2]) - p0
                length2 = wp.dot(e, e)
                if length2 > zero:
                    along = wp.dot(e, x - p0) / length2
                    if along >= zero and along <= wp.float64(1.0):
                        q, r, s = project_on(X, u, nodes, c, p0 + along * e, zero, zero)
                        if inside(c, r, s, tol):
                            d2 = wp.dot(q - x, q - x)
                            if d2 < best_d2:
                                best = f
                                best_d2 = d2
                                best_q = q
                                best_r = r
                                best_s = s
    if best >= 0:
        return best, best_q, best_r, best_s
    # Last, the nearest node itself, unless it is on the boundary of the
    # surface. FEBio returns the first facet at the node with q the node and
    # the facet coordinates left at zero.
    if on_boundary[nearest] == 0 and star_start[nearest + 1] > star_start[nearest]:
        return star_facet[star_start[nearest]], rm, zero, zero
    return int(-1), x, zero, zero


# ---------------------------------------------------------------------------
# what a surface gives, on the host


def facet_table(facets: list, local: np.ndarray) -> np.ndarray:
    """(F, 4) int32: the facets numbered within the surface by `local`
    (mesh node index to surface index), with -1 fourth for a tri3."""
    table = np.full((len(facets), 4), -1, dtype=np.int32)
    for f, nodes in enumerate(facets):
        corners = np.asarray(nodes)
        if len(corners) not in (3, 4):
            raise ValueError(f"facet {f} has {len(corners)} nodes: tri3 and quad4 only")
        table[f, : len(corners)] = local[corners]
    return table


def surface_tables(facets: np.ndarray, count: int) -> tuple:
    """For the facets `facets` (F, 4), -1 fourth for a tri3, over `count`
    surface nodes: the facets at each node in facet order (offsets, indices),
    which edges are shared with another facet (F, 4), and which nodes lie on
    an edge that is not (FEElemElemList, FENodeElemList)."""
    at_node = [[] for _ in range(count)]
    corners = [4 if c[3] >= 0 else 3 for c in facets]
    for f, c in enumerate(facets):
        for n in c[: corners[f]]:
            at_node[n].append(f)
    start = np.zeros(count + 1, dtype=np.int32)
    start[1:] = np.cumsum([len(a) for a in at_node])
    star = np.array([f for a in at_node for f in a], dtype=np.int32)
    uses: dict = {}
    for f, c in enumerate(facets):
        m = corners[f]
        for k in range(m):
            edge = tuple(sorted((int(c[k]), int(c[(k + 1) % m]))))
            uses[edge] = uses.get(edge, 0) + 1
    interior = np.zeros((len(facets), 4), dtype=np.int32)
    boundary = np.zeros(count, dtype=np.int32)
    for f, c in enumerate(facets):
        m = corners[f]
        for k in range(m):
            a, b = int(c[k]), int(c[(k + 1) % m])
            if uses[tuple(sorted((a, b)))] > 1:
                interior[f, k] = 1
            else:
                boundary[[a, b]] = 1
    return start, star, interior, boundary
