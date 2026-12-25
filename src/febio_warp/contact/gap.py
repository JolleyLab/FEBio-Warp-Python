"""FEBio's `contact gap` of a contact potential, per contact point.

Design notes: docs/design/output.md, section 3.2, and
docs/design/contact_in_run.md.

FEBio counterpart
    FEContactPotential::Update, where the gap of a primary integration point
    is set while the list of active element pairs is built, and
    FEPlotContactGap / FELogContactGap, which average it over the
    integration points of a facet.
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEContactPotential.cpp

FEBio's rule, as its source has it
    For element e1 of the primary surface, its integration points n are
    taken in order, with one list of excluded elements for the whole
    element: at first the neighbors of e1 (or e1 alone, with
    `exclude_neighbors` 0). For point n, and every element e2 of the
    secondary surface that is not excluded, the integration points m of e2
    are taken in order until one passes

        |x_n - x_m| < R_out,  |e . n_n| >= w_tol,  |X_n - X_m| >= R0_min

    with e the unit vector between the two points and n_n the current normal
    at the primary point. If one passes, e2 becomes an active element of e1,
    e2 is excluded for the points of e1 that follow, and the gap of point n
    becomes that distance if it is smaller than the gap found so far. A
    point that finds no element keeps the gap zero.

    So the gap of a point is not the smallest distance to the other surface.
    It is the smallest, over the elements that this point is the first of
    its element to find, of the distance to the first point of that element
    that passes. A facet whose first point finds every element in range has
    zero at its other points, and the facet value, the mean over the points,
    is about a quarter of a distance. This is followed here because the
    variable is FEBio's and the published post-processing reads it; the
    rule is stated in docs/design/output.md, section 3.2.

    Only the primary surface has a gap: the points of the secondary keep zero.

Here
    One kernel over the contact points, launched at output states only. A
    hash grid of the current points gives the candidates. The order of the
    points within a facet is FEBio's (`rank`, from FEBIO_POINT_ORDER of
    contact/in_run.py), since the rule depends on it.
    The tests of a pair are those of the search of this interface
    (contact/search.py: `pair_excluded` for topology and reference distance),
    with the normal test on the primary point only, as FEBio has it. With
    the smooth form of the law the tests are that tier's (no normal test, its
    reference-distance exclusion), so the gap is over the pairs that can act.
    Its quad4 points keep the order of contact/points.py.
"""

from __future__ import annotations

import warp as wp

from .search import pair_excluded

f64 = wp.float64
vec3d = wp.vec3d


@wp.func
def _passes(
    n: int,
    m: int,
    pts: wp.array(dtype=vec3d),
    normals: wp.array(dtype=vec3d),
    ref_pts: wp.array(dtype=vec3d),
    body: wp.array(dtype=int),
    element: wp.array(dtype=int),
    pt_nodes: wp.array2d(dtype=int),
    pair_class: wp.array2d(dtype=int),
    r_out: wp.array(dtype=f64),
    w_tol: f64,
    r_self: f64,
    r_cross: f64,
    exclusion: int,
) -> f64:
    """The distance of points n (primary) and m if the pair passes FEBio's
    tests, else -1."""
    c = pair_class[body[n], body[m]]
    if c < 0:
        return f64(-1.0)
    d = pts[n] - pts[m]
    dist = wp.length(d)
    if dist <= f64(0.0) or dist >= r_out[c]:
        return f64(-1.0)
    if wp.abs(wp.dot(d / dist, normals[n])) < w_tol:
        return f64(-1.0)
    if pair_excluded(n, m, body, element, ref_pts, r_self, r_cross, pt_nodes, exclusion):
        return f64(-1.0)
    return dist


@wp.kernel
def febio_point_gap(
    grid: wp.uint64,
    pts: wp.array(dtype=vec3d),
    normals: wp.array(dtype=vec3d),
    ref_pts: wp.array(dtype=vec3d),
    body: wp.array(dtype=int),
    element: wp.array(dtype=int),
    pt_nodes: wp.array2d(dtype=int),
    pair_class: wp.array2d(dtype=int),
    r_out: wp.array(dtype=f64),
    w_tol: f64,
    r_self: f64,
    r_cross: f64,
    exclusion: int,
    search_radius: f64,
    facet: wp.array(dtype=int),  # (points,) facet of each point, numbered over both surfaces
    rank: wp.array(dtype=int),  # (points,) place of the point in its facet, FEBio's order
    facet_points: wp.array2d(dtype=int),  # (facets, most points of a facet) by rank, -1 beyond
    primary_body: int,
    gap: wp.array(dtype=f64),
):
    """The gap of each primary point by the rule of FEContactPotential::Update
    (module docstring): the current distance to the first passing point of
    each facet that this point is the first of its own facet to find, the
    smallest over those facets. Positive, and 0 where it finds none."""
    n = wp.tid()
    gap[n] = f64(0.0)
    if body[n] != primary_body:
        return
    e1 = facet[n]
    most = facet_points.shape[1]
    best = f64(0.0)
    q = wp.hash_grid_query(grid, pts[n], search_radius)
    m = int(0)
    while wp.hash_grid_query_next(q, m):
        if m == n:
            continue
        dist = _passes(n, m, pts, normals, ref_pts, body, element, pt_nodes, pair_class, r_out, w_tol, r_self, r_cross, exclusion)  # fmt: skip
        if dist < f64(0.0):
            continue
        e2 = facet[m]
        taken = bool(False)
        # m must be the first point of its facet that passes for n ...
        for k in range(rank[m]):
            other = facet_points[e2, k]
            if _passes(n, other, pts, normals, ref_pts, body, element, pt_nodes, pair_class, r_out, w_tol, r_self, r_cross, exclusion) >= f64(0.0):  # fmt: skip
                taken = True
        # ... and no earlier point of n's facet may have found that facet.
        for a in range(rank[n]):
            earlier = facet_points[e1, a]
            for k in range(most):
                other = facet_points[e2, k]
                if other >= 0 and not taken:
                    if _passes(earlier, other, pts, normals, ref_pts, body, element, pt_nodes, pair_class, r_out, w_tol, r_self, r_cross, exclusion) >= f64(0.0):  # fmt: skip
                        taken = True
        if not taken:
            if best == f64(0.0) or dist < best:
                best = dist
    gap[n] = best


@wp.kernel
def point_traction(
    f_pts: wp.array(dtype=vec3d),
    weight: wp.array(dtype=f64),
    scale: f64,
    traction: wp.array(dtype=vec3d),
):
    """FEBio's traction FECPContactPoint::m_tc at a point of a contact
    potential, as a vector: the force on the point over `scale` times its
    weight (see `point_pressure`, which is its length)."""
    i = wp.tid()
    w = scale * weight[i]
    if w > f64(0.0):
        traction[i] = f_pts[i] / w
    else:
        traction[i] = vec3d()


@wp.kernel
def point_pressure(
    f_pts: wp.array(dtype=vec3d),
    weight: wp.array(dtype=f64),
    scale: f64,
    pressure: wp.array(dtype=f64),
):
    """FEBio's contact pressure at a point of a contact potential: the
    magnitude of the traction FECPContactPoint::m_tc, the sum over the other
    points of the pair force per area times their integration weight. The
    force on point i here is that sum times the weight of i (and times
    `scale`, 2 where one surface is in contact with itself and each pair is
    listed once), so the traction is the force over `scale` times the weight.
    `weight` is the current weight of the point for FEBio's laws (through
    4.13.0 and since 95d1998a, which scales m_tc by m_J0 / m_Jt so that it
    stays a traction per unit current area); the weight of the law for the
    smooth form."""
    i = wp.tid()
    w = scale * weight[i]
    if w > f64(0.0):
        pressure[i] = wp.length(f_pts[i]) / w
    else:
        pressure[i] = f64(0.0)
