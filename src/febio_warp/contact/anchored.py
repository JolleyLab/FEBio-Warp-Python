# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The anchored-point term: points of a primary surface held to material
points of a secondary surface by a penalty on the whole gap vector.

Design note: docs/design/contact.md, "The anchored-point term";
docs/design/valve_workflow.md, section 4.1 (decision W3).

FEBio counterpart
    No one class. FEBio's `sticky` (FEStickyInterface), `tied-node-on-facet`
    (FETiedInterface), `tied-elastic` (FETiedElasticInterface) and the stick
    state of `sliding-elastic` (FESlidingElasticInterface) are the same
    force, read at `e4df3f8`: a spring of stiffness penalty times area
    between a point x of the primary surface and a point q(r, s) of a facet
    of the secondary surface whose facet coordinates (r, s) are kept once
    chosen (the anchor),

        gap        g = x - q(r, s)                    a vector
        traction   t = penalty g
        force      -A t on the point, +A H_l(r, s) t on node l of the facet
        stiffness  A penalty N N^T (x) I, N = (1, -H_0, ..., -H_3)

    With the anchor held the force is linear in the nodal positions and the
    stiffness is its exact derivative, symmetric and constant. The
    interfaces differ in where the points are, how and when the anchor is
    chosen, when it is let go, what gap is held and which area A enters.
    This module holds what they share, and each FEBio interface is one
    setting of `AnchoredPoints`:

        sticky              contact/sticky.py   chosen ON_CROSSING, released above `max_traction`
        tied-node-on-facet  contact/tied.py     chosen AT_ACTIVATION, never released

    Built for points at the nodes of the primary surface, with the anchor
    found by FEBio's closest point projection and the reference area per
    node, which is what those two interfaces use. Points at integration
    points with a ray along the normal and the current area (`tied-elastic`,
    the stick state of `sliding-elastic`) are not built.

The anchors and the State
    The anchors are history: per primary point the kept facet (-1 while the
    point is free) and its two facet coordinates. The term keeps those of
    the state being solved and those of the last converged state; a kept
    State carries them as host arrays in its restart record,

        state.restart.terms[term.name] == {"facet": (P,) int32, "where": (P, 2) float64}

    in the order of `primary_nodes` (Term.restart_data, set_restart_data).
    With `augmented` (sticky by augmented Lagrangian) the term also keeps a
    Lagrange multiplier per point, added to the traction (t = Lm + penalty
    g) and kept and restored with the anchors, under the key "multiplier",
    (P, 3) float64; the setting's `augment` changes it.
    That layout is the same for every setting and is what a reverse sweep
    would read to hold each state's anchors as the forward run found them
    (decision S3 of docs/design/sensitivity.md).

Gradients
    Refused (`adjoint_ready` False; sensitivity/adjoint.py). Between events
    the term is a set of linear springs with an exact tangent, so the
    adjoint of a state would be right with the anchors of that state; the
    reverse sweep does not yet put them back per state. Two things are not
    derivatives and would stay so: the choice and the release of an anchor
    (events, held as found), and, with the shell offset of a tied interface,
    the stiffness, in which FEBio leaves out the turning of the facet normal.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp
import warp.sparse

from ..assembly.system import State, Term
from ..materials.status import OK
from .in_run import _mask_rows_and_columns

vec3d = wp.vec3d
mat33d = wp.mat33d

#: When the anchor of a point is chosen. ON_CROSSING: in every update, for a
#: point that has none, when it is behind the secondary surface (within
#: `snap_tol`) and the penalty is not zero (FEStickyInterface::Update).
#: AT_ACTIVATION: once, when the interface is activated, for every point
#: with a projection within `max_distance` (FETiedInterface::ProjectSurface).
ON_CROSSING = wp.constant(0)
AT_ACTIVATION = wp.constant(1)


# ---------------------------------------------------------------------------
# geometry of a quad4 facet (FEBio's quad4: nodes at (-1,-1), (1,-1), (1,1), (-1,1))


@wp.func
def _shape(r: wp.float64, s: wp.float64):
    one = wp.float64(1.0)
    q = wp.float64(0.25)
    return wp.vec4d(
        q * (one - r) * (one - s), q * (one + r) * (one - s), q * (one + r) * (one + s), q * (one - r) * (one + s)
    )


@wp.func
def _tangents(y0: vec3d, y1: vec3d, y2: vec3d, y3: vec3d, r: wp.float64, s: wp.float64):
    """dy/dr and dy/ds of the bilinear patch."""
    one = wp.float64(1.0)
    q = wp.float64(0.25)
    yr = q * (-(one - s) * y0 + (one - s) * y1 + (one + s) * y2 - (one + s) * y3)
    ys = q * (-(one - r) * y0 - (one + r) * y1 + (one + r) * y2 + (one - r) * y3)
    return yr, ys


@wp.func
def _closest_on_quad(y0: vec3d, y1: vec3d, y2: vec3d, y3: vec3d, x: vec3d, r0: wp.float64, s0: wp.float64):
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
        H = _shape(r, s)
        q = H[0] * y0 + H[1] * y1 + H[2] * y2 + H[3] * y3
        yr, ys = _tangents(y0, y1, y2, y3, r, s)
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
def _project_to_quad(y0: vec3d, y1: vec3d, y2: vec3d, y3: vec3d, x: vec3d):
    """FESurface::ProjectToSurface for a quad4, from (0, 0): (q, r, s).

    If the iterations for x do not converge, FEBio walks from the centroid of
    the facet toward x, projecting points on the way, each from the
    coordinates of the one before."""
    zero = wp.float64(0.0)
    converged, r, s, q = _closest_on_quad(y0, y1, y2, y3, x, zero, zero)
    if converged == 0:
        x0 = wp.float64(0.25) * (y0 + y1 + y2 + y3)
        converged, r, s, q = _closest_on_quad(y0, y1, y2, y3, x0, zero, zero)
        w = wp.float64(0.5)
        level = int(1)
        count = int(0)
        go = int(1)
        while go == 1:
            xi = x0 * (wp.float64(1.0) - w) + x * w
            converged, r, s, q = _closest_on_quad(y0, y1, y2, y3, xi, r, s)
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
def _inside(r: wp.float64, s: wp.float64, tol: wp.float64):
    """FESurface::IsInsideElement for a quad4."""
    one = wp.float64(1.0)
    return r >= -one - tol and r <= one + tol and s >= -one - tol and s <= one + tol


@wp.func
def _position(X: wp.array(dtype=vec3d), u: wp.array(dtype=vec3d), entry: int):
    return X[entry] + u[entry]


@wp.kernel
def _attach(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    primary: wp.array(dtype=wp.int32),  # (P,) entry of each primary node
    offset: wp.array(dtype=vec3d),  # (P,) gap_offset times the reference nodal normal
    nodes: wp.array(dtype=wp.int32),  # (N,) entry of each secondary node
    facets: wp.array(dtype=wp.vec4i),  # (F,) secondary nodes of each facet, numbered within the surface
    star_start: wp.array(dtype=wp.int32),  # (N + 1,) the facets at each secondary node: offsets ...
    star_facet: wp.array(dtype=wp.int32),  # ... and facet indices, in facet order
    interior_edge: wp.array(dtype=wp.vec4i),  # (F,) 1 where edge k (nodes k, k + 1) is shared with another facet
    on_boundary: wp.array(dtype=wp.int32),  # (N,) 1 for a node on a boundary edge
    tol: wp.float64,
    normal_sign: wp.float64,  # -1 with flip_secondary
    snap_tol: wp.float64,
    max_traction: wp.float64,
    penalty: wp.float64,  # at this time; not zero where anchors are chosen on crossing
    special: int,  # 1: the special cases of the projection (ProjectSpecial)
    chosen: int,  # ON_CROSSING or AT_ACTIVATION
    max_distance: wp.float64,  # AT_ACTIVATION: the largest distance to the projection, 0 for none
    augmented: int,  # 1: the traction of the release test has the multiplier
    facet: wp.array(dtype=wp.int32),  # (P,) the kept facet, -1 while not attached
    where: wp.array(dtype=wp.vec2d),  # (P,) the kept facet coordinates
    multiplier: wp.array(dtype=vec3d),  # (P,) Lagrange multiplier (augmented Lagrangian), zero for none
):
    """The choice and the release of the anchor of every primary point.

    ON_CROSSING is FEStickyInterface::Update: the release test for a point
    that is attached (with `max_traction` above zero), the attachment test
    for one that is not (the branch `else if (m_eps != 0)`). AT_ACTIVATION
    is FETiedInterface::ProjectSurface: a point takes the anchor its
    projection gives, if it has one and it is within `max_distance`.
    Selection only: never differentiated."""
    i = wp.tid()
    x = _position(X, u, primary[i]) + offset[i]
    if facet[i] >= 0:
        if max_traction > wp.float64(0.0):
            # Released when nu . (penalty gap) exceeds max_traction, with nu
            # the normal of the kept facet at the kept coordinates, now.
            c = facets[facet[i]]
            y0 = _position(X, u, nodes[c[0]])
            y1 = _position(X, u, nodes[c[1]])
            y2 = _position(X, u, nodes[c[2]])
            y3 = _position(X, u, nodes[c[3]])
            H = _shape(where[i][0], where[i][1])
            gap = x - (H[0] * y0 + H[1] * y1 + H[2] * y2 + H[3] * y3)
            yr, ys = _tangents(y0, y1, y2, y3, where[i][0], where[i][1])
            nu = normal_sign * wp.normalize(wp.cross(yr, ys))
            if augmented == 1:
                # tc = Lm + gap eps; a released node loses its multiplier.
                if wp.dot(nu, multiplier[i] + penalty * gap) > max_traction:
                    facet[i] = -1
                    multiplier[i] = vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
            elif penalty * wp.dot(nu, gap) > max_traction:
                facet[i] = -1
        return
    # The nearest secondary node (FENNQuery::Find); the lowest index wins a tie.
    nearest = int(-1)
    nearest_d2 = wp.float64(0.0)
    for k in range(nodes.shape[0]):
        d = _position(X, u, nodes[k]) - x
        d2 = wp.dot(d, d)
        if nearest < 0 or d2 < nearest_d2:
            nearest = k
            nearest_d2 = d2
    if nearest < 0:
        return
    rm = _position(X, u, nodes[nearest])
    best = int(-1)
    best_d2 = wp.float64(0.0)
    best_q = rm
    best_r = wp.float64(0.0)
    best_s = wp.float64(0.0)
    # projectToPatch: the facets at the nearest node.
    for a in range(star_start[nearest], star_start[nearest + 1]):
        f = star_facet[a]
        c = facets[f]
        q, r, s = _project_to_quad(
            _position(X, u, nodes[c[0]]),
            _position(X, u, nodes[c[1]]),
            _position(X, u, nodes[c[2]]),
            _position(X, u, nodes[c[3]]),
            x,
        )
        if _inside(r, s, tol):
            d2 = wp.dot(q - x, q - x)
            if best < 0 or d2 < best_d2:
                best = f
                best_d2 = d2
                best_q = q
                best_r = r
                best_s = s
    if best < 0 and special == 1:
        # ProjectSpecial. First the facets at the nodes of those facets; a
        # projection counts only if it is nearer than the nearest node.
        best_d2 = nearest_d2
        for a in range(star_start[nearest], star_start[nearest + 1]):
            for j in range(4):
                mj = facets[star_facet[a]][j]
                for b in range(star_start[mj], star_start[mj + 1]):
                    f = star_facet[b]
                    c = facets[f]
                    q, r, s = _project_to_quad(
                        _position(X, u, nodes[c[0]]),
                        _position(X, u, nodes[c[1]]),
                        _position(X, u, nodes[c[2]]),
                        _position(X, u, nodes[c[3]]),
                        x,
                    )
                    if _inside(r, s, tol):
                        d2 = wp.dot(q - x, q - x)
                        if d2 < best_d2:
                            best = f
                            best_d2 = d2
                            best_q = q
                            best_r = r
                            best_s = s
    if best < 0 and special == 1:
        # Then an interior edge at the nearest node: the projection of x on
        # the edge (Project2Edge), projected on the facet.
        for a in range(star_start[nearest], star_start[nearest + 1]):
            f = star_facet[a]
            c = facets[f]
            for k in range(4):
                n1 = c[k]
                n2 = c[(k + 1) % 4]
                if interior_edge[f][k] == 1 and (n1 == nearest or n2 == nearest):
                    p0 = _position(X, u, nodes[n1])
                    e = _position(X, u, nodes[n2]) - p0
                    length2 = wp.dot(e, e)
                    if length2 > wp.float64(0.0):
                        along = wp.dot(e, x - p0) / length2
                        if along >= wp.float64(0.0) and along <= wp.float64(1.0):
                            q, r, s = _project_to_quad(
                                _position(X, u, nodes[c[0]]),
                                _position(X, u, nodes[c[1]]),
                                _position(X, u, nodes[c[2]]),
                                _position(X, u, nodes[c[3]]),
                                p0 + along * e,
                            )
                            if _inside(r, s, tol):
                                d2 = wp.dot(q - x, q - x)
                                if d2 < best_d2:
                                    best = f
                                    best_d2 = d2
                                    best_q = q
                                    best_r = r
                                    best_s = s
    if best < 0 and special == 1:
        # Last, the nearest node itself, unless it is on the boundary of the
        # surface. FEBio returns the first facet at the node and leaves the
        # facet coordinates at zero.
        if on_boundary[nearest] == 0 and star_start[nearest + 1] > star_start[nearest]:
            best = star_facet[star_start[nearest]]
            best_q = rm
            best_r = wp.float64(0.0)
            best_s = wp.float64(0.0)
    if best < 0:
        return
    if chosen == AT_ACTIVATION:
        # FETiedInterface::ProjectSurface: "make sure we are within the max
        # distance", D = |x - q|, with no test of the side.
        if max_distance == wp.float64(0.0) or wp.length(x - best_q) <= max_distance:
            facet[i] = best
            where[i] = wp.vec2d(best_r, best_s)
        return
    c = facets[best]
    yr, ys = _tangents(
        _position(X, u, nodes[c[0]]),
        _position(X, u, nodes[c[1]]),
        _position(X, u, nodes[c[2]]),
        _position(X, u, nodes[c[3]]),
        best_r,
        best_s,
    )
    nu = normal_sign * wp.normalize(wp.cross(yr, ys))
    # "only allow contact after penetration": d > -snap_tol.
    if wp.dot(nu, best_q - x) > -snap_tol:
        facet[i] = best
        where[i] = wp.vec2d(best_r, best_s)


@wp.func
def _gap(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    x: vec3d,
    nodes: wp.array(dtype=wp.int32),
    c: wp.vec4i,
    H: wp.vec4d,
):
    q = (
        H[0] * _position(X, u, nodes[c[0]])
        + H[1] * _position(X, u, nodes[c[1]])
        + H[2] * _position(X, u, nodes[c[2]])
        + H[3] * _position(X, u, nodes[c[3]])
    )
    return x - q


@wp.kernel
def _add_forces(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    active: wp.array(dtype=wp.int32),  # (attached,) indices of the attached primary nodes
    primary: wp.array(dtype=wp.int32),
    offset: wp.array(dtype=vec3d),
    shell_offset: wp.array(dtype=wp.float64),  # (P,) held along the current facet normal; zero for none
    area: wp.array(dtype=wp.float64),
    nodes: wp.array(dtype=wp.int32),
    facets: wp.array(dtype=wp.vec4i),
    facet: wp.array(dtype=wp.int32),
    where: wp.array(dtype=wp.vec2d),
    penalty: wp.array(dtype=wp.float64),
    factor: wp.array(dtype=wp.float64),
    normal_sign: wp.float64,
    max_traction: wp.float64,
    augmented: int,  # 1: t = Lm + penalty g (augmented Lagrangian)
    multiplier: wp.array(dtype=vec3d),
    residual: wp.array(dtype=vec3d),
    traction: wp.array(dtype=vec3d),
):
    """residual += the forces of every attached node (LoadVector): -A t on
    the node and +A H_l t on the nodes of its facet, t = penalty (x - q).

    With `max_traction` above zero, t is zero where nu . t exceeds it
    (LoadVector's cap). The update before this residual has released every
    node that was attached and above the limit, so the cap acts on a node
    that has attached in that same update, within `snap_tol` and farther
    from the surface than max_traction / penalty: it is attached, carries
    no force in this residual, has its stiffness, and is released by the
    next update."""
    i = active[wp.tid()]
    c = facets[facet[i]]
    H = _shape(where[i][0], where[i][1])
    gap = _gap(X, u, _position(X, u, primary[i]) + offset[i], nodes, c, H)
    if shell_offset[i] != wp.float64(0.0):
        # FETiedInterface::Update: m_vgap = (rt - q) - nu m_off, with nu the
        # unit normal of the kept facet at the kept coordinates, now.
        sr, ss = _tangents(
            _position(X, u, nodes[c[0]]),
            _position(X, u, nodes[c[1]]),
            _position(X, u, nodes[c[2]]),
            _position(X, u, nodes[c[3]]),
            where[i][0],
            where[i][1],
        )
        gap = gap - shell_offset[i] * wp.normalize(wp.cross(sr, ss))
    t = (penalty[0] * factor[0]) * gap
    if augmented == 1:
        t = multiplier[i] + t
    if max_traction > wp.float64(0.0):
        yr, ys = _tangents(
            _position(X, u, nodes[c[0]]),
            _position(X, u, nodes[c[1]]),
            _position(X, u, nodes[c[2]]),
            _position(X, u, nodes[c[3]]),
            where[i][0],
            where[i][1],
        )
        nu = normal_sign * wp.normalize(wp.cross(yr, ys))
        if wp.dot(nu, t) > max_traction:
            t = vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    traction[i] = t
    wp.atomic_sub(residual, primary[i], area[i] * t)
    for k in range(4):
        wp.atomic_add(residual, nodes[c[k]], (area[i] * H[k]) * t)


@wp.kernel
def _gaps(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    active: wp.array(dtype=wp.int32),
    primary: wp.array(dtype=wp.int32),
    offset: wp.array(dtype=vec3d),
    nodes: wp.array(dtype=wp.int32),
    facets: wp.array(dtype=wp.vec4i),
    facet: wp.array(dtype=wp.int32),
    where: wp.array(dtype=wp.vec2d),
    gap: wp.array(dtype=vec3d),
):
    """The gap vector x - q(r, s) of every attached node, at its row of
    the primary nodes (the rows of free nodes are left as they are)."""
    i = active[wp.tid()]
    c = facets[facet[i]]
    H = _shape(where[i][0], where[i][1])
    gap[i] = _gap(X, u, _position(X, u, primary[i]) + offset[i], nodes, c, H)


@wp.kernel
def _stiffness(
    active: wp.array(dtype=wp.int32),
    primary: wp.array(dtype=wp.int32),
    area: wp.array(dtype=wp.float64),
    nodes: wp.array(dtype=wp.int32),
    facets: wp.array(dtype=wp.vec4i),
    facet: wp.array(dtype=wp.int32),
    where: wp.array(dtype=wp.vec2d),
    penalty: wp.array(dtype=wp.float64),
    factor: wp.array(dtype=wp.float64),
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    vals: wp.array(dtype=mat33d),
):
    """25 blocks per attached node (StiffnessMatrix): with N = (1, -H_0, ...,
    -H_3) over the node and the four nodes of its facet, K_ab = A penalty
    N_a N_b I."""
    a = wp.tid()
    i = active[a]
    c = facets[facet[i]]
    H = _shape(where[i][0], where[i][1])
    k = area[i] * penalty[0] * factor[0]
    identity = wp.identity(n=3, dtype=wp.float64)
    for m in range(5):
        row = primary[i]
        Nm = wp.float64(1.0)
        if m > 0:
            row = nodes[c[m - 1]]
            Nm = -H[m - 1]
        for n in range(5):
            col = primary[i]
            Nn = wp.float64(1.0)
            if n > 0:
                col = nodes[c[n - 1]]
                Nn = -H[n - 1]
            rows[25 * a + 5 * m + n] = row
            cols[25 * a + 5 * m + n] = col
            vals[25 * a + 5 * m + n] = (k * Nm * Nn) * identity


@wp.kernel
def _apply(
    active: wp.array(dtype=wp.int32),
    primary: wp.array(dtype=wp.int32),
    area: wp.array(dtype=wp.float64),
    nodes: wp.array(dtype=wp.int32),
    facets: wp.array(dtype=wp.vec4i),
    facet: wp.array(dtype=wp.int32),
    where: wp.array(dtype=wp.vec2d),
    penalty: wp.array(dtype=wp.float64),
    factor: wp.array(dtype=wp.float64),
    x: wp.array(dtype=vec3d),
    alpha: wp.float64,
    y: wp.array(dtype=vec3d),
):
    """y += alpha K x over the attached nodes, without the matrix."""
    i = active[wp.tid()]
    c = facets[facet[i]]
    H = _shape(where[i][0], where[i][1])
    jump = x[primary[i]]
    for k in range(4):
        jump -= H[k] * x[nodes[c[k]]]
    f = (alpha * area[i] * penalty[0] * factor[0]) * jump
    wp.atomic_add(y, primary[i], f)
    for k in range(4):
        wp.atomic_sub(y, nodes[c[k]], H[k] * f)


# ---------------------------------------------------------------------------
# what the surfaces give, on the host


def nodal_areas_and_normals(X: np.ndarray, facets: list) -> tuple:
    """Per node of a surface: the reference area that belongs to it and its
    unit normal, as FEBio has them.

    Args:
        X: (n, 3) reference positions.
        facets: The facets of the surface, each an array of 3 or 4 node indices into `X`.

    Returns:
        (nodes, area, normal): the sorted node indices of the surface, and
        for each the sum over its facets of w J0 with the facet integrated
        at its nodes (FESurface::jac0 with FE_TRI3NI or FE_QUAD4NI), and the
        normalized sum of (y_next - y) x (y_prev - y) (FESurface::UpdateNodeNormals).
    """
    nodes = np.unique(np.concatenate([np.asarray(f) for f in facets]))
    local = {int(n): k for k, n in enumerate(nodes)}
    area = np.zeros(len(nodes))
    normal = np.zeros((len(nodes), 3))
    corners = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    for facet in facets:
        y = X[np.asarray(facet)]
        count = len(facet)
        for j, node in enumerate(facet):
            k = local[int(node)]
            normal[k] += np.cross(y[(j + 1) % count] - y[j], y[(j - 1) % count] - y[j])
            if count == 3:
                area[k] += np.linalg.norm(np.cross(y[1] - y[0], y[2] - y[0])) / 6.0
            else:
                r, s = corners[j]
                Gr = 0.25 * corners[:, 0] * (1.0 + corners[:, 1] * s)
                Gs = 0.25 * corners[:, 1] * (1.0 + corners[:, 0] * r)
                area[k] += np.linalg.norm(np.cross(Gr @ y, Gs @ y))
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    return nodes, area, np.divide(normal, length, out=np.zeros_like(normal), where=length > 0)


def _secondary_tables(facets: np.ndarray, count: int) -> tuple:
    """For the quad4 facets `facets` (F, 4) over `count` surface nodes: the
    facets at each node in facet order (offsets, indices), which edges are
    shared with another facet (F, 4), and which nodes lie on an edge that is not."""
    at_node = [[] for _ in range(count)]
    for f, c in enumerate(facets):
        for n in c:
            at_node[n].append(f)
    start = np.zeros(count + 1, dtype=np.int32)
    start[1:] = np.cumsum([len(a) for a in at_node])
    star = np.array([f for a in at_node for f in a], dtype=np.int32)
    uses: dict = {}
    for c in facets:
        for k in range(4):
            edge = tuple(sorted((int(c[k]), int(c[(k + 1) % 4]))))
            uses[edge] = uses.get(edge, 0) + 1
    interior = np.zeros((len(facets), 4), dtype=np.int32)
    boundary = np.zeros(count, dtype=np.int32)
    for f, c in enumerate(facets):
        for k in range(4):
            a, b = int(c[k]), int(c[(k + 1) % 4])
            if uses[tuple(sorted((a, b)))] > 1:
                interior[f, k] = 1
            else:
                boundary[[a, b]] = 1
    return start, star, interior, boundary


class AnchoredPoints(Term):
    """Points of a primary surface held to anchors on a secondary surface.

    The points are the nodes of the primary surface; the settings are those
    in which FEBio's interfaces of this kind differ (module docstring).

    Args:
        name: Name of the term.
        surface_names: (primary, secondary), names of surfaces of the model.
        model: The Model, for the surfaces and the load curve.
        fields: The field table; surface nodes move with their `displacement` entries (for a shell, its front face).
        device: The Warp device.
        chosen: ON_CROSSING or AT_ACTIVATION.
        penalty: The penalty, a stiffness per area.
        load_controller: Id of the load curve of the penalty, or None.
        search_tolerance: Tolerance of the projection on a facet, in facet coordinates.
        special: Whether the projection handles its special cases (FEClosestPointProjection::HandleSpecialCases).
        gap_offset: The point is the node moved by this along its reference nodal normal.
        flip: Reverse the facet normal in the tests of the side and of the traction.
        snap_tol: ON_CROSSING: a point attaches when it is nearer to the surface than this, or behind it.
        max_traction: A point is released when the traction along the normal exceeds this; 0 for never.
        max_distance: AT_ACTIVATION: the largest distance to the projection; 0 for none.
        shell_offset: Per primary node (in the order of `primary_nodes`), a
            distance from the anchor at which the node is held, along the
            current normal of its facet, or None.
        augmented: Whether the traction carries a Lagrange multiplier per
            node, t = Lm + penalty g (`laugon` AUGLAG of a sticky
            interface; the multipliers are set by the setting's `augment`).
    """

    internal = False
    block_count = 0  # its blocks are in `contact_matrix`, not in the block buffer
    element_type = "contact"
    #: The adjoint refuses a system with this term (module docstring, "Gradients").
    adjoint_ready = False

    def __init__(
        self,
        name,
        surface_names,
        model,
        fields,
        device,
        *,
        chosen,
        penalty=1.0,
        load_controller=None,
        search_tolerance=0.0001,
        special=True,
        gap_offset=0.0,
        flip=False,
        snap_tol=0.0,
        max_traction=0.0,
        max_distance=0.0,
        shell_offset=None,
        augmented=False,
    ):
        self.name = name
        self.model = model
        self.device = device
        self.n = fields.count
        self.surface_names = surface_names
        primary, secondary = (model.mesh.surfaces[n] for n in self.surface_names)
        self._facet_counts = (len(primary.facets), len(secondary.facets))
        entry = fields.entries_of("displacement")
        X = np.zeros((self.n, 3))
        X[entry] = model.mesh.nodes
        # Primary: its nodes, the area of each and the offset along its
        # reference normal.
        nodes, area, normal = nodal_areas_and_normals(model.mesh.nodes, primary.facets)
        self.primary_nodes = nodes  # mesh node indices, in the order of the per-node results
        self.count = len(nodes)
        self.gap_offset = float(gap_offset)
        # Secondary: nodes numbered within the surface, and its facets.
        s_nodes = np.unique(np.concatenate([np.asarray(f) for f in secondary.facets]))
        local = np.full(len(model.mesh.nodes), -1, dtype=np.int32)
        local[s_nodes] = np.arange(len(s_nodes), dtype=np.int32)
        s_facets = local[np.array(secondary.facets, dtype=np.int32)]
        start, star, interior, boundary = _secondary_tables(s_facets, len(s_nodes))
        self.secondary_nodes = s_nodes
        on = dict(device=device)
        self.X = wp.array(X, dtype=vec3d, **on)
        self.primary = wp.array(entry[nodes].astype(np.int32), dtype=wp.int32, **on)
        self.offset = wp.array(self.gap_offset * normal, dtype=vec3d, **on)
        self.shell_offset = wp.array(
            np.zeros(self.count) if shell_offset is None else np.asarray(shell_offset, dtype=np.float64),
            dtype=wp.float64,
            **on,
        )
        self.area = wp.array(area, dtype=wp.float64, **on)
        self.nodes = wp.array(entry[s_nodes].astype(np.int32), dtype=wp.int32, **on)
        self.facets = wp.array(s_facets, dtype=wp.vec4i, **on)
        self._tables = [
            wp.array(start, dtype=wp.int32, **on),
            wp.array(star, dtype=wp.int32, **on),
            wp.array(interior, dtype=wp.vec4i, **on),
            wp.array(boundary, dtype=wp.int32, **on),
        ]
        self.chosen = int(chosen)
        self.search_tolerance = float(search_tolerance)
        self.special = 1 if special else 0
        self.normal_sign = -1.0 if flip else 1.0
        self.snap_tol = float(snap_tol)
        self.max_traction = float(max_traction)
        self.max_distance = float(max_distance)
        self.load_controller = load_controller
        self.penalty = wp.array([float(penalty)], dtype=wp.float64, requires_grad=True, **on)
        self.factor = wp.array([1.0], dtype=wp.float64, **on)
        self._factor = 1.0
        # The anchors: per primary node the kept facet (-1 while free) and
        # its facet coordinates; and the same at the last converged state,
        # which a time step that is tried again starts from.
        self.facet = wp.full(self.count, -1, dtype=wp.int32, **on)
        self.where = wp.zeros(self.count, dtype=wp.vec2d, **on)
        self._kept = (wp.clone(self.facet), wp.clone(self.where))
        # The Lagrange multipliers per primary node (zero, and not read,
        # without `augmented`), and those of the last converged state.
        self.augmented = 1 if augmented else 0
        self.multiplier = wp.zeros(self.count, dtype=vec3d, **on)
        self._kept_multiplier = wp.clone(self.multiplier)
        self._time = None  # the time of the step being solved
        self.attached = 0
        self._active_host = np.zeros(0, dtype=np.int32)
        self._active = wp.zeros(0, dtype=wp.int32, **on)
        self.traction = wp.zeros(self.count, dtype=vec3d, **on)
        self._triplets = None
        self._K = None

    # -- attachment state ------------------------------------------------------

    def _restore(self) -> None:
        wp.copy(self.facet, self._kept[0])
        wp.copy(self.where, self._kept[1])
        wp.copy(self.multiplier, self._kept_multiplier)
        self._set_active()

    def _set_active(self) -> None:
        """The list of attached nodes, from `facet` (one array to the host)."""
        index = np.nonzero(self.facet.numpy() >= 0)[0].astype(np.int32)
        if not np.array_equal(index, self._active_host):
            self._active_host = index
            self._active = wp.array(index, dtype=wp.int32, device=self.device)
        self.attached = len(index)

    def attachments(self) -> tuple:
        """(facet, where) on the host: per primary node (in the order of
        `primary_nodes`) the index of the secondary facet it is attached to,
        -1 if none, and its (r, s) on that facet."""
        return self.facet.numpy().copy(), self.where.numpy().copy()

    # -- Term ----------------------------------------------------------------

    def activate(self, state: State) -> None:
        """An interface declared in a step: the projection of FEBio's
        Activate (FEStickyInterface, FETiedInterface) at the state the step
        starts from, with the penalty of that time. For anchors chosen
        ON_CROSSING, the first update of the step's first time step then
        tests with `snap_tol` at the same positions, which is the update
        FESolidSolver2::PrepStep makes before the first residual."""
        if self._time is None:
            self.update(state)

    def _choose(self, state: State, snap_tol: float, max_traction: float, penalty: float) -> None:
        wp.launch(
            _attach,
            dim=self.count,
            inputs=[
                self.X,
                state.u,
                self.primary,
                self.offset,
                self.nodes,
                self.facets,
                *self._tables,
                self.search_tolerance,
                self.normal_sign,
                snap_tol,
                max_traction,
                penalty,
                self.special,
                self.chosen,
                self.max_distance,
                self.augmented,
            ],
            outputs=[self.facet, self.where, self.multiplier],
            device=self.device,
        )
        self._set_active()

    def update(self, state: State) -> int:
        """The penalty at this time, and the choice and release of anchors.

        ON_CROSSING: the release and attachment tests of
        FEStickyInterface::Update. AT_ACTIVATION: nothing after the first
        update (FETiedInterface::Update evaluates the gaps of the anchors it
        has; that is done in `residual`).

        A first update at a new time is the start of a time step, or of a
        new try of one: the anchors are those of the last converged state
        (FEBio rewinds a failed step with the state it started from)."""
        if self.load_controller is not None:
            self._factor = float(self.model.load_controller(self.load_controller).value(state.time))
            self.factor.assign([self._factor])
        first = self._time is None
        if not first and state.time != self._time:
            self._restore()
        self._time = state.time
        penalty = float(self.penalty.numpy()[0]) * self._factor
        if self.chosen == AT_ACTIVATION:
            if first:
                # FETiedInterface::Activate projects the surface once,
                # whatever the penalty is then.
                self._choose(state, 0.0, 0.0, penalty)
                self.commit(None)
            return OK
        # The first update is the activation: FEBio's ProjectSurface, which
        # attaches what is behind the surface (d > 0, without snap_tol) and
        # releases nothing.
        snap_tol = 0.0 if first else self.snap_tol
        max_traction = 0.0 if first else self.max_traction
        releases = max_traction > 0.0 and self.attached > 0
        if penalty != 0.0 and (self.attached < self.count or releases):
            self._choose(state, snap_tol, max_traction, penalty)
        if first:
            # Activation (FEStickyInterface::Activate projects the surface
            # once): what attaches here is the state the first time step
            # starts from.
            self.commit(None)
        return OK

    def commit(self, trial_history: Any) -> None:
        """Keep the attachments of a converged step."""
        wp.copy(self._kept[0], self.facet)
        wp.copy(self._kept[1], self.where)
        wp.copy(self._kept_multiplier, self.multiplier)

    def rollback(self) -> None:
        self._restore()

    def restart_data(self) -> dict | None:
        """The anchors of the last converged state: history, since a point
        that attached stays attached (FEBio: FEStickySurface::Serialize,
        FETiedInterface::Serialize). The keys and the order of the rows are
        the same for every setting (module docstring, "The anchors and the
        State"); with `augmented` the multipliers are added as
        "multiplier", (P, 3)."""
        data = {"facet": self._kept[0].numpy().copy(), "where": self._kept[1].numpy().copy()}
        if self.augmented:
            data["multiplier"] = self._kept_multiplier.numpy().copy()
        return data

    def set_restart_data(self, data: dict | None, state: State) -> None:
        """The attachments of the converged `state`, as kept and as current.
        The interface then counts as activated: the next update at a later
        time is the start of a time step and not the projection of
        `activate`."""
        if data is None:
            # The interface does not act at `state` (it is declared in a
            # later step): nothing attached and not yet activated.
            self._kept[0].fill_(-1)
            self._kept_multiplier.zero_()
            self._restore()
            self._time = None
            return
        self._kept[0].assign(data["facet"])
        self._kept[1].assign(data["where"])
        if "multiplier" in data:
            self._kept_multiplier.assign(data["multiplier"])
        else:
            self._kept_multiplier.zero_()
        self._restore()
        self._time = state.time

    def _law(self):
        return [self.nodes, self.facets, self.facet, self.where, self.penalty, self.factor]

    def residual(self, state: State, history: Any, out: wp.array) -> None:
        if self.attached == 0:
            return
        wp.launch(
            _add_forces,
            dim=self.attached,
            inputs=[
                self.X,
                state.u,
                self._active,
                self.primary,
                self.offset,
                self.shell_offset,
                self.area,
                *self._law(),
                self.normal_sign,
                self.max_traction,
                self.augmented,
                self.multiplier,
            ],
            outputs=[out, self.traction],
            device=self.device,
        )

    def gaps(self, state: State) -> np.ndarray:
        """(P, 3) on the host: per primary node the gap vector x - q(r, s)
        at `state`, zero for a node that is not attached (FEBio keeps the
        gap of a free node at zero: FEStickySurface::Data)."""
        gap = wp.zeros(self.count, dtype=vec3d, device=self.device)
        if self.attached:
            wp.launch(
                _gaps,
                dim=self.attached,
                inputs=[
                    self.X,
                    state.u,
                    self._active,
                    self.primary,
                    self.offset,
                    self.nodes,
                    self.facets,
                    self.facet,
                    self.where,
                ],
                outputs=[gap],
                device=self.device,
            )
        return gap.numpy()

    def linearize(self, state: State, history: Any, exact: bool = False):
        return None  # see contact_matrix; FEBio's stiffness is the exact one

    def parameters(self) -> dict:
        return {"penalty": self.penalty}

    # -- beyond Term ---------------------------------------------------------

    def contact_matrix(self, free: wp.array):
        """The stiffness over the attached nodes as a block matrix with the
        constrained rows and columns zeroed, or None while nothing is
        attached or the penalty is zero. Call after `update`."""
        if self.attached == 0 or float(self.penalty.numpy()[0]) * self._factor == 0.0:
            return None
        count = 25 * self.attached
        if self._triplets is None or self._triplets[0].shape[0] != count:
            on = dict(device=self.device)
            self._triplets = (
                wp.zeros(count, dtype=wp.int32, **on),
                wp.zeros(count, dtype=wp.int32, **on),
                wp.zeros(count, dtype=mat33d, **on),
            )
        wp.launch(
            _stiffness,
            dim=self.attached,
            inputs=[self._active, self.primary, self.area, *self._law()],
            outputs=list(self._triplets),
            device=self.device,
        )
        K = warp.sparse.bsr_from_triplets(self.n, self.n, *self._triplets, prune_numerical_zeros=False)
        nnz = K.nnz_sync()
        wp.launch(
            _mask_rows_and_columns,
            dim=nnz,
            inputs=[K.uncompress_rows()[:nnz], K.columns[:nnz], free, K.values[:nnz]],
            device=self.device,
        )
        return K

    def apply_own_tangent(self, x: wp.array, y: wp.array, alpha: float = 1.0) -> None:
        """y += alpha K x with the unconstrained stiffness of the attached
        nodes (System.apply_tangent adds it to that of the block buffer)."""
        if self.attached == 0:
            return
        wp.launch(
            _apply,
            dim=self.attached,
            inputs=[self._active, self.primary, self.area, *self._law(), x, alpha],
            outputs=[y],
            device=self.device,
        )

    def surface_data(self, state: State | None = None) -> dict:
        """FEBio's surface outputs by surface name. On the surfaces of a
        sticky interface FEBio's `contact gap` and `contact pressure` are
        zero on every facet and its `contact area` is zero, whatever the
        interface does: FEStickySurface does not fill the data they read
        (FEContactSurface::GetContactArea returns 0). The same is given for
        a tied interface, by our reading of FETiedContactSurface, which
        overrides the traction only; not compared with a plot file of FEBio."""
        return {
            name: {"contact gap": np.zeros(count), "contact pressure": np.zeros(count), "contact area": 0.0}
            for name, count in zip(self.surface_names, self._facet_counts)
        }

    def results(self) -> dict:
        """At the last residual: the number of attached nodes, the nodes of
        the primary surface (mesh indices) and, for each, FEBio's nodal
        traction penalty (x - q) (zero for a node that is not attached) and
        the force on the node, minus the traction times the node's area."""
        traction = self.traction.numpy() * (self.facet.numpy() >= 0)[:, None]
        return {
            "attached nodes": self.attached,
            "nodes": self.primary_nodes,
            "contact traction": traction,
            "force": -traction * self.area.numpy()[:, None],
        }
