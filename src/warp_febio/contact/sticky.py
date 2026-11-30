# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Sticky contact in its penalty form, as a term of a run.

FEBio's `sticky` interface with `laugon` PENALTY, compared with FEBio 4.13.0
on stored cases and on one input of FEBio's test suite (tests/test_sticky.py).
Design note: docs/design/contact.md, "Sticky contact".

FEBio counterpart
    FEStickyInterface (type "sticky"): node on facet. A node of the primary
    surface that passes through the secondary surface is attached to the
    point of the facet it meets and held there by a penalty on the whole gap
    vector. In the published mitral clip repairs it is the grasp: the
    primary is the surface of a clip arm, the secondary a leaflet (Aslan et
    al., arXiv:2509.22865; FEBio model repository, project 134).
    https://github.com/febiosoftware/FEBio/blob/develop/FEBioMech/FEStickyInterface.cpp
    https://github.com/febiosoftware/FEBio/blob/develop/FECore/FEClosestPointProjection.cpp
    https://github.com/febiosoftware/FEBio/blob/develop/FECore/FESurface.cpp

    For primary node i with current position x_i (FEStickyInterface::Update,
    which FEBio calls in every update of the model, so also inside the
    iterations and the line search of a time step):

      point        x = x_i + gap_offset n_i, with n_i the nodal normal of the
                   primary surface in the reference configuration: the sum
                   over the facets at the node of (y_next - y) x (y_prev - y),
                   normalized (FESurface::UpdateNodeNormals, called once from
                   FESurface::Init). The interface never computes it again,
                   so the offset does not turn with a primary that rotates.
      projection   only for a node that is not attached, and only while the
                   penalty is not zero (FEClosestPointProjection::Project
                   with HandleSpecialCases). The secondary node nearest to x
                   is found, over the whole surface: there is no search
                   radius. x is projected on each facet at that node (for a
                   quad4, Newton iterations for the closest point of the
                   bilinear patch, project2quad); of the facets whose
                   projection lies inside within `search_tolerance` (in
                   facet coordinates) the one with the nearest projection is
                   taken. If there is none: the same over the facets at the
                   nodes of those facets, accepting only a projection nearer
                   than the nearest node; then the projection on an interior
                   edge at the nearest node; then the nearest node itself,
                   unless it lies on the boundary of the surface.
      attachment   with q the projection, (r, s) its facet coordinates and
                   nu the unit normal of the facet there (reversed by
                   `flip_secondary`): the node attaches if nu . (q - x) >
                   -snap_tol. From then on the facet and (r, s) are kept.
                   At activation (FEStickyInterface::Activate, which calls
                   ProjectSurface once) the test is nu . (q - x) > 0,
                   without snap_tol. FESolidSolver2::PrepStep then updates
                   the model before the first residual of a time step, so
                   the test with snap_tol follows at the same positions,
                   with the penalty of the new time.
      gap          of an attached node: g = x - q(r, s), a vector, with q
                   the point of the kept facet at the kept coordinates.
      force        t = penalty g. On the primary node -A_i t and on node l
                   of the facet +A_i H_l(r, s) t (LoadVector), with A_i the
                   reference area of the primary surface that belongs to the
                   node: the sum over the facets at the node of w J0, the
                   facets being integrated at their nodes (FE_TRI3NI, w =
                   1/6 and J0 twice the area; FE_QUAD4NI, w = 1 and J0 the
                   Jacobian at the corner).
      stiffness    A_i penalty [[I, -H_l I], [-H_k I, H_k H_l I]]
                   (StiffnessMatrix). With the attachment held the force is
                   linear in the positions and this is its exact derivative,
                   symmetric.
      release      with `max_traction` above zero, an attached node is
                   released in an update when nu . t exceeds it, nu being the
                   normal of its facet at its kept coordinates now. A node
                   released in an update is not tested for attachment in
                   that same update; from the next one it can attach again.
                   At penalty zero t is zero and nothing is released.
      cap          LoadVector also sets t to zero where nu . t exceeds
                   `max_traction`. An attached node above the limit has
                   been released by the update before the residual, so the
                   cap acts only on a node that attached in that update by
                   `snap_tol`, farther from the surface than max_traction /
                   penalty: no force in that residual, though its stiffness
                   is there (StiffnessMatrix has no cap), and the next
                   update releases it. With snap_tol above max_traction /
                   penalty a node in that band attaches and is released in
                   turn from one update to the next.

    Our reading of the source, not confirmed by a run: a time step that
    fails is tried again with the attachments it started with
    (FEAnalysis::Solve serializes the model before a time step and reads it
    back after a failure; FEStickySurface::Data is part of what is written).

Same as FEBio
    All of the above for `laugon` PENALTY: the point with its offset along
    the reference normal, the projection and its special cases, the
    attachment test with `snap_tol` and the release by `max_traction` in
    every update, the cap of the force, the kept facet coordinates, the force with the reference
    area per node, the stiffness, a penalty on a load curve (which is also the switch: at
    penalty zero nothing attaches and nothing acts), and the attachments of
    the last converged state when a time step is tried again. The outputs:
    FEBio's `contact gap`, `contact pressure` and `contact area` are zero on
    the surfaces of a sticky interface, whatever it does (it does not fill
    the data those read).

Different, and why
    The tangent is not in the system's block buffer: its pattern follows the
    attachments. It is a matrix of its own (`contact_matrix`), as for the
    contact potential, and `apply_own_tangent` gives its product with a
    vector so that a prescribed increment of an attached node (a node of a
    rigid arm that the input moves) reaches the right-hand side of the first
    iteration as it does through the block buffer for other terms.

    The nearest secondary node is found by a loop over all of them on the
    device, not by FEBio's sorted list (FENNQuery): the same node, except
    where two are equally near (which of the two FEBio returns then is not
    something we have established).

    The nearest node as the projection (the last special case): FEBio keeps
    the facet with the facet coordinates left at (0, 0) and uses the node's
    position for the gap of that one update only; here the gap is that of
    the kept coordinates from the start. The converged state is the same.

Not built (refused by the coverage report)
    Augmented Lagrangian; a tri3 secondary surface; facets other than tri3
    and quad4.

Compared with FEBio, and not
    Compared (tests/test_sticky.py): a rigid primary that the input moves,
    with tri3 and quad4 facets, against a shell; a deformable primary
    (quad4 face of hex8) against a face of solid elements, without release,
    with `max_traction` and `snap_tol`, and with nodes that are released
    and attach again; an interface declared in a step, without and with
    `snap_tol`; co42 of FEBio's test suite (a strip peeled off a rigid
    surface) with the free components of its rigid body held. Not compared
    with FEBio: a time step that fails and is tried again while nodes are
    attached (the restoring of the attachments is tested on the term
    alone); release under BFGS other than in co42, which needs the suite
    checkout; the special cases of the projection (a point that projects on
    no facet at its nearest node, on an edge or on the node itself, as on a
    curved secondary), which the cases do not reach; a tri3 primary on a
    deformable body.

Gradients
    Not planned, and refused (`adjoint_ready`; sensitivity/adjoint.py), so
    that a gradient through a model with this term fails with a reason.
    Between attachment events the term is a set of linear springs and its
    tangent is exact, so the adjoint of a state would be right with the
    attachments of that state. But the attachments are kept for the state
    being solved only, not per stored state, and the reverse sweep brings
    the terms to each stored state with `update`, which here would test
    attachment again with the history of the last state. The State must
    carry the attachments first, should this be wanted.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp
import warp.sparse

from ..assembly.system import State, Term
from ..coverage import IMPLEMENTED, NOT_SUPPORTED
from ..materials.status import OK
from .in_run import _mask_rows_and_columns

vec3d = wp.vec3d
mat33d = wp.mat33d

TYPE = "sticky"

_READ = ("penalty", "search_tolerance", "flip_secondary", "gap_offset", "max_traction", "snap_tol")
# Augmentation settings, which do nothing with PENALTY.
_NO_EFFECT = ("tolerance", "minaug", "maxaug")


def _surface_pair(record, model):
    name = record.attrs.get("surface_pair")
    pair = next((r for r in model.mesh.other if r.tag == "SurfacePair" and r.attrs.get("name") == name), None)
    if pair is None:
        return None
    return str(pair.get("primary")), str(pair.get("secondary"))


def inspect_contact(record, model):
    """Coverage of one contact record: (status, note), or None if it is not sticky."""
    if record.type != TYPE:
        return None
    names = _surface_pair(record, model)
    if names is None or any(n not in model.mesh.surfaces for n in names):
        return NOT_SUPPORTED, "surface pair not resolved"
    primary, secondary = (model.mesh.surfaces[n] for n in names)
    if any(t not in ("tri3", "quad4") for t in primary.facet_types):
        return NOT_SUPPORTED, "primary facets other than tri3 and quad4"
    if any(t != "quad4" for t in secondary.facet_types):
        return NOT_SUPPORTED, "secondary facets other than quad4"
    if str(record.get("laugon", "PENALTY")).upper() not in ("PENALTY", "0"):
        return NOT_SUPPORTED, "augmented Lagrangian"
    for c in record.children:
        if c.tag not in _READ and c.tag not in _NO_EFFECT and c.tag != "laugon":
            return NOT_SUPPORTED, f"setting {c.tag!r}"
        # FEBio scales any of these by its load curve; only the penalty's is read here.
        if c.tag in _READ and c.tag != "penalty" and c.attrs.get("lc"):
            return NOT_SUPPORTED, f"a load curve on {c.tag!r} (only the penalty's is read)"
    return IMPLEMENTED, (
        "penalty form: a node attaches when it crosses the secondary surface (within snap_tol) and is "
        "released above max_traction; "
        "FEBio's stiffness, which is exact; tangent in a matrix of its own"
    )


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
    penalty: wp.float64,  # at this time; not zero
    facet: wp.array(dtype=wp.int32),  # (P,) the kept facet, -1 while not attached
    where: wp.array(dtype=wp.vec2d),  # (P,) the kept facet coordinates
):
    """FEStickyInterface::Update for every primary node: the release test
    for one that is attached (with `max_traction` above zero), the
    attachment test for one that is not (the branch `else if (m_eps != 0)`).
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
            if penalty * wp.dot(nu, gap) > max_traction:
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
    if best < 0:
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
    if best < 0:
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
    if best < 0:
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
    area: wp.array(dtype=wp.float64),
    nodes: wp.array(dtype=wp.int32),
    facets: wp.array(dtype=wp.vec4i),
    facet: wp.array(dtype=wp.int32),
    where: wp.array(dtype=wp.vec2d),
    penalty: wp.array(dtype=wp.float64),
    factor: wp.array(dtype=wp.float64),
    normal_sign: wp.float64,
    max_traction: wp.float64,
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
    t = (penalty[0] * factor[0]) * _gap(X, u, _position(X, u, primary[i]) + offset[i], nodes, c, H)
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


class Sticky(Term):
    """One "sticky" interface in its penalty form.

    Args:
        record: The <contact type="sticky"> Record.
        model: The Model, for the surface pair and the load curve.
        fields: The field table; surface nodes move with their `displacement` entries (for a shell, its front face).
        device: The Warp device.
    """

    internal = False
    block_count = 0  # its blocks are in `contact_matrix`, not in the block buffer
    element_type = "contact"
    #: The adjoint refuses a system with this term (module docstring, "Gradients").
    adjoint_ready = False

    def __init__(self, record, model, fields, device):
        self.name = record.name or record.attrs.get("surface_pair", TYPE)
        self.model = model
        self.device = device
        self.n = fields.count
        self.surface_names = _surface_pair(record, model)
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
        self.gap_offset = float(record.get("gap_offset", 0.0))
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
        self.area = wp.array(area, dtype=wp.float64, **on)
        self.nodes = wp.array(entry[s_nodes].astype(np.int32), dtype=wp.int32, **on)
        self.facets = wp.array(s_facets, dtype=wp.vec4i, **on)
        self._tables = [
            wp.array(start, dtype=wp.int32, **on),
            wp.array(star, dtype=wp.int32, **on),
            wp.array(interior, dtype=wp.vec4i, **on),
            wp.array(boundary, dtype=wp.int32, **on),
        ]
        self.search_tolerance = float(record.get("search_tolerance", 0.0001))
        self.normal_sign = -1.0 if int(float(record.get("flip_secondary", 0))) else 1.0
        self.snap_tol = float(record.get("snap_tol", 0.0))
        self.max_traction = float(record.get("max_traction", 0.0))
        # Without a penalty in the input FEBio's is 1 (the constructor of FEStickyInterface).
        penalty = record.child("penalty")
        lc = penalty.attrs.get("lc") if penalty is not None else None
        self.load_controller = int(lc) if lc else None
        value = float(penalty.value) if penalty is not None else 1.0
        self.penalty = wp.array([value], dtype=wp.float64, requires_grad=True, **on)
        self.factor = wp.array([1.0], dtype=wp.float64, **on)
        self._factor = 1.0
        # The attachment state: per primary node the kept facet (-1 while
        # free) and its facet coordinates; and the same at the last converged
        # state, which a time step that is tried again starts from.
        self.facet = wp.full(self.count, -1, dtype=wp.int32, **on)
        self.where = wp.zeros(self.count, dtype=wp.vec2d, **on)
        self._kept = (wp.clone(self.facet), wp.clone(self.where))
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
        """An interface declared in a step: the projection of
        FEStickyInterface::Activate at the state the step starts from, with
        the penalty of that time. The first update of the step's first time
        step then tests with `snap_tol` at the same positions, which is the
        update FESolidSolver2::PrepStep makes before the first residual."""
        if self._time is None:
            self.update(state)

    def update(self, state: State) -> int:
        """The penalty at this time, and the release and attachment tests
        (FEStickyInterface::Update).

        A first update at a new time is the start of a time step, or of a
        new try of one: the attachments are those of the last converged
        state (FEBio rewinds a failed step with the state it started from)."""
        if self.load_controller is not None:
            self._factor = float(self.model.load_controller(self.load_controller).value(state.time))
            self.factor.assign([self._factor])
        first = self._time is None
        if not first and state.time != self._time:
            self._restore()
        self._time = state.time
        penalty = float(self.penalty.numpy()[0]) * self._factor
        # The first update is the activation: FEBio's ProjectSurface, which
        # attaches what is behind the surface (d > 0, without snap_tol) and
        # releases nothing.
        snap_tol = 0.0 if first else self.snap_tol
        max_traction = 0.0 if first else self.max_traction
        releases = max_traction > 0.0 and self.attached > 0
        if penalty != 0.0 and (self.attached < self.count or releases):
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
                ],
                outputs=[self.facet, self.where],
                device=self.device,
            )
            self._set_active()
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

    def rollback(self) -> None:
        self._restore()

    def restart_data(self) -> dict | None:
        """The attachments of the last converged state: history, since a node
        that attached stays attached (FEBio: FEStickySurface::Serialize)."""
        return {"facet": self._kept[0].numpy().copy(), "where": self._kept[1].numpy().copy()}

    def set_restart_data(self, data: dict | None, state: State) -> None:
        """The attachments of the converged `state`, as kept and as current.
        The interface then counts as activated: the next update at a later
        time is the start of a time step and not the projection of
        `activate`."""
        if data is None:
            # The interface does not act at `state` (it is declared in a
            # later step): nothing attached and not yet activated.
            self._kept[0].fill_(-1)
            self._restore()
            self._time = None
            return
        self._kept[0].assign(data["facet"])
        self._kept[1].assign(data["where"])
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
                self.area,
                *self._law(),
                self.normal_sign,
                self.max_traction,
            ],
            outputs=[out, self.traction],
            device=self.device,
        )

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
        (FEContactSurface::GetContactArea returns 0)."""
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
