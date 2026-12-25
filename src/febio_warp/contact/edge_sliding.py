# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Sliding contact of an edge (a wire, a beam) with a surface, by penalty.

Design note: docs/design/beams.md, section 12.

FEBio counterpart
    None as an interface of its own type. FEBio's contact between an edge
    and a surface is the edge-to-surface contact potential
    (contact/edge_to_surface.py) and the `edge-to-surface sliding contact`
    (FEEdgeToSurfaceSlidingContact, contact/edge_to_surface_sliding.py),
    which the run choice edge_contact="closest" runs as this form; its
    other sliding interfaces (`sliding-elastic`, FESlidingElasticInterface, and
    the node-on-facet one) are between two surfaces of facets, and a beam
    has none. This is what `sliding-elastic` does, frictionless and in
    compression only, with an edge in place of the primary surface: a
    penalty on the gap between a point and the facet it projects onto.

The interface
    Points along the edge (Gauss points of each two-node element, with the
    length they stand for as weight w). For a point p, with q its closest
    point on the surface, on a facet with unit normal m (the side the wire
    is on), d = p - q, and rho the radius of the wire:

        gap      g = s |d| - rho,  s = sign(d . m)     negative: penetration
        normal   n = s d / |d|
        energy   E = eps w <-g>^2 / 2                   <.> the positive part
        force    on the point  eps w <-g> n, shared to the two nodes of its
                 element by the shape functions; on the facet the opposite,
                 shared to its nodes by the barycentric coordinates of q

    An open rim (an edge of one facet only, or a node on one): a point
    whose closest point is there is past the rim. Its gap is to the plane
    of that facet, h = d . m, and a taper rounds the rim off:

        gap      g = h - rho
        energy   E = eps w psi <-g>^2 / 2,  psi = (1 - s^2)^2 for s < 1, 0 beyond
                 s = (distance from the rim in the facet's plane) / rim_width

    The force is the gradient of E, with the turn of the facet's normal at
    its nodes. E and the force are continuous across the rim edge (psi = 1
    there, and the gap is that of the face) and across the plane, so the
    force has no jump at the rim; a point further than `rim_width` beside
    it carries nothing, as FEBio's form leaves a node that projects on no
    facet. `rim_width` defaults to a quarter of the mean length of the open
    edges (RIM_FRACTION); a setting of the input can give it, not the run
    choice edge_contact="closest". Past a node of the rim the plane is that
    of the facet the search finds (in single precision, so a tie between
    two facets is decided by rounding); between two rim facets at an angle
    the gap can jump there by the depth times (1 - cos angle), second order
    in the angle, and none where they are flat. An interior ridge that ends
    at a rim node has a jump of the same order (the distance on one side,
    the plane on the other). With a radius rho above 0 the rule acts on the
    side of the wire too (0 < h < rho): a wire that meets the rim edge-on is
    pushed along the facet's normal, and one with rho above `rim_width`
    overlaps the edge by up to rho - rim_width before a force. A signed
    distance to the rim edge would jump by twice the distance from the rim
    where a point crosses the plane, and hold a wire behind the end of a
    tube it never touches (docs/design/beams.md, Robustness).

    Compression only: a point with a positive gap carries nothing (FEBio's
    `tension` 0). No friction: the force is along n, and the point slides
    freely over the surface. The closest point is taken on triangles (a
    quad4 facet as two), so on a face n is the facet normal, and at an edge
    or a corner of the mesh it turns smoothly from one facet to the next.

    The force is the exact gradient of E in the positions of the five
    nodes of a pair (the closest point minimizes the distance, so its own
    motion does not enter the first derivative). The tangent is the second
    derivative, by reverse mode through the pair kernel: one pass over
    fifteen copies of each pair, one for each component of its force (or
    fifteen passes, TANGENTS, with the same values). It is symmetric.

    Against the contact potential on the same edge: the gap is to the facet
    itself and not to a lattice of points on it, so there is nothing to
    resolve on a coarse surface and no reach beyond the wire's own radius;
    the price is a force whose stiffness jumps where a point touches (a
    corner in the tangent at g = 0, as every penalty contact has) and a
    penetration of the order of the pressure over eps.

The search
    The surface is a `wp.Mesh` of its triangles at the current positions,
    refitted at every update; each point asks it for the closest face
    within `search_radius` of the wire's surface (single precision), and the
    closest point on that face is then computed in double precision.

Gradients
    The pairing (which facet a point projects onto) is held at the
    converged state, as the pairs of the contact potential are. `penalty`
    and `radius` are parameters of the system ("<name>.penalty",
    "<name>.radius"): the radius of the wire is a design variable here.

Not built
    Friction. An augmented Lagrangian (the penalty alone; the augmentation
    loop of the system is there for it). Two passes. Contact of an edge
    with an edge.

A load curve on the penalty
    The penalty of the input is scaled by its load curve at the time being
    solved, and at zero the interface does nothing, as FEBio's contact
    potential does with its kc. That is how a frame that starts where the
    wall of a vessel is can be crimped first and the contact brought on
    afterwards.
"""

from __future__ import annotations

import numpy as np
import warp as wp
import warp.sparse

from ..assembly.system import State, Term
from ..coverage import IMPLEMENTED, NOT_SUPPORTED
from ..materials.status import OK
from . import pattern as contact_pattern
from .in_run import FEBIO_WARP_ONLY, _mask_rows_and_columns, _positions
from .points import segment_points

f64 = wp.float64
vec3d = wp.vec3d
mat33d = wp.mat33d

#: The constraint type of an input. FEBio-Warp only, and the only type this
#: form answers to by its own name: FEBio's `edge-to-surface sliding contact`
#: is FEBio's class unless the run choice edge_contact="closest" (the
#: febio_warp preset) runs it as this form (docs/design/contact.md F1).
TYPE = "edge-to-surface sliding"
_SETTINGS = ("penalty", "radius", "search_radius", "points_per_segment", "flip_secondary", "edgelist", "rim_width")
_FACETS = ("quad4", "tri3")
#: Nodes of a pair: the two of the edge element, the three of the triangle.
SLOTS = 5
#: The default width of the rounded rim, as a fraction of the mean length of
#: the open edges: a narrow taper, so that a wire that runs on past the end
#: of a tube (a frame beyond a crimping tube) is not held by it.
RIM_FRACTION = 0.25
#: How the tangent is evaluated (`EdgeSliding.tangent`), the same matrix by both:
#:   "one-pass"      one reverse pass over 15 copies of each point whose blocks
#:                   are in the matrix
#:   "fifteen-pass"  15 reverse passes over every point of the edge, one for
#:                   each component of a pair's force: slower, with less
#:                   memory for each point; the reference of the tests
TANGENTS = ("one-pass", "fifteen-pass")


def inspect_constraint(record, model):
    """Coverage of one constraint record: (status, note), or None if it is
    not this interface."""
    if record.type != TYPE:
        return None
    unknown = [c.tag for c in record.children if c.tag not in _SETTINGS]
    if unknown:
        return NOT_SUPPORTED, f"setting(s) not read: {', '.join(unknown)}"
    surface = model.mesh.surfaces.get(record.attrs.get("surface", ""))
    if surface is None:
        return NOT_SUPPORTED, f"surface {record.attrs.get('surface')!r} not resolved"
    if any(t not in _FACETS for t in surface.facet_types):
        return NOT_SUPPORTED, "the surface has facets other than quad4 and tri3"
    try:
        if len(model.mesh.edge(str(record.get("edgelist")))) == 0:
            return NOT_SUPPORTED, f"edge {record.get('edgelist')!r} has no segments"
    except (KeyError, ValueError) as err:
        return NOT_SUPPORTED, f"edgelist: {err}"
    penalty = record.child("penalty")
    if penalty is None or not isinstance(penalty.value, (int, float)) or not penalty.value > 0:
        return NOT_SUPPORTED, "penalty must be given and positive"
    if float(record.get("radius", 0.0)) < 0.0:
        return NOT_SUPPORTED, "radius must not be negative"
    if not _search_radius(record) > 0.0:
        return NOT_SUPPORTED, "search_radius must be positive (it defaults to twice the radius)"
    if int(record.get("points_per_segment", 2)) < 1:
        return NOT_SUPPORTED, "points_per_segment must be at least 1"
    return IMPLEMENTED, (
        f"{FEBIO_WARP_ONLY}. A penalty on the gap between points of the edge and the facets they project onto: "
        "frictionless, compression only; what sliding-elastic does, with an edge for the primary surface"
    )


def open_rim(triangles: np.ndarray, X: np.ndarray):
    """(T,) the rim bits of each triangle (`_rim_bit`): bit i if the edge
    opposite corner i is an edge of this triangle only, bit 3 + i if
    corner i is on such an edge; and the mean length of those edges in the
    reference positions X (0 without any)."""
    T = len(triangles)
    if T == 0:
        return np.zeros(0, dtype=np.int32), 0.0
    # Edge opposite corner i: corners (i + 1, i + 2).
    edges = np.concatenate([triangles[:, [1, 2]], triangles[:, [2, 0]], triangles[:, [0, 1]]])
    edges = np.sort(edges, axis=1).astype(np.int64)
    _, inverse, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    opened = (counts[inverse.reshape(-1)] == 1).reshape(3, T).T  # (T, 3) by opposite corner
    on_rim = np.zeros(int(triangles.max()) + 1, dtype=bool)
    rim_edges = edges.reshape(3, T, 2).transpose(1, 0, 2)[opened]
    on_rim[rim_edges.reshape(-1)] = True
    bits = np.zeros(T, dtype=np.int32)
    for i in range(3):
        bits |= opened[:, i].astype(np.int32) << i
        bits |= on_rim[triangles[:, i]].astype(np.int32) << (3 + i)
    width = float(np.linalg.norm(X[rim_edges[:, 0]] - X[rim_edges[:, 1]], axis=1).mean()) if len(rim_edges) else 0.0
    return bits, width


def _search_radius(record) -> float:
    return float(record.get("search_radius", 2.0 * float(record.get("radius", 0.0))))


@wp.func
def closest_barycentric(p: vec3d, a: vec3d, b: vec3d, c: vec3d) -> vec3d:
    """Barycentric coordinates of the point of triangle (a, b, c) closest
    to p (Ericson, Real-Time Collision Detection, 5.1.5): a corner, a point
    of an edge, or a point of the face."""
    zero = f64(0.0)
    one = f64(1.0)
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    if d1 <= zero and d2 <= zero:
        return vec3d(one, zero, zero)
    bp = p - b
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    if d3 >= zero and d4 <= d3:
        return vec3d(zero, one, zero)
    vc = d1 * d4 - d3 * d2
    if vc <= zero and d1 >= zero and d3 <= zero:
        v = d1 / (d1 - d3)
        return vec3d(one - v, v, zero)
    cp = p - c
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    if d6 >= zero and d5 <= d6:
        return vec3d(zero, zero, one)
    vb = d5 * d2 - d1 * d6
    if vb <= zero and d2 >= zero and d6 <= zero:
        w = d2 / (d2 - d6)
        return vec3d(one - w, zero, w)
    va = d3 * d6 - d5 * d4
    if va <= zero and (d4 - d3) >= zero and (d5 - d6) >= zero:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return vec3d(zero, one - w, w)
    denominator = one / (va + vb + vc)
    v = vb * denominator
    w = vc * denominator
    return vec3d(one - v - w, v, w)


@wp.kernel
def _to_single(x: wp.array(dtype=vec3d), out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    out[i] = wp.vec3(wp.float32(x[i][0]), wp.float32(x[i][1]), wp.float32(x[i][2]))


@wp.kernel
def _find(
    mesh: wp.uint64,
    x: wp.array(dtype=vec3d),
    pt_nodes: wp.array2d(dtype=wp.int32),
    pt_w: wp.array2d(dtype=f64),
    reach: wp.float32,
    face: wp.array(dtype=wp.int32),
):
    """The triangle each point of the edge projects onto, or -1 beyond reach."""
    k = wp.tid()
    p = pt_w[k, 0] * x[pt_nodes[k, 0]] + pt_w[k, 1] * x[pt_nodes[k, 1]]
    query = wp.mesh_query_point(mesh, wp.vec3(wp.float32(p[0]), wp.float32(p[1]), wp.float32(p[2])), reach)
    face[k] = -1
    if query.result:
        face[k] = query.face


@wp.func
def _rim_bit(bary: vec3d, rim: int) -> int:
    """1 if the closest point (barycentric coordinates `bary`, exact zeros
    on an edge or at a corner) is on an open rim of the surface: an edge of
    this triangle only, or a node on such an edge. `rim`: bit i for the edge
    opposite corner i, bit 3 + i for corner i."""
    zero = f64(0.0)
    nz = 0
    i = 0
    j = 0
    for c in range(3):
        if bary[c] == zero:
            nz += 1
            i = c
        else:
            j = c
    open_ = 0
    if nz == 1:
        open_ = (rim >> i) & 1
    if nz == 2:
        open_ = (rim >> (3 + j)) & 1
    return open_


@wp.kernel
def _pairs(
    x: wp.array(dtype=vec3d),
    pt_nodes: wp.array2d(dtype=wp.int32),
    pt_w: wp.array2d(dtype=f64),
    weight: wp.array(dtype=f64),
    face: wp.array(dtype=wp.int32),  # the triangle each point projects onto, or -1 (_find)
    triangles: wp.array2d(dtype=wp.int32),
    rim: wp.array(dtype=wp.int32),  # the open edges and corners of each triangle, as bits (_rim_bit)
    rim_width: f64,
    flip: f64,  # -1 with `flip_secondary`, else 1: which side of the triangles is m
    radius: wp.array(dtype=f64),
    penalty: wp.array(dtype=f64),
    factor: f64,  # the value of the penalty's load curve, 1 without one
    dp: wp.array2d(dtype=vec3d),  # (P, 5) an increment of the pair's own, zero but on the tape of the tangent
    fp: wp.array2d(dtype=vec3d),  # (P, 5) the contact force at the pair's nodes; zero on entry
    gap: wp.array(dtype=f64),
    energy: wp.array(dtype=f64),
):
    """The gap, energy E and nodal forces of each point of the edge (module
    docstring, "The interface"). fp = -dE/dx, an external force: slots 0 and 1
    are the nodes of the edge element, 2 to 4 those of the triangle. Without a
    triangle, or `rim_width` past a rim, the gap is 1e300 and the force zero."""
    k = wp.tid()
    f = face[k]
    if f < 0:
        gap[k] = f64(1.0e300)
        return
    w0 = pt_w[k, 0]
    w1 = pt_w[k, 1]
    p = w0 * (x[pt_nodes[k, 0]] + dp[k, 0]) + w1 * (x[pt_nodes[k, 1]] + dp[k, 1])
    a = x[triangles[f, 0]] + dp[k, 2]
    b = x[triangles[f, 1]] + dp[k, 3]
    c = x[triangles[f, 2]] + dp[k, 4]
    bary = closest_barycentric(p, a, b, c)
    d = p - (bary[0] * a + bary[1] * b + bary[2] * c)
    distance = wp.length(d)
    normal = wp.cross(b - a, c - a)
    area2 = wp.length(normal)
    m = flip * wp.normalize(normal)
    eps = penalty[0] * factor
    if _rim_bit(bary, rim[f]) == 1:
        # Past an open rim: the rounded rim. The gap to the plane of the
        # facet, h - rho, weighted by psi = (1 - s^2)^2, s the distance
        # from the rim in that plane over the rim width; nothing beyond it.
        h = wp.dot(p - a, m)
        g = h - radius[0]
        width2 = rim_width * rim_width
        s2 = f64(1.0)
        if width2 > f64(0.0) and area2 > f64(0.0):  # a degenerate facet holds nothing past its rim
            s2 = (wp.dot(d, d) - h * h) / width2
        if s2 >= f64(1.0):
            gap[k] = f64(1.0e300)
            return
        gap[k] = g
        if g < f64(0.0) and eps > f64(0.0):
            psi = (f64(1.0) - s2) * (f64(1.0) - s2)
            dpsi = f64(-2.0) * (f64(1.0) - s2)  # d psi / d s^2
            # E = eps w psi g^2 / 2; its gradient is
            #   eps w (psi g grad h + g^2 / 2 dpsi grad s^2), with
            #   grad s^2 = (grad |d|^2 - 2 h grad h) / width^2
            # and the closest point held on the rim (it minimizes |d|).
            # grad h: m at p; at b and c through the turn of the normal
            # (v the part of p - a in the plane); at a, minus the rest.
            v = (p - a) - h * m
            gb = (flip / area2) * wp.cross(c - a, v)
            gc = (flip / area2) * wp.cross(v, b - a)
            ga = -m - gb - gc
            ch = eps * weight[k] * (psi * g - g * g * dpsi * h / width2)
            cd = eps * weight[k] * g * g * dpsi / width2  # times grad |d|^2 / 2
            force = -(ch * m + cd * d)  # on the point
            fp[k, 0] = w0 * force
            fp[k, 1] = w1 * force
            fp[k, 2] = -(ch * ga - cd * bary[0] * d)
            fp[k, 3] = -(ch * gb - cd * bary[1] * d)
            fp[k, 4] = -(ch * gc - cd * bary[2] * d)
            energy[k] = f64(0.5) * eps * weight[k] * psi * g * g
        return
    side = wp.where(wp.dot(d, m) < f64(0.0), f64(-1.0), f64(1.0))
    g = side * distance - radius[0]
    gap[k] = g
    if g < f64(0.0) and eps > f64(0.0):
        # On the surface itself (d = 0) the normal is the facet's.
        n = m
        if distance > f64(0.0):
            n = (side / distance) * d
        force = (eps * weight[k] * (-g)) * n
        fp[k, 0] = w0 * force
        fp[k, 1] = w1 * force
        fp[k, 2] = -bary[0] * force
        fp[k, 3] = -bary[1] * force
        fp[k, 4] = -bary[2] * force
        energy[k] = f64(0.5) * eps * weight[k] * g * g


@wp.kernel
def _scatter(
    pt_nodes: wp.array2d(dtype=wp.int32),
    face: wp.array(dtype=wp.int32),
    triangles: wp.array2d(dtype=wp.int32),
    fp: wp.array2d(dtype=vec3d),
    out: wp.array(dtype=vec3d),
):
    """out += the contact forces: an external force."""
    k = wp.tid()
    f = face[k]
    if f < 0:
        return
    wp.atomic_add(out, pt_nodes[k, 0], fp[k, 0])
    wp.atomic_add(out, pt_nodes[k, 1], fp[k, 1])
    wp.atomic_add(out, triangles[f, 0], fp[k, 2])
    wp.atomic_add(out, triangles[f, 1], fp[k, 3])
    wp.atomic_add(out, triangles[f, 2], fp[k, 4])


@wp.kernel
def _pair_entries(
    pt_nodes: wp.array2d(dtype=wp.int32),
    face: wp.array(dtype=wp.int32),
    triangles: wp.array2d(dtype=wp.int32),
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
):
    """The entries of the 5 x 5 blocks of each pair. A point without a
    facet gets row and column -1 for all, which warp.sparse leaves out of the
    matrix (its blocks are zero)."""
    k, s, t = wp.tid()
    f = face[k]
    row = -1
    col = -1
    if f >= 0:
        row = pt_nodes[k, s] if s < 2 else triangles[f, s - 2]
        col = pt_nodes[k, t] if t < 2 else triangles[f, t - 2]
    i = (k * wp.static(SLOTS) + s) * wp.static(SLOTS) + t
    rows[i] = row
    cols[i] = col


@wp.kernel(enable_backward=False)
def _copy_pairs(
    points: wp.array(dtype=wp.int32),  # (m,) the points taken
    pt_nodes: wp.array2d(dtype=wp.int32),
    pt_w: wp.array2d(dtype=f64),
    weight: wp.array(dtype=f64),
    face: wp.array(dtype=wp.int32),
    nodes_out: wp.array2d(dtype=wp.int32),
    w_out: wp.array2d(dtype=f64),
    weight_out: wp.array(dtype=f64),
    face_out: wp.array(dtype=wp.int32),
    seed: wp.array2d(dtype=vec3d),
):
    """Copy r of point points[k] is pair r m + k. Its seed is 1 in the
    component of the pair's force that r stands for: slot r // 3, component
    r % 3."""
    r, k = wp.tid()
    i = r * points.shape[0] + k
    p = points[k]
    for a in range(2):
        nodes_out[i, a] = pt_nodes[p, a]
        w_out[i, a] = pt_w[p, a]
    weight_out[i] = weight[p]
    face_out[i] = face[p]
    one = vec3d()
    one[r % 3] = f64(1.0)
    seed[i, r // 3] = one


@wp.kernel(enable_backward=False)
def _write_blocks(
    grad: wp.array2d(dtype=vec3d),  # (15 m, 5): d fp[k, s][c] / d dp[k, t] at pair (3 s + c) m + k
    m: int,
    vals: wp.array(dtype=mat33d),
):
    """K = -d(contact force)/dx, the 5 x 5 blocks of each of the m points."""
    k, s, t = wp.tid()
    block = mat33d()
    for c in range(3):
        g = grad[(3 * s + c) * m + k, t]
        block[c, 0] = -g[0]
        block[c, 1] = -g[1]
        block[c, 2] = -g[2]
    vals[(k * wp.static(SLOTS) + s) * wp.static(SLOTS) + t] = block


@wp.kernel(enable_backward=False)
def _write_row(
    grad: wp.array2d(dtype=vec3d),  # (P, 5): d fp[k, slot][component] / d dp[k, t]
    slot: int,
    component: int,
    vals: wp.array(dtype=mat33d),
):
    """K = -d(contact force)/dx, one row of every block."""
    k, t = wp.tid()
    i = (k * wp.static(SLOTS) + slot) * wp.static(SLOTS) + t
    block = vals[i]
    g = grad[k, t]
    block[component, 0] = -g[0]
    block[component, 1] = -g[1]
    block[component, 2] = -g[2]
    vals[i] = block


def _held(a: wp.array) -> wp.array:
    """`a` without its gradient, for a reverse pass that must not add to it."""
    return wp.array(ptr=a.ptr, shape=a.shape, dtype=a.dtype, device=a.device, requires_grad=False)


class EdgeSliding(Term):
    """One `edge-to-surface sliding` constraint of a model."""

    internal = False
    #: FEBio assembles the force of its sliding interfaces with
    #: FEResidualVector::Assemble (FESlidingElasticInterface, and
    #: FEEdgeToSurfaceSlidingContact), which also adds it to the reaction at a
    #: prescribed component (m_Fr[-I - 2] -= fe): a prescribed facet node
    #: reports the contact force on it.
    counts_in_reaction = True
    block_count = 0  # its blocks are in `contact_matrix`, not in the block buffer
    element_type = "contact"

    @classmethod
    def from_febio_form(cls, record, model, fields, device):
        """This interface in place of FEBio's `edge-to-surface sliding
        contact` (contact/edge_to_surface_sliding.py), the run choice
        edge_contact="closest" (analysis/choices.py): the same edge list,
        surface, penalty (FEBio's default 1 if absent, with its load curve)
        and name, a wire of no radius, and a reach of the longest edge of the
        surface's facets.

        What differs from FEBio's form, beside the points (Gauss points of the
        segments, not the nodes) and quad4 facets (two triangles):

        - The force turns continuously across an edge between two facets that
          make a valley seen from the wire, where FEBio's jumps from one
          facet normal to the other. At a ridge seen from the wire the
          closest point of a penetrating point jumps between the facets at
          the bisector, so the direction jumps there as FEBio's does.
        - Reach: a point further behind the surface than the longest facet
          edge finds no face and carries no force. FEBio's form with
          `search_radius` 0 has no such limit. A wire already deep in the
          wall when the interface comes on is not held.
        - An open rim: a point past the rim of the surface and within the
          rim width beside it is held by the plane of the last facet, with a
          force that tapers to nothing at that width (the rounded rim of the
          module docstring); FEBio's form leaves such a node free.
        - `search_tol`, `seg_up` and `search_radius` of the record have no
          counterpart (the closest point is found anew at every update) and
          are not read; `tolerance`, `minaug` and `maxaug` have no effect in
          FEBio's form either. Friction (`fric_coeff`, of this code only) is
          not built here and is refused (ValueError).
        """
        from ..model.model import Record
        from .edge_to_surface_sliding import DEFAULTS as FEBIO_DEFAULTS

        if float(record.get("fric_coeff", 0.0)) != 0.0:
            raise ValueError(f'{record.name}: fric_coeff with edge_contact="closest" is not built')
        surface = model.mesh.surfaces[record.attrs["surface"]]
        X = np.asarray(model.mesh.nodes)
        longest = 0.0
        for facet in surface.facets:
            ring = X[np.asarray(facet)]
            longest = max(longest, float(np.max(np.linalg.norm(ring - np.roll(ring, 1, axis=0), axis=1))))
        penalty = record.child("penalty")
        children = [
            Record(
                "penalty",
                dict(penalty.attrs) if penalty is not None else {},
                float(record.get("penalty", FEBIO_DEFAULTS["penalty"])),
            ),
            Record("radius", {}, 0.0),
            Record("search_radius", {}, longest),
            Record("points_per_segment", {}, 2),
            Record("edgelist", {}, str(record.get("edgelist"))),
        ]
        shim = Record(
            "constraint", {"name": record.name, "surface": record.attrs["surface"], "type": TYPE}, None, children
        )
        return cls(shim, model, fields, device)

    def __init__(self, record, model, fields, device):
        self.name = record.name or record.type
        self.device = device
        self.n = fields.count
        dev = dict(device=device)
        entry = fields.entries_of("displacement")
        X = np.zeros((self.n, 3))
        X[entry] = model.mesh.nodes
        segments = entry[model.mesh.edge(str(record.get("edgelist")))]
        count = int(record.get("points_per_segment", 2))
        points = segment_points(segments, X, 0, n_per_segment=count, rule="gauss")
        self.points = P = points.count
        self._pt_nodes = wp.array(points.pt_nodes, dtype=wp.int32, **dev)
        self._pt_w = wp.array(points.pt_w, dtype=f64, **dev)
        self._weight = wp.array(points.weight, dtype=f64, **dev)
        surface = model.mesh.surfaces[record.attrs["surface"]]
        triangles = []
        for facet, kind in zip(surface.facets, surface.facet_types):
            e = entry[np.asarray(facet)]
            triangles.append(e[[0, 1, 2]])
            if kind == "quad4":
                triangles.append(e[[0, 2, 3]])
        triangles = np.array(triangles, dtype=np.int32)
        self._triangles = wp.array(triangles, dtype=wp.int32, **dev)
        rim, width = open_rim(triangles, X)
        self._rim = wp.array(rim, dtype=wp.int32, **dev)
        #: The width of the rounded rim (the module docstring): the setting,
        #: or RIM_FRACTION of the mean length of the open edges in the
        #: reference.
        self.rim_width = float(record.get("rim_width", RIM_FRACTION * width))
        self._flip = -1.0 if int(record.get("flip_secondary", 0)) else 1.0
        # Parameters, with gradients.
        self.penalty = wp.array([float(record.get("penalty"))], dtype=f64, requires_grad=True, **dev)
        # A load curve on the penalty: the interface does nothing while its
        # value is zero (a wire that starts inside the wall of a vessel is
        # crimped first), and comes on with it.
        lc = record.child("penalty").attrs.get("lc")
        self.model = model
        self.load_controller = int(lc) if lc else None
        self.factor = 1.0
        self.radius = wp.array([float(record.get("radius", 0.0))], dtype=f64, requires_grad=True, **dev)
        self._reach = _search_radius(record) + float(record.get("radius", 0.0))
        # Positions: in double for the forces (with a gradient, for a tape
        # over `update` and `residual`), in single for the search.
        self.X = wp.array(X, dtype=vec3d, **dev)
        self.x = wp.zeros(self.n, dtype=vec3d, requires_grad=True, **dev)
        self._x32 = wp.array(X.astype(np.float32), dtype=wp.vec3, **dev)
        self._mesh = wp.Mesh(points=self._x32, indices=wp.array(triangles.reshape(-1), dtype=wp.int32, **dev))
        self._face = wp.full(P, -1, dtype=wp.int32, **dev)
        self._zero = wp.zeros((P, SLOTS), dtype=vec3d, **dev)
        self.data = self._new_data(P)
        #: The block pattern of the contact matrix (contact/pattern.py): the
        #: run choice contact_pattern, set by build_system.
        self.pattern = "pairs"
        #: How the tangent is evaluated, one of TANGENTS.
        self.tangent = "one-pass"
        self._seeds = []  # those of "fifteen-pass", made at its first use
        self._neighbours = None
        self._triangles_host = triangles
        self._X_host = X

    def _new_data(self, pairs: int) -> dict:
        opts = dict(device=self.device, requires_grad=True)
        return dict(
            fp=wp.zeros((pairs, SLOTS), dtype=vec3d, **opts),
            gap=wp.zeros(pairs, dtype=f64, **opts),
            energy=wp.zeros(pairs, dtype=f64, **opts),
        )

    def _launch(self, x, pairs: tuple, radius, penalty, dp: wp.array, data: dict) -> None:
        """`_pairs` into `data`, for `pairs`: (nodes, their weights, weight, face)."""
        data["fp"].zero_()
        data["energy"].zero_()
        wp.launch(
            _pairs,
            dim=dp.shape[0],
            inputs=[
                x,
                *pairs,
                self._triangles,
                self._rim,
                float(self.rim_width),
                self._flip,
                radius,
                penalty,
                float(self.factor),
                dp,
            ],
            outputs=[data["fp"], data["gap"], data["energy"]],
            device=self.device,
        )

    # -- Term ----------------------------------------------------------------

    def update(self, state: State) -> int:
        """Current positions, the facet each point projects onto, and the
        forces of the pairs."""
        dev = dict(device=self.device)
        if self.load_controller is not None:
            self.factor = float(self.model.load_controller(self.load_controller).value(state.time))
        wp.launch(_positions, dim=self.n, inputs=[self.X, state.u], outputs=[self.x], **dev)
        wp.launch(_to_single, dim=self.n, inputs=[self.x], outputs=[self._x32], **dev)
        self._mesh.refit()
        wp.launch(
            _find,
            dim=self.points,
            inputs=[self._mesh.id, self.x, self._pt_nodes, self._pt_w, float(self._reach)],
            outputs=[self._face],
            **dev,
        )
        pairs = (self._pt_nodes, self._pt_w, self._weight, self._face)
        self._launch(self.x, pairs, self.radius, self.penalty, self._zero, self.data)
        return OK

    def residual(self, state: State, history, out: wp.array) -> None:
        wp.launch(
            _scatter,
            dim=self.points,
            inputs=[self._pt_nodes, self._face, self._triangles, self.data["fp"]],
            outputs=[out],
            device=self.device,
        )

    def linearize(self, state: State, history, exact: bool = False):
        return None  # see contact_matrix

    def parameters(self) -> dict:
        return {"penalty": self.penalty, "radius": self.radius}

    @property
    def pairs(self) -> int:
        """Points of the edge that press on the surface at the last update."""
        if self.factor <= 0.0:
            return 0
        return int((self.data["gap"].numpy() < 0.0).sum())

    def contact_matrix(self, free: wp.array):
        """The tangent of the pairs that press, as a block matrix with the
        constrained rows and columns zeroed, or None without any. By
        reverse mode through the pair kernel (the module docstring), on the
        block pattern of `self.pattern` (contact/pattern.py)."""
        return self._matrix(free, self.pattern)

    def _reverse(self, pairs: tuple, dp: wp.array) -> tuple:
        """(the tape, the pair forces) of `_pairs` in `dp`, with the positions,
        the radius and the penalty held."""
        data = self._new_data(dp.shape[0])
        tape = wp.Tape()
        with tape:
            self._launch(_held(self.x), pairs, _held(self.radius), _held(self.penalty), dp, data)
        return tape, data["fp"]

    def _blocks_one_pass(self, points: np.ndarray, vals: wp.array) -> tuple:
        """The blocks of the points of the edge `points` into `vals`: one
        reverse pass on 15 copies of each, a copy with the seed of one
        component of the pair's force. Returns their nodes and facets."""
        dev = dict(device=self.device)
        m = len(points)
        copies = 3 * SLOTS
        M = copies * m
        nodes, w = wp.empty((M, 2), dtype=wp.int32, **dev), wp.empty((M, 2), dtype=f64, **dev)
        weight, face = wp.empty(M, dtype=f64, **dev), wp.empty(M, dtype=wp.int32, **dev)
        seed = wp.zeros((M, SLOTS), dtype=vec3d, **dev)
        taken = wp.array(points, dtype=wp.int32, **dev)
        wp.launch(
            _copy_pairs,
            dim=(copies, m),
            inputs=[taken, self._pt_nodes, self._pt_w, self._weight, self._face],
            outputs=[nodes, w, weight, face, seed],
            **dev,
        )
        dp = wp.zeros((M, SLOTS), dtype=vec3d, requires_grad=True, **dev)
        tape, fp = self._reverse((nodes, w, weight, face), dp)
        tape.backward(grads={fp: seed})
        wp.launch(_write_blocks, dim=(m, SLOTS, SLOTS), inputs=[dp.grad, m], outputs=[vals], **dev)
        return nodes[:m], face[:m]

    def _blocks_fifteen_passes(self, vals: wp.array) -> None:
        """The blocks of every point of the edge into `vals`: one reverse pass
        for each of the 15 components of a pair's force."""
        dev = dict(device=self.device)
        dim = (self.points, SLOTS)
        dp = wp.zeros(dim, dtype=vec3d, requires_grad=True, **dev)
        tape, fp = self._reverse((self._pt_nodes, self._pt_w, self._weight, self._face), dp)
        if not self._seeds:
            for slot in range(SLOTS):
                for component in range(3):
                    seed = np.zeros((*dim, 3))
                    seed[:, slot, component] = 1.0
                    self._seeds.append((slot, component, wp.array(seed, dtype=vec3d, **dev)))
        for slot, component, seed in self._seeds:
            tape.backward(grads={fp: seed})
            wp.launch(_write_row, dim=dim, inputs=[dp.grad, slot, component], outputs=[vals], **dev)
            tape.zero()

    def _triplets(self, points: np.ndarray) -> tuple:
        """((rows, cols, vals) of the 5 x 5 blocks of `points`, in their
        order, unconstrained; their nodes; their facets), by `self.tangent`.
        K = -d(contact force)/dx with the facet of each point held, so it is
        added to the stiffness."""
        dev = dict(device=self.device)
        m = len(points)
        size = m * SLOTS * SLOTS
        vals = wp.empty(size, dtype=mat33d, **dev)
        if self.tangent == "fifteen-pass":
            self._blocks_fifteen_passes(vals)
            nodes, face = self._pt_nodes, self._face
        else:
            nodes, face = self._blocks_one_pass(points, vals)
        rows, cols = wp.empty(size, dtype=wp.int32, **dev), wp.empty(size, dtype=wp.int32, **dev)
        inputs = [nodes, face, self._triangles]
        wp.launch(_pair_entries, dim=(m, SLOTS, SLOTS), inputs=inputs, outputs=[rows, cols], **dev)
        return (rows, cols, vals), nodes, face

    def _matrix(self, free: wp.array, pattern: str):
        """The tangent on the block pattern `pattern` (contact/pattern.py),
        with the rows and columns of constrained unknowns zeroed. None if no
        point presses, or no block is left. But for "fifteen-pass", which
        takes every point, only the points whose blocks are in the matrix are
        looked at: those with a facet, and under "neighbours" and "near" of
        these only the ones that are not far, or that press, by the gaps of
        the last update."""
        if self.tangent not in TANGENTS:
            raise ValueError(f"tangent must be one of {TANGENTS}, not {self.tangent!r}")
        gap = self.data["gap"].numpy()
        press = gap < 0.0
        if self.factor <= 0.0 or not press.any():
            return None
        dev = dict(device=self.device)
        found = self._face.numpy() >= 0
        press &= found
        far = np.zeros(self.points, dtype=bool)
        if pattern != "pairs":
            if self._neighbours is None:
                self._neighbours = contact_pattern.NeighbourPattern(
                    self._triangles_host, contact_pattern.mean_edge(self._triangles_host, self._X_host), self.device
                )
            far = found & (gap > self._neighbours.distance)
        inside = found & (press | ~far)
        points = np.arange(self.points) if self.tangent == "fifteen-pass" else np.flatnonzero(inside)
        if len(points) == 0:
            return None
        triplets, nodes, face = self._triplets(points)
        zeros = ()
        if pattern != "pairs":
            flags = [wp.array(v[points].astype(np.int32), dtype=wp.int32, **dev) for v in (press, far)]
            around = (face, nodes, wp.full(len(points), 2, dtype=wp.int32, **dev))
            if pattern == "near":
                triplets, blocks = self._neighbours.apply_near(*triplets, SLOTS * SLOTS, flags[1], *around)
                zeros = (blocks,)
            else:
                triplets = self._neighbours.apply(*triplets, SLOTS * SLOTS, *flags, *around)
            # The far points that were not looked at.
            contact_pattern.STATS["dropped_points_last"] += int(far.sum() - far[points].sum())
        K = warp.sparse.bsr_from_triplets(self.n, self.n, *triplets, prune_numerical_zeros=False)
        nnz = K.nnz_sync()
        if nnz == 0:
            return None
        wp.launch(
            _mask_rows_and_columns,
            dim=nnz,
            inputs=[K.uncompress_rows()[:nnz], K.columns[:nnz], free, K.values[:nnz]],
            **dev,
        )
        return contact_pattern.with_zero_blocks(K, zeros)

    def apply_own_tangent(self, x: wp.array, y: wp.array, alpha: float = 1.0) -> None:
        """y += alpha K x with the unconstrained tangent of the pairs that
        press (System.apply_tangent adds it to that of the block buffer).
        What the first right-hand side of a time step needs where a facet
        node of a pair is prescribed, as that of a surface the input moves
        into the edge: the prescribed increment times K goes to the
        right-hand side, as FEBio moves it there, and `contact_matrix`
        returns K with those columns zeroed. Without it the edge sees no
        load from the surface's move in the first iteration."""
        if self.pairs == 0:
            return
        K = self._matrix(wp.ones(self.n, dtype=vec3d, device=self.device), "pairs")
        if K is not None:
            warp.sparse.bsr_mv(K, x, y, alpha=alpha, beta=1.0)

    def results(self) -> dict:
        """Outputs at the last update, kept per state under the name of the
        constraint: the pairs that press, the contact energy, and the
        smallest gap (negative: the deepest penetration)."""
        gap = self.data["gap"].numpy()
        found = gap[gap < 1.0e299]
        return {
            "pairs": self.pairs,
            "energy": float(self.data["energy"].numpy().sum()),
            "gap": float(found.min()) if len(found) else float("inf"),
        }
