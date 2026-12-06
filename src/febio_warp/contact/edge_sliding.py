# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Sliding contact of an edge (a wire, a beam) with a surface, by penalty.

TEMPLATE (beam contact, December 2026). Structure for discussion, not
final. Design note: docs/design/beams.md, section 12.

FEBio counterpart
    `edge-to-surface sliding contact` (FEEdgeToSurfaceSlidingContact,
    FEBioMech/FEEdgeToSurfaceSlidingContact.cpp; read at the pinned commit
    e4df3f8), a surface constraint. Each node of the edge (line2 with nodal
    integration) is projected onto a facet of the surface; the gap is
    g = -nu . (x - q), nu the facet's normal at the projection q, positive
    for penetration; the force is max(0, penalty g) nu on the node, times
    the node's weight (the sum over its segments of half the current
    length), and the opposite on the facet's nodes by the shape functions.
    The facet is kept from one update to the next and searched again only
    when the node has left it by `search_tol` (and, with `seg_up` above 0,
    only in the first `seg_up` iterations of a time step); `search_radius`
    0 is no limit. The class has no `Augment`: `tolerance`, `minaug` and
    `maxaug` are read and do nothing. The beam's rotations do not enter.

    This module is FEBio-Warp's form of that interface ("form A" of
    handoff AD), under a type of its own, `edge-to-surface sliding`, with a
    wire radius and Gauss points. It also reads FEBio's type, on the choice
    edge_sliding="edge-sliding" (`--preset febio_warp`; analysis/choices.py):
    then the points are FEBio's (the nodes of the edge, half the length of
    each segment as weight), the radius is 0 and the side is FEBio's. What
    still differs from FEBio (docs/design/deviations.md, row 14k):

        the search    the closest facet at every update, within a reach
                      (`search_radius`, or with 0 the diagonal of the box
                      of the edge and the surface in the reference
                      configuration, which no distance of the pair
                      exceeds); FEBio keeps a facet until the node leaves
                      it by search_tol. search_tol and seg_up: no effect
        the facets    a quad4 facet as two flat triangles, and the closest
                      point of a triangle (its face, an edge or a corner);
                      FEBio projects onto the bilinear facet
        the weights   half the reference length of each segment; FEBio's
                      is the current length
        the tangent   the derivative of the force for the pairs held; on
                      tri3 that is FEBio's normal stiffness with the
                      geometric terms of the facet

    FEBio's own form, under FEBio's type and the default edge_sliding=
    "febio", is not built yet (handoff AE): an input with the type is
    refused there, with a note that names the preset that runs it.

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

    Compression only: a point with a positive gap carries nothing (FEBio's
    `tension` 0). No friction: the force is along n, and the point slides
    freely over the surface. The closest point is taken on triangles (a
    quad4 facet as two), so on a face n is the facet normal, and at an edge
    or a corner of the mesh it turns smoothly from one facet to the next.

    The force is the exact gradient of E in the positions of the five
    nodes of a pair (the closest point minimizes the distance, so its own
    motion does not enter the first derivative). The tangent is the second
    derivative, by reverse mode through the pair kernel: fifteen passes,
    one for each component of a pair's force. It is symmetric.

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
from ..coverage import IMPLEMENTED, NO_EFFECT, NOT_SUPPORTED
from ..materials.status import OK
from ..model.activity import records_and_steps
from .in_run import FEBIO_WARP_ONLY, _mask_rows_and_columns, _positions
from .points import segment_points

f64 = wp.float64
vec3d = wp.vec3d
mat33d = wp.mat33d

#: The constraint type of an input. FEBio-Warp only.
TYPE = "edge-to-surface sliding"
_SETTINGS = ("penalty", "radius", "search_radius", "points_per_segment", "flip_secondary", "edgelist")
#: FEBio's type (FEEdgeToSurfaceSlidingContact), which this term reads on the
#: choice edge_sliding=FORM (the module docstring).
FEBIO_TYPE = "edge-to-surface sliding contact"
TYPES = (TYPE, FEBIO_TYPE)
#: The value of the choice `edge_sliding` (analysis/choices.py) with which
#: FEBio's type runs in this form.
FORM = "edge-sliding"
#: The settings of FEBio's type, with FEBio's defaults
#: (FEEdgeToSurfaceSlidingContact's constructor).
FEBIO_SETTINGS = {
    "tolerance": 0.1,
    "penalty": 1.0,
    "minaug": 0,
    "maxaug": 0,
    "search_tol": 0.01,
    "seg_up": 0,
    "search_radius": 0.0,
    "edgelist": None,
}
#: The settings of FEBio's type that do nothing in this form, and why. FEBio
#: reads all of them; the class has no `Augment`, so the first three do
#: nothing there either (FEBio at e4df3f8).
NO_EFFECT_SETTINGS = {
    "tolerance": "the tolerance of an augmentation; FEBio's class has no Augment, so it does nothing in FEBio either",
    "minaug": "the least augmentations; FEBio's class has no Augment, so it does nothing in FEBio either",
    "maxaug": "the most augmentations; FEBio's class has no Augment, so it does nothing in FEBio either",
    "search_tol": (
        "FEBio keeps a node's facet until the node leaves it by this tolerance; this form takes the closest "
        "facet at every update, which the tolerance does not enter"
    ),
    "seg_up": (
        "FEBio allows a change of facet only in the first seg_up iterations of a time step (0: always); this "
        "form takes the closest facet at every update, as FEBio does with 0"
    ),
}
_FACETS = ("quad4", "tri3")
#: Nodes of a pair: the two of the edge element, the three of the triangle.
SLOTS = 5


def inspect_constraint(record, model, edge_sliding: str = "febio"):
    """Coverage of one constraint record: (status, note), or None if it is
    not this interface.

    Args:
        record: A record of a Constraints section.
        model: The Model.
        edge_sliding: The run's value of the choice `edge_sliding`. FEBio's
            type is read only with FORM; with any other it is refused.
    """
    if record.type == FEBIO_TYPE:
        return _inspect_febio(record, model, edge_sliding)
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


def _inspect_febio(record, model, edge_sliding: str):
    """Coverage of a record of FEBio's type."""
    if edge_sliding != FORM:
        return NOT_SUPPORTED, (
            "FEBio's form of this interface (FEEdgeToSurfaceSlidingContact: the nodes of the edge, each keeping "
            "its facet until it leaves it by search_tol) is not built yet. FEBio-Warp's penalty form of it runs "
            f'it, which is not FEBio\'s model: --preset febio_warp, or build_system(model, edge_sliding="{FORM}")'
        )
    unknown = [c.tag for c in record.children if c.tag not in FEBIO_SETTINGS]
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
    value = FEBIO_SETTINGS["penalty"] if penalty is None else penalty.value
    if not isinstance(value, (int, float)) or not value > 0:
        return NOT_SUPPORTED, "penalty must be positive"
    if float(record.get("search_radius", 0.0)) < 0.0:
        return NOT_SUPPORTED, "search_radius must not be negative"
    given = float(record.get("search_radius", 0.0))
    reach = (
        f"search_radius {given:g}"
        if given > 0.0
        else f"search_radius 0 (no limit in FEBio): the reach is {search_reach(record, model):.6g}, the diagonal "
        "of the box of the edge and the surface in the reference configuration"
    )
    return IMPLEMENTED, (
        f"edge_sliding=\"{FORM}\": run in FEBio-Warp's penalty form (`{TYPE}`), not FEBio's model. FEBio's "
        "points (the nodes of the edge, half the length of each segment as weight, of the reference "
        "configuration here), penalty, side (the facet normal) and no wire radius; the closest facet at every "
        f"update, with a quad4 facet as two flat triangles. {reach}. For FEBio's form: not built yet"
    )


def febio_rows(model, edge_sliding: str) -> list:
    """Coverage rows for the settings of FEBio's type that do nothing in this
    form (NO_EFFECT_SETTINGS), for each record of the type in the model and
    in its steps, when the run reads it (edge_sliding=FORM)."""
    if edge_sliding != FORM:
        return []
    rows = []
    for record, steps in records_and_steps(model, "constraint"):
        if record.type != FEBIO_TYPE:
            continue
        where = record.name or record.attrs.get("surface", "")
        if steps is not None:
            where = f"{where}, declared in a step"
        for tag, why in NO_EFFECT_SETTINGS.items():
            if record.child(tag) is not None:
                rows.append(("constraint", f"{FEBIO_TYPE}.{tag}", NO_EFFECT, where, why))
    return rows


def search_reach(record, model) -> float:
    """How far a point of the edge looks for a facet.

    FEBio's `search_radius` where the record gives one above 0. FEBio's 0 is
    no limit; the device search needs a distance, and the one taken is the
    diagonal of the box that holds the nodes of the edge and of the surface
    in the reference configuration: no point of the edge is farther than
    that from the surface there, and a point that is farther in a deformed
    state is far outside it. The search prunes by the closest facet found
    so far (Warp's mesh_query_point), so a long reach costs little.

    For this code's own type: `search_radius` (twice the radius of the wire
    if not given) plus the radius.
    """
    if record.type == TYPE:
        return _search_radius(record) + float(record.get("radius", 0.0))
    given = float(record.get("search_radius", 0.0))
    if given > 0.0:
        return given
    surface = model.mesh.surfaces[record.attrs["surface"]]
    nodes = np.unique(np.concatenate([np.ravel(model.mesh.edge(str(record.get("edgelist"))))] + list(surface.facets)))
    x = np.asarray(model.mesh.nodes)[nodes]
    return float(np.linalg.norm(x.max(axis=0) - x.min(axis=0)))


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


@wp.kernel
def _pairs(
    x: wp.array(dtype=vec3d),
    pt_nodes: wp.array2d(dtype=wp.int32),
    pt_w: wp.array2d(dtype=f64),
    weight: wp.array(dtype=f64),
    face: wp.array(dtype=wp.int32),
    triangles: wp.array2d(dtype=wp.int32),
    flip: f64,
    radius: wp.array(dtype=f64),
    penalty: wp.array(dtype=f64),
    factor: f64,  # the value of the penalty's load curve, 1 without one
    dp: wp.array2d(dtype=vec3d),  # (P, 5) an increment of the pair's own, zero but on the tape of the tangent
    fp: wp.array2d(dtype=vec3d),  # (P, 5) the contact force at the pair's nodes; zero on entry
    gap: wp.array(dtype=f64),
    energy: wp.array(dtype=f64),
):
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
    m = flip * wp.normalize(wp.cross(b - a, c - a))
    side = wp.where(wp.dot(d, m) < f64(0.0), f64(-1.0), f64(1.0))
    g = side * distance - radius[0]
    gap[k] = g
    eps = penalty[0] * factor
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
    facet gets entry 0 for all, with blocks of zero."""
    k, s, t = wp.tid()
    f = face[k]
    row = 0
    col = 0
    if f >= 0:
        row = pt_nodes[k, s] if s < 2 else triangles[f, s - 2]
        col = pt_nodes[k, t] if t < 2 else triangles[f, t - 2]
    i = (k * wp.static(SLOTS) + s) * wp.static(SLOTS) + t
    rows[i] = row
    cols[i] = col


@wp.kernel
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


class EdgeSliding(Term):
    """One `edge-to-surface sliding` constraint of a model, or one of FEBio's
    `edge-to-surface sliding contact` read in this form (the module
    docstring)."""

    internal = False
    #: FEBio assembles the force of FEEdgeToSurfaceSlidingContact with
    #: FEResidualVector::Assemble, which also adds it to the reaction at a
    #: prescribed component (m_Fr[-I - 2] -= fe): a facet node of the surface
    #: that is prescribed reports the contact force on it. Measured on
    #: es_e3_beam_on_tri3_plate, whose held rim has facet nodes under the beam.
    counts_in_reaction = True
    block_count = 0  # its blocks are in `contact_matrix`, not in the block buffer
    element_type = "contact"

    def __init__(self, record, model, fields, device):
        self.name = record.name or record.type
        self.device = device
        self.n = fields.count
        dev = dict(device=device)
        entry = fields.entries_of("displacement")
        X = np.zeros((self.n, 3))
        X[entry] = model.mesh.nodes
        segments = entry[model.mesh.edge(str(record.get("edgelist")))]
        febio = record.type == FEBIO_TYPE
        if febio:
            # FEBio's points: the nodes of the edge (FE_LINE2NI), each end of
            # a segment with half its length as weight. A node shared by two
            # segments has a point for each, at one place, so the two find
            # the same facet: one node with the sum of the two halves.
            points = segment_points(segments, X, 0, rule="nodal")
        else:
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
        # FEBio's side is that of the facet normal, x_r ^ x_s
        # (FESurface::SurfaceNormal), which is the normal of the triangles
        # here with flip_secondary 0.
        self._flip = -1.0 if (not febio and int(record.get("flip_secondary", 0))) else 1.0
        # Parameters, with gradients.
        penalty = float(record.get("penalty", FEBIO_SETTINGS["penalty"] if febio else None))
        self.penalty = wp.array([penalty], dtype=f64, requires_grad=True, **dev)
        # A load curve on the penalty: the interface does nothing while its
        # value is zero (a wire that starts inside the wall of a vessel is
        # crimped first), and comes on with it.
        lc = record.child("penalty").attrs.get("lc") if record.child("penalty") is not None else None
        self.model = model
        self.load_controller = int(lc) if lc else None
        self.factor = 1.0
        # FEBio's type has no wire radius: the gap is to the facet.
        rho = 0.0 if febio else float(record.get("radius", 0.0))
        self.radius = wp.array([rho], dtype=f64, requires_grad=True, **dev)
        self._reach = search_reach(record, model)
        # Positions: in double for the forces (with a gradient, for a tape
        # over `update` and `residual`), in single for the search.
        self.X = wp.array(X, dtype=vec3d, **dev)
        self.x = wp.zeros(self.n, dtype=vec3d, requires_grad=True, **dev)
        self._x32 = wp.array(X.astype(np.float32), dtype=wp.vec3, **dev)
        self._mesh = wp.Mesh(points=self._x32, indices=wp.array(triangles.reshape(-1), dtype=wp.int32, **dev))
        self._face = wp.full(P, -1, dtype=wp.int32, **dev)
        self._zero = wp.zeros((P, SLOTS), dtype=vec3d, **dev)
        self.data = self._new_data()
        self._rows = wp.zeros(P * SLOTS * SLOTS, dtype=wp.int32, **dev)
        self._cols = wp.zeros(P * SLOTS * SLOTS, dtype=wp.int32, **dev)
        self._vals = wp.zeros(P * SLOTS * SLOTS, dtype=mat33d, **dev)
        self._seeds = []
        for slot in range(SLOTS):
            for component in range(3):
                seed = np.zeros((P, SLOTS, 3))
                seed[:, slot, component] = 1.0
                self._seeds.append((slot, component, wp.array(seed, dtype=vec3d, **dev)))

    def _new_data(self) -> dict:
        opts = dict(device=self.device, requires_grad=True)
        return dict(
            fp=wp.zeros((self.points, SLOTS), dtype=vec3d, **opts),
            gap=wp.zeros(self.points, dtype=f64, **opts),
            energy=wp.zeros(self.points, dtype=f64, **opts),
        )

    def _launch(self, dp: wp.array, data: dict) -> None:
        data["fp"].zero_()
        data["energy"].zero_()
        wp.launch(
            _pairs,
            dim=self.points,
            inputs=[
                self.x,
                self._pt_nodes,
                self._pt_w,
                self._weight,
                self._face,
                self._triangles,
                self._flip,
                self.radius,
                self.penalty,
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
        self._launch(self._zero, self.data)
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
        reverse mode through the pair kernel (the module docstring)."""
        if self.pairs == 0:
            return None
        dev = dict(device=self.device)
        P = self.points
        dp = wp.zeros((P, SLOTS), dtype=vec3d, requires_grad=True, **dev)
        data = self._new_data()
        tape = wp.Tape()
        with tape:
            self._launch(dp, data)
        for slot, component, seed in self._seeds:
            tape.backward(grads={data["fp"]: seed})
            wp.launch(_write_row, dim=(P, SLOTS), inputs=[dp.grad, slot, component], outputs=[self._vals], **dev)
            tape.zero()
        wp.launch(
            _pair_entries,
            dim=(P, SLOTS, SLOTS),
            inputs=[self._pt_nodes, self._face, self._triangles],
            outputs=[self._rows, self._cols],
            **dev,
        )
        K = warp.sparse.bsr_from_triplets(
            self.n, self.n, self._rows, self._cols, self._vals, prune_numerical_zeros=False
        )
        nnz = K.nnz_sync()
        if nnz == 0:
            return None
        wp.launch(
            _mask_rows_and_columns,
            dim=nnz,
            inputs=[K.uncompress_rows()[:nnz], K.columns[:nnz], free, K.values[:nnz]],
            **dev,
        )
        return K

    def apply_own_tangent(self, x: wp.array, y: wp.array, alpha: float = 1.0) -> None:
        """y += alpha K x with the unconstrained tangent of the pairs that
        press (System.apply_tangent adds it to that of the block buffer).
        What the first right-hand side of a time step needs where a node of
        a pair is prescribed, as those of a tube that the input moves out
        while the edge follows it (the release of the TPVR inputs): FEBio
        moves K times the prescribed increment to the right-hand side, and
        `contact_matrix` returns K with those columns zeroed. Without it the
        edge sees no load in the first iteration, and the line search of a
        zero step divides by zero (es_e8_ring_released_in_tube)."""
        if self.pairs == 0:
            return
        K = self.contact_matrix(wp.ones(self.n, dtype=vec3d, device=self.device))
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
