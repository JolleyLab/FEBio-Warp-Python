# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FEBio's `edge-to-surface sliding contact`: the nodes of an edge pressed
onto a surface of facets by a penalty on the normal gap.

Design note: docs/design/contact.md, "Edge-to-surface sliding contact
(FEBio's form)".

FEBio counterpart
    FEEdgeToSurfaceSlidingContact (FEBioMech/FEEdgeToSurfaceSlidingContact.cpp
    at `e4df3f8`), a nonlinear constraint of the Constraints section. The
    FEBio-Warp interface `edge-to-surface sliding` (contact/edge_sliding.py)
    is another form of this contact and is not this one.

Points, gap and force
    Each node of the edge (line2 with nodal integration, FE_LINE2NI) is
    projected on the surface (contact/closest_point.py). With the facet it
    keeps, its coordinates (r, s) there, q the point at (r, s), n the unit
    normal of the facet at (r, s) now and g = -n . (x - q) (positive behind
    the facet):

        t  = max(0, penalty g)
        W  = the sum over the node's segments of half their current length
        on the edge node          + W t n
        on node l of the facet    - W t H_l(r, s) n

    in FEBio's residual (external minus internal). No radius, no offset, no
    augmentation (`tolerance`, `minaug`, `maxaug` are read by FEBio and not
    used).

The facet of a node (FEEdgeToSurfaceSlidingContact::ProjectSurface)
    In an update that may change facets: a node with a facet is projected
    on it, a quad4 from the kept (r, s); if the projection is outside the facet by more than
    `search_tol`, the surface is searched (the form of the search for a node
    of the model, within `search_radius` if it is above zero). A node
    without one is searched for. A node the search finds nothing for is
    free: gap 0, no force, nothing in the matrix. Facets may change in
    every update with `seg_up` 0 (FEBio's default); with `seg_up` N above
    0, only while the Newton iteration of the time step (FEBio's m_niter,
    from 0; State.newton_iteration) is at most N, and in the first update
    of the run. In the other updates a node is projected on the facet it
    has, inside it or not, and a node without one stays free.

Stiffness
    FEBio's ContactNodalStiffness, in closed form, times W, on the three
    translations of the node and of the facet's nodes (the module of the
    note writes it out). W is held: its change with the positions is not in
    the matrix, as in FEBio. Symmetric. Every node with a facet is in the
    pattern, as in FEBio's profile, with zero blocks while its gap is
    negative.

History
    Per node the kept facet (-1 while free), (r, s), normal and gap, and the
    same at the last converged state. A time step that is tried again starts
    from (r, s), normal and gap of the last converged state and keeps the
    facet of the failed attempt's last update, as FEBio does (its dump does
    not hold the facet; docs/design/contact.md, decision E2). Restart record
    {"facet": (P,) int32, "where": (P, 2), "normal": (P, 3), "gap": (P,)
    float64}, per node in the order of `edge_nodes`.

Gradients
    Through the adjoint (sensitivity/adjoint.py), at a State a run kept,
    with the pairing held as the run found it: the facet of each edge node
    and its (r, s) are read from the State's record (`HISTORY_HELD`;
    `adjoint_ready` stays False, since the term alone cannot be linearized
    at an earlier state). The tangent the adjoint solves with is the exact
    one (`linearize(..., exact=True)`): FEBio's stiffness, which holds the
    weights W, plus the change of W with the segment lengths
    (`_weight_stiffness`, W_i = sum of |x_b - x_a| / 2 over the segments at
    node i). The pairing is a selection and is not differentiated; a
    parameter that moves an edge node off its facet or across gap 0 is
    beyond the derivative. `penalty` is a parameter. FEBio has no
    gradients (row A7 of docs/design/beyond_febio.md; docs/design/contact.md,
    "Gradients (stage E-G)"). A parameter of a prescribed condition acts
    through lambda . dR/du at the prescribed components, which the term
    puts on the tape itself (`_record_displacement_gradient`).

    The closest point on a quad4 stops at FEBio's tolerance (a squared
    increment below 1e-10 in (r, s), not applied), so a solve again from a
    State with a parameter changed by a little keeps the State's (r, s)
    (`equilibrate`): differences of the equilibrium at one State are off
    the derivative by about 1e-3 there (case E2). Differences of the whole
    run agree (2e-5), and on a tri3, where the projection is exact, those
    of the equilibrium do (2e-6, case E1). Forward sensitivities
    (sensitivity/forward.py) are refused.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp
import warp.sparse

from ..assembly.system import State, Term
from ..coverage import IMPLEMENTED, NOT_SUPPORTED
from ..materials.status import OK
from . import edge_friction
from . import pattern as contact_pattern
from .closest_point import (
    facet_corners,
    facet_table,
    inside,
    position,
    project_on,
    search,
    shape,
    shape_derivatives,
    surface_tables,
    tangents,
)
from .in_run import _mask_rows_and_columns

f64 = wp.float64
vec3d = wp.vec3d
mat33d = wp.mat33d

#: The constraint type of an input (FEBio's name).
TYPE = "edge-to-surface sliding contact"
#: FEBio's parameters and their defaults (the class constructor).
DEFAULTS = {
    "tolerance": 0.1,
    "penalty": 1.0,
    "minaug": 0,
    "maxaug": 0,
    "search_tol": 0.01,
    "seg_up": 0,
    "search_radius": 0.0,
}
#: Read by FEBio and never used: the class has no Augment.
NO_EFFECT = ("tolerance", "minaug", "maxaug")
#: FEBio-Warp only (contact/edge_friction.py): FEBio's class has no such
#: parameter and stops on it. 0, the default, is FEBio's interface.
OURS = {"fric_coeff": 0.0}
_FACETS = ("tri3", "quad4")
#: Nodes of a pair: the edge node and the four of a facet (the fourth
#: unused on a tri3).
SLOTS = 5


def inspect_constraint(record, model):
    """Coverage of one constraint record: (status, note), or None if it is
    not this interface."""
    if record.type != TYPE:
        return None
    unknown = [c.tag for c in record.children if c.tag not in (*DEFAULTS, *OURS, "edgelist")]
    if unknown:
        return NOT_SUPPORTED, f"setting(s) not read: {', '.join(unknown)}"
    surface = model.mesh.surfaces.get(record.attrs.get("surface", ""))
    if surface is None:
        return NOT_SUPPORTED, f"surface {record.attrs.get('surface')!r} not resolved"
    if any(t not in _FACETS for t in surface.facet_types):
        return NOT_SUPPORTED, "the surface has facets other than tri3 and quad4"
    try:
        segments = model.mesh.edge(str(record.get("edgelist")))
    except (KeyError, ValueError) as err:
        return NOT_SUPPORTED, f"edgelist (FEBio creates it as line2): {err}"
    if len(segments) == 0:
        return NOT_SUPPORTED, f"edge {record.get('edgelist')!r} has no segments"
    # Nodes on a rigid body with unknowns: not compared with FEBio.
    from ..constraints.rigid_parts import body_nodes, moving_rigid_nodes, rigid_unknowns

    unknowns = rigid_unknowns(model)
    if unknowns:
        nodes = np.unique(np.concatenate([np.ravel(segments), *[np.ravel(f) for f in surface.facets]]))
        for body, of_body in body_nodes(model, list(unknowns)).items():
            if np.isin(nodes, of_body).any():
                return NOT_SUPPORTED, (
                    f"edge or surface nodes on rigid body {body!r}, which has unknowns: not yet compared with FEBio"
                )
    given = [name for name in NO_EFFECT if record.child(name) is not None]
    note = "FEBio's penalty form: nodes of the edge on the facets they project onto"
    moved = moving_rigid_nodes(model)
    if moved:
        nodes = np.unique(np.concatenate([np.ravel(segments), *[np.ravel(f) for f in surface.facets]]))
        if any(np.isin(nodes, of_body).any() for of_body in moved.values()):
            # FEBio adds no reaction at a rigid node (FEResidualVector::Assemble,
            # the m_rid test); here its prescribed components take the force.
            note += "; nodes on a rigid body the input moves: their nodal reaction is not FEBio's (not yet compared)"
    if given:
        note += f"; {', '.join(given)}: no effect, as in FEBio (the class has no augmentation)"
    if float(record.get("fric_coeff", 0.0)) != 0.0:
        if float(record.get("fric_coeff")) < 0.0:
            return NOT_SUPPORTED, "fric_coeff below 0"
        note += (
            "; fric_coeff: FEBio-Warp only (FEBio's class has no such parameter: FEBio 4.13.0 stops on it as an unrecognized tag): regularized "
            "Coulomb on a committed anchor, contact/edge_friction.py; not verified against FEBio"
        )
    return IMPLEMENTED, note


# ---------------------------------------------------------------------------
# kernels


@wp.kernel
def _weights(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    edge: wp.array(dtype=wp.int32),  # (P,) entry of each edge node
    segments: wp.array(dtype=wp.vec2i),  # (S,) edge nodes of each segment
    weight: wp.array(dtype=f64),  # (P,) zero on entry
):
    """W: per edge node the sum over its segments of J w, J = L / 2 the
    Jacobian of a line2 at the current positions, w = 1 (FE_LINE2NI;
    FEEdgeToSurfaceSlidingContactEdge::Update)."""
    k = wp.tid()
    a = segments[k][0]
    b = segments[k][1]
    J = wp.length(position(X, u, edge[b]) - position(X, u, edge[a])) * f64(0.5)
    wp.atomic_add(weight, a, J)
    wp.atomic_add(weight, b, J)


@wp.kernel
def _project(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    edge: wp.array(dtype=wp.int32),
    nodes: wp.array(dtype=wp.int32),
    facets: wp.array(dtype=wp.vec4i),
    star_start: wp.array(dtype=wp.int32),
    star_facet: wp.array(dtype=wp.int32),
    interior_edge: wp.array(dtype=wp.vec4i),
    on_boundary: wp.array(dtype=wp.int32),
    tol: f64,
    radius: f64,
    update_segments: int,  # 1: a facet may change (FEBio's bupseg)
    facet: wp.array(dtype=wp.int32),  # (P,) in: the kept facet; out: the facet now
    where: wp.array(dtype=wp.vec2d),  # (P,) in and out: (r, s)
    normal: wp.array(dtype=vec3d),
    gap: wp.array(dtype=f64),
):
    """FEEdgeToSurfaceSlidingContact::ProjectSurface(bupseg). With
    `update_segments` 1 a node outside its facet, or without one, is
    searched for; with 0 a node keeps its facet, inside it or not, and a
    node without one stays free. Selection: never differentiated."""
    i = wp.tid()
    x = position(X, u, edge[i])
    f = facet[i]
    q = x
    r = f64(0.0)
    s = f64(0.0)
    if f >= 0:
        c = facets[f]
        q, r, s = project_on(X, u, nodes, c, x, where[i][0], where[i][1])
        if update_segments == 1 and not inside(c, r, s, tol):
            f, q, r, s = search(
                X, u, x, edge[i], radius, nodes, facets, star_start, star_facet, interior_edge, on_boundary, tol, 1
            )
    elif update_segments == 1:
        f, q, r, s = search(
            X, u, x, edge[i], radius, nodes, facets, star_start, star_facet, interior_edge, on_boundary, tol, 1
        )
    facet[i] = f
    if f < 0:
        # FEBio sets (r, s) to (0, 0) before each search (ProjectSurface), so
        # a free node keeps none.
        where[i] = wp.vec2d(f64(0.0), f64(0.0))
        gap[i] = f64(0.0)
        normal[i] = vec3d(f64(0.0), f64(0.0), f64(0.0))
        return
    where[i] = wp.vec2d(r, s)
    c = facets[f]
    y0, y1, y2, y3 = facet_corners(X, u, nodes, c)
    yr, ys = tangents(c, y0, y1, y2, y3, r, s)
    n = wp.normalize(wp.cross(yr, ys))
    normal[i] = n
    gap[i] = -wp.dot(n, x - q)


def _active_tape():
    """The tape that is recording, or None (as sensitivity/adjoint.py asks:
    Warp has no public way to ask). If a later Warp moves it, this gives
    None and the term's reverse step is not recorded: the gradient tests of
    a prescribed-condition parameter then fail."""
    try:
        return wp._src.context.runtime.tape
    except AttributeError:
        return None


@wp.kernel
def _forces(
    active: wp.array(dtype=wp.int32),
    edge: wp.array(dtype=wp.int32),
    nodes: wp.array(dtype=wp.int32),
    facets: wp.array(dtype=wp.vec4i),
    facet: wp.array(dtype=wp.int32),
    where: wp.array(dtype=wp.vec2d),
    normal: wp.array(dtype=vec3d),
    gap: wp.array(dtype=f64),
    weight: wp.array(dtype=f64),
    penalty: wp.array(dtype=f64),
    factor: wp.array(dtype=f64),
    residual: wp.array(dtype=vec3d),
    traction: wp.array(dtype=f64),
):
    """residual += W t n on the edge node and -W t H_l n on the facet's
    nodes, t = <penalty g> (LoadVector, ContactNodalForce; m_Lm is 0)."""
    i = active[wp.tid()]
    c = facets[facet[i]]
    t = wp.max(f64(0.0), penalty[0] * factor[0] * gap[i])
    traction[i] = t
    F = (weight[i] * t) * normal[i]
    wp.atomic_add(residual, edge[i], F)
    H = shape(c, where[i][0], where[i][1])
    for k in range(4):
        if c[k] >= 0:
            wp.atomic_sub(residual, nodes[c[k]], H[k] * F)


@wp.func
def _slot(slot: int, n: vec3d, t1: vec3d, t2: vec3d, H: wp.vec4d, Hr: wp.vec4d, Hs: wp.vec4d):
    """The parts of FEBio's vectors N, T1, T2, N1, N2 on one slot: the edge
    node (slot 0), or node slot - 1 of the facet."""
    zero = vec3d(f64(0.0), f64(0.0), f64(0.0))
    if slot == 0:
        return n, t1, t2, zero, zero
    k = slot - 1
    return -H[k] * n, -H[k] * t1, -H[k] * t2, -Hr[k] * n, -Hs[k] * n


@wp.kernel
def _stiffness(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    active: wp.array(dtype=wp.int32),
    edge: wp.array(dtype=wp.int32),
    nodes: wp.array(dtype=wp.int32),
    facets: wp.array(dtype=wp.vec4i),
    facet: wp.array(dtype=wp.int32),
    where: wp.array(dtype=wp.vec2d),
    normal: wp.array(dtype=vec3d),
    gap: wp.array(dtype=f64),
    weight: wp.array(dtype=f64),
    penalty: wp.array(dtype=f64),
    factor: wp.array(dtype=f64),
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    vals: wp.array(dtype=mat33d),
):
    """Block (a, b) of W times FEBio's ContactNodalStiffness for one node
    with a facet. With N = (n; -H_l n), T_a = (tau_a; -H_l tau_a),
    N_a = (0; -H_l,a n), M_ab = tau_a . tau_b, K_ab = n . y,ab (only K_12 on
    a quad4, nothing on a tri3), A = M + g K:

        D_1 = [A_22 (T_1 + g N_1) - A_12 (T_2 + g N_2)] / det A
        D_2 = [A_11 (T_2 + g N_2) - A_12 (T_1 + g N_1)] / det A
        Nb_1 = N_1 - K_12 D_2,  Nb_2 = N_2 - K_12 D_1
        k = t [g (M^-1)_ab Nb_a Nb_b - D_a N_a - N_a D_a + K_12 (D_1 D_2 + D_2 D_1)]
            + penalty step(penalty g) N N

    A slot without a node (the fourth of a tri3) gets a zero block on the
    edge node."""
    p, a, b = wp.tid()
    i = active[p]
    c = facets[facet[i]]
    out = (p * wp.static(SLOTS) + a) * wp.static(SLOTS) + b
    row = edge[i]
    col = edge[i]
    if a > 0:
        if c[a - 1] >= 0:
            row = nodes[c[a - 1]]
    if b > 0:
        if c[b - 1] >= 0:
            col = nodes[c[b - 1]]
    rows[out] = row
    cols[out] = col
    zero = f64(0.0)
    unused = (a == 4 or b == 4) and c[3] < 0
    eps = penalty[0] * factor[0]
    g = gap[i]
    if unused or eps * g < zero:
        vals[out] = mat33d()
        return
    r = where[i][0]
    s = where[i][1]
    n = normal[i]
    H = shape(c, r, s)
    Hr, Hs = shape_derivatives(c, r, s)
    y0, y1, y2, y3 = facet_corners(X, u, nodes, c)
    t1, t2 = tangents(c, y0, y1, y2, y3, r, s)
    M00 = wp.dot(t1, t1)
    M01 = wp.dot(t1, t2)
    M11 = wp.dot(t2, t2)
    detM = M00 * M11 - M01 * M01
    Mi00 = M11 / detM
    Mi01 = -M01 / detM
    Mi11 = M00 / detM
    # Curvature: n . y,rs on a quad4 (y,rr and y,ss are zero there), zero
    # on a tri3 (FESurfaceElement::shape_deriv2).
    K01 = zero
    if c[3] >= 0:
        K01 = wp.dot(n, f64(0.25) * (y0 - y1 + y2 - y3))
    A00 = M00
    A01 = M01 + g * K01
    A11 = M11
    detA = A00 * A11 - A01 * A01
    Na, T1a, T2a, N1a, N2a = _slot(a, n, t1, t2, H, Hr, Hs)
    Nb, T1b, T2b, N1b, N2b = _slot(b, n, t1, t2, H, Hr, Hs)
    D1a = (A11 * (T1a + g * N1a) - A01 * (T2a + g * N2a)) / detA
    D2a = (A00 * (T2a + g * N2a) - A01 * (T1a + g * N1a)) / detA
    D1b = (A11 * (T1b + g * N1b) - A01 * (T2b + g * N2b)) / detA
    D2b = (A00 * (T2b + g * N2b) - A01 * (T1b + g * N1b)) / detA
    Nb1a = N1a - K01 * D2a
    Nb2a = N2a - K01 * D1a
    Nb1b = N1b - K01 * D2b
    Nb2b = N2b - K01 * D1b
    tn = wp.max(zero, eps * g)
    geo = g * (
        Mi00 * wp.outer(Nb1a, Nb1b) + Mi01 * (wp.outer(Nb1a, Nb2b) + wp.outer(Nb2a, Nb1b)) + Mi11 * wp.outer(Nb2a, Nb2b)
    )
    geo = geo - (wp.outer(D1a, N1b) + wp.outer(D2a, N2b) + wp.outer(N1a, D1b) + wp.outer(N2a, D2b))
    geo = geo + K01 * (wp.outer(D1a, D2b) + wp.outer(D2a, D1b))
    # HEAVYSIDE(Lm + eps g) with Lm = 0: 1 at g >= 0.
    vals[out] = weight[i] * (tn * geo + eps * wp.outer(Na, Nb))


@wp.kernel
def _weight_stiffness(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    segments: wp.array(dtype=wp.vec2i),
    edge: wp.array(dtype=wp.int32),
    nodes: wp.array(dtype=wp.int32),
    facets: wp.array(dtype=wp.vec4i),
    facet: wp.array(dtype=wp.int32),
    where: wp.array(dtype=wp.vec2d),
    normal: wp.array(dtype=vec3d),
    gap: wp.array(dtype=f64),
    penalty: wp.array(dtype=f64),
    factor: wp.array(dtype=f64),
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    vals: wp.array(dtype=mat33d),
):
    """The change of the weights, which FEBio's stiffness leaves out: the
    part of K = -dR/du that the exact tangent adds (stage E-G).

    Node i of segment k = (a, b) has the share J = |x_b - x_a| / 2 of its
    weight W_i, and its force on slot m is W_i t_i v_m, with v the normal on
    the edge node and -H_l n on node l of its facet. So, with
    e = (x_b - x_a) / |x_b - x_a|,

        K[m, a] = t_i v_m (x) e / 2,    K[m, b] = -t_i v_m (x) e / 2

    One block per (segment, end, slot, column); zero for a node without a
    facet or a traction, and for the fourth slot of a tri3."""
    k, end, slot, m = wp.tid()
    out = ((k * 2 + end) * wp.static(SLOTS) + slot) * 2 + m
    i = segments[k][end]
    j = segments[k][m]
    row = edge[i]
    rows[out] = row
    cols[out] = edge[j]
    vals[out] = mat33d()
    f = facet[i]
    if f < 0:
        return
    t = wp.max(f64(0.0), penalty[0] * factor[0] * gap[i])
    if t == f64(0.0):
        return
    c = facets[f]
    v = normal[i]
    if slot > 0:
        if c[slot - 1] < 0:
            return
        H = shape(c, where[i][0], where[i][1])
        rows[out] = nodes[c[slot - 1]]
        v = -H[slot - 1] * normal[i]
    xa = position(X, u, edge[segments[k][0]])
    xb = position(X, u, edge[segments[k][1]])
    e = wp.normalize(xb - xa) * f64(0.5)
    if m == 1:
        e = -e
    vals[out] = t * wp.outer(v, e)


@wp.kernel
def _apply_blocks(
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    vals: wp.array(dtype=mat33d),
    x: wp.array(dtype=vec3d),
    alpha: f64,
    y: wp.array(dtype=vec3d),
):
    """y += alpha K x over the blocks of the stiffness."""
    k = wp.tid()
    wp.atomic_add(y, rows[k], alpha * (vals[k] * x[cols[k]]))


# ---------------------------------------------------------------------------
# the term


#: The per-node data of the last converged state, as `restart_data` names it.
_RESTART = ("facet", "where", "normal", "gap")


@wp.kernel
def _pattern_points(
    active: wp.array(dtype=wp.int32),
    facet: wp.array(dtype=wp.int32),
    gap: wp.array(dtype=f64),
    distance: f64,
    own_node: wp.array2d(dtype=wp.int32),
    own_node_count: wp.array(dtype=wp.int32),
    press: wp.array(dtype=wp.int32),
    far: wp.array(dtype=wp.int32),
    facet_p: wp.array(dtype=wp.int32),
    own: wp.array2d(dtype=wp.int32),
    own_count: wp.array(dtype=wp.int32),
):
    """For contact_pattern="neighbours" and "near", per node with a facet (the rows of
    `stiffness_triplets`): it presses at a gap of zero or more (FEBio's
    HEAVYSIDE), and is far beyond `distance` clear of the facet; its facet;
    its own nodes, the node and its neighbours along the edge (the columns of
    the weights' and the friction's blocks)."""
    p = wp.tid()
    i = active[p]
    g = gap[i]
    press[p] = wp.where(g >= f64(0.0), 1, 0)
    far[p] = wp.where(g < -distance, 1, 0)
    facet_p[p] = facet[i]
    own_count[p] = own_node_count[i]
    for j in range(own_node.shape[1]):
        own[p, j] = own_node[i, j]


class EdgeToSurfaceSliding(Term):
    """One `edge-to-surface sliding contact` constraint of a model.

    Args:
        record: The constraint record.
        model: The Model, for the edge, the surface and the load curve.
        fields: The field table; nodes move with their `displacement` entries.
        device: The Warp device.
    """

    internal = False
    block_count = 0  # its blocks are in `contact_matrix`, not in the block buffer

    @property
    def counts_in_reaction(self) -> bool:
        """FEBio assembles the force into its reaction at a prescribed
        component (FEResidualVector::Assemble, m_Fr[-I - 2] -= fe[i]); seen
        in E9, where the prescribed tube's reaction is the ring's contact
        force. Not in the state at time zero, which FEBio writes before any
        residual (AF2's wire behind a distant wall is paired there)."""
        return self._stepped

    element_type = "contact"
    #: The term alone cannot be linearized at an earlier state: the adjoint
    #: holds its pairing from a kept State (HISTORY_HELD of
    #: sensitivity/adjoint.py). Forward sensitivities refuse it, and say so.
    adjoint_ready = False
    adjoint_refusal = (
        "forward sensitivities through FEBio's edge-to-surface sliding contact are not built; the adjoint "
        "(sensitivity/adjoint.py) has its gradients, with the pairing of a kept State held"
    )

    def __init__(self, record, model, fields, device):
        self.name = record.name or record.type
        self.model = model
        self.device = device
        self.n = fields.count
        on = dict(device=device)
        entry = fields.entries_of("displacement")
        X = np.zeros((self.n, 3))
        X[entry] = model.mesh.nodes
        self.X = wp.array(X, dtype=vec3d, **on)
        # The edge: its nodes in sorted order, and each segment by them.
        segments = np.asarray(model.mesh.edge(str(record.get("edgelist"))), dtype=np.int64)
        self.edge_nodes = np.unique(segments)  # mesh node indices, in the order of the per-node results
        self.count = len(self.edge_nodes)
        self.edge = wp.array(entry[self.edge_nodes].astype(np.int32), dtype=wp.int32, **on)
        self.segments = wp.array(np.searchsorted(self.edge_nodes, segments).astype(np.int32), dtype=wp.vec2i, **on)
        # The surface: nodes numbered within it, its facets (-1 fourth for a
        # tri3) and the tables of the search.
        self.surface_name = record.attrs["surface"]
        surface = model.mesh.surfaces[self.surface_name]
        self._facet_count = len(surface.facets)
        s_nodes = np.unique(np.concatenate([np.asarray(f) for f in surface.facets]))
        local = np.full(len(model.mesh.nodes), -1, dtype=np.int32)
        local[s_nodes] = np.arange(len(s_nodes), dtype=np.int32)
        table = facet_table(surface.facets, local)
        self.surface_nodes = s_nodes
        self.nodes = wp.array(entry[s_nodes].astype(np.int32), dtype=wp.int32, **on)
        self.facets = wp.array(table, dtype=wp.vec4i, **on)
        self._tables = [
            wp.array(t, dtype=dtype, **on)
            for t, dtype in zip(surface_tables(table, len(s_nodes)), (wp.int32, wp.int32, wp.vec4i, wp.int32))
        ]
        # Parameters.
        self.search_tolerance = float(record.get("search_tol", DEFAULTS["search_tol"]))
        self.search_radius = float(record.get("search_radius", DEFAULTS["search_radius"]))
        # Friction, FEBio-Warp only (contact/edge_friction.py): the anchor of
        # each node (facet, -1 for none, and (r, s)), committed and trial;
        # the state and the force W T of the last residual.
        self.fric_coeff = float(record.get("fric_coeff", OURS["fric_coeff"]))
        P = self.count
        self.anchor = wp.full(P, -1, dtype=wp.int32, **on)
        self.anchor_where = wp.zeros(P, dtype=wp.vec2d, **on)
        self._kept_anchor = (np.full(P, -1, dtype=np.int32), np.zeros((P, 2)))
        self.friction_state = wp.zeros(P, dtype=wp.int32, **on)
        self.friction = wp.zeros(P, dtype=vec3d, **on)
        self._friction_triplets = None
        self._friction_weight_triplets = None
        # FEBio's m_nsegup, and m_bfirst: the first update of the run
        # always searches (FEEdgeToSurfaceSlidingContact::Update).
        self.seg_up = int(float(record.get("seg_up", DEFAULTS["seg_up"])))
        self._first = True
        self.penalty = wp.array(
            [float(record.get("penalty", DEFAULTS["penalty"]))], dtype=f64, requires_grad=True, **on
        )
        child = record.child("penalty")
        lc = child.attrs.get("lc") if child is not None else None
        self.load_controller = int(lc) if lc else None
        self.factor = wp.array([1.0], dtype=f64, **on)
        self._factor = 1.0
        # Per edge node: the facet (-1 while free), (r, s), the normal, the
        # gap, the weight W and the traction of the last residual; and the
        # facet, (r, s), normal and gap of the last converged state.
        P = self.count
        self.facet = wp.full(P, -1, dtype=wp.int32, **on)
        self.where = wp.zeros(P, dtype=wp.vec2d, **on)
        self.normal = wp.zeros(P, dtype=vec3d, **on)
        self.gap = wp.zeros(P, dtype=f64, **on)
        self.weight = wp.zeros(P, dtype=f64, **on)
        self.traction = wp.zeros(P, dtype=f64, **on)
        self._kept = (wp.clone(self.facet), wp.clone(self.where), wp.clone(self.normal), wp.clone(self.gap))
        self._active_host = np.zeros(0, dtype=np.int32)
        self._active = wp.zeros(0, dtype=wp.int32, **on)
        self.found = 0
        self._triplets = None
        self._u = None  # the displacements of the last update
        self._stepped = False  # a time step has begun (counts_in_reaction)
        self._exact = False  # the last tangent asked for is the exact one
        self._weight_triplets = None
        #: The block pattern of the contact matrix (contact/pattern.py): the
        #: run choice contact_pattern, set by build_system.
        self.pattern = "pairs"
        self._neighbours = None
        self._facet_nodes_host = np.where(table >= 0, entry[s_nodes][np.maximum(table, 0)], -1)
        self._X_host = X
        self._segments_host = np.searchsorted(self.edge_nodes, segments)

    # -- history -------------------------------------------------------------

    def _set_active(self) -> None:
        """The list of nodes with a facet, from `facet` (one array to the host)."""
        index = np.nonzero(self.facet.numpy() >= 0)[0].astype(np.int32)
        if not np.array_equal(index, self._active_host):
            self._active_host = index
            self._active = wp.array(index, dtype=wp.int32, device=self.device)
        self.found = len(index)

    def _restore(self) -> None:
        """(r, s), the normal and the gap of the last converged state; the
        facet stays the one of the last update. FEBio writes the point data
        before a time step and reads it back after a failure
        (FEE2SSlidingContactPoint::Serialize: the gap, the multipliers, the
        normal and (r, s)); the facet is a pointer and is not written, so a
        retried time step goes on from the failed attempt's facet
        (docs/design/contact.md, decision E2; open_questions.md)."""
        wp.copy(self.where, self._kept[1])
        wp.copy(self.normal, self._kept[2])
        wp.copy(self.gap, self._kept[3])
        self.anchor.assign(self._kept_anchor[0])
        self.anchor_where.assign(self._kept_anchor[1])
        self._set_active()

    def begin_time_step(self) -> None:
        """A time step, or a new try of one, starts from the state the
        last converged one left (`_restore`)."""
        self._stepped = True
        self._restore()

    def commit(self, trial_history: Any) -> None:
        for kept, now in zip(self._kept, (self.facet, self.where, self.normal, self.gap), strict=True):
            wp.copy(kept, now)
        if self.fric_coeff > 0.0:
            self._commit_anchors()

    def _commit_anchors(self) -> None:
        """The anchors of the converged state (edge_friction.commit_anchors)."""
        wp.launch(
            edge_friction.commit_anchors,
            dim=self.count,
            inputs=[
                self.X,
                self._u,
                self.edge,
                self.nodes,
                self.facets,
                self.facet,
                self.where,
                self.traction,
                self.weight,
                self.friction_state,
                self.friction,
                self.penalty,
                self.factor,
            ],
            outputs=[self.anchor, self.anchor_where],
            device=self.device,
        )
        self._kept_anchor = (self.anchor.numpy().copy(), self.anchor_where.numpy().copy())

    def rollback(self) -> None:
        self._restore()

    def restart_data(self) -> dict | None:
        # The facet too: a run read back from a restart has no failed attempt to take it from.
        data = {name: kept.numpy().copy() for name, kept in zip(_RESTART, self._kept, strict=True)}
        if self.fric_coeff > 0.0:
            data["anchor"], data["anchor_where"] = (a.copy() for a in self._kept_anchor)
        return data

    def set_restart_data(self, data: dict | None, state: State) -> None:
        if data is None:
            self._kept[0].fill_(-1)
            for kept in self._kept[1:]:
                kept.zero_()
        else:
            for name, kept in zip(_RESTART, self._kept, strict=True):
                kept.assign(data[name])
        if data is None or "anchor" not in data:
            self._kept_anchor = (np.full(self.count, -1, dtype=np.int32), np.zeros((self.count, 2)))
        else:
            self._kept_anchor = (np.asarray(data["anchor"], dtype=np.int32), np.asarray(data["anchor_where"]))
        # A run from time zero writes that state before any time step
        # (counts_in_reaction); a restart is past it.
        self._stepped = data is not None
        # A run from time zero searches in its first update whatever
        # `seg_up` is (FEBio's m_bfirst); a restart is past it.
        self._first = data is None
        wp.copy(self.facet, self._kept[0])
        self._restore()

    # -- Term ----------------------------------------------------------------

    def activate(self, state: State) -> None:
        """Nothing: the first projection is the first update of the step
        (FEBio's Activate only marks the constraint active)."""

    def update(self, state: State) -> int:
        """The penalty at this time, the weights at the current positions,
        and the projection of every edge node (FEEdgeToSurfaceSlidingContact::Update)."""
        if self.load_controller is not None:
            self._factor = float(self.model.load_controller(self.load_controller).value(state.time))
            self.factor.assign([self._factor])
        self._u = state.u
        self.update_weights(state)
        # FEEdgeToSurfaceSlidingContact::Update: (m_bfirst || m_nsegup == 0) ?
        # true : (niter <= m_nsegup), with niter the Newton iteration.
        segments = self._first or self.seg_up == 0 or state.newton_iteration <= self.seg_up
        self._first = False
        wp.launch(
            _project,
            dim=self.count,
            inputs=[
                self.X,
                state.u,
                self.edge,
                self.nodes,
                self.facets,
                *self._tables,
                self.search_tolerance,
                self.search_radius,
                int(segments),
            ],
            outputs=[self.facet, self.where, self.normal, self.gap],
            device=self.device,
        )
        self._set_active()
        return OK

    def update_weights(self, state: State) -> None:
        """W at the positions of `state`."""
        self.weight.zero_()
        wp.launch(
            _weights,
            dim=self.segments.shape[0],
            inputs=[self.X, state.u, self.edge, self.segments],
            outputs=[self.weight],
            device=self.device,
        )

    def _law(self):
        return [
            self._active,
            self.edge,
            self.nodes,
            self.facets,
            self.facet,
            self.where,
            self.normal,
            self.gap,
            self.weight,
            self.penalty,
            self.factor,
        ]

    def residual(self, state: State, history: Any, out: wp.array) -> None:
        self.traction.zero_()
        self.friction_state.zero_()
        self.friction.zero_()
        if self.found == 0:
            return
        wp.launch(_forces, dim=self.found, inputs=self._law(), outputs=[out, self.traction], device=self.device)
        if self.fric_coeff > 0.0:
            wp.launch(
                edge_friction.forces,
                dim=self.found,
                inputs=[self.X, self._u, *self._friction_inputs()],
                outputs=[out, self.friction_state, self.friction],
                device=self.device,
            )
        self._record_displacement_gradient(state, out)

    def _friction_inputs(self) -> list:
        return [
            self._active,
            self.edge,
            self.nodes,
            self.facets,
            self.facet,
            self.where,
            self.anchor,
            self.anchor_where,
            self.weight,
            self.penalty,
            self.factor,
            self.fric_coeff,
        ]

    def friction_triplets(self) -> list:
        """(rows, cols, vals) of the friction's stiffness at the positions of
        the last `update`, with the change of the weights; [] without
        friction (contact/edge_friction.py)."""
        if self.fric_coeff <= 0.0 or self.found == 0:
            return []
        on = dict(device=self.device)
        count = edge_friction.SLOTS * edge_friction.SLOTS * self.found
        if self._friction_triplets is None or self._friction_triplets[0].shape[0] != count:
            self._friction_triplets = tuple(wp.zeros(count, dtype=t, **on) for t in (wp.int32, wp.int32, mat33d))
        wp.launch(
            edge_friction.stiffness,
            dim=(self.found, edge_friction.SLOTS),
            inputs=[self.X, self._u, *self._friction_inputs()],
            outputs=list(self._friction_triplets),
            device=self.device,
        )
        count = self.segments.shape[0] * 2 * edge_friction.SLOTS * 2
        if self._friction_weight_triplets is None:
            self._friction_weight_triplets = tuple(wp.zeros(count, dtype=t, **on) for t in (wp.int32, wp.int32, mat33d))
        inputs = self._friction_inputs()
        wp.launch(
            edge_friction.weight_stiffness,
            dim=(self.segments.shape[0], 2, edge_friction.SLOTS, 2),
            inputs=[self.X, self._u, self.segments, *inputs[1:8], *inputs[9:]],
            outputs=list(self._friction_weight_triplets),
            device=self.device,
        )
        return [self._friction_triplets, self._friction_weight_triplets]

    def _record_displacement_gradient(self, state: State, out: wp.array) -> None:
        """On a tape that gives the displacements a gradient: their part,
        lambda . dR/du = -K^T lambda with the exact K at the pairing held.

        The force kernel reads the gap, normal and weights the update left,
        work arrays the tape does not follow back to u, so a reverse pass
        alone gives the displacements nothing from this term. The adjoint
        solves for the free components with K; this adds what reaches every
        component, which the prescribed ones need (the `scale` of a
        `normal displacement`, through `accumulate_parameter_gradients` and
        the sweep over steps)."""
        tape = _active_tape()
        if tape is None or not state.u.requires_grad or not out.requires_grad:
            return
        # Taken now, off the tape (the kernels that make them are not part of
        # the residual): the buffers hold this state's blocks only until the
        # next update.
        runtime = wp._src.context.runtime
        runtime.tape = None
        try:
            parts = (self.stiffness_triplets(), self.weight_triplets())
            blocks = [tuple(a.numpy().copy() for a in part) for part in parts]
        finally:
            runtime.tape = tape
        u = state.u

        def backward():
            lam = out.grad.numpy()
            g = np.zeros_like(lam)
            for rows, cols, vals in blocks:
                # (K^T lam)[c] += K_rc^T lam_r
                np.add.at(g, cols, np.einsum("kji,kj->ki", vals, lam[rows]))
            u.grad.assign(u.grad.numpy() - g)

        tape.record_func(backward, arrays=[u, out])

    def linearize(self, state: State, history: Any, exact: bool = False):
        """Nothing to the block buffer (see contact_matrix). Notes whether
        the tangent asked for is the exact one, for `contact_matrix` and
        `apply_own_tangent`: FEBio's for Newton, FEBio's plus the change of
        the weights for the adjoint. The flag stays until the next call:
        Newton asks for its tangent through `System.tangent` before every
        matrix, so a call of `contact_matrix` or `apply_own_tangent` that
        does not follow one gets the tangent asked for last."""
        self._exact = exact
        return None

    def parameters(self) -> dict:
        return {"penalty": self.penalty}

    # -- beyond Term ---------------------------------------------------------

    def stiffness_triplets(self) -> tuple:
        """(rows, cols, vals) of the stiffness over the nodes with a facet,
        unmasked, SLOTS x SLOTS blocks per node, at the positions of the
        last `update`."""
        count = SLOTS * SLOTS * self.found
        if self._triplets is None or self._triplets[0].shape[0] != count:
            on = dict(device=self.device)
            self._triplets = (
                wp.zeros(count, dtype=wp.int32, **on),
                wp.zeros(count, dtype=wp.int32, **on),
                wp.zeros(count, dtype=mat33d, **on),
            )
        wp.launch(
            _stiffness,
            dim=(self.found, SLOTS, SLOTS),
            inputs=[self.X, self._u, *self._law()],
            outputs=list(self._triplets),
            device=self.device,
        )
        return self._triplets

    def weight_triplets(self) -> tuple:
        """(rows, cols, vals) of the change of the weights at the positions
        of the last `update` (`_weight_stiffness`): what the exact tangent
        adds to FEBio's."""
        count = self.segments.shape[0] * 2 * SLOTS * 2
        if self._weight_triplets is None:
            on = dict(device=self.device)
            self._weight_triplets = (
                wp.zeros(count, dtype=wp.int32, **on),
                wp.zeros(count, dtype=wp.int32, **on),
                wp.zeros(count, dtype=mat33d, **on),
            )
        wp.launch(
            _weight_stiffness,
            dim=(self.segments.shape[0], 2, SLOTS, 2),
            inputs=[
                self.X,
                self._u,
                self.segments,
                self.edge,
                self.nodes,
                self.facets,
                self.facet,
                self.where,
                self.normal,
                self.gap,
                self.penalty,
                self.factor,
            ],
            outputs=list(self._weight_triplets),
            device=self.device,
        )
        return self._weight_triplets

    def _tangent_triplets(self) -> list:
        """FEBio's blocks, and with the exact tangent those of the weights."""
        parts = [self.stiffness_triplets()]
        if self._exact:
            parts.append(self.weight_triplets())
        # The friction's own tangent, whole in every tangent: it is not FEBio's.
        return parts + self.friction_triplets()

    def contact_matrix(self, free: wp.array):
        """The stiffness over the nodes with a facet as a block matrix with
        the constrained rows and columns zeroed, or None while no node has
        one, or while `pattern` leaves out the blocks of every node that has
        (all far). Call after `update`."""
        if self.found == 0:
            return None
        parts = self._tangent_triplets()
        zeros = ()
        if self.pattern != "pairs":
            parts[0], zeros = self._pattern_triplets(parts[0])
        K = warp.sparse.bsr_from_triplets(self.n, self.n, *parts[0], prune_numerical_zeros=False)
        for extra in parts[1:]:
            warp.sparse.bsr_axpy(warp.sparse.bsr_from_triplets(self.n, self.n, *extra, prune_numerical_zeros=False), K)
        nnz = K.nnz_sync()
        if nnz == 0:
            return None
        wp.launch(
            _mask_rows_and_columns,
            dim=nnz,
            inputs=[K.uncompress_rows()[:nnz], K.columns[:nnz], free, K.values[:nnz]],
            device=self.device,
        )
        return contact_pattern.with_zero_blocks(K, zeros)

    def _pattern_triplets(self, triplets) -> tuple:
        """(FEBio's blocks on the pattern "neighbours" or "near", the functions
        for the zero blocks of "near") (contact/pattern.py).
        The weights' and the friction's blocks, which only the exact tangent
        and friction add, keep their own pattern."""
        on = dict(device=self.device)
        if self._neighbours is None:
            self._neighbours = contact_pattern.NeighbourPattern(
                self._facet_nodes_host, contact_pattern.mean_edge(self._facet_nodes_host, self._X_host), self.device
            )
            edge = self.edge.numpy()
            near = [[i] for i in range(self.count)]
            for a, b in self._segments_host:
                near[a].append(int(b))
                near[b].append(int(a))
            width = max(len(n) for n in near)
            own = np.full((self.count, width), -1, dtype=np.int32)
            for i, n in enumerate(near):
                own[i, : len(n)] = edge[n]
            self._own_node = wp.array(own, dtype=wp.int32, **on)
            self._own_node_count = wp.array([len(n) for n in near], dtype=wp.int32, **on)
        P = self.found
        press = wp.zeros(P, dtype=wp.int32, **on)
        far = wp.zeros(P, dtype=wp.int32, **on)
        facet = wp.zeros(P, dtype=wp.int32, **on)
        own = wp.zeros((P, self._own_node.shape[1]), dtype=wp.int32, **on)
        own_count = wp.zeros(P, dtype=wp.int32, **on)
        wp.launch(
            _pattern_points,
            dim=P,
            inputs=[
                self._active,
                self.facet,
                self.gap,
                float(self._neighbours.distance),
                self._own_node,
                self._own_node_count,
            ],
            outputs=[press, far, facet, own, own_count],
            **on,
        )
        rows, cols, vals = (wp.clone(a) for a in triplets)  # apply_own_tangent keeps the stock ones
        if self.pattern == "near":
            triplets, zeros = self._neighbours.apply_near(rows, cols, vals, SLOTS * SLOTS, far, facet, own, own_count)
            return triplets, (zeros,)
        return self._neighbours.apply(rows, cols, vals, SLOTS * SLOTS, press, far, facet, own, own_count), ()

    def apply_own_tangent(self, x: wp.array, y: wp.array, alpha: float = 1.0) -> None:
        """y += alpha K x with the unconstrained stiffness of the nodes with a
        facet (System.apply_tangent adds it to that of the block buffer; the
        Newton loop moves K times the prescribed increment to the first
        right-hand side with it, as FEBio does with its whole matrix)."""
        if self.found == 0:
            return
        for rows, cols, vals in self._tangent_triplets():
            wp.launch(
                _apply_blocks, dim=rows.shape[0], inputs=[rows, cols, vals, x, alpha], outputs=[y], device=self.device
            )

    def results(self) -> dict:
        """At the last residual: the number of nodes that press, the largest
        gap of a node with a facet, and the total normal force sum W t."""
        found = self.facet.numpy() >= 0
        t = self.traction.numpy()
        gap = self.gap.numpy()[found]
        return {
            "pressing nodes": int((t > 0.0).sum()),
            "nodes with a facet": int(found.sum()),
            "largest gap": float(gap.max()) if len(gap) else 0.0,
            "normal force": float((self.weight.numpy() * t).sum()),
            **(
                {
                    "sticking nodes": int((self.friction_state.numpy() == edge_friction.STICK).sum()),
                    "slipping nodes": int((self.friction_state.numpy() == edge_friction.SLIP).sum()),
                    "friction force": self.friction.numpy().sum(axis=0).tolist(),
                }
                if self.fric_coeff > 0.0
                else {}
            ),
        }
