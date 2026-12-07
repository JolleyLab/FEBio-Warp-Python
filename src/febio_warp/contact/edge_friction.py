# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Friction for the edge-to-surface sliding contact: FEBio-Warp only.

The kernels of contact/edge_to_surface_sliding.py for `fric_coeff` above
zero. FEBio's `edge-to-surface sliding contact` has no friction (its
parameters are tolerance, penalty, minaug, maxaug, search_tol, seg_up and
search_radius), so this law has no FEBio reference: it is checked in closed
form and against central differences (tests/test_edge_friction.py). Design
note: docs/design/beams.md, section 13.3; docs/design/contact.md.

The law (per edge node, regularized Coulomb)
    The normal law is FEBio's and is not touched: t_n = max(0, eps g) along
    the facet normal n of the current projection, with the node's weight W
    (half the current length of each of its segments). A node keeps an
    anchor: a facet and facet coordinates (r_a, s_a) on the surface, a
    material point of the surface taken from the last converged state. In
    every residual, with q_a the anchor at the current positions and x the
    node:

      trial   T = eps (I - n n)(q_a - x): the tangential part of the
              vector to the anchor
      stick   if |T| <= mu t_n: the traction is T
      slip    otherwise: mu t_n T / |T|

    The force W T acts on the edge node; its reaction, -H_l W T, on the
    anchor's facet in stick (at (r_a, s_a)) and on the current facet in
    slip (at the current projection). This is the tangential half of the
    stick and slip of FEBio's sliding-elastic (contact/sliding_friction.py),
    whose stick penalizes the whole gap vector; here the normal part stays
    FEBio's edge law, so `fric_coeff` 0 is FEBio's interface unchanged.

The anchor (history)
    Committed with the time step (`commit_anchors`): a node that stuck keeps
    its anchor; a node that presses without one takes its projection, so a
    node that comes into contact has no friction in that time step; a node
    that slipped takes the point of its current facet at x + T / eps, the
    return mapping, so that the next time step starts from the traction
    this one ended with and steady sliding keeps mu t_n. (FEBio's
    sliding-elastic restarts every point from its projection, PrepStep;
    here that would make the force of a steady slide fall back each time
    step and climb again.) A node that does not press loses its anchor.
    Restored at every attempt of a time step and on a rollback; kept in the
    restart record.

Stiffness
    K = -dF/du of the law above at fixed weights, per node, over its nine
    slots (the node, the four of its current facet, the four of its
    anchor's), by central differences of the law itself inside the kernel
    (step 1e-7 of the facet's size; the projection on the current facet is
    made anew at each perturbed position). Measured against central
    differences of the residual to about 1e-8 of the largest entry. Plus the
    change of the weights, (F / W) (x) dW/dx, in closed form. The matrix is
    not symmetric.

Gradients
    None: the adjoint refuses the interface with `fric_coeff` above zero.
"""

from __future__ import annotations

import warp as wp

from .closest_point import facet_corners, position, project_to_facet, shape, tangents

vec3d = wp.vec3d
mat33d = wp.mat33d
f64 = wp.float64

#: Slots of a node's friction: the node, the four of its current facet, the
#: four of its anchor's facet.
SLOTS = 9
#: Friction state of a node in the last residual.
NONE, STICK, SLIP = 0, 1, 2
#: Step of the differences in the stiffness, relative to the facet's size.
RELATIVE_STEP = 1.0e-7


@wp.func
def law(
    c: wp.vec4i,
    y0: vec3d,
    y1: vec3d,
    y2: vec3d,
    y3: vec3d,
    ca: wp.vec4i,
    a0: vec3d,
    a1: vec3d,
    a2: vec3d,
    a3: vec3d,
    x: vec3d,
    r0: f64,
    s0: f64,
    ra: f64,
    sa: f64,
    eps: f64,
    mu: f64,
):
    """(state, T, r, s): the friction traction per unit weight on the edge
    node at x, with its current facet c (corners y) projected from (r0, s0)
    and its anchor on facet ca (corners a) at (ra, sa); r, s the current
    projection."""
    zero = f64(0.0)
    q, r, s = project_to_facet(c, y0, y1, y2, y3, x, r0, s0)
    t1, t2 = tangents(c, y0, y1, y2, y3, r, s)
    n = wp.normalize(wp.cross(t1, t2))
    tn = wp.max(zero, -eps * wp.dot(n, x - q))
    if tn <= zero:
        return int(NONE), vec3d(zero, zero, zero), r, s
    Ha = shape(ca, ra, sa)
    qa = Ha[0] * a0 + Ha[1] * a1 + Ha[2] * a2
    if ca[3] >= 0:
        qa = qa + Ha[3] * a3
    d = qa - x
    T = eps * (d - wp.dot(d, n) * n)
    size = wp.length(T)
    if size <= mu * tn:
        return int(STICK), T, r, s
    return int(SLIP), (mu * tn / size) * T, r, s


@wp.func
def slot_entry(
    slot: int,
    i: int,
    edge: wp.array(dtype=wp.int32),
    nodes: wp.array(dtype=wp.int32),
    c: wp.vec4i,
    ca: wp.vec4i,
):
    """The entry of a slot, or -1 for the fourth slot of a tri3."""
    if slot == 0:
        return edge[i]
    if slot < 5:
        k = c[slot - 1]
        if k < 0:
            return -1
        return nodes[k]
    k = ca[slot - 5]
    if k < 0:
        return -1
    return nodes[k]


@wp.func
def slot_forces(state: int, T: vec3d, slot: int, c: wp.vec4i, ca: wp.vec4i, r: f64, s: f64, ra: f64, sa: f64):
    """The force per unit weight on a slot: T on the node, -H_l T on the
    anchor's facet in stick, on the current facet in slip."""
    zero = vec3d(f64(0.0), f64(0.0), f64(0.0))
    if state == NONE:
        return zero
    if slot == 0:
        return T
    if slot < 5:
        if state != SLIP or c[slot - 1] < 0:
            return zero
        H = shape(c, r, s)
        return -H[slot - 1] * T
    if state != STICK or ca[slot - 5] < 0:
        return zero
    Ha = shape(ca, ra, sa)
    return -Ha[slot - 5] * T


@wp.kernel
def forces(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    active: wp.array(dtype=wp.int32),
    edge: wp.array(dtype=wp.int32),
    nodes: wp.array(dtype=wp.int32),
    facets: wp.array(dtype=wp.vec4i),
    facet: wp.array(dtype=wp.int32),
    where: wp.array(dtype=wp.vec2d),
    anchor: wp.array(dtype=wp.int32),
    anchor_where: wp.array(dtype=wp.vec2d),
    weight: wp.array(dtype=f64),
    penalty: wp.array(dtype=f64),
    factor: wp.array(dtype=f64),
    mu: f64,
    residual: wp.array(dtype=vec3d),
    state: wp.array(dtype=wp.int32),
    friction: wp.array(dtype=vec3d),
):
    """residual += the friction forces of the nodes with a facet; the state
    and the traction W T of each."""
    i = active[wp.tid()]
    zero = vec3d(f64(0.0), f64(0.0), f64(0.0))
    state[i] = int(NONE)
    friction[i] = zero
    if anchor[i] < 0:
        return
    c = facets[facet[i]]
    ca = facets[anchor[i]]
    y0, y1, y2, y3 = facet_corners(X, u, nodes, c)
    a0, a1, a2, a3 = facet_corners(X, u, nodes, ca)
    x = position(X, u, edge[i])
    eps = penalty[0] * factor[0]
    w = where[i]
    aw = anchor_where[i]
    st, T, r, s = law(c, y0, y1, y2, y3, ca, a0, a1, a2, a3, x, w[0], w[1], aw[0], aw[1], eps, mu)
    state[i] = st
    friction[i] = weight[i] * T
    for slot in range(SLOTS):
        e = slot_entry(slot, i, edge, nodes, c, ca)
        if e >= 0:
            F = slot_forces(st, T, slot, c, ca, r, s, aw[0], aw[1])
            wp.atomic_add(residual, e, weight[i] * F)


@wp.kernel
def stiffness(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    active: wp.array(dtype=wp.int32),
    edge: wp.array(dtype=wp.int32),
    nodes: wp.array(dtype=wp.int32),
    facets: wp.array(dtype=wp.vec4i),
    facet: wp.array(dtype=wp.int32),
    where: wp.array(dtype=wp.vec2d),
    anchor: wp.array(dtype=wp.int32),
    anchor_where: wp.array(dtype=wp.vec2d),
    weight: wp.array(dtype=f64),
    penalty: wp.array(dtype=f64),
    factor: wp.array(dtype=f64),
    mu: f64,
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    vals: wp.array(dtype=mat33d),
):
    """Column b of the SLOTS x SLOTS blocks of one node: -dF_a/dx_b at fixed
    weight, by central differences of `law` with slot b moved. Blocks of a
    missing slot, and all blocks of a node without an anchor, are zero on
    the edge node."""
    p, b = wp.tid()
    i = active[p]
    first = p * wp.static(SLOTS * SLOTS)
    for a in range(SLOTS):
        rows[first + a * SLOTS + b] = edge[i]
        cols[first + a * SLOTS + b] = edge[i]
        vals[first + a * SLOTS + b] = mat33d()
    if anchor[i] < 0:
        return
    c = facets[facet[i]]
    ca = facets[anchor[i]]
    eb = slot_entry(b, i, edge, nodes, c, ca)
    if eb < 0:
        return
    y0, y1, y2, y3 = facet_corners(X, u, nodes, c)
    a0, a1, a2, a3 = facet_corners(X, u, nodes, ca)
    x = position(X, u, edge[i])
    eps = penalty[0] * factor[0]
    w = where[i]
    aw = anchor_where[i]
    h = f64(RELATIVE_STEP) * wp.length(y1 - y0)
    for k in range(3):
        dx = vec3d(f64(0.0), f64(0.0), f64(0.0))
        dx[k] = h
        # +h and -h: move the copy of slot b only.
        for sign in range(2):
            d = dx
            if sign == 1:
                d = -dx
            xx = x
            z0 = y0
            z1 = y1
            z2 = y2
            z3 = y3
            b0 = a0
            b1 = a1
            b2 = a2
            b3 = a3
            if b == 0:
                xx = x + d
            elif b == 1:
                z0 = y0 + d
            elif b == 2:
                z1 = y1 + d
            elif b == 3:
                z2 = y2 + d
            elif b == 4:
                z3 = y3 + d
            elif b == 5:
                b0 = a0 + d
            elif b == 6:
                b1 = a1 + d
            elif b == 7:
                b2 = a2 + d
            else:
                b3 = a3 + d
            st, T, r, s = law(c, z0, z1, z2, z3, ca, b0, b1, b2, b3, xx, w[0], w[1], aw[0], aw[1], eps, mu)
            for a in range(SLOTS):
                if slot_entry(a, i, edge, nodes, c, ca) >= 0:
                    F = weight[i] * slot_forces(st, T, a, c, ca, r, s, aw[0], aw[1])
                    # K = -dF/dx: column k of block (a, b).
                    t = first + a * SLOTS + b
                    m = vals[t]
                    scale = f64(-0.5) / h
                    if sign == 1:
                        scale = f64(0.5) / h
                    for row in range(3):
                        m[row, k] = m[row, k] + scale * F[row]
                    vals[t] = m
    for a in range(SLOTS):
        ea = slot_entry(a, i, edge, nodes, c, ca)
        if ea >= 0:
            rows[first + a * SLOTS + b] = ea
            cols[first + a * SLOTS + b] = eb
        else:
            vals[first + a * SLOTS + b] = mat33d()


@wp.kernel
def weight_stiffness(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    segments: wp.array(dtype=wp.vec2i),
    edge: wp.array(dtype=wp.int32),
    nodes: wp.array(dtype=wp.int32),
    facets: wp.array(dtype=wp.vec4i),
    facet: wp.array(dtype=wp.int32),
    where: wp.array(dtype=wp.vec2d),
    anchor: wp.array(dtype=wp.int32),
    anchor_where: wp.array(dtype=wp.vec2d),
    penalty: wp.array(dtype=f64),
    factor: wp.array(dtype=f64),
    mu: f64,
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    vals: wp.array(dtype=mat33d),
):
    """The change of the weights: node i of segment k = (a, b) has the share
    |x_b - x_a| / 2 of W_i, so K[slot, a] = -(F_slot / W) (x) dW/dx_a with
    dW/dx_a = -e / 2, e the unit vector from a to b, and the opposite for
    b. One block per (segment, end, slot, column)."""
    k, end, slot, m = wp.tid()
    out = ((k * 2 + end) * wp.static(SLOTS) + slot) * 2 + m
    i = segments[k][end]
    j = segments[k][m]
    rows[out] = edge[i]
    cols[out] = edge[j]
    vals[out] = mat33d()
    f = facet[i]
    if f < 0 or anchor[i] < 0:
        return
    c = facets[f]
    ca = facets[anchor[i]]
    e = slot_entry(slot, i, edge, nodes, c, ca)
    if e < 0:
        return
    y0, y1, y2, y3 = facet_corners(X, u, nodes, c)
    a0, a1, a2, a3 = facet_corners(X, u, nodes, ca)
    x = position(X, u, edge[i])
    w = where[i]
    aw = anchor_where[i]
    st, T, r, s = law(c, y0, y1, y2, y3, ca, a0, a1, a2, a3, x, w[0], w[1], aw[0], aw[1], penalty[0] * factor[0], mu)
    v = slot_forces(st, T, slot, c, ca, r, s, aw[0], aw[1])
    rows[out] = e
    xa = position(X, u, edge[segments[k][0]])
    xb = position(X, u, edge[segments[k][1]])
    dW = wp.normalize(xb - xa) * f64(-0.5)
    if m == 1:
        dW = -dW
    vals[out] = -wp.outer(v, dW)


@wp.kernel
def commit_anchors(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    edge: wp.array(dtype=wp.int32),
    nodes: wp.array(dtype=wp.int32),
    facets: wp.array(dtype=wp.vec4i),
    facet: wp.array(dtype=wp.int32),
    where: wp.array(dtype=wp.vec2d),
    traction: wp.array(dtype=f64),
    weight: wp.array(dtype=f64),
    state: wp.array(dtype=wp.int32),
    friction: wp.array(dtype=vec3d),
    penalty: wp.array(dtype=f64),
    factor: wp.array(dtype=f64),
    anchor: wp.array(dtype=wp.int32),
    anchor_where: wp.array(dtype=wp.vec2d),
):
    """The anchor of each node at a converged state. A node that does not
    press loses it; one that stuck keeps it; one that slipped, or presses
    without one, takes the point of its current facet at x + T / eps, T its
    traction (0 without an anchor): the return mapping, so that the next
    time step starts from the traction this one ended with."""
    i = wp.tid()
    f = facet[i]
    if f < 0 or traction[i] <= f64(0.0):
        anchor[i] = -1
        anchor_where[i] = wp.vec2d(f64(0.0), f64(0.0))
        return
    if state[i] == STICK:
        return
    c = facets[f]
    y0, y1, y2, y3 = facet_corners(X, u, nodes, c)
    target = position(X, u, edge[i])
    if state[i] == SLIP:
        target = target + friction[i] / (weight[i] * penalty[0] * factor[0])
    q, r, s = project_to_facet(c, y0, y1, y2, y3, target, where[i][0], where[i][1])
    anchor[i] = f
    anchor_where[i] = wp.vec2d(r, s)
