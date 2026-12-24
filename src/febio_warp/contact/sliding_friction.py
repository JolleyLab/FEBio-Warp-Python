# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Friction for sliding-elastic contact: the stick and slip states of a point.

The kernels of contact/sliding_pair.py for `fric_coeff` above zero, and for
`knmult` 1 without friction. Design note: docs/design/contact.md, "Friction".

FEBio counterpart
    FESlidingElasticInterface::ContactTraction, SlipTangent and the two
    branches of StiffnessMatrix, read at `e4df3f8`.
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FESlidingElasticInterface.cpp

    Friction is the anchored-point force with a release rule
    (docs/design/valve_workflow.md, section 4.1). At the start of a time
    step every integration point is projected at the last converged state
    (FESolidSolver2::PrepStep updates the model) and the secondary facet and
    facet coordinates it then has become its anchor (the interface's
    PrepStep, InitSlidingSurface: m_pmep, m_rsp). In every residual, for
    a point that projects on the secondary surface now:

      trial        t = eps dg, dg = q_p - r - offset nu, with q_p the anchor
                   in the current configuration, r the point and nu its
                   normal: the whole gap vector to the anchor. Its normal
                   part is t_n = t . nu and its shear part
                   t_s = |t - t_n nu|.
      stick        if t_n < 0 and t_s < mu |t_n|: the traction is t and the
                   point keeps its anchor as its facet and coordinates
                   (which the next time step then starts from).
      slip         otherwise: t = -p (nu + mu s), p = eps g with g the
                   normal gap of the current projection, released if p <= 0
                   (unless `tension`). s is the slip direction of the time
                   step (SlipTangent): with dx_1 and dx_2 the displacements
                   of the point and of its current projection since the
                   last converged state, w = c (-g) knmult + dx_1 - dx_2,
                   s = P w / sqrt(|P w|^2 + h_0^2), P = I - nu nu^T,
                   h_0 = slip_tol sqrt(J). c carries the turning of the
                   primary facet over the step.
      force        H_k t J w on the primary facet, -H_l(r, s) t J w on the
                   secondary, at the anchor's coordinates for a point that
                   sticks and at the current projection's for one that slips.
      stiffness    FEBio's, transcribed: for stick the anchored-point
                   stiffness eps J w N N^T I with a part for the change of
                   the area; for slip the expression of StiffnessMatrix with
                   its terms in mu and, with `knmult` 1, its higher-order
                   terms in the gap. FEBio sets `knmult` to 1 whenever
                   `fric_coeff` is not zero (Init).

    The stick state depends on the iterates as the attachment of `sticky`
    does: which branch a point takes is decided in every residual, and the
    anchor a point holds at the end of a time step is the one of the branch
    it took last.

Gradients
    None: the adjoint refuses the term (contact/sliding_pair.py).
"""

from __future__ import annotations

import warp as wp

from .sliding_pair import _corner, _quad_shape, _quad_shape_r, _quad_shape_s

vec3d = wp.vec3d
mat33d = wp.mat33d


@wp.func
def _on(X: wp.array(dtype=vec3d), u: wp.array(dtype=vec3d), t: wp.vec4i, rs: wp.vec2d):
    """The point of facet t at facet coordinates rs, at displacements u."""
    Hm = _quad_shape(rs[0], rs[1])
    return Hm[0] * _corner(X, u, t, 0) + Hm[1] * _corner(X, u, t, 1) + Hm[2] * _corner(X, u, t, 2) + Hm[3] * _corner(X, u, t, 3)  # fmt: skip


@wp.func
def _slip_tangent(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    u_prev: wp.array(dtype=vec3d),
    facet: wp.vec4i,
    Hj: wp.vec4d,
    Grj: wp.vec4d,
    Gsj: wp.vec4d,
    target: wp.vec4i,
    rs: wp.vec2d,
    g: wp.float64,
    nu: vec3d,
    knmult: wp.float64,
    slip_tol: wp.float64,
):
    """FESlidingElasticInterface::SlipTangent: (s1, dh, w), the slip
    direction, the regularized slip length it was divided by (0 where there
    is no slip) and the slip vector."""
    x1 = vec3d(wp.float64(0.0))
    x1p = vec3d(wp.float64(0.0))
    g1 = vec3d(wp.float64(0.0))
    g2 = vec3d(wp.float64(0.0))
    g1p = vec3d(wp.float64(0.0))
    g2p = vec3d(wp.float64(0.0))
    for k in range(4):
        x = _corner(X, u, facet, k)
        xp = _corner(X, u_prev, facet, k)
        x1 += Hj[k] * x
        x1p += Hj[k] * xp
        g1 += Grj[k] * x
        g2 += Gsj[k] * x
        g1p += Grj[k] * xp
        g2p += Gsj[k] * xp
    dx1 = x1 - x1p
    dx2 = _on(X, u, target, rs) - _on(X, u_prev, target, rs)
    dg1 = g1 - g1p
    dg2 = g2 - g2p
    m = wp.cross(dg1, g2) + wp.cross(g1, dg2)
    detJ = wp.length(wp.cross(g1, g2))
    c = (m - wp.dot(nu, m) * nu) / detJ
    w = (-g * knmult) * c + dx1 - dx2
    Pw = w - wp.dot(nu, w) * nu
    norm = wp.length(Pw)
    h0 = slip_tol * wp.sqrt(detJ)
    dh = wp.sqrt(norm * norm + h0 * h0)
    s1 = vec3d(wp.float64(0.0))
    if dh > wp.float64(0.0):
        s1 = Pw / dh
    else:
        w = vec3d(wp.float64(0.0))
    return s1, dh, w


@wp.kernel
def add_forces(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    u_prev: wp.array(dtype=vec3d),  # the displacements of the last converged state
    active: wp.array(dtype=wp.int32),  # indices 4 f + j of the points with a secondary facet
    facets: wp.array(dtype=wp.vec4i),
    H: wp.array(dtype=wp.vec4d),
    Gr: wp.array(dtype=wp.vec4d),
    Gs: wp.array(dtype=wp.vec4d),
    weight: wp.array(dtype=wp.float64),
    targets: wp.array(dtype=wp.vec4i),
    gap: wp.array(dtype=wp.float64),
    normal: wp.array(dtype=vec3d),
    prev_hit: wp.array(dtype=wp.int32),  # the anchors: facet and coordinates at the last converged state
    prev_where: wp.array(dtype=wp.vec2d),
    tension: int,
    penalty: wp.array(dtype=wp.float64),
    factor: wp.array(dtype=wp.float64),
    eps_facet: wp.array(dtype=wp.float64),
    mu: wp.float64,
    knmult: wp.float64,
    slip_tol: wp.float64,
    offset: wp.float64,
    hit: wp.array(dtype=wp.int32),  # in: the projection of the update; out: the anchor's facet where a point sticks
    where: wp.array(dtype=wp.vec2d),
    stick: wp.array(dtype=wp.int32),
    residual: wp.array(dtype=vec3d),
    pressure: wp.array(dtype=wp.float64),
):
    """residual += the forces of every point in contact, by
    FESlidingElasticInterface::ContactTraction: the trial state, then stick
    or slip (module docstring)."""
    p = active[wp.tid()]
    f = p / 4
    j = p - 4 * f
    stick[p] = 0
    if hit[p] < 0:
        return
    eps = penalty[0] * factor[0] * eps_facet[f]
    nu = normal[p]
    r = vec3d(wp.float64(0.0))
    g1 = vec3d(wp.float64(0.0))
    g2 = vec3d(wp.float64(0.0))
    for k in range(4):
        x = _corner(X, u, facets[f], k)
        r += H[j][k] * x
        g1 += Gr[j][k] * x
        g2 += Gs[j][k] * x
    Jw = wp.length(wp.cross(g1, g2)) * weight[j]
    t = vec3d(wp.float64(0.0))
    pn = wp.float64(0.0)
    sticks = int(0)
    if prev_hit[p] >= 0:
        # "assume stick and calculate the trial traction"
        dg = _on(X, u, targets[prev_hit[p]], prev_where[p]) - r - offset * nu
        t = eps * dg
        tn = wp.dot(t, nu)
        ts = wp.length(t - tn * nu)
        if tn < wp.float64(0.0) and ts < mu * wp.abs(tn):
            sticks = int(1)
            pn = -tn
    if sticks == 1:
        stick[p] = 1
        # "store the previous values as the current"
        hit[p] = prev_hit[p]
        where[p] = prev_where[p]
    else:
        pn = eps * gap[p]
        if tension == 0 and pn <= wp.float64(0.0):
            return
        if pn == wp.float64(0.0):
            return
        s1, _dh, _w = _slip_tangent(X, u, u_prev, facets[f], H[j], Gr[j], Gs[j], targets[hit[p]], where[p], gap[p], nu, knmult, slip_tol)  # fmt: skip
        t = (-pn) * (nu + mu * s1)
    pressure[p] = pn
    force = Jw * t
    Hm = _quad_shape(where[p][0], where[p][1])
    tq = targets[hit[p]]
    for k in range(4):
        wp.atomic_add(residual, facets[f][k], H[j][k] * force)
        wp.atomic_sub(residual, tq[k], Hm[k] * force)


@wp.kernel
def stiffness(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    u_prev: wp.array(dtype=vec3d),
    active: wp.array(dtype=wp.int32),
    facets: wp.array(dtype=wp.vec4i),
    H: wp.array(dtype=wp.vec4d),
    Gr: wp.array(dtype=wp.vec4d),
    Gs: wp.array(dtype=wp.vec4d),
    weight: wp.array(dtype=wp.float64),
    targets: wp.array(dtype=wp.vec4i),
    hit: wp.array(dtype=wp.int32),  # as the last residual left them
    where: wp.array(dtype=wp.vec2d),
    stick: wp.array(dtype=wp.int32),
    gap: wp.array(dtype=wp.float64),
    normal: wp.array(dtype=vec3d),
    tension: int,
    penalty: wp.array(dtype=wp.float64),
    factor: wp.array(dtype=wp.float64),
    eps_facet: wp.array(dtype=wp.float64),
    mu: wp.float64,
    knmult: wp.float64,
    slip_tol: wp.float64,
    offset: wp.float64,
    base: int,
    nodes: int,  # 8: the nodes of the two facets. An argument, so that the loops over them stay loops in the compiled kernel
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    vals: wp.array(dtype=mat33d),
):
    """64 blocks per point in contact: the stick and the slip branch of
    FESlidingElasticInterface::StiffnessMatrix, with FEBio's names."""
    a = wp.tid()
    p = active[a]
    f = p / 4
    j = p - 4 * f
    start = base + 64 * a
    facet = facets[f]
    zero = mat33d(wp.float64(0.0))
    identity = wp.identity(n=3, dtype=wp.float64)
    if hit[p] < 0:
        for i in range(nodes * nodes):
            rows[start + i] = facet[0]
            cols[start + i] = facet[0]
            vals[start + i] = zero
        return
    tq = targets[hit[p]]
    eps = penalty[0] * factor[0] * eps_facet[f]
    nu = normal[p]
    g = gap[p]
    r = vec3d(wp.float64(0.0))
    g1 = vec3d(wp.float64(0.0))
    g2 = vec3d(wp.float64(0.0))
    g1p = vec3d(wp.float64(0.0))
    g2p = vec3d(wp.float64(0.0))
    for k in range(4):
        x = _corner(X, u, facet, k)
        xp = _corner(X, u_prev, facet, k)
        r += H[j][k] * x
        g1 += Gr[j][k] * x
        g2 += Gs[j][k] * x
        g1p += Gr[j][k] * xp
        g2p += Gs[j][k] * xp
    detJ = wp.length(wp.cross(g1, g2))
    w = weight[j]
    Hm = _quad_shape(where[p][0], where[p][1])
    Gmr = _quad_shape_r(where[p][1])
    Gms = _quad_shape_s(where[p][0])
    live = int(1)
    # Quantities of the two branches; those of the branch not taken stay zero.
    t = vec3d(wp.float64(0.0))
    tn = wp.float64(0.0)
    Ttb = zero
    B = zero
    T = zero
    L1 = zero
    Sh1Nh1 = zero
    N1 = wp.outer(nu, nu)
    s1 = vec3d(wp.float64(0.0))
    c = vec3d(wp.float64(0.0))
    n = nu
    c1 = vec3d(wp.float64(0.0))  # gmcnt[0]
    c2 = vec3d(wp.float64(0.0))  # gmcnt[1]
    k1 = vec3d(wp.float64(0.0))  # gscnt[0]
    k2 = vec3d(wp.float64(0.0))  # gscnt[1]
    a00 = wp.float64(0.0)
    a01 = wp.float64(0.0)
    a10 = wp.float64(0.0)
    a11 = wp.float64(0.0)
    dg1 = g1 - g1p
    dg2 = g2 - g2p
    if stick[p] == 1:
        t = eps * (_on(X, u, tq, where[p]) - r - offset * nu)
    else:
        pn = eps * g
        if (tension == 0 and pn <= wp.float64(0.0)) or pn == wp.float64(0.0):
            live = int(0)
        tn = -pn
        dh = wp.float64(0.0)
        dr = vec3d(wp.float64(0.0))
        s1, dh, dr = _slip_tangent(X, u, u_prev, facet, H[j], Gr[j], Gs[j], tq, where[p], g, nu, knmult, slip_tol)
        hd = wp.float64(0.0)
        if dh != wp.float64(0.0):
            hd = wp.float64(1.0) / dh
        # covariant vectors of the secondary facet at (r, s), and A = gscov . gmcov
        m1 = vec3d(wp.float64(0.0))
        m2 = vec3d(wp.float64(0.0))
        for k in range(4):
            y = _corner(X, u, tq, k)
            m1 += Gmr[k] * y
            m2 += Gms[k] * y
        A00 = wp.dot(g1, m1)
        A01 = wp.dot(g1, m2)
        A10 = wp.dot(g2, m1)
        A11 = wp.dot(g2, m2)
        dA = A00 * A11 - A01 * A10
        a00 = A11 / dA
        a01 = -A01 / dA
        a10 = -A10 / dA
        a11 = A00 / dA
        if knmult == wp.float64(0.0):
            # "true contravariant basis vectors when gap = 0"
            s11 = wp.dot(g1, g1)
            s12 = wp.dot(g1, g2)
            s22 = wp.dot(g2, g2)
            ds = s11 * s22 - s12 * s12
            k1 = (s22 * g1 - s12 * g2) / ds
            k2 = (s11 * g2 - s12 * g1) / ds
            b11 = wp.dot(m1, m1)
            b12 = wp.dot(m1, m2)
            b22 = wp.dot(m2, m2)
            db = b11 * b22 - b12 * b12
            c1 = (b22 * m1 - b12 * m2) / db
            c2 = (b11 * m2 - b12 * m1) / db
            n = wp.normalize(wp.cross(c1, c2))
        else:
            # "approximate contravariant basis vectors when gap != 0"
            c1 = a00 * g1 + a01 * g2
            c2 = a10 * g1 + a11 * g2
            k1 = a00 * m1 + a10 * m2
            k2 = a01 * m1 + a11 * m2
            n = -nu
        Nh1 = identity - N1
        Nb1 = identity - knmult * (wp.outer(g1, k1) + wp.outer(g2, k2))
        Nb1nu = Nb1 * nu
        Nt1 = wp.outer(nu, Nb1nu)
        S1 = wp.outer(s1, nu)
        Sh1 = hd * (identity - wp.outer(s1, s1))
        Sb1 = wp.outer(s1, Nb1nu)
        m = wp.cross(dg1, g2) + wp.cross(g1, dg2)
        Sh1Nh1 = Sh1 * Nh1
        c = (Sh1Nh1 * m) / detJ
        Mg = (wp.dot(nu, m) * identity + wp.outer(nu, m)) / detJ
        B = knmult * wp.outer(c, Nb1nu) - Sh1Nh1
        R = wp.dot(nu, dr) * identity + wp.outer(nu, dr)
        L1 = Sh1 * (((-g * knmult) * (Nh1 * Mg - identity) + R) * Nh1)
        T = N1 + mu * S1
        Ttb = Nt1 + mu * Sb1
    Jw = detJ * w
    for row in range(nodes):
        node_row = facet[0]
        N_row = wp.float64(0.0)
        if row < 4:
            node_row = facet[row]
            N_row = H[j][row]
        else:
            node_row = tq[row - 4]
            N_row = -Hm[row - 4]
        for col in range(nodes):
            node_col = facet[0]
            N_col = wp.float64(0.0)
            if col < 4:
                node_col = facet[col]
                N_col = H[j][col]
            else:
                node_col = tq[col - 4]
                N_col = -Hm[col - 4]
            block = zero
            if live == 1 and stick[p] == 1:
                # a. the I term, and b. the A term: As = t (Ac nu)^T
                block = (eps * Jw * N_row * N_col) * identity
                if col < 4:
                    Acnu = (Gr[j][col] * wp.cross(g2, nu) - Gs[j][col] * wp.cross(g1, nu)) / detJ
                    block -= (Jw * N_row) * wp.outer(t, Acnu)
            elif live == 1:
                # a. the N x N term
                block = (Jw * N_row * N_col) * (eps * Ttb + (mu * tn) * B)
                if col < 4:
                    # b. the Na, Nb term: As + mu (Pc - Jc)
                    mc = Gr[j][col] * k1 + Gs[j][col] * k2
                    Ac = (Gr[j][col] * wp.skew(g2) - Gs[j][col] * wp.skew(g1)) / detJ
                    Ab = (Gr[j][col] * wp.skew(dg2) - Gs[j][col] * wp.skew(dg1)) / detJ
                    N1mc = wp.dot(nu, mc) * nu
                    Acnu = Ac * nu
                    Pc = wp.outer(s1, knmult * N1mc - Acnu) + (-g * knmult) * wp.outer(c, N1mc + Acnu)
                    As = Ac + knmult * (wp.outer(nu, mc) * N1)
                    Jc = L1 * Ac - (-g * knmult) * (Sh1Nh1 * Ab)
                    block += (tn * Jw * N_row) * (As + mu * (Pc - Jc))
                if row >= 4:
                    # c. the Nc, Nd term: Pb = n mb^T - mu s1 mb^T
                    mb = Gmr[row - 4] * c1 + Gms[row - 4] * c2
                    block -= (tn * Jw * N_col) * (wp.outer(n, mb) - mu * wp.outer(s1, mb))
                    if col < 4:
                        # the Gbc term
                        Gbc = (
                            a00 * Gmr[row - 4] * Gr[j][col]
                            + a01 * Gmr[row - 4] * Gs[j][col]
                            + a10 * Gms[row - 4] * Gr[j][col]
                            + a11 * Gms[row - 4] * Gs[j][col]
                        ) * (-g * knmult)
                        block -= (Gbc * tn * Jw) * T
            rows[start + 8 * row + col] = node_row
            cols[start + 8 * row + col] = node_col
            vals[start + 8 * row + col] = block
