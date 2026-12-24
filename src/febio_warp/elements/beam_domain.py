# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FEBio's geometrically exact beam, `linear-beam`, on line2 and line3 elements.

Design note: docs/design/beams.md.

FEBio counterpart
    FEElasticBeamDomain and FEElasticBeamMaterial, with the beam parts of
    FESolidSolver2 (UpdateKinematics, UpdateIncrements, Update).
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEElasticBeamDomain.cpp
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEElasticBeamMaterial.cpp
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FESolidSolver2.cpp
    Read at commit e4df3f8.

The element, as FEBio has it
    Unknowns at a node: the displacement and a rotation vector. Elements of
    two nodes (line2) or three (line3: the two ends, then the middle), two
    Gauss points each (FE_BEAM2G2, FE_BEAM3G2). An element is straight in
    the reference configuration: L0 is the distance of its ends and
    dS/dr = L0 / 2 (FEElasticBeamDomain::Init). Its frame Q = [E1 E2 E3] has
    E3 along the element, E2 = E3 x (0, 1, 0) if |E3 . x| > 0.5, else
    E3 x (1, 0, 0), normalized, and E1 = E2 x E3.

    At an integration point, with R the rotation of the cross section,
    x the current position and S the arc length of the reference:

        G0    = dx/dS                      (spatial)
        Gamma = R^T G0 - E3                (material strain)
        Kappa = R^T k                      (material curvature; k spatial)
        N     = Q diag(G A1, G A2, E A) Q^T Gamma
        M     = Q diag(E I1, E I2, G (I1 + I2)) Q^T Kappa
        t = R N,  m = R M                  (spatial stress and stress couple)

    Internal force at node a, with H_a the shape function and
    G_a = dH_a/dS (ElementInternalForces):

        force   integral of  G_a t
        moment  integral of  G_a m - H_a (G0 x t)

    Stiffness (ElementStiffnessMatrix), 6 x 6 per node pair, with
    c1 = R Q D1 Q^T R^T, c2 = R Q D2 Q^T R^T, S = skew(G0):

        uu   G_a G_b c1
        ur   G_a H_b c1 S - G_a H_b skew(t)
        ru  -H_a G_b S c1 + H_a G_b skew(t)
        rr  -H_a H_b S c1 S + G_a G_b c2
             + H_a H_b (t (x) G0 - (t . G0) 1) - G_a H_b skew(m)

    It is not symmetric away from equilibrium.

The rotation and the curvature (IncrementalUpdate)
    The rotation of a point is not interpolated from the nodal rotation
    vectors. For the increment of an iterate, with nodal rotation increments
    dr_a, the point takes dr = sum H_a dr_a and dr' = sum G_a dr_a, and

        R = exp(dr) R_i R_p
        k = T(dr) dr' + exp(dr) k_n

    with R_p the rotation at the last converged time step, R_i what the
    accepted iterates of this time step have added, k_n the curvature at the
    last accepted iterate and

        T(dr) dr' = g1 dr' + (1 - g1) (e . dr') e + (g2^2 / 2) dr x dr',
        g1 = sin(a) / a,  g2 = sin(a / 2) / (a / 2),  a = |dr|,  e = dr / a.

    When the iterate is accepted (FEBio's finalFlag) the point keeps
    R_i = exp(dr) R_i and k_n = k. At the start of a time step
    (FEElasticBeamMaterialPoint::Update) R_p = R and R_i = 1. So a point has
    history, and its state depends on the sequence of increments, which is
    why the Newton loop calls `incremental_update` and why the term is not
    ready for the adjoint (docs/design/beams.md, section 6).

    A node whose three rotation components are all constrained takes, in the
    first iteration of a time step, the increment log(Q_p^T Q_t) from its
    old rotation vector to its new one (a prescribed rotation).

Same as FEBio
    All of the above. Rotations are kept as matrices here and as quaternions
    in FEBio; the products are the same.

Dynamic steps
    FEElasticBeamDomain::UpdateElement, ElementInertialForce and
    ElementMassMatrix. The translational inertia is rho A a, with the
    consistent mass rho A H_a H_b, a number per pair of displacement
    entries, which the system applies as it does the mass of every other
    domain (`mass_coefficients`). The rotational inertia is the domain's
    own: with w and alpha the angular velocity and acceleration of the
    nodes (spatial; the `v` and `a` of their rotation entries,
    analysis/dynamics.py) interpolated to the point, and
    I = R I0 R^T, I0 = rho (I1 E1 E1 + I2 E2 E2 + (I1 + I2) E3 E3),

        rate of angular momentum   h' = I alpha + w x (I w)
        moment at node a           -integral of H_a h'

    and FEBio's tangent of it, in the rotation blocks,

        H_a H_b [ -R skew(I0 A + W x I0 W)
                  + R (I0 - dt gamma skew(I0 W) + dt gamma skew(W) I0)
                    / (beta dt^2) ] R_p^T T(r_i)

        W = R^T w,  A = R^T alpha,
        T(r) = e e^T + (1 - e e^T) (th / 2) / tan(th / 2) - skew(r) / 2,

    with r_i the rotation vector of R_i, th its length and e its axis. For
    the initial accelerations FEBio takes the same expression with
    1 / (beta dt^2) and dt gamma set to 1, which at rest is I0.

Not built here
    A body force that varies over the beam. A constant one acts through the
    row sums of the translational mass, as for every other domain
    (loads/body_force.py).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp

from ..assembly.system import BlockTangent, State, Term
from ..materials.status import NON_FINITE, OK

f64 = wp.float64
vec3d = wp.vec3d
mat33d = wp.mat33d

TYPE = "linear-beam"
#: FEBio's parameters of the material, in the order of the device array.
PARAMETERS = ("density", "E", "G", "A", "A1", "A2", "I1", "I2")
ELEMENTS = {"line2": 2, "line3": 3}
#: FEBio's plot variables of a beam part, each one vector per element.
PLOT_VARIABLES = ("beam stress", "beam stress couple", "beam strain", "beam curvature")
POINTS = 2  # FE_BEAM2G2 and FE_BEAM3G2
MAX_NODES = 3
_GAUSS = 1.0 / np.sqrt(3.0)


@wp.kernel
def _section_in_use(
    params: wp.array(dtype=f64),
    factors: wp.array(dtype=f64),
    release: wp.array(dtype=f64),
    released: int,
    radius: wp.array(dtype=f64),
    round_wire: int,
    live: wp.array(dtype=f64),
):
    """live = the beam parameters in use: density, E, G, A, A1, A2, I1, I2. With
    `round_wire`, A = A1 = A2 = pi r^2 and I1 = I2 = pi r^4 / 4. Each is times
    its load curve, and E and G times `release` when `released`."""
    i = wp.tid()
    value = params[i]
    if round_wire != 0 and i >= 3:  # A, A1, A2, I1, I2 of a round wire
        r2 = radius[0] * radius[0]
        if i <= 5:
            value = f64(wp.pi) * r2
        else:
            value = f64(wp.pi) * r2 * r2 / f64(4.0)
    value = value * factors[i]
    if released != 0 and (i == 1 or i == 2):  # E and G
        value = value * release[0]
    live[i] = value


class SectionCurves:
    """FEBio's load curve on a parameter of the section (`<E lc="1">`), and
    the release of the simple nitinol level.

    FESolver::InitStep calls FEModel::EvaluateLoadParameters before every
    time step: a parameter with a load curve is set to the value of the
    input times the curve at the time being solved, and the material reads
    it in every evaluation after that. The section of FEElasticBeamMaterial
    is total (N = E A Gamma), so a step in E acts on the whole strain at
    once. Here the values of the input stay the parameter array, with its
    gradient, and `live` is that array times the curve values, formed by a
    kernel in `update` (on the tape of a reverse pass, so a gradient reaches
    the values of the input). Without curves `live` is the array itself.

    A curve on the density is refused, and on A, I1 or I2 in a dynamic
    analysis: the mass reads the input's values, not `live` (analysis/steps.py,
    `beam_coverage`).

    A round wire (`set_wire_radius`, nitinol.round_wire): A, A1, A2, I1
    and I2 follow one radius, a parameter with a gradient.

    The release (`set_release`, materials/models/nitinol.py,
    `effective_modulus_nitinol_beam`): after `release_time` E and G are
    multiplied by `release_factor`, which is an array of its own, a
    parameter with a gradient on a beam that has them. FEBio's form is a
    STEP load curve with the points (release_time, 1) and (any later time,
    factor) on E and on G: the same numbers.
    """

    release = None
    release_time = 0.0
    radius = None

    def _make_live(self) -> None:
        if self.curves or self.release is not None or self.radius is not None:
            grad = getattr(self.params, "requires_grad", False)
            self.live = wp.zeros(len(PARAMETERS), dtype=f64, device=self.device, requires_grad=grad)
            self._factors = wp.ones(len(PARAMETERS), dtype=f64, device=self.device)
            self._no_release = wp.ones(1, dtype=f64, device=self.device)
            self._no_radius = wp.zeros(1, dtype=f64, device=self.device)
        else:
            self.live = self.params

    def set_curves(self, curves: dict) -> None:
        """curves: index in `PARAMETERS` -> load controller."""
        self.curves = dict(curves)
        self._make_live()

    def set_release(self, release_time: float, release_factor: float) -> None:
        """E and G times `release_factor` at every time after `release_time`."""
        grad = getattr(self.params, "requires_grad", False)
        self.release_time = float(release_time)
        self.release = wp.array([float(release_factor)], dtype=f64, device=self.device, requires_grad=grad)
        self._make_live()

    def set_wire_radius(self, radius: float) -> None:
        """A round wire: A = A1 = A2 = pi r^2 and I1 = I2 = pi r^4 / 4 from
        `radius`, an array of its own (a parameter with a gradient on a beam
        that has them). The five values of the input are replaced by those
        of the radius, also where the mass reads them."""
        grad = getattr(self.params, "requires_grad", False)
        r = float(radius)
        self.radius = wp.array([r], dtype=f64, device=self.device, requires_grad=grad)
        values = self.params.numpy().copy()
        values[3:6] = np.pi * r**2
        values[6:8] = np.pi * r**4 / 4.0
        self.params.assign(values)
        self._make_live()

    def section_at(self, time: float) -> None:
        if not self.curves and self.release is None and self.radius is None:
            return
        factors = np.ones(len(PARAMETERS))
        for i, curve in self.curves.items():
            factors[i] = curve.value(time)
        self._factors.assign(factors)
        released = self.release is not None and time > self.release_time
        wp.launch(
            _section_in_use,
            dim=len(PARAMETERS),
            inputs=[
                self.params,
                self._factors,
                self.release if released else self._no_release,
                int(released),
                self._no_radius if self.radius is None else self.radius,
                int(self.radius is not None),
            ],
            outputs=[self.live],
            device=self.device,
        )


def shape_functions(nodes: int) -> tuple:
    """(H, Hr): values and derivatives with respect to r of the shape
    functions at the two Gauss points, (2, nodes) each. line3 in FEBio's
    order: the ends, then the middle (FELine3)."""
    r = np.array([-_GAUSS, _GAUSS])
    if nodes == 2:
        H = np.stack([0.5 * (1 - r), 0.5 * (1 + r)], axis=1)
        Hr = np.stack([np.full(2, -0.5), np.full(2, 0.5)], axis=1)
    elif nodes == 3:
        H = np.stack([0.5 * r * (r - 1), 0.5 * r * (r + 1), 1 - r * r], axis=1)
        Hr = np.stack([r - 0.5, r + 0.5, -2 * r], axis=1)
    else:
        raise ValueError("a beam element has two or three nodes")
    return H, Hr


def element_frames(X: np.ndarray) -> tuple:
    """(L0, Q): reference length and frame [E1 E2 E3] (columns) of each
    element, from its first two nodes, which are its ends
    (FEElasticBeamDomain::Init).

    Args:
        X: (E, nodes, 3) reference positions.
    """
    X = np.asarray(X, dtype=np.float64)
    axis = X[:, 1] - X[:, 0]
    L0 = np.linalg.norm(axis, axis=1)
    E3 = axis / L0[:, None]
    near_x = np.abs(E3[:, 0]) > 0.5
    other = np.where(near_x[:, None], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0])
    E2 = np.cross(E3, other)
    E2 /= np.linalg.norm(E2, axis=1)[:, None]
    E1 = np.cross(E2, E3)
    return L0, np.stack([E1, E2, E3], axis=2)


@wp.func
def rotation_from_vector(v: vec3d) -> mat33d:
    """exp of the skew matrix of v (Rodrigues), the identity for v = 0."""
    a = wp.length(v)
    one = wp.identity(n=3, dtype=f64)
    if a == f64(0.0):
        return one
    K = wp.skew(v / a)
    return one + wp.sin(a) * K + (f64(1.0) - wp.cos(a)) * (K * K)


@wp.func
def vector_from_rotation(R: mat33d) -> vec3d:
    """The rotation vector of a rotation matrix, with an angle in [0, pi]."""
    w = vec3d(R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1])
    s = f64(0.5) * wp.length(w)  # sin of the angle
    c = f64(0.5) * (R[0, 0] + R[1, 1] + R[2, 2] - f64(1.0))  # its cosine
    angle = wp.atan2(s, c)
    if s > f64(1.0e-12):
        return w * (angle / (f64(2.0) * s))
    if c > f64(0.0):
        return f64(0.5) * w  # near the identity
    # An angle near pi: the axis from the symmetric part, R + 1 = 2 e e^T.
    d = vec3d(R[0, 0] + f64(1.0), R[1, 1] + f64(1.0), R[2, 2] + f64(1.0))
    e = vec3d()
    if d[0] >= d[1] and d[0] >= d[2]:
        e = vec3d(d[0], R[0, 1], R[0, 2])
    elif d[1] >= d[2]:
        e = vec3d(R[1, 0], d[1], R[1, 2])
    else:
        e = vec3d(R[2, 0], R[2, 1], d[2])
    return wp.normalize(e) * angle


@wp.func
def compose_rotation_vectors(a: vec3d, b: vec3d) -> vec3d:
    """The rotation vector of the rotation a after the rotation b, as FEBio
    computes it for the nodal rotation of a beam: (quatd(a) * quatd(b))
    .GetRotationVector(), with quatd(v) = (cos(|v| / 2), sin(|v| / 2) v / |v|)
    and GetRotationVector = (x, y, z) / |(x, y, z)| times the angle
    2 atan2(|(x, y, z)|, w) (FECore/quatd.h).

    The angle that comes out is in [0, 2 pi], and the sign of the quaternion
    is kept, so a total turn theta between 2 pi and 4 pi comes out as
    theta - 4 pi about the same axis. FEBio's nodal rotation of a beam that
    is rolled up more than once is therefore not the angle turned: suite
    problem bt02 has it."""
    la = wp.length(a)
    lb = wp.length(b)
    wa = wp.cos(f64(0.5) * la)
    wb = wp.cos(f64(0.5) * lb)
    va = vec3d()
    vb = vec3d()
    if la > f64(0.0):
        va = (wp.sin(f64(0.5) * la) / la) * a
    if lb > f64(0.0):
        vb = (wp.sin(f64(0.5) * lb) / lb) * b
    w = wa * wb - wp.dot(va, vb)
    v = wa * vb + wb * va + wp.cross(va, vb)
    lv = wp.length(v)
    if lv == f64(0.0):
        return vec3d()
    return v * (f64(2.0) * wp.atan2(lv, w) / lv)


@wp.kernel
def _incremental_update(
    nodes: int,
    emap: wp.array2d(dtype=wp.int32),  # (E, 2 nodes): displacement entries, then rotation entries
    H: wp.array2d(dtype=f64),
    Hr: wp.array2d(dtype=f64),
    L0: wp.array(dtype=f64),
    du: wp.array(dtype=vec3d),  # the increment of the iterate, per entry
    scale: f64,  # the fraction of it that is tried
    first: int,  # 1 in the first iteration of a time step
    free: wp.array(dtype=vec3d),
    u_before: wp.array(dtype=vec3d),  # the entries at the start of the time step
    u_now: wp.array(dtype=vec3d),  # the entries with the prescribed values of this time
    final: int,
    Rp: wp.array2d(dtype=mat33d),
    Ri: wp.array2d(dtype=mat33d),
    kn: wp.array2d(dtype=vec3d),
    R: wp.array2d(dtype=mat33d),
    k: wp.array2d(dtype=vec3d),
):
    """FEElasticBeamDomain::IncrementalUpdate for one element."""
    e = wp.tid()
    J = f64(0.5) * L0[e]
    for q in range(POINTS):
        dr = vec3d()
        drdS = vec3d()
        for a in range(nodes):
            entry = emap[e, nodes + a]
            d = scale * du[entry]
            constrained = free[entry][0] == f64(0.0) and free[entry][1] == f64(0.0) and free[entry][2] == f64(0.0)
            if constrained:
                d = vec3d()
                if first == 1:
                    # A prescribed rotation: from the old rotation vector
                    # to the new one, as a rotation.
                    Qp = rotation_from_vector(u_before[entry])
                    Qt = rotation_from_vector(u_now[entry])
                    d = vector_from_rotation(wp.transpose(Qp) * Qt)
            dr += H[q, a] * d
            drdS += (Hr[q, a] / J) * d
        dR = rotation_from_vector(dr)
        R[e, q] = dR * Ri[e, q] * Rp[e, q]
        angle = wp.length(dr)
        g1 = f64(1.0)
        g2 = f64(1.0)
        axis = vec3d()
        if angle != f64(0.0):
            g1 = wp.sin(angle) / angle
            g2 = wp.sin(f64(0.5) * angle) / (f64(0.5) * angle)
            axis = dr / angle
        w1 = g1 * drdS + ((f64(1.0) - g1) * wp.dot(axis, drdS)) * axis + (f64(0.5) * g2 * g2) * wp.cross(dr, drdS)
        k[e, q] = w1 + dR * kn[e, q]
        if final == 1:
            Ri[e, q] = dR * Ri[e, q]
            kn[e, q] = k[e, q]


@wp.func
def _resultants(
    R: mat33d,
    Q: mat33d,
    G0: vec3d,
    k: vec3d,
    p: wp.array(dtype=f64),
):
    """Material strains and spatial resultants at a point
    (FEElasticBeamDomain::UpdateElement, FEElasticBeamMaterial::Stress)."""
    E3 = vec3d(Q[0, 2], Q[1, 2], Q[2, 2])
    Rt = wp.transpose(R)
    Gamma = Rt * G0 - E3
    Kappa = Rt * k
    Qt = wp.transpose(Q)
    g = Qt * Gamma
    c = Qt * Kappa
    # p: density, E, G, A, A1, A2, I1, I2
    N = Q * vec3d(p[2] * p[4] * g[0], p[2] * p[5] * g[1], p[1] * p[3] * g[2])
    M = Q * vec3d(p[1] * p[6] * c[0], p[1] * p[7] * c[1], p[2] * (p[6] + p[7]) * c[2])
    return Gamma, Kappa, R * N, R * M


@wp.kernel
def _update_points(
    nodes: int,
    emap: wp.array2d(dtype=wp.int32),
    Hr: wp.array2d(dtype=f64),
    L0: wp.array(dtype=f64),
    Q: wp.array(dtype=mat33d),
    X: wp.array2d(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    params: wp.array(dtype=f64),
    R: wp.array2d(dtype=mat33d),
    k: wp.array2d(dtype=vec3d),
    G0: wp.array2d(dtype=vec3d),
    Gamma: wp.array2d(dtype=vec3d),
    Kappa: wp.array2d(dtype=vec3d),
    t: wp.array2d(dtype=vec3d),
    m: wp.array2d(dtype=vec3d),
):
    """G0, Gamma, Kappa, t and m at the Gauss points of each element, from the
    displacement u and the rotation R and curvature k already updated
    (FEElasticBeamDomain::UpdateElement, without its dynamic terms)."""
    e = wp.tid()
    J = f64(0.5) * L0[e]
    for q in range(POINTS):
        g0 = vec3d()
        for a in range(nodes):
            g0 += (Hr[q, a] / J) * (X[e, a] + u[emap[e, a]])
        G0[e, q] = g0
        gamma, kappa, force, moment = _resultants(R[e, q], Q[e], g0, k[e, q], params)
        Gamma[e, q] = gamma
        Kappa[e, q] = kappa
        t[e, q] = force
        m[e, q] = moment


@wp.kernel
def _residual(
    nodes: int,
    emap: wp.array2d(dtype=wp.int32),
    H: wp.array2d(dtype=f64),
    Hr: wp.array2d(dtype=f64),
    L0: wp.array(dtype=f64),
    G0: wp.array2d(dtype=vec3d),
    t: wp.array2d(dtype=vec3d),
    m: wp.array2d(dtype=vec3d),
    residual: wp.array(dtype=vec3d),
):
    """residual -= internal force (FEBio's sign), ElementInternalForces."""
    e = wp.tid()
    J = f64(0.5) * L0[e]
    for q in range(POINTS):
        wJ = J  # Gauss weight 1
        for a in range(nodes):
            G = Hr[q, a] / J
            wp.atomic_sub(residual, emap[e, a], (G * wJ) * t[e, q])
            wp.atomic_sub(residual, emap[e, nodes + a], wJ * (G * m[e, q] - H[q, a] * wp.cross(G0[e, q], t[e, q])))


@wp.kernel
def _stiffness(
    nodes: int,
    H: wp.array2d(dtype=f64),
    Hr: wp.array2d(dtype=f64),
    L0: wp.array(dtype=f64),
    Q: wp.array(dtype=mat33d),
    params: wp.array(dtype=f64),
    R: wp.array2d(dtype=mat33d),
    G0: wp.array2d(dtype=vec3d),
    t: wp.array2d(dtype=vec3d),
    m: wp.array2d(dtype=vec3d),
    vals: wp.array(dtype=mat33d),
):
    """ElementStiffnessMatrix. Blocks of an element in the order
    ((2 nodes) i + j): rows and columns are the displacement entries of its
    nodes, then their rotation entries.

    The blocks at e (2 nodes)^2 are the element's own, so each is summed
    over the integration points in local matrices and assigned once: Warp's
    deterministic mode refuses an array that takes `+=` (an atomic sum) and
    a direct write in one kernel (docs/design/linear_solve.md, "Repeatability
    from run to run"). The terms of a block are summed in the order of the
    points, as FEBio's ElementStiffnessMatrix adds them; the frame of a point
    is computed again for each pair of nodes."""
    e = wp.tid()
    J = f64(0.5) * L0[e]
    width = 2 * nodes
    base = e * width * width
    one = wp.identity(n=3, dtype=f64)
    for a in range(nodes):
        for b in range(nodes):
            Kuu = mat33d()
            Kur = mat33d()
            Kru = mat33d()
            Krr = mat33d()
            for q in range(POINTS):
                wJ = J
                RQ = R[e, q] * Q[e]
                D1 = wp.diag(vec3d(params[2] * params[4], params[2] * params[5], params[1] * params[3]))
                D2 = wp.diag(vec3d(params[1] * params[6], params[1] * params[7], params[2] * (params[6] + params[7])))
                c1 = RQ * D1 * wp.transpose(RQ)
                c2 = RQ * D2 * wp.transpose(RQ)
                S = wp.skew(G0[e, q])
                St = wp.skew(t[e, q])
                Sm = wp.skew(m[e, q])
                P = wp.outer(t[e, q], G0[e, q]) - wp.dot(t[e, q], G0[e, q]) * one
                Ga = Hr[q, a] / J
                Ha = H[q, a]
                Gb = Hr[q, b] / J
                Hb = H[q, b]
                uu = (Ga * Gb) * c1
                ur = (Ga * Hb) * (c1 * S) - (Ga * Hb) * St
                ru = -(Ha * Gb) * (S * c1) + (Ha * Gb) * St
                rr = -(Ha * Hb) * (S * c1 * S) + (Ga * Gb) * c2 + (Ha * Hb) * P - (Ga * Hb) * Sm
                Kuu += wJ * uu
                Kur += wJ * ur
                Kru += wJ * ru
                Krr += wJ * rr
            vals[base + a * width + b] = Kuu
            vals[base + a * width + nodes + b] = Kur
            vals[base + (nodes + a) * width + b] = Kru
            vals[base + (nodes + a) * width + nodes + b] = Krr


@wp.func
def _material_inertia(Q: mat33d, p: wp.array(dtype=f64)) -> mat33d:
    """I0 = rho (I1 E1 E1 + I2 E2 E2 + (I1 + I2) E3 E3)."""
    return Q * wp.diag(vec3d(p[0] * p[6], p[0] * p[7], p[0] * (p[6] + p[7]))) * wp.transpose(Q)


@wp.kernel
def _inertial_residual(
    nodes: int,
    emap: wp.array2d(dtype=wp.int32),
    H: wp.array2d(dtype=f64),
    L0: wp.array(dtype=f64),
    Q: wp.array(dtype=mat33d),
    params: wp.array(dtype=f64),
    R: wp.array2d(dtype=mat33d),
    w_nodes: wp.array(dtype=vec3d),  # the entries' v: angular velocity at rotation entries
    alpha_nodes: wp.array(dtype=vec3d),  # the entries' a: angular acceleration there
    residual: wp.array(dtype=vec3d),
):
    """residual -= H_a (I alpha + w x I w) at the rotation entries
    (UpdateElement and ElementInertialForce; the translational part is the
    system's, through the mass blocks)."""
    e = wp.tid()
    J = f64(0.5) * L0[e]
    I0 = _material_inertia(Q[e], params)
    for q in range(POINTS):
        w = vec3d()
        alpha = vec3d()
        for a in range(nodes):
            w += H[q, a] * w_nodes[emap[e, nodes + a]]
            alpha += H[q, a] * alpha_nodes[emap[e, nodes + a]]
        inertia = R[e, q] * I0 * wp.transpose(R[e, q])
        dh = inertia * alpha + wp.cross(w, inertia * w)
        for a in range(nodes):
            wp.atomic_sub(residual, emap[e, nodes + a], (H[q, a] * J) * dh)


@wp.kernel
def _inertial_stiffness(
    nodes: int,
    emap: wp.array2d(dtype=wp.int32),
    H: wp.array2d(dtype=f64),
    L0: wp.array(dtype=f64),
    Q: wp.array(dtype=mat33d),
    params: wp.array(dtype=f64),
    R: wp.array2d(dtype=mat33d),
    Rp: wp.array2d(dtype=mat33d),
    Ri: wp.array2d(dtype=mat33d),
    w_nodes: wp.array(dtype=vec3d),
    alpha_nodes: wp.array(dtype=vec3d),
    h2bi: f64,  # 1 / (beta dt^2), or 1 for the initial accelerations
    hg: f64,  # dt gamma, or 1 for the initial accelerations
    vals: wp.array(dtype=mat33d),
):
    """vals += the rotational part of ElementMassMatrix, in the rotation
    blocks of the element: M22 H_a H_b J w at every integration point."""
    e = wp.tid()
    J = f64(0.5) * L0[e]
    width = 2 * nodes
    base = e * width * width
    one = wp.identity(n=3, dtype=f64)
    I0 = _material_inertia(Q[e], params)
    for q in range(POINTS):
        w = vec3d()
        alpha = vec3d()
        for a in range(nodes):
            w += H[q, a] * w_nodes[emap[e, nodes + a]]
            alpha += H[q, a] * alpha_nodes[emap[e, nodes + a]]
        Rt = R[e, q]
        ri = vector_from_rotation(Ri[e, q])
        theta = wp.length(ri)
        T = one
        if theta > f64(0.0):
            axis = ri / theta
            half = f64(0.5) * theta
            factor = f64(1.0)
            if half >= f64(1.0e-9):
                factor = half / wp.tan(half)  # 1 / (tan(x) / x)
            exe = wp.outer(axis, axis)
            T = exe + factor * (one - exe) - f64(0.5) * wp.skew(ri)
        W = wp.transpose(Rt) * w
        A = wp.transpose(Rt) * alpha
        Hs = wp.skew(I0 * A + wp.cross(W, I0 * W))
        IW = wp.skew(I0 * W)
        M22 = (-(Rt * Hs) + h2bi * (Rt * (I0 - hg * IW + hg * (wp.skew(W) * I0)))) * wp.transpose(Rp[e, q]) * T
        for a in range(nodes):
            for b in range(nodes):
                vals[base + (nodes + a) * width + nodes + b] += (H[q, a] * H[q, b] * J) * M22


@wp.kernel
def _fill_rows_cols(
    width: int,
    emap: wp.array2d(dtype=wp.int32),
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
):
    e, i, j = wp.tid()
    rows[(e * width + i) * width + j] = emap[e, i]
    cols[(e * width + i) * width + j] = emap[e, j]


@wp.kernel
def _all_finite(t: wp.array2d(dtype=vec3d), m: wp.array2d(dtype=vec3d), bad: wp.array(dtype=wp.int32)):
    e, q = wp.tid()
    if not (wp.isfinite(wp.length_sq(t[e, q])) and wp.isfinite(wp.length_sq(m[e, q]))):
        wp.atomic_add(bad, 0, 1)


class BeamDomain(SectionCurves, Term):
    """FEBio "linear-beam" on line2 or line3 elements.

    Args:
        name: Part name.
        element_type: "line2" or "line3".
        X: (E, nodes, 3) reference positions of the element nodes, in
            FEBio's order (for line3 the ends, then the middle).
        displacement_entries: (E, nodes) entries of `displacement`.
        rotation_entries: (E, nodes) entries of `rotation`.
        params: FEBio's material parameters in the order of `PARAMETERS`.
        n_entries: Number of entries of the field table.
        device: Warp device.
    """

    internal = True
    febio_type = TYPE
    #: The state of a point depends on the iterates that led to it, which a
    #: State does not hold: no gradient through this term yet
    #: (docs/design/beams.md, section 6).
    adjoint_ready = False
    #: The rotation entries of this part follow FEBio's rule of update for a
    #: beam node, composed and not added (assembly/system.py reads this; the
    #: invariant beam has True).
    additive_rotations = False
    #: What the points start a retried time step from: "febio", as a failed
    #: attempt left them, or "restored", the last converged state
    #: (`begin_time_step`; the choice `beam_retry` of build_system).
    retry_history = "febio"

    @property
    def rotation_entries(self) -> np.ndarray:
        """(E, nodes) the rotation entries of the elements."""
        return self.emap.numpy()[:, self.nodes :]

    def __init__(self, name, element_type, X, displacement_entries, rotation_entries, params, n_entries, device):
        self.name = name
        self.element_type = element_type
        self.device = device
        self.n = n_entries
        self.nodes = nodes = ELEMENTS[element_type]
        X = np.asarray(X, dtype=np.float64)
        self.count = E = len(X)
        dev = dict(device=device)
        H, Hr = shape_functions(nodes)
        L0, Q = element_frames(X)
        self.H = wp.array(H, dtype=f64, **dev)
        self.Hr = wp.array(Hr, dtype=f64, **dev)
        self.L0 = wp.array(L0, dtype=f64, **dev)
        self.Q = wp.array(Q, dtype=mat33d, **dev)
        self.X = wp.array(X, dtype=vec3d, **dev)
        self.emap = wp.array(
            np.concatenate([displacement_entries, rotation_entries], axis=1).astype(np.int32), dtype=wp.int32, **dev
        )
        self.params = wp.array(np.asarray(params, dtype=np.float64), dtype=f64, **dev)
        self.density = float(params[0])
        self.live, self.curves = self.params, {}  # the section in use (SectionCurves)
        identity = np.tile(np.eye(3), (E, POINTS, 1, 1))
        zeros3 = lambda: wp.zeros((E, POINTS), dtype=vec3d, **dev)
        # History of the points. `R` and `k` are those of the last update;
        # `Rp`, `Ri` and `kn` are FEBio's m_Rp, m_Ri and m_kn; the committed
        # pair is that of the last converged state (a restart starts from
        # it, and a rejected time step returns to it with `retry_history`
        # "restored").
        self.Rp = wp.array(identity, dtype=mat33d, **dev)
        self.Ri = wp.array(identity, dtype=mat33d, **dev)
        self.R = wp.array(identity, dtype=mat33d, **dev)
        self.kn, self.k = zeros3(), zeros3()
        self._committed_R = wp.array(identity, dtype=mat33d, **dev)
        self._committed_k = zeros3()
        self._identity = wp.array(identity, dtype=mat33d, **dev)
        # Point data of the last update.
        self.G0, self.Gamma, self.Kappa, self.t, self.m = zeros3(), zeros3(), zeros3(), zeros3(), zeros3()
        self._bad = wp.zeros(1, dtype=wp.int32, **dev)
        self.width = 2 * nodes
        self.block_count = E * self.width * self.width
        # For a dynamic step: the System the term is part of, for the time
        # integration of the step (set by analysis/steps.py), and the host
        # arrays the mass is made from.
        self.system = None
        self._H_host, self._L0_host = H, L0

    # -- Term ----------------------------------------------------------------

    def bind_blocks(self, rows, cols, vals) -> None:
        super().bind_blocks(rows, cols, vals)
        wp.launch(
            _fill_rows_cols,
            dim=(self.count, self.width, self.width),
            inputs=[self.width, self.emap],
            outputs=[rows, cols],
            device=self.device,
        )

    def begin_time_step(self) -> None:
        """FEElasticBeamMaterialPoint::Update, which FEBio calls at the
        start of a time step: the current rotation becomes R_p and the
        increment of the time step starts at the identity. The curvature of
        the last accepted iterate stays.

        After a converged time step the current rotation and curvature are
        those of the last converged state. After a failed one they are, with
        `retry_history` "febio", what the failed attempt left: FEBio does not
        write the beam's points to the dump it reads back, so the retried
        time step starts from them. With "restored" the points start every
        time step from the last converged state."""
        if self.retry_history == "restored":
            self._restore()
        wp.copy(self.Rp, self.R)
        wp.copy(self.Ri, self._identity)

    def incremental_update(self, du, scale, final, first, free, u_before, u_now) -> None:
        """The rotation and the curvature of the points for the increment
        `scale * du` of an iterate (FEElasticBeamDomain::IncrementalUpdate).
        With `final` the points keep it."""
        wp.launch(
            _incremental_update,
            dim=self.count,
            inputs=[
                self.nodes,
                self.emap,
                self.H,
                self.Hr,
                self.L0,
                du,
                f64(scale),
                int(bool(first)),
                free,
                u_before,
                u_now,
                int(bool(final)),
                self.Rp,
                self.Ri,
                self.kn,
            ],
            outputs=[self.R, self.k],
            device=self.device,
        )

    def update(self, state: State) -> int:
        self.section_at(state.time)
        wp.launch(
            _update_points,
            dim=self.count,
            inputs=[self.nodes, self.emap, self.Hr, self.L0, self.Q, self.X, state.u, self.live, self.R, self.k],
            outputs=[self.G0, self.Gamma, self.Kappa, self.t, self.m],
            device=self.device,
        )
        self._bad.zero_()
        wp.launch(
            _all_finite, dim=(self.count, POINTS), inputs=[self.t, self.m], outputs=[self._bad], device=self.device
        )
        return OK if int(self._bad.numpy()[0]) == 0 else NON_FINITE

    def residual(self, state: State, history: Any, out: wp.array) -> None:
        wp.launch(
            _residual,
            dim=self.count,
            inputs=[self.nodes, self.emap, self.H, self.Hr, self.L0, self.G0, self.t, self.m],
            outputs=[out],
            device=self.device,
        )
        if self._inertial(state):
            # A dynamic step: the rate of angular momentum of the sections.
            wp.launch(
                _inertial_residual,
                dim=self.count,
                inputs=[self.nodes, self.emap, self.H, self.L0, self.Q, self.live, self.R, state.v, state.a],
                outputs=[out],
                device=self.device,
            )

    def _inertial(self, state: State) -> bool:
        """A state of a dynamic step. A static step after a dynamic one has
        a velocity too (analysis/dynamics.py, `static_predictor`: FEBio's
        predictor runs in every analysis type, for the angular velocity of
        a beam node as well), but FEBio adds no inertial force there
        (FESolidSolver2 calls InertialForces in a dynamic analysis only)."""
        if state.v is None:
            return False
        return self.system is None or self.system.time_integration is not None

    def mass_coefficients(self) -> np.ndarray:
        """Consistent mass, one number per stiffness block in the order of
        the blocks: rho A integral of H_a H_b between the displacement
        entries of an element (FEElasticBeamDomain::ElementMassMatrix, M11),
        and zero where a rotation entry is involved. The rotational inertia
        is not a number times the identity and is the domain's own
        (`residual`, `linearize`, `add_initial_mass_blocks`)."""
        n, width = self.nodes, self.width
        rho_A = float(self.params.numpy()[0] * self.params.numpy()[3])
        per_length = np.einsum("qa,qb->ab", self._H_host, self._H_host)  # Gauss weight 1
        mass = np.zeros((self.count, width, width))
        mass[:, :n, :n] = rho_A * 0.5 * self._L0_host[:, None, None] * per_length[None]
        return mass.reshape(-1)

    def _add_inertial_stiffness(self, v, a, h2bi: float, hg: float) -> None:
        wp.launch(
            _inertial_stiffness,
            dim=self.count,
            inputs=[
                self.nodes,
                self.emap,
                self.H,
                self.L0,
                self.Q,
                self.live,
                self.R,
                self.Rp,
                self.Ri,
                v,
                a,
                f64(h2bi),
                f64(hg),
            ],
            outputs=[self.vals],
            device=self.device,
        )

    def add_initial_mass_blocks(self) -> None:
        """The rotational inertia in the mass matrix of the initial
        accelerations (System.mass_matrix): ElementMassMatrix at time zero,
        where FEBio sets 1 / (beta dt^2) and dt gamma to 1. At rest it is
        I0 H_a H_b in the rotation blocks."""
        zero = wp.zeros(self.n, dtype=vec3d, device=self.device)
        self._add_inertial_stiffness(zero, zero, 1.0, 1.0)

    def linearize(self, state: State, history: Any, exact: bool = False) -> BlockTangent:
        wp.launch(
            _stiffness,
            dim=self.count,
            inputs=[self.nodes, self.H, self.Hr, self.L0, self.Q, self.live, self.R, self.G0, self.t, self.m],
            outputs=[self.vals],
            device=self.device,
        )
        if self._inertial(state) and state.dt > 0.0:
            ti = self.system.time_integration
            self._add_inertial_stiffness(state.v, state.a, 1.0 / (ti.beta * state.dt**2), state.dt * ti.gamma)
        return BlockTangent(self.n, self.rows, self.cols, self.vals)

    def commit(self, trial_history: Any) -> None:
        wp.copy(self._committed_R, self.R)
        wp.copy(self._committed_k, self.kn)

    def rollback(self) -> None:
        """A failed time step: the points go back to the last converged
        state with `retry_history` "restored", and stay as the failed
        attempt left them with "febio" (`begin_time_step`)."""
        if self.retry_history == "restored":
            self._restore()

    def _restore(self) -> None:
        wp.copy(self.R, self._committed_R)
        wp.copy(self.k, self._committed_k)
        wp.copy(self.kn, self._committed_k)

    def restart_data(self) -> dict | None:
        """The rotation and the curvature of every integration point at the
        last converged state: the history of the beam, which a continued run
        starts from. (FEBio's FEElasticBeamMaterialPoint has no Serialize at
        e4df3f8, so its own restart does not carry them; nor does the dump of
        a failed time step, see `begin_time_step`.)"""
        return {"R": self._committed_R.numpy().copy(), "k": self._committed_k.numpy().copy()}

    def set_restart_data(self, data: dict | None, state: State) -> None:
        """The history of the converged `state`, as committed and as
        current; without data, that of the reference state."""
        if data is None:
            wp.copy(self._committed_R, self._identity)
            self._committed_k.zero_()
        else:
            self._committed_R.assign(np.asarray(data["R"], dtype=np.float64).reshape(self._committed_R.shape + (3, 3)))
            self._committed_k.assign(np.asarray(data["k"], dtype=np.float64).reshape(self._committed_k.shape + (3,)))
        self._restore()
        wp.copy(self.Rp, self._committed_R)
        wp.copy(self.Ri, self._identity)

    # -- beyond Term ---------------------------------------------------------

    def plot(self, variable: str) -> np.ndarray:
        """Host copy of a plot variable at the last update, (E, 3): the mean
        over the two integration points, as FEBio writes a beam variable
        (FEPlotBeamStress and the three after it in FEBioMechPlot.cpp):
        "beam stress" (t), "beam stress couple" (m), "beam strain"
        (R Gamma), "beam curvature" (R Kappa)."""
        if variable == "beam stress":
            return self.t.numpy().mean(axis=1)
        if variable == "beam stress couple":
            return self.m.numpy().mean(axis=1)
        # FEPlotBeamStrain and FEPlotBeamCurvature write R Gamma and
        # R Kappa: the material measures turned to the current frame.
        material = {"beam strain": self.Gamma, "beam curvature": self.Kappa}[variable].numpy()
        return np.einsum("eqij,eqj->eqi", self.R.numpy(), material).mean(axis=1)
