"""Eight-node trilinear brick: internal force, stiffness and stress.

One kernel serves two FEBio element types.

hex8 solid
    FEBio: FEElasticSolidDomain with the FEHex8G8 rule (2x2x2 Gauss).
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FEElasticSolidDomain.cpp

quad4 shell ("elastic-shell")
    FEBio: FEElasticShellDomain with the FEShellQuad4G8 rule.
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FEElasticShellDomain.cpp
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FESSIShellDomain.cpp
    A FEBio shell node carries a front-face displacement (x, y, z) and a
    back-face displacement (sx, sy, sz). The position inside the shell is
        x(r, s, t) = sum_i M_i(r, s) [ x_i - D_i (1 - t) / 2 ],
        D_i = d0_i + u_i - su_i,
    (FESSIShellDomain::CoBaseVectors), which is linear through the thickness
    between the back face (t = -1, at x_i - D_i) and the front face (t = +1).
    That is the trilinear brick whose nodes 0..3 are the back-face points and
    nodes 4..7 the front-face points. FEBio's shell gradients
        gradMu = (gradM (1 + t) + g3 M) / 2,  gradMd = (gradM (1 - t) - g3 M) / 2
    are the gradients of that brick's shape functions, and FEShellQuad4G8 uses
    the same eight points, in the same order, as FEHex8G8. So the shell is
    evaluated here as a brick; only the node and degree-of-freedom maps differ
    (compiled.py builds them).

Formulation (updated Lagrangian, as in FEBio):
    internal force   f_i   = int  sigma grad N_i  dv
    material part    K_ij  = int  grad N_i . c . grad N_j  dv      (vdotTdotv)
    geometric part   K_ij += int (grad N_i . sigma grad N_j) I dv

Degrees of freedom are ordered node by node: (node 0: x, y, z), (node 1: ...).
"""

import numpy as np
import warp as wp

from ..materials.status import NEGATIVE_JACOBIAN, NON_FINITE, OK

# Status codes written per element, shared with the material layer
# (materials/status.py). A kernel cannot throw; the host reads these after the
# launch and treats a failure as FEBio treats its NegativeJacobian exception.
# FEHex8G8 / FEShellQuad4G8 integration points, in FEBio's order.
# https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FECore/FEElementTraits.cpp
_A = 1.0 / np.sqrt(3.0)
GAUSS_POINTS = _A * np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ],
    dtype=np.float64,
)
GAUSS_WEIGHTS = np.ones(8, dtype=np.float64)

# Natural coordinates of the eight nodes, FEBio hex8 order.
NODE_RST = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ],
    dtype=np.float64,
)


def shape_values(points=GAUSS_POINTS):
    """N_i at each point: array of shape (points, 8)."""
    r, s, t = (np.asarray(points)[:, None, k] for k in range(3))
    return 0.125 * (1 + NODE_RST[None, :, 0] * r) * (1 + NODE_RST[None, :, 1] * s) * (1 + NODE_RST[None, :, 2] * t)


# FEPenta6G6 (FECore/FEElementTraits.cpp): the three points of the triangle
# at (1/6, 1/6), (2/3, 1/6), (1/6, 2/3), at t = -1/sqrt(3) and +1/sqrt(3)
# through the height, weight 1/6 each. Natural coordinates (r, s, t) with
# r, s >= 0, r + s <= 1 and t in [-1, 1]; the reference wedge has volume 1.
PENTA6_GAUSS_POINTS = np.array(
    [[r, s, t] for t in (-_A, _A) for r, s in ((1 / 6, 1 / 6), (2 / 3, 1 / 6), (1 / 6, 2 / 3))], dtype=np.float64
)
PENTA6_GAUSS_WEIGHTS = np.full(6, 1.0 / 6.0)


def penta6_shape_values(points=PENTA6_GAUSS_POINTS):
    """N_i at each point for FEBio's penta6 (FEPenta6::shape_fnc): nodes 0,
    1, 2 the triangle at t = -1 and 3, 4, 5 the one at t = +1, with
    N = (1 -+ t) / 2 times (1 - r - s, r, s). Array of shape (points, 6)."""
    r, s, t = (np.asarray(points, dtype=np.float64)[:, k] for k in range(3))
    triangle = np.stack([1 - r - s, r, s], axis=1)
    return np.concatenate([0.5 * (1 - t)[:, None] * triangle, 0.5 * (1 + t)[:, None] * triangle], axis=1)


def penta6_shape_derivatives(points=PENTA6_GAUSS_POINTS):
    """dN_i/d(r,s,t) at each point (FEPenta6::shape_deriv): (points, 6, 3)."""
    r, s, t = (np.asarray(points, dtype=np.float64)[:, k] for k in range(3))
    out = np.zeros((len(r), 6, 3))
    triangle = np.stack([1 - r - s, r, s], axis=1)  # (points, 3)
    d_triangle = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])  # d/dr, d/ds of the three
    for face, sign in ((0, -1.0), (1, 1.0)):
        half = 0.5 * (1 + sign * t)
        out[:, 3 * face : 3 * face + 3, :2] = half[:, None, None] * d_triangle[None]
        out[:, 3 * face : 3 * face + 3, 2] = 0.5 * sign * triangle
    return out


# FETet4G1 (FECore/FEElementTraits.cpp), FEBio's default rule for tet4
# (FEModelBuilder: m_ntet4 = FE_TET4G1): one point at the centroid,
# r = s = t = 1/4, with weight 1/6, the volume of the reference tetrahedron
# (r, s, t >= 0, r + s + t <= 1). It integrates a constant to the element
# volume, and the deformation gradient of a tet4 is one constant per element,
# so the internal force and the stiffness are exact with it. The mass is not:
# see `consistent_mass`.
TET4_GAUSS_POINTS = np.full((1, 3), 0.25)
TET4_GAUSS_WEIGHTS = np.full(1, 1.0 / 6.0)


def tet4_shape_values(points=TET4_GAUSS_POINTS):
    """N_i at each point for FEBio's tet4 (FETet4::shape_fnc,
    FECore/FESolidElementShape.cpp): N = (1 - r - s - t, r, s, t), in FEBio's
    node order. Array of shape (points, 4)."""
    r, s, t = (np.asarray(points, dtype=np.float64)[:, k] for k in range(3))
    return np.stack([1 - r - s - t, r, s, t], axis=1)


def tet4_shape_derivatives(points=TET4_GAUSS_POINTS):
    """dN_i/d(r,s,t) at each point (FETet4::shape_deriv): constants, the same
    at every point. Array of shape (points, 4, 3)."""
    d = np.array([[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    return np.repeat(d[None], len(np.asarray(points)), axis=0)


def element_tables(element: str) -> tuple:
    """(shape values (Q, n), shape derivatives (Q, n, 3), weights (Q,)) of an
    element the brick domain runs: "hex8" (FEHex8G8), "penta6" (FEPenta6G6)
    or "tet4" (FETet4G1), at FEBio's integration points in FEBio's order."""
    if element == "hex8":
        return shape_values(), shape_derivatives(), GAUSS_WEIGHTS
    if element == "penta6":
        return penta6_shape_values(), penta6_shape_derivatives(), PENTA6_GAUSS_WEIGHTS
    if element == "tet4":
        return tet4_shape_values(), tet4_shape_derivatives(), TET4_GAUSS_WEIGHTS
    raise KeyError(f"no tables for element {element!r}")


def consistent_mass(X, density: float, element: str = "hex8") -> np.ndarray:
    """Consistent mass of each element as (E, n, n) numbers (n = 8 for hex8,
    6 for penta6, 4 for tet4):
    m_ab = density * sum over points of N_a N_b det(J0) w, the block of a node
    pair being m_ab times the identity.

    FEElasticSolidDomain::MassMatrix for a hex8, and
    FEElasticShellDomain::ElementMassMatrix for a quad4 shell, whose shape
    functions M_i (1 +- eta) / 2 for the two faces are the eight of the brick
    the shell is run as here.

    tet4. FEBio integrates the mass at the points of the element's own rule
    (MassMatrix goes through FESolidDomain::LoadStiffness, a loop over the
    element's integration points with mp.m_shape and mp.m_J0), which for
    tet4 is the one point of FE_TET4G1. There every N_a is 1/4 and
    det(J0) w is the element volume V, so every entry of an element's mass
    is density V / 16. That is FEBio's mass, followed here, and not the
    textbook consistent mass of a linear tetrahedron (density V / 10 on the
    diagonal and density V / 20 off it), which needs a rule exact for
    quadratics. The row sums (density V / 4 per node) and the total are the
    same for both.
    """
    N, dN, weights = element_tables(element)  # (Q, n), (Q, n, 3), (Q,)
    J = np.einsum("eia,qib->eqab", np.asarray(X, dtype=np.float64), dN)
    w = np.linalg.det(J) * weights[None, :]  # (E, Q)
    return density * np.einsum("eq,qa,qb->eab", w, N, N)


def shape_derivatives(points=GAUSS_POINTS):
    """dN_i/d(r,s,t) at each point: array of shape (points, 8, 3)."""
    out = np.zeros((len(points), 8, 3))
    for q, (r, s, t) in enumerate(points):
        for i, (ri, si, ti) in enumerate(NODE_RST):
            out[q, i] = 0.125 * np.array(
                [
                    ri * (1 + si * s) * (1 + ti * t),
                    si * (1 + ri * r) * (1 + ti * t),
                    ti * (1 + ri * r) * (1 + si * s),
                ]
            )
    return out


@wp.func
def voigt(i: int, j: int):
    """Row of FEBio's tens4ds storage for the index pair (i, j):
    11 -> 0, 22 -> 1, 33 -> 2, 12 -> 3, 23 -> 4, 13 -> 5."""
    if i == j:
        return i
    s = i + j
    if s == 1:
        return 3
    if s == 3:
        return 4
    return 5


_KERNELS = {}


def make_brick_kernel(material):
    """Build the element kernel for one material.

    `material` is a BoundMaterial (materials/febio.py). Warp kernels cannot
    dispatch on a material type at run time, so the model's function is
    captured here and one kernel is generated per material model. A solid
    mixture is one model, so it is one kernel with no branching.
    """
    key = material.model.name
    if key in _KERNELS:
        return _KERNELS[key]
    stress_and_tangent = material.stress_and_tangent()
    pvec = material.model.param_vector(wp.float64)
    gvec = material.model.geometry_vector(wp.float64)

    def brick(
        X: wp.array2d(dtype=wp.vec3d),  # (E, 8) reference positions
        dofmap: wp.array2d(dtype=wp.int32),  # (E, 24) global degrees of freedom
        u: wp.array(dtype=wp.float64),  # global displacement vector
        dN: wp.array3d(dtype=wp.float64),  # (Q, 8, 3) shape derivatives
        gw: wp.array(dtype=wp.float64),  # (Q,) weights
        params: wp.array(dtype=pvec),  # one entry per domain for now
        geom: wp.array(dtype=gvec),  # (E,) material axes / fibers
        fe: wp.array2d(dtype=wp.float64),  # (E, 24) internal force
        ke: wp.array3d(dtype=wp.float64),  # (E, 24, 24) stiffness
        sigma: wp.array2d(dtype=wp.mat33d),  # (E, Q) Cauchy stress
        status: wp.array(dtype=wp.int32),  # (E,)
    ):
        """Internal force fe = +int sigma grad N_i dv, its derivative ke and the
        Cauchy stress of one element (module docstring).
        FEElasticSolidDomain::ElementInternalForce accumulates -fe. FEBio's rule
        for J <= 0 is a status here, not an exception."""
        e = wp.tid()
        nn = X.shape[1]
        nq = gw.shape[0]
        ndof = dofmap.shape[1]
        p = params[0]
        g = geom[e]
        for a in range(ndof):
            fe[e, a] = wp.float64(0.0)
            for b in range(ndof):
                ke[e, a, b] = wp.float64(0.0)
        status[e] = wp.static(OK)

        for q in range(nq):
            # Jacobians of the reference and current maps, J = sum x_i (x) dN_i.
            J0 = wp.mat33d()
            Jt = wp.mat33d()
            for i in range(nn):
                Xi = X[e, i]
                ui = wp.vec3d(
                    u[dofmap[e, 3 * i]],
                    u[dofmap[e, 3 * i + 1]],
                    u[dofmap[e, 3 * i + 2]],
                )
                dn = wp.vec3d(dN[q, i, 0], dN[q, i, 1], dN[q, i, 2])
                J0 = J0 + wp.outer(Xi, dn)
                Jt = Jt + wp.outer(Xi + ui, dn)
            detJ0 = wp.determinant(J0)
            detJt = wp.determinant(Jt)
            if detJ0 <= wp.float64(0.0) or detJt <= wp.float64(0.0):
                status[e] = wp.static(NEGATIVE_JACOBIAN)
                return
            F = Jt * wp.inverse(J0)
            JtiT = wp.transpose(wp.inverse(Jt))
            s, c = stress_and_tangent(F, g, p)
            if not (wp.isfinite(s) and wp.isfinite(c)):
                status[e] = wp.static(NON_FINITE)
                return
            sigma[e, q] = s
            w = detJt * gw[q]

            for i in range(nn):
                # Spatial gradient of N_i.
                gi = JtiT * wp.vec3d(dN[q, i, 0], dN[q, i, 1], dN[q, i, 2])
                fi = s * gi
                for a in range(3):
                    fe[e, 3 * i + a] = fe[e, 3 * i + a] + fi[a] * w
                for j in range(nn):
                    gj = JtiT * wp.vec3d(dN[q, j, 0], dN[q, j, 1], dN[q, j, 2])
                    # Geometric (initial stress) part.
                    kg = wp.dot(gi, s * gj) * w
                    for a in range(3):
                        for b in range(3):
                            # Material part: (gi . c . gj)_ab = gi_m c_ambn gj_n,
                            # FEBio's vdotTdotv.
                            val = wp.float64(0.0)
                            for m in range(3):
                                for n in range(3):
                                    val = val + gi[m] * c[voigt(a, m), voigt(b, n)] * gj[n]
                            ke[e, 3 * i + a, 3 * j + b] = ke[e, 3 * i + a, 3 * j + b] + val * w
                        ke[e, 3 * i + a, 3 * j + a] = ke[e, 3 * i + a, 3 * j + a] + kg

    kernel = wp.kernel(brick, module="unique")
    _KERNELS[key] = kernel
    return kernel


@wp.kernel
def scatter_internal_force(
    fe: wp.array2d(dtype=wp.float64),
    dofmap: wp.array2d(dtype=wp.int32),
    residual: wp.array(dtype=wp.float64),
):
    """residual -= internal force (FEBio's sign: R = F_external - F_internal)."""
    e, a = wp.tid()
    wp.atomic_sub(residual, dofmap[e, a], fe[e, a])


@wp.kernel
def stiffness_triplets(
    ke: wp.array3d(dtype=wp.float64),
    dofmap: wp.array2d(dtype=wp.int32),
    offset: int,
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    vals: wp.array(dtype=wp.float64),
):
    e, a, b = wp.tid()
    n = dofmap.shape[1]
    k = offset + (e * n + a) * n + b
    rows[k] = dofmap[e, a]
    cols[k] = dofmap[e, b]
    vals[k] = ke[e, a, b]
