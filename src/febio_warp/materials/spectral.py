"""An isotropic tensor function of a symmetric tensor, with an exact adjoint.

Materials written in principal stretches (Ogden) return a stress of the form

    S = sum_i g(d_i) q_i (x) q_i

where d_i and q_i are the eigenvalues and eigenvectors of a symmetric tensor A
(the left Cauchy-Green tensor b, or its deviatoric form) and g is a scalar
function. FEBio builds it this way (FEOgdenMaterial::DevStress,
FEOgdenUnconstrained::Stress).

Why this file exists
    The forward value needs nothing special. Its reverse-mode derivative
    does: the derivative of an eigenvector has a factor 1 / (d_i - d_j), so
    a tape that differentiates through the eigenvectors of `wp.eig3` is
    unreliable where two eigenvalues are close and loses a term where they
    are equal (the documentation of `wp.eig3` says so). Equal principal
    stretches are not a corner case: the undeformed state and every
    equibiaxial state have them. S itself is a smooth function of A there,
    and its derivative is known in closed form (Daleckii and Krein):

        dS = Q (G o (Q^T dA Q)) Q^T,   G_ij = (g_i - g_j) / (d_i - d_j),  i != j
                                        G_ii = g'(d_i)

    with G_ij -> g'(d) as d_j -> d_i. `spectral_apply` returns S and carries
    that derivative as a custom adjoint, so a gradient through the stress is
    exact at repeated stretches as well.

How the adjoint is split
    The caller computes Q, d = wp.eig3(A), then g_i = g(d_i) and
    gp_i = g'(d_i) with ordinary code, and calls
    spectral_apply(A, Q, d, g, gp). The adjoint here gives

        adj_g_i += (Q^T adj_S Q)_ii             (parameters of g, and the
                                                 diagonal part: g -> d -> A
                                                 goes back through wp.eig3,
                                                 which is exact for
                                                 eigenvalues)
        adj_A   += Q (G o (Q^T adj_S Q)) Q^T   off-diagonal entries only

    and leaves the adjoints of Q and d untouched. `wp.eig3` then sees no
    adjoint on its eigenvectors, the case in which its own adjoint is exact.
    For this to hold the caller must not use Q in any other differentiated
    output.

    Two eigenvalues closer than 1e-8 of their size use the mean of g' in
    place of the divided difference; the error of that is of the order of
    the gap squared.

This is FEBio-Warp's own: FEBio has no adjoint. It changes no forward value.
"""

from typing import Any

import warp as wp

# One overload per precision: a function with a custom adjoint cannot be
# generic, and the models compile for both (model.py). Warp collects
# functions of one name in a module as overloads, so the two definitions
# below are written out, with the arithmetic shared through `_adjoint`.


@wp.func
def _adjoint(Q: Any, d: Any, g: Any, gp: Any, adj_ret: Any):
    """(adj_g, adj_A) of S = Q diag(g) Q^T for the adjoint adj_ret of S."""
    half = adj_ret.dtype(0.5)
    # M = Q^T sym(adj_S) Q. Only the symmetric part of adj_S acts on a
    # symmetric S.
    M = wp.transpose(Q) * ((adj_ret + wp.transpose(adj_ret)) * half) * Q
    W = M - M  # zeros of the same type
    for i in range(3):
        for j in range(3):
            if i != j:
                gap = d[i] - d[j]
                size = wp.max(wp.abs(d[i]), wp.abs(d[j]))
                if wp.abs(gap) <= adj_ret.dtype(1.0e-8) * size:
                    W[i, j] = half * (gp[i] + gp[j]) * M[i, j]
                else:
                    W[i, j] = (g[i] - g[j]) / gap * M[i, j]
    return wp.vector(M[0, 0], M[1, 1], M[2, 2]), Q * W * wp.transpose(Q)


@wp.func
def spectral_apply(A: wp.mat33d, Q: wp.mat33d, d: wp.vec3d, g: wp.vec3d, gp: wp.vec3d) -> wp.mat33d:
    """S = Q diag(g) Q^T. A, d and gp enter the adjoint only."""
    return Q * wp.diag(g) * wp.transpose(Q)


@wp.func_grad(spectral_apply)
def adj_spectral_apply(A: wp.mat33d, Q: wp.mat33d, d: wp.vec3d, g: wp.vec3d, gp: wp.vec3d, adj_ret: wp.mat33d):
    adj_g, adj_A = _adjoint(Q, d, g, gp, adj_ret)
    wp.adjoint[g] += adj_g
    wp.adjoint[A] += adj_A


@wp.func
def spectral_apply(A: wp.mat33f, Q: wp.mat33f, d: wp.vec3f, g: wp.vec3f, gp: wp.vec3f) -> wp.mat33f:
    """The single-precision overload."""
    return Q * wp.diag(g) * wp.transpose(Q)


@wp.func_grad(spectral_apply)
def adj_spectral_apply(A: wp.mat33f, Q: wp.mat33f, d: wp.vec3f, g: wp.vec3f, gp: wp.vec3f, adj_ret: wp.mat33f):
    adj_g, adj_A = _adjoint(Q, d, g, gp, adj_ret)
    wp.adjoint[g] += adj_g
    wp.adjoint[A] += adj_A
