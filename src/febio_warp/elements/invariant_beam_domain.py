# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A two-node beam whose state is a function of its nodal unknowns: the form
of the beam that carries gradients.

Design note: docs/design/beams.md, section 12 (decision BM2), and
docs/design/nitinol.md, section 8.1, piece B2.

FEBio counterpart
    None for the element. FEBio's `linear-beam` (elements/beam_domain.py)
    keeps the rotation of each integration point as a product of the
    increments of the Newton iterates, so a converged state is not a
    function of the nodal values and cannot be differentiated. The material
    is FEBio's (FEElasticBeamMaterial), and with it this element and
    FEBio's converge to the same solution as the mesh is refined, which is
    how it is held against FEBio.

The element
    Nodes a and b with positions x_a, x_b and rotation vectors theta_a,
    theta_b, the unknowns of the field table. Reference: straight, of
    length L, with FEBio's frame Q = [E1 E2 E3], E3 along it. With
    Lambda = exp(theta) the rotation of a node:

        phi      = log(Lambda_a^T Lambda_b)      relative rotation
        Lambda_m = Lambda_a exp(phi / 2)         rotation of the section at the middle
        Kappa    = phi / L                       material curvature
        Gamma    = Lambda_m^T (x_b - x_a) / L - E3    material strain

    One section, at the middle. The strains are those of the geometrically
    exact beam (Simo and Vu-Quoc 1986) with the rotation interpolated
    through the relative rotation of the nodes, which is what makes them
    unchanged by a rigid rotation of the element and independent of the way
    the state was reached (Crisfield and Jelenic 1999; Jelenic and Crisfield
    1999: for two nodes and one point these are their strains exactly. The
    nodal moments below are not theirs, which come from plain test
    functions and share the moment of the section equally; these follow
    from the virtual work. docs/design/beams.md, section 12). With
    one point a two-node element has no shear in bending, which FEBio's has
    at its two (docs/design/nitinol.md, 8.1).

    Internal force, from the virtual work L (N . dGamma + M . dKappa). With
    spatial spins dw at the nodes, n = Lambda_m N, g = (x_b - x_a) / L,
    c = L (n x g), P = Jl^-1(phi) Lambda_a^T, A = Lambda_a Jl(phi / 2) / 2
    and mu = P^T (A^T c + M), where Jl is the left Jacobian of the rotation
    vector (exp(phi + dphi) = exp(Jl dphi) exp(phi)), the forces are -n and
    n and the moments c - mu and mu. The rows of the residual are conjugate
    to the unknowns, which are rotation vectors and not spins: a spin is
    Jl(theta) dtheta, so

        force on a   -n        rotation row of a   Jl(theta_a)^T (c - mu)
        force on b    n        rotation row of b   Jl(theta_b)^T mu

    The internal force is then the derivative of the work of the section
    with respect to the unknowns, and for an elastic section the gradient
    of its energy: the tangent is symmetric, FEBio's line search (which
    follows the work of the residual along the step) is a search on that
    energy, and a symmetric solver serves. With moments in the rotation
    rows instead the tangent is not symmetric and the line search stalls
    on a loaded frame (docs/design/beams.md, BM4).

    What it changes for an input: a nodal load on a rotation component of
    such a node is the force conjugate to the rotation vector, not a
    moment. The two are the same while the node turns about the axis of the
    load (any planar problem) and for small rotations; otherwise they
    differ by Jl(theta)^T. Loads of device models are forces, contact and
    prescribed motion, which this does not touch.

The rotation vector is added to, not composed
    The unknown of a node is its total rotation vector, and an iterate adds
    to it: Lambda = exp(theta) is a smooth function of theta, so the state
    alone gives the element, R(u, p) = 0 defines u, and the tangent
    K = -dR/du in those same variables serves Newton's iteration and the
    adjoint alike.
    The entries of such a node are therefore taken out of the solver's rule
    for FEBio's beam rotations (`additive_rotations`; assembly/system.py).
    The price: dLambda/dtheta loses rank where |theta| = 2 pi, so a node may
    not turn through a whole turn from the reference. Changing to the
    equivalent vector of length below pi between time steps would lift
    that, and is not built.

The tangent
    K is the exact derivative of the internal force with respect to the
    twelve unknowns of an element, in two parts, neither derived by hand.
    The internal force is linear in the six resultants of the section,
    f = G(u) (N, M), so

        K = G D G^T / L  +  d(G (N, M))/du at fixed (N, M)

    with D the tangent of the section, 6 x 6 (FEBio's diagonal one, or the
    sum over the fibers of w E_t b b^T with shear and torsion). The columns
    of G are six evaluations of the force kernel with unit resultants. The
    second part, the geometric stiffness, is twelve reverse passes over the
    force kernel alone. The fibers are evaluated once and never
    differentiated, so the cost does not grow with their number as it does
    with the whole update on a tape (`linearize_by_tape`, kept as the
    check of this one).

A section of fibers with a law and history
    With a uniaxial law (materials/uniaxial.py; the superelastic laws of
    materials/models/nitinol.py) the axial force and the two bending
    moments of the section are integrated over fibers, as in
    elements/fiber_beam_domain.py, which has the expressions: a fiber at
    (y1, y2) has the strain g3 + c1 y2 - c2 y1 and its own state of the
    law. Shear and torsion stay linear. Here the fibers are one launch over
    (elements, fibers) that adds into the resultants, so that a tape
    follows every fiber, and their positions and areas are computed in the
    kernel from A, I1 and I2 of the section, so that those carry gradients
    (a wire radius is a map to them). The history is committed and trial
    state per fiber, kept by each converged State
    (elements/point_history.py), which is what both sweeps over the steps
    of a run carry (sensitivity/over_steps.py, sensitivity/forward.py).

Dynamic steps
    The mass of the translations is the consistent one of a two-node bar,
    rho A L (1/3, 1/6; 1/6, 1/3), as FEBio's beam has (FEElasticBeamDomain::
    ElementMassMatrix). The inertia of the rotations is taken as one number
    at each node, rho (2/3) (I1 + I2) L / 2 (a third of the trace of
    FEBio's inertia rho diag(I1, I2, I1 + I2), lumped), acting on the second
    time derivative of the rotation vector. That is the rotary inertia of
    the section for small rotations with its three axes made alike, and not
    the rate of angular momentum of a section that turns far: no gyroscopic
    term. For the wire of a device it is small beside the translational
    inertia (by the square of the radius over the element length) and what
    it is for is a mass matrix that can be inverted and a time step of the
    rotations that is not zero. In return the element needs nothing of its
    own in a dynamic step: the system applies its mass and damping as it
    does those of a solid, and the sweeps over the steps of a dynamic run
    differentiate it as they do any other part. A device whose rotary
    inertia matters (a thick strut spun fast) needs the real term, which
    Jelenic and Crisfield (1999, section 2.2) give.

    A body force acts on the translations only (`lumped_mass`). The mass and
    the body force are written from the section array at every update
    (`write_mass`, `add_lumped_mass`), so both follow density, A, I1 and I2
    and pass a gradient to them. Not to `wire_radius`, which is refused with
    either (materials/models/nitinol.py, `round_wire`).

The reference positions
    The parameter `reference_position` is the position of an element's node
    at zero displacement and nothing else: L0, the frame Q and the mass stay
    as built. Its gradient is that of a support displacement at a held node
    and of a shift of the zero of displacement at a free one. It is not a
    shape gradient.

The undeformed nodes as a parameter
    `System.follow_node_positions` (assembly/node_positions.py) makes the
    place of a node in the input a parameter, `node_position`. A kernel then
    writes X, L0 and Q from it at every update, by the rule of
    `element_frames`, and `reference_position` is no longer listed. The rule
    changes the axes of the section where E3 is 60 degrees from global x;
    each element keeps the side it has in the input, so no step of a
    difference changes it. The stiffness of a section with A1 = A2 and I1 =
    I2 is the same about any axes, so nothing jumps there; an element of
    another section within AXES_MARGIN of that angle is refused. Not built: with a `law`, and with
    the mass and the body force, which read L0.

Not built
    alpha_f below 1 (the generalized-alpha rules of FEBio with rhoi above
    0). More than one turn of a node. A curved reference. A law for shear
    or torsion.
"""

from typing import Any

import numpy as np
import warp as wp

from ..assembly.system import BlockTangent, State, Term
from ..materials.status import NON_FINITE, OK
from ..materials.uniaxial import UniaxialModel
from .beam_domain import PARAMETERS, SectionCurves, _fill_rows_cols, element_frames
from .fiber_beam_domain import section_rule
from .point_history import PointHistory

f64 = wp.float64
vec3d = wp.vec3d
mat33d = wp.mat33d
mat66d = wp.types.matrix(shape=(6, 6), dtype=wp.float64)

#: The domain type of an input that asks for this element.
TYPE = "invariant-beam"
#: The length of a nodal rotation vector at which a converged time step is
#: refused: 0.1 rad short of a whole turn, where dLambda/dtheta loses rank.
WHOLE_TURN = 2.0 * np.pi - 0.1
#: The largest rotation of a node in one Newton iterate, in rad: a larger
#: increment is scaled as a whole to it (solvers/nonlinear/newton.py). Path
#: only; docs/design/beams.md, Robustness. Above what a load step of the
#: tests asks (a half circle in two steps, a 45-degree bend in three), where
#: 0.5 stalled the bend; below the faults of the project 152
#: baseline's crimp (1.2 to 17).
ROTATION_CAP = 1.0
#: How near |E3 . x| may be to 0.5, where the rule of `element_frames` takes
#: another global axis, for a section whose axes matter.
AXES_MARGIN = 1.0e-3
#: Entries of an element, in the order of its blocks: displacement and
#: rotation of node a, displacement and rotation of node b.
SLOTS = 4
#: Below this squared angle the series of the rotation functions are used.
SMALL = 1.0e-8


@wp.func
def rotation_of(v: vec3d) -> mat33d:
    """exp of the skew matrix of v (Rodrigues), with series at a small angle
    so that the function and its derivative are defined at zero."""
    a2 = wp.dot(v, v)
    small = a2 < f64(SMALL)
    a = wp.sqrt(wp.where(small, f64(1.0), a2))
    s = wp.where(small, f64(1.0) - a2 / f64(6.0), wp.sin(a) / a)
    c = wp.where(small, f64(0.5) - a2 / f64(24.0), (f64(1.0) - wp.cos(a)) / (a * a))
    K = wp.skew(v)
    return wp.identity(n=3, dtype=f64) + s * K + c * (K * K)


@wp.func
def vector_of(R: mat33d) -> vec3d:
    """The rotation vector of R, for an angle below pi: log, the inverse of
    `rotation_of`."""
    w = f64(0.5) * vec3d(R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1])  # sin(a) axis
    s2 = wp.dot(w, w)
    cosine = f64(0.5) * (wp.trace(R) - f64(1.0))
    small = (s2 < f64(SMALL)) and (cosine > f64(0.0))
    s = wp.sqrt(wp.where(small, f64(1.0), s2))
    # a / sin(a): asin(s) / s near zero, atan2 elsewhere.
    factor = wp.where(small, f64(1.0) + s2 / f64(6.0) + f64(0.075) * s2 * s2, wp.atan2(s, cosine) / s)
    return factor * w


@wp.func
def left_jacobian(v: vec3d) -> mat33d:
    """Jl(v): exp(v + dv) = exp(Jl dv) exp(v) to first order."""
    a2 = wp.dot(v, v)
    small = a2 < f64(SMALL)
    a = wp.sqrt(wp.where(small, f64(1.0), a2))
    b1 = wp.where(small, f64(0.5) - a2 / f64(24.0), (f64(1.0) - wp.cos(a)) / (a * a))
    b2 = wp.where(small, f64(1.0) / f64(6.0) - a2 / f64(120.0), (a - wp.sin(a)) / (a * a * a))
    K = wp.skew(v)
    return wp.identity(n=3, dtype=f64) + b1 * K + b2 * (K * K)


@wp.func
def left_jacobian_inverse(v: vec3d) -> mat33d:
    """Jl(v)^-1 = 1 - K/2 + c K K, K = skew(v), a = |v|,
    c = 1/a^2 - (1 + cos a) / (2 a sin a); its series near a = 0. Singular at
    a = 2 pi."""
    a2 = wp.dot(v, v)
    small = a2 < f64(SMALL)
    a = wp.sqrt(wp.where(small, f64(1.0), a2))
    sine = wp.where(small, f64(1.0), wp.sin(a))
    c = wp.where(
        small,
        f64(1.0) / f64(12.0) + a2 / f64(720.0),
        f64(1.0) / (a * a) - (f64(1.0) + wp.cos(a)) / (f64(2.0) * a * sine),
    )
    K = wp.skew(v)
    return wp.identity(n=3, dtype=f64) - f64(0.5) * K + c * (K * K)


@wp.kernel
def _reference(
    position: wp.array(dtype=vec3d),  # the undeformed nodes (assembly/node_positions.py)
    rows: wp.array2d(dtype=wp.int32),  # (E, 2) the row of each end
    from_y: wp.array(dtype=wp.int32),  # (E,) 1: E2 from global y, 0: from x, as in the input
    X: wp.array2d(dtype=vec3d),
    L0: wp.array(dtype=f64),
    Q: wp.array(dtype=mat33d),
):
    """`beam_domain.element_frames` (FEElasticBeamDomain::Init), from the
    node positions, so that a tape passes them a gradient."""
    e = wp.tid()
    a = position[rows[e, 0]]
    b = position[rows[e, 1]]
    L = wp.length(b - a)
    E3 = (b - a) / L
    other = wp.where(from_y[e] == 1, vec3d(f64(0.0), f64(1.0), f64(0.0)), vec3d(f64(1.0), f64(0.0), f64(0.0)))
    E2 = wp.normalize(wp.cross(E3, other))
    X[e, 0] = a
    X[e, 1] = b
    L0[e] = L
    Q[e] = wp.matrix_from_cols(wp.cross(E2, E3), E2, E3)


@wp.kernel
def _strains(
    emap: wp.array2d(dtype=wp.int32),  # (E, 4): displacement a, rotation a, displacement b, rotation b
    X: wp.array2d(dtype=vec3d),  # (E, 2) reference positions
    L0: wp.array(dtype=f64),
    Q: wp.array(dtype=mat33d),
    u: wp.array(dtype=vec3d),
    de: wp.array2d(dtype=vec3d),  # (E, 4) an increment of the element's own, zero but on the tape of the tangent
    Gamma: wp.array(dtype=vec3d),  # (E,) material strain, in the frame of the section
    Kappa: wp.array(dtype=vec3d),  # (E,) material curvature, in the frame of the section
):
    """Gamma = Q^T (Lambda_m^T (x_b - x_a) / L - E3) and Kappa = Q^T phi / L, the
    strains of the one section of an element (module docstring) in the
    section's own axes; the third component is along the beam."""
    e = wp.tid()
    L = L0[e]
    xa = X[e, 0] + u[emap[e, 0]] + de[e, 0]
    xb = X[e, 1] + u[emap[e, 2]] + de[e, 2]
    Ra = rotation_of(u[emap[e, 1]] + de[e, 1])
    Rb = rotation_of(u[emap[e, 3]] + de[e, 3])
    phi = vector_of(wp.transpose(Ra) * Rb)
    Rm = Ra * rotation_of(f64(0.5) * phi)
    Qt = wp.transpose(Q[e])
    # R^T G0 - E3, then to the frame of the section; Q^T E3 = (0, 0, 1).
    Gamma[e] = Qt * (wp.transpose(Rm) * (xb - xa)) / L - vec3d(f64(0.0), f64(0.0), f64(1.0))
    Kappa[e] = Qt * phi / L


@wp.kernel
def _linear_section(
    params: wp.array(dtype=f64),  # density, E, G, A, A1, A2, I1, I2
    Gamma: wp.array(dtype=vec3d),
    Kappa: wp.array(dtype=vec3d),
    N: wp.array(dtype=vec3d),  # (E,) force of the section, in its frame
    M: wp.array(dtype=vec3d),  # (E,) moment of the section, in its frame
    D: wp.array(dtype=mat66d),  # (E,) tangent of (N, M) to (Gamma, Kappa)
):
    """FEElasticBeamMaterial::Stress."""
    e = wp.tid()
    g = Gamma[e]
    c = Kappa[e]
    N[e] = vec3d(params[2] * params[4] * g[0], params[2] * params[5] * g[1], params[1] * params[3] * g[2])
    M[e] = vec3d(params[1] * params[6] * c[0], params[1] * params[7] * c[1], params[2] * (params[6] + params[7]) * c[2])
    d = mat66d()
    d[0, 0] = params[2] * params[4]
    d[1, 1] = params[2] * params[5]
    d[2, 2] = params[1] * params[3]
    d[3, 3] = params[1] * params[6]
    d[4, 4] = params[1] * params[7]
    d[5, 5] = params[2] * (params[6] + params[7])
    D[e] = d


_FIBER_KERNELS = {}


def _make_fibers(model: UniaxialModel):
    """The kernel over (elements, fibers) for one uniaxial law."""
    if model in _FIBER_KERNELS:
        return _FIBER_KERNELS[model]
    law = model.update
    pvec = model.param_vector(f64)
    svec = model.state_vector(f64)

    def fibers(
        count: int,  # fibers of a section
        params: wp.array(dtype=f64),  # density, E, G, A, A1, A2, I1, I2
        law_params: wp.array(dtype=pvec),
        xi: wp.array(dtype=f64),  # (F,) the rule over a unit shape (fiber_beam_domain.section_rule)
        eta: wp.array(dtype=f64),
        omega: wp.array(dtype=f64),
        Gamma: wp.array(dtype=vec3d),
        Kappa: wp.array(dtype=vec3d),
        committed: wp.array(dtype=svec),  # (E F,) row e F + f
        N3: wp.array(dtype=f64),  # (E,) sums over the fibers, zero on entry
        M1: wp.array(dtype=f64),
        M2: wp.array(dtype=f64),
        T: wp.array(dtype=mat33d),  # (E,) sum of area E_t b b^T, b = (1, y2, -y1); zero on entry
        trial: wp.array(dtype=svec),
    ):
        """One fiber of one section: its strain Gamma_3 + Kappa_1 y2 - Kappa_2 y1,
        the law's stress s and slope E_t, and its share of N3 = sum(area s),
        M1 = sum(area s y2), M2 = -sum(area s y1) and of T."""
        e, f = wp.tid()
        A = params[3]
        y1 = wp.sqrt(params[7] / A) * xi[f]
        y2 = wp.sqrt(params[6] / A) * eta[f]
        area = A * omega[f]
        strain = Gamma[e][2] + Kappa[e][0] * y2 - Kappa[e][1] * y1
        row = e * count + f
        s, Et, new_state = law(strain, law_params[0], committed[row])
        trial[row] = new_state
        wp.atomic_add(N3, e, area * s)
        wp.atomic_add(M1, e, area * s * y2)
        wp.atomic_add(M2, e, -area * s * y1)
        b = vec3d(f64(1.0), y2, -y1)
        wp.atomic_add(T, e, (area * Et) * wp.outer(b, b))

    kernel = wp.kernel(fibers, module="unique")
    _FIBER_KERNELS[model] = kernel
    return kernel


@wp.kernel
def _fiber_section(
    params: wp.array(dtype=f64),
    Gamma: wp.array(dtype=vec3d),
    Kappa: wp.array(dtype=vec3d),
    N3: wp.array(dtype=f64),
    M1: wp.array(dtype=f64),
    M2: wp.array(dtype=f64),
    T: wp.array(dtype=mat33d),
    N: wp.array(dtype=vec3d),
    M: wp.array(dtype=vec3d),
    D: wp.array(dtype=mat66d),
):
    """The axial force and the bending moments from the fibers; shear and
    torsion as FEElasticBeamMaterial::Stress. The tangent of the section
    couples the axial force and the two bending moments."""
    e = wp.tid()
    g = Gamma[e]
    c = Kappa[e]
    N[e] = vec3d(params[2] * params[4] * g[0], params[2] * params[5] * g[1], N3[e])
    M[e] = vec3d(M1[e], M2[e], params[2] * (params[6] + params[7]) * c[2])
    t = T[e]
    d = mat66d()
    d[0, 0] = params[2] * params[4]
    d[1, 1] = params[2] * params[5]
    d[5, 5] = params[2] * (params[6] + params[7])
    # (N3, M1, M2) against (g3, c1, c2): rows and columns 2, 3, 4.
    for i in range(3):
        for j in range(3):
            d[2 + i, 2 + j] = t[i, j]
    D[e] = d


@wp.kernel
def _forces(
    emap: wp.array2d(dtype=wp.int32),
    X: wp.array2d(dtype=vec3d),
    L0: wp.array(dtype=f64),
    Q: wp.array(dtype=mat33d),
    u: wp.array(dtype=vec3d),
    de: wp.array2d(dtype=vec3d),
    N: wp.array(dtype=vec3d),
    M: wp.array(dtype=vec3d),
    fe: wp.array2d(dtype=vec3d),  # (E, 4) internal force at the element's entries
    t: wp.array(dtype=vec3d),  # (E,) spatial force of the section
    m: wp.array(dtype=vec3d),  # (E,) spatial moment of the section
    frame: wp.array(dtype=mat33d),  # (E,) the frame of the section, turned: Lambda_m Q
):
    """Internal force fe of an element from N and M in the section's axes:
    -n and n at the nodes, moments c - mu and mu taken to the rotation
    vectors by Jl(theta)^T (module docstring, "Internal force"). t and m are
    the section's force and moment in space. No FEBio counterpart."""
    e = wp.tid()
    L = L0[e]
    xa = X[e, 0] + u[emap[e, 0]] + de[e, 0]
    xb = X[e, 1] + u[emap[e, 2]] + de[e, 2]
    theta_a = u[emap[e, 1]] + de[e, 1]
    theta_b = u[emap[e, 3]] + de[e, 3]
    Ra = rotation_of(theta_a)
    Rb = rotation_of(theta_b)
    phi = vector_of(wp.transpose(Ra) * Rb)
    half = f64(0.5) * phi
    Rm = Ra * rotation_of(half)
    n = Rm * (Q[e] * N[e])
    moment = Q[e] * M[e]  # material, in the frame of node a turned by phi / 2: phi is its own image
    g = (xb - xa) / L
    c = L * wp.cross(n, g)
    # mu = P^T (A^T c + M): A = Ra Jl(phi / 2) / 2, P = Jl^-1(phi) Ra^T.
    inner = f64(0.5) * (wp.transpose(left_jacobian(half)) * (wp.transpose(Ra) * c)) + moment
    mu = Ra * (wp.transpose(left_jacobian_inverse(phi)) * inner)
    # The rotation rows are conjugate to the rotation vectors, the unknowns:
    # a spin is Jl(theta) dtheta, so a moment m does the work
    # (Jl(theta)^T m) . dtheta. The internal force is then the derivative of
    # the work of the section with respect to the unknowns themselves.
    fe[e, 0] = -n
    fe[e, 1] = wp.transpose(left_jacobian(theta_a)) * (c - mu)
    fe[e, 2] = n
    fe[e, 3] = wp.transpose(left_jacobian(theta_b)) * mu
    t[e] = n
    m[e] = Rm * moment
    frame[e] = Rm * Q[e]


@wp.kernel
def _scatter(
    emap: wp.array2d(dtype=wp.int32),
    fe: wp.array2d(dtype=vec3d),
    residual: wp.array(dtype=vec3d),
):
    """residual -= internal force (FEBio's sign)."""
    e, s = wp.tid()
    wp.atomic_sub(residual, emap[e, s], fe[e, s])


@wp.kernel
def _add_material(
    L0: wp.array(dtype=f64),
    D: wp.array(dtype=mat66d),
    G: wp.array3d(dtype=vec3d),  # (6, E, 4): the internal force of each unit resultant
    vals: wp.array(dtype=mat33d),
):
    """vals += G D G^T / L, block by block."""
    e, s, t = wp.tid()
    d = D[e]
    block = mat33d()
    for a in range(6):
        for b in range(6):
            if d[a, b] != f64(0.0):
                block += d[a, b] * wp.outer(G[a, e, s], G[b, e, t])
    i = (e * wp.static(SLOTS) + s) * wp.static(SLOTS) + t
    vals[i] = vals[i] + block / L0[e]


@wp.kernel
def _write_row(
    grad: wp.array2d(dtype=vec3d),  # (E, 4): d fe[e, slot][component] / d de[e, t]
    slot: int,
    component: int,
    vals: wp.array(dtype=mat33d),
):
    e, t = wp.tid()
    i = (e * wp.static(SLOTS) + slot) * wp.static(SLOTS) + t
    block = vals[i]
    g = grad[e, t]
    block[component, 0] = g[0]
    block[component, 1] = g[1]
    block[component, 2] = g[2]
    vals[i] = block


@wp.kernel
def _beam_mass(
    section: wp.array(dtype=f64),  # density, E, G, A, A1, A2, I1, I2
    L0: wp.array(dtype=f64),
    offset: wp.int32,
    mass: wp.array(dtype=f64),  # the system's mass, one number per block
):
    """`mass_coefficients` of one element, from the section array."""
    e = wp.tid()
    m = section[0] * section[3] * L0[e]
    j = section[0] * (section[6] + section[7]) * L0[e] / f64(3.0)
    k = offset + 16 * e
    mass[k] = m / f64(3.0)
    mass[k + 2] = m / f64(6.0)
    mass[k + 5] = j
    mass[k + 8] = m / f64(6.0)
    mass[k + 10] = m / f64(3.0)
    mass[k + 15] = j


@wp.kernel
def _beam_lumped_mass(
    emap: wp.array2d(dtype=wp.int32),
    section: wp.array(dtype=f64),
    L0: wp.array(dtype=f64),
    out: wp.array(dtype=f64),  # one number per entry
):
    """rho A L / 2 at the displacement entry of each end."""
    e = wp.tid()
    m = section[0] * section[3] * L0[e] / f64(2.0)
    wp.atomic_add(out, emap[e, 0], m)
    wp.atomic_add(out, emap[e, 2], m)


class InvariantBeamDomain(SectionCurves, PointHistory, Term):
    """A part of two-node beams of the strain-invariant form, with FEBio's
    linear section or with a section of fibers that follow a uniaxial law.

    Args:
        name: Part name.
        X: (E, 2, 3) reference positions of the element nodes.
        displacement_entries: (E, 2) entries of `displacement`.
        rotation_entries: (E, 2) entries of `rotation`.
        params: FEBio's beam parameters in the order of
            `beam_domain.PARAMETERS`.
        n_entries: Number of entries of the field table.
        device: Warp device.
        law: A uniaxial law for the fibers of the section, or None for
            FEBio's linear section. With a law, E of `params` is not read.
        law_params: Its parameters, in the order of `law.param_names`.
        shape, points: The rule over the section
            (`fiber_beam_domain.section_rule`).
    """

    internal = True
    febio_type = TYPE
    element_type = "line2"
    #: The rotation entries of this part hold a rotation vector that an
    #: iterate adds to: not FEBio's rule for a beam node (the module
    #: docstring). The system reads this (assembly/system.py).
    additive_rotations = True
    #: Newton's limit on the rotation of a node in one iterate (ROTATION_CAP).
    rotation_cap = ROTATION_CAP
    node_positions = "follows"
    _positions = None  # the array followed, once asked for

    def __init__(
        self,
        name,
        X,
        displacement_entries,
        rotation_entries,
        params,
        n_entries,
        device,
        law: UniaxialModel | None = None,
        law_params=None,
        shape: str = "round",
        points: int = 4,
    ):
        self.name = name
        self.device = device
        self.n = n_entries
        X = np.asarray(X, dtype=np.float64)
        self.count = E = len(X)
        dev = dict(device=device)
        grad_on = dict(requires_grad=True, **dev)
        L0, Q = element_frames(X)
        self.L0 = wp.array(L0, dtype=f64, **dev)
        self.Q = wp.array(Q, dtype=mat33d, **dev)
        displacement_entries = np.asarray(displacement_entries, dtype=np.int32)
        #: (E, 2) the rotation entries, for the system's rule of the update.
        self.rotation_entries = np.asarray(rotation_entries, dtype=np.int32)
        emap = np.stack(
            [
                displacement_entries[:, 0],
                self.rotation_entries[:, 0],
                displacement_entries[:, 1],
                self.rotation_entries[:, 1],
            ],
            axis=1,
        )
        self.emap = wp.array(emap, dtype=wp.int32, **dev)
        # The rotation entries of the part's nodes, for the check of a whole turn.
        self._rotation_rows = np.unique(self.rotation_entries)
        #: The same rows, and the largest rotation of a node in one Newton
        #: iterate (Newton scales a larger increment as a whole to it).
        self.rotation_rows = self._rotation_rows
        self._last_u = None
        # Differentiable parameters.
        self.X = wp.array(X, dtype=vec3d, **grad_on)
        self.params = wp.array(np.asarray(params, dtype=np.float64), dtype=f64, **grad_on)
        self.density = float(params[0])
        self.live, self.curves = self.params, {}  # the section in use (SectionCurves)
        # A section of fibers: the rule, the law and one state per fiber.
        self.law = law
        self.fibers = 0
        if law is not None:
            values = dict(zip(PARAMETERS, np.asarray(params, dtype=np.float64), strict=True))
            if not (values["A"] > 0.0 and values["I1"] > 0.0 and values["I2"] > 0.0):
                raise ValueError(f"{name}: a fiber section needs A, I1 and I2 positive")
            xi, eta, omega = section_rule(shape, points)
            self.fibers = F = len(omega)
            self._xi = wp.array(xi, dtype=f64, **dev)
            self._eta = wp.array(eta, dtype=f64, **dev)
            self._omega = wp.array(omega, dtype=f64, **dev)
            self.law_params = wp.array(
                [np.asarray(law_params, dtype=np.float64)], dtype=law.param_vector(f64), **grad_on
            )
            self._fibers = _make_fibers(law)
            rows = np.tile(np.asarray(law.initial_state, dtype=np.float64), (E * F, 1))
            self._init_history(law.state_vector(f64), rows)
        # Data of the last update.
        self._zero = wp.zeros((E, SLOTS), dtype=vec3d, **dev)
        self.data = self._new_data()
        self.block_count = E * SLOTS * SLOTS
        self._L0_host = L0
        # The six unit resultants, for the columns of G (the module docstring).
        self._units = []
        for k in range(6):
            unit = np.zeros((2, E, 3))
            unit[k // 3, :, k % 3] = 1.0
            self._units.append((wp.array(unit[0], dtype=vec3d, **dev), wp.array(unit[1], dtype=vec3d, **dev)))
        self._G = wp.zeros((6, E, SLOTS), dtype=vec3d, **dev)
        # The twelve seeds of the tangent: one component of one slot, in every element.
        self._seeds = []
        for slot in range(SLOTS):
            for component in range(3):
                seed = np.zeros((E, SLOTS, 3))
                seed[:, slot, component] = 1.0
                self._seeds.append((slot, component, wp.array(seed, dtype=vec3d, **dev)))

    def node_entries(self) -> np.ndarray:
        """(E, 2) the displacement entries of the two ends."""
        return self.emap.numpy()[:, [0, 2]]

    def follow_node_positions(self, array: wp.array, rows: np.ndarray) -> None:
        """Take X, L0 and Q from `array`, (E, 2) `rows` of it, at every update."""
        self._positions = array
        self._position_rows = wp.array(np.asarray(rows, dtype=np.int32), dtype=wp.int32, device=self.device)
        from_y = np.abs(self.Q.numpy()[:, 0, 2]) > 0.5  # the rule of `element_frames`
        self._from_y = wp.array(from_y.astype(np.int32), dtype=wp.int32, device=self.device)
        # Work arrays from here on: X was a parameter, whose gradient an
        # earlier pass may have left, and the next pass would add to it.
        self.X.grad.zero_()
        self.L0 = wp.clone(self.L0, requires_grad=True)
        self.Q = wp.clone(self.Q, requires_grad=True)

    def node_positions_refusal(self) -> str | None:
        if self.law is not None:
            return "a section of fibers with a law"
        section = self.params.numpy()
        equal = section[4] == section[5] and section[6] == section[7]
        if equal and not any(i in self.curves for i in (4, 5, 6, 7)):  # A1, A2, I1, I2
            return None
        near = np.abs(np.abs(self.Q.numpy()[:, 0, 2]) - 0.5) < AXES_MARGIN
        if near.any():
            return (
                f"element {int(np.flatnonzero(near)[0]) + 1} of the part: its axis is 60 degrees from global x, where "
                "FEBio's rule turns the axes of the section, and A1, A2 or I1, I2 differ"
            )
        return None

    def _new_data(self) -> dict:
        opts = dict(device=self.device, requires_grad=True)
        E = self.count
        sums = {}
        if self.law is not None:
            sums = {name: wp.zeros(E, dtype=f64, **opts) for name in ("N3", "M1", "M2")}
            sums["T"] = wp.zeros(E, dtype=mat33d, **opts)
        return dict(
            **sums,
            D=wp.zeros(E, dtype=mat66d, **opts),
            Gamma=wp.zeros(E, dtype=vec3d, **opts),
            Kappa=wp.zeros(E, dtype=vec3d, **opts),
            N=wp.zeros(E, dtype=vec3d, **opts),
            M=wp.zeros(E, dtype=vec3d, **opts),
            fe=wp.zeros((E, SLOTS), dtype=vec3d, **opts),
            t=wp.zeros(E, dtype=vec3d, **opts),
            m=wp.zeros(E, dtype=vec3d, **opts),
            frame=wp.zeros(E, dtype=mat33d, **opts),
        )

    def _section(self, data: dict, start: wp.array | None, trial: wp.array | None) -> None:
        """The force and the moment of the section from its strains: with
        fibers, from the history `start` and into `trial`."""
        if self.law is not None:
            for name in ("N3", "M1", "M2", "T"):
                data[name].zero_()
            sums = [data["N3"], data["M1"], data["M2"], data["T"]]
            wp.launch(
                self._fibers,
                dim=(self.count, self.fibers),
                inputs=[
                    self.fibers,
                    self.live,
                    self.law_params,
                    self._xi,
                    self._eta,
                    self._omega,
                    data["Gamma"],
                    data["Kappa"],
                    start,
                ],
                outputs=[*sums, trial],
                device=self.device,
            )
            wp.launch(
                _fiber_section,
                dim=self.count,
                inputs=[self.live, data["Gamma"], data["Kappa"], *sums],
                outputs=[data["N"], data["M"], data["D"]],
                device=self.device,
            )
            return
        wp.launch(
            _linear_section,
            dim=self.count,
            inputs=[self.live, data["Gamma"], data["Kappa"]],
            outputs=[data["N"], data["M"], data["D"]],
            device=self.device,
        )

    def _launch(self, u: wp.array, de: wp.array, data: dict, start=None, trial=None) -> None:
        geometry = [self.emap, self.X, self.L0, self.Q, u, de]
        wp.launch(_strains, dim=self.count, inputs=geometry, outputs=[data["Gamma"], data["Kappa"]], device=self.device)
        self._section(data, start, trial)
        wp.launch(
            _forces,
            dim=self.count,
            inputs=[*geometry, data["N"], data["M"]],
            outputs=[data["fe"], data["t"], data["m"], data["frame"]],
            device=self.device,
        )

    # -- Term ----------------------------------------------------------------

    def bind_blocks(self, rows, cols, vals) -> None:
        super().bind_blocks(rows, cols, vals)
        wp.launch(
            _fill_rows_cols,
            dim=(self.count, SLOTS, SLOTS),
            inputs=[SLOTS, self.emap],
            outputs=[rows, cols],
            device=self.device,
        )

    def update(self, state: State) -> int:
        self._last_u = state.u
        self.section_at(state.time)
        if self._positions is not None:
            wp.launch(
                _reference,
                dim=self.count,
                inputs=[self._positions, self._position_rows, self._from_y],
                outputs=[self.X, self.L0, self.Q],
                device=self.device,
            )
        if self.history:
            # From the history the State holds, or the committed one.
            start = self._history_start(state)
            self._launch(state.u, self._zero, self.data, start, self.trial)
            self._history_evaluated(state, start)
        else:
            self._launch(state.u, self._zero, self.data)
        return OK if np.isfinite(self.data["fe"].numpy()).all() else NON_FINITE

    def commit(self, trial_history=None) -> None:
        """Accept a converged time step, after checking that no node of the
        part has turned near a whole turn from the reference (WHOLE_TURN)."""
        if self._last_u is not None:
            theta = np.linalg.norm(self._last_u.numpy()[self._rotation_rows], axis=1)
            k = int(np.argmax(theta))
            if theta[k] >= WHOLE_TURN:
                raise ValueError(
                    f"{self.name!r}: the rotation vector of entry {int(self._rotation_rows[k])} has length "
                    f"{theta[k]:.4f} rad, within {2.0 * np.pi - WHOLE_TURN:.2f} rad of a whole turn from the "
                    f"reference, where the map from the vector to the rotation loses rank. The {TYPE} keeps the "
                    "total rotation vector of a node as its unknown and is not built for more than a turn "
                    "(docs/design/beams.md, section 12). FEBio's element has no such limit: "
                    'build_system(model, beams="febio")'
                )
        super().commit(trial_history)

    def residual(self, state: State, history: Any, out: wp.array) -> None:
        if state.alpha_f != 1.0:
            raise NotImplementedError(f"{self.name!r}: the {TYPE} is built for alpha_f = 1 only")
        wp.launch(
            _scatter, dim=(self.count, SLOTS), inputs=[self.emap, self.data["fe"]], outputs=[out], device=self.device
        )

    def linearize(self, state: State, history: Any, exact: bool = False) -> BlockTangent:
        """The derivative of the internal force with respect to the entries
        of each element: G D G^T / L and the geometric part by twelve
        reverse passes over the force kernel (the module docstring). The
        same matrix for Newton and for the adjoint."""
        de = wp.zeros((self.count, SLOTS), dtype=vec3d, device=self.device, requires_grad=True)
        data = self._new_data()
        # With fibers: from the history of the State, into a trial array of
        # its own, so that the domain's is left as `update` wrote it.
        start = self._history_start(state) if self.history else None
        trial = self._new_trial() if self.history else None
        geometry = [self.emap, self.X, self.L0, self.Q, state.u]
        dev = dict(device=self.device)
        wp.launch(
            _strains, dim=self.count, inputs=[*geometry, self._zero], outputs=[data["Gamma"], data["Kappa"]], **dev
        )
        self._section(data, start, trial)
        # The geometric part: the force at fixed resultants, on a tape.
        tape = wp.Tape()
        with tape:
            wp.launch(
                _forces,
                dim=self.count,
                inputs=[*geometry, de, data["N"], data["M"]],
                outputs=[data["fe"], data["t"], data["m"], data["frame"]],
                **dev,
            )
        for slot, component, seed in self._seeds:
            tape.backward(grads={data["fe"]: seed})
            wp.launch(
                _write_row, dim=(self.count, SLOTS), inputs=[de.grad, slot, component], outputs=[self.vals], **dev
            )
            tape.zero()
        # The material part: the columns of G, then G D G^T / L.
        scratch = self._new_data()
        for k, (N, M) in enumerate(self._units):
            wp.launch(
                _forces,
                dim=self.count,
                inputs=[*geometry, self._zero, N, M],
                outputs=[scratch["fe"], scratch["t"], scratch["m"], scratch["frame"]],
                **dev,
            )
            wp.copy(self._G, scratch["fe"], dest_offset=k * self.count * SLOTS, count=self.count * SLOTS)
        wp.launch(
            _add_material,
            dim=(self.count, SLOTS, SLOTS),
            inputs=[self.L0, data["D"], self._G],
            outputs=[self.vals],
            **dev,
        )
        return BlockTangent(self.n, self.rows, self.cols, self.vals)

    def linearize_by_tape(self, state: State) -> BlockTangent:
        """The same tangent with the whole update on a tape, fibers and all:
        twelve reverse passes through everything. Slower as the fibers grow
        in number; kept as the check of `linearize`."""
        de = wp.zeros((self.count, SLOTS), dtype=vec3d, device=self.device, requires_grad=True)
        data = self._new_data()
        start = self._history_start(state) if self.history else None
        trial = self._new_trial() if self.history else None
        tape = wp.Tape()
        with tape:
            self._launch(state.u, de, data, start, trial)
        for slot, component, seed in self._seeds:
            tape.backward(grads={data["fe"]: seed})
            wp.launch(
                _write_row,
                dim=(self.count, SLOTS),
                inputs=[de.grad, slot, component],
                outputs=[self.vals],
                device=self.device,
            )
            tape.zero()
        return BlockTangent(self.n, self.rows, self.cols, self.vals)

    def mass_coefficients(self) -> np.ndarray:
        """One number per block, in the order of the blocks: the consistent
        mass of the translations and one rotary inertia at each node (the
        module docstring, "Dynamic steps")."""
        values = dict(zip(PARAMETERS, self.params.numpy(), strict=True))
        translation = values["density"] * values["A"] * self._L0_host
        rotation = values["density"] * (2.0 / 3.0) * (values["I1"] + values["I2"]) * self._L0_host / 2.0
        mass = np.zeros((self.count, SLOTS, SLOTS))
        mass[:, 0, 0] = mass[:, 2, 2] = translation / 3.0
        mass[:, 0, 2] = mass[:, 2, 0] = translation / 6.0
        mass[:, 1, 1] = mass[:, 3, 3] = rotation
        return mass.reshape(-1)

    def lumped_mass(self) -> tuple:
        """(entries, mass) for a body force: the displacement entries of the
        two nodes of each element, with half its mass each. The rotation
        entries carry no weight."""
        emap = self.emap.numpy()
        values = self.params.numpy()
        half = 0.5 * float(values[0]) * float(values[3]) * self._L0_host
        return emap[:, [0, 2]].reshape(-1), np.repeat(half, 2)

    def write_mass(self, mass: wp.array, offset: int) -> bool:
        """The mass from the section array, so it passes a gradient to it (Term.write_mass)."""
        inputs = [self.params, self.L0, offset]
        wp.launch(_beam_mass, dim=self.count, inputs=inputs, outputs=[mass], device=self.device)
        return True

    def add_lumped_mass(self, out: wp.array) -> bool:
        """The weight of a body force, likewise (Term.add_lumped_mass)."""
        inputs = [self.emap, self.params, self.L0]
        wp.launch(_beam_lumped_mass, dim=self.count, inputs=inputs, outputs=[out], device=self.device)
        return True

    def parameters(self) -> dict:
        own = {"section": self.params}
        if self._positions is None:
            own["reference_position"] = self.X
        if self.release is not None:
            own["release_factor"] = self.release
        if self.radius is not None:
            own["wire_radius"] = self.radius
        if self.law is not None:
            own["law"] = self.law_params
        return own

    def fiber_state(self, state: State | None = None) -> np.ndarray:
        """The state of every fiber, (E, F, state size), on the host: at
        the end of `state`, or as committed."""
        array = self.committed if state is None else state.history[self.name][1]
        return array.numpy().reshape(self.count, self.fibers, -1).copy()

    # -- beyond Term ---------------------------------------------------------

    @property
    def parameter_names(self) -> tuple:
        return PARAMETERS

    def plot(self, variable: str) -> np.ndarray:
        """Host copy of a plot variable at the last update, (E, 3), by
        FEBio's names for a beam: "beam stress" (t), "beam stress couple"
        (m), and "beam strain" and "beam curvature", the material measures
        turned to the current frame as FEBio writes them."""
        d = self.data
        if variable == "beam stress":
            return d["t"].numpy().copy()
        if variable == "beam stress couple":
            return d["m"].numpy().copy()
        measure = {"beam strain": d["Gamma"], "beam curvature": d["Kappa"]}[variable].numpy()
        return np.einsum("eij,ej->ei", d["frame"].numpy(), measure)
