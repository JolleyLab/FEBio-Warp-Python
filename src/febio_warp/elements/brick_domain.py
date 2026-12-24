"""Brick domain: hex8, penta6 and tet4 solids and quad4 and tri3 shells as one term.

The element mathematics is that of the fixture in elements/brick8.py, which
documents how a FEBio quad4 "elastic-shell" is the same trilinear brick as a
hex8. What changes here is the structure around it.

FEBio counterpart
    FEElasticSolidDomain and FEElasticShellDomain: Update (stresses at the
    integration points), InternalForces, StiffnessMatrix.
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEElasticSolidDomain.cpp
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEElasticShellDomain.cpp

Same as FEBio
    The three calls and what each computes; updated Lagrangian; FEBio's
    integration points in FEBio's order; Cauchy stress and the spatial tangent
    from the material.

Different, and why
    A domain is a batch: one element type, one material tree, three kernels
    with no branch on type. FEBio stores stress on material point objects;
    here `update` stores point data in flat device arrays (stress, 6x6
    tangent, spatial shape gradients, weight) and the force and stiffness
    kernels read them, so the material is called once per point per iterate
    (lesson 1 of the assembly note). The force path (`update`, `residual`) is
    written for reverse mode, so the adjoint gets d(residual)/d(parameters)
    from a tape without a second implementation of the element.

History at the integration points
    A material with history (materials/history.py; FEBio: material point
    data with Init and Update) has two more arrays here, one row per
    integration point: `committed`, the state at the last converged time
    step, and `trial`, the state of the iterate. `update` reads the first
    and writes the second, at every iterate from the same committed array.
    `commit`, which the Newton loop calls when a time step has converged,
    makes the trial array the committed one and takes a new trial array; a
    time step that is cut leaves the committed array as it was, so
    `rollback` has nothing to do. The converged State gets references to
    the array its time step started from and the one it ended with
    (`State.history`), and an `update` with that State reads the first
    again, whatever the domain has moved on to: a converged State can be
    evaluated on its own. FEBio keeps both sets of values at the material
    point and copies current to previous at the start of the next time step
    (FEMaterialPointData::Update, called from PreSolveUpdate); the two
    orders give the same values to every evaluation.

    In a dynamic step with alpha_f below 1 the update is at the
    configuration alpha_f x + (1 - alpha_f) x_n, like the elastic one, and
    the history that is committed is the one computed there: FEBio's
    material point has that deformation gradient when the material is
    called (FEElasticSolidDomain::UpdateElementStress). At alpha_f = 1/2
    FEBio also corrects the stress with the strain energy of the material,
    which a material with history does not give here: refused.

    Gradients: the reverse sweep over the steps of a run carries the
    sensitivity of the history from step to step
    (sensitivity/over_steps.py; docs/design/nitinol.md, section 5). It reads
    `trial`, the array `update` writes, and the pair each State holds. The
    forward sweep (sensitivity/forward.py) carries it too. The adjoint and
    the forward sensitivity of one state alone refuse such a domain.
"""

# No `from __future__ import annotations` here: the kernels below are built in a
# closure and Warp evaluates their annotations (pvec, gvec) when they are made.
from typing import Any

import numpy as np
import warp as wp

from ..assembly.system import BlockTangent, State, Term
from ..materials.history import has_history
from ..materials.status import NEGATIVE_JACOBIAN, NON_FINITE, OK
from .brick8 import consistent_mass, element_tables, voigt
from .material_curves import apply_material_curves, curved_parameters

vec3d = wp.vec3d
mat33d = wp.mat33d
mat66d = wp.types.matrix(shape=(6, 6), dtype=wp.float64)

_KERNELS = {}
_NEWTON_KERNELS = {}


@wp.func
def _principal_values(E: mat33d):
    """Eigenvalues of a symmetric tensor in descending order, by the closed
    form of FEBio's mat3ds::exact_eigen (FECore/mat3d.cpp), which its log
    variables E1, E2, E3 and s1, s2, s3 use."""
    third = wp.float64(1.0 / 3.0)
    s3 = wp.float64(1.7320508075688772)
    s2 = wp.float64(1.4142135623730951)
    tr = wp.trace(E)
    S = E - (third * tr) * wp.identity(n=3, dtype=wp.float64)
    S2 = S * S
    T = S2 - (third * wp.trace(S2)) * wp.identity(n=3, dtype=wp.float64)
    nS = wp.sqrt(wp.ddot(S, S))
    nT = wp.sqrt(wp.ddot(T, T))
    D = nS * nT
    if D > wp.float64(0.0):
        w = wp.clamp(wp.ddot(S, T) / D, wp.float64(-1.0), wp.float64(1.0))
        t = wp.asin(w) * third
        z = tr / s3
        return vec3d(
            z / s3 + (nS / s2) * (wp.sin(t) / s3 + wp.cos(t)),
            z / s3 - (s2 / s3) * nS * wp.sin(t),
            z / s3 + (nS / s2) * (wp.sin(t) / s3 - wp.cos(t)),
        )
    # A multiple of the identity; FEBio returns the diagonal here.
    return vec3d(E[0, 0], E[1, 1], E[2, 2])


def _make_point_mean(dtype):
    @wp.kernel(module="unique")
    def mean(values: wp.array2d(dtype=dtype), out: wp.array(dtype=dtype)):
        e = wp.tid()
        total = values[e, 0]
        for q in range(1, values.shape[1]):
            total = total + values[e, q]
        out[e] = total / wp.float64(values.shape[1])

    return mean


_POINT_MEAN = {t: _make_point_mean(t) for t in (wp.float64, vec3d, mat33d)}


def point_mean(values: wp.array) -> np.ndarray:
    """Host copy of the mean over the integration points of an (E, Q) device
    array, taken on the device so that E values are copied and not E x Q:
    how FEBio forms an element value (writeAverageElementValue). For
    outputs; not on a tape."""
    out = wp.zeros(values.shape[0], dtype=values.dtype, device=values.device)
    wp.launch(_POINT_MEAN[values.dtype], dim=values.shape[0], inputs=[values], outputs=[out], device=values.device)
    return out.numpy()


@wp.kernel
def _right_stretch(
    strain: wp.array2d(dtype=mat33d),  # (E, Q) Green-Lagrange strain
    stretch: wp.array2d(dtype=mat33d),  # (E, Q)
):
    """The right stretch tensor U = sqrt(C), C = 1 + 2 E, at every
    integration point, by the eigenvalues and eigenvectors of C. FEBio:
    FEElasticMaterialPoint::RightStretch. An output: not differentiated."""
    e, q = wp.tid()
    C = wp.float64(2.0) * strain[e, q] + wp.identity(n=3, dtype=wp.float64)
    V, c = wp.eig3(C)
    root = vec3d(
        wp.sqrt(wp.max(c[0], wp.float64(0.0))),
        wp.sqrt(wp.max(c[1], wp.float64(0.0))),
        wp.sqrt(wp.max(c[2], wp.float64(0.0))),
    )
    stretch[e, q] = V * wp.diag(root) * wp.transpose(V)


@wp.kernel
def _principal_of(
    tensor: wp.array2d(dtype=mat33d),  # (E, Q) symmetric
    principal: wp.array2d(dtype=vec3d),  # (E, Q), descending
):
    """Principal values of a symmetric tensor at every integration point, by
    FEBio's closed form (mat3ds::exact_eigen)."""
    e, q = wp.tid()
    principal[e, q] = _principal_values(tensor[e, q])


_STATE_KERNELS = {}


def _make_state_kernels(nodes: int):
    """The strain and relative-volume kernels for one number of element
    nodes. The number is a constant of the kernels and not read from the
    arrays: Warp unrolls a loop over a constant, and it does not
    differentiate a loop of variable length that updates a local (J0, Jt),
    so with `range(X.shape[1])` the tape returned a zero gradient."""
    if nodes in _STATE_KERNELS:
        return _STATE_KERNELS[nodes]
    NODES = nodes

    def lagrange_strain(
        X: wp.array2d(dtype=vec3d),  # (E, nodes) reference positions
        emap: wp.array2d(dtype=wp.int32),  # (E, nodes) entry of each element node
        u: wp.array(dtype=vec3d),
        dN: wp.array3d(dtype=wp.float64),  # (Q, nodes, 3)
        strain: wp.array2d(dtype=mat33d),  # (E, Q)
        principal: wp.array2d(dtype=vec3d),  # (E, Q), descending
    ):
        """Green-Lagrange strain E = (F^T F - I) / 2 at every integration point,
        with F as the domain's update kernel forms it, and its principal values.
        FEBio: FEElasticMaterialPoint::Strain. A kernel on the State with its
        inputs and outputs declared, so that an objective can be built on it."""
        e, q = wp.tid()
        J0 = mat33d()
        Jt = mat33d()
        for i in range(NODES):
            dn = vec3d(dN[q, i, 0], dN[q, i, 1], dN[q, i, 2])
            Xi = X[e, i]
            J0 = J0 + wp.outer(Xi, dn)
            Jt = Jt + wp.outer(Xi + u[emap[e, i]], dn)
        F = Jt * wp.inverse(J0)
        E = wp.float64(0.5) * (wp.transpose(F) * F - wp.identity(n=3, dtype=wp.float64))
        strain[e, q] = E
        principal[e, q] = _principal_values(E)

    def relative_volume(
        X: wp.array2d(dtype=vec3d),  # (E, nodes) reference positions
        emap: wp.array2d(dtype=wp.int32),  # (E, nodes) entry of each element node
        u: wp.array(dtype=vec3d),
        dN: wp.array3d(dtype=wp.float64),  # (Q, nodes, 3)
        J: wp.array2d(dtype=wp.float64),  # (E, Q)
    ):
        """J = det F at every integration point, with F as the domain's update
        kernel forms it. FEBio: FEElasticMaterialPoint::m_J, which the plot
        variable "relative volume" and the log variable J average over the
        points of an element. A kernel on the State, as `lagrange_strain`."""
        e, q = wp.tid()
        J0 = mat33d()
        Jt = mat33d()
        for i in range(NODES):
            dn = vec3d(dN[q, i, 0], dN[q, i, 1], dN[q, i, 2])
            Xi = X[e, i]
            J0 = J0 + wp.outer(Xi, dn)
            Jt = Jt + wp.outer(Xi + u[emap[e, i]], dn)
        J[e, q] = wp.determinant(Jt) / wp.determinant(J0)

    def deformation_gradient(
        X: wp.array2d(dtype=vec3d),  # (E, nodes) reference positions
        emap: wp.array2d(dtype=wp.int32),  # (E, nodes) entry of each element node
        u: wp.array(dtype=vec3d),
        dN: wp.array3d(dtype=wp.float64),  # (Q, nodes, 3)
        F: wp.array2d(dtype=mat33d),  # (E, Q)
    ):
        """F at every integration point, as the domain's update kernel forms
        it. FEBio: FEElasticMaterialPoint::m_F, which the log variables Fxx
        ... Fzz average over the points of an element. A kernel on the
        State, as `lagrange_strain`."""
        e, q = wp.tid()
        J0 = mat33d()
        Jt = mat33d()
        for i in range(NODES):
            dn = vec3d(dN[q, i, 0], dN[q, i, 1], dN[q, i, 2])
            Xi = X[e, i]
            J0 = J0 + wp.outer(Xi, dn)
            Jt = Jt + wp.outer(Xi + u[emap[e, i]], dn)
        F[e, q] = Jt * wp.inverse(J0)

    def point_values(
        X: wp.array2d(dtype=vec3d),  # (E, nodes) reference positions
        emap: wp.array2d(dtype=wp.int32),  # (E, nodes) entry of each element node
        field: wp.array(dtype=vec3d),  # one 3-vector per entry
        N: wp.array2d(dtype=wp.float64),  # (Q, nodes) shape values
        reference: wp.float64,  # 1: add the reference position, 0: not
        out: wp.array2d(dtype=vec3d),  # (E, Q)
    ):
        """A nodal field interpolated to every integration point,
        sum_i N_i (reference X_i + field_i): with reference 1 and the
        displacement, the current position of the point (FEBio's
        FEMaterialPoint::m_rt); with reference 0 and the velocity or the
        acceleration, FEElasticMaterialPoint::m_v or m_a. A shell is the
        solid of its two faces, so this is FEBio's
        FESSIShellDomain::evaluate(el, front, back, n) there."""
        e, q = wp.tid()
        total = vec3d()
        for i in range(NODES):
            total = total + N[q, i] * (reference * X[e, i] + field[emap[e, i]])
        out[e, q] = total

    kernels = tuple(
        wp.kernel(f, module="unique") for f in (lagrange_strain, relative_volume, deformation_gradient, point_values)
    )
    _STATE_KERNELS[nodes] = kernels
    return kernels


#: How a material's strain energy is reported, as FEBio's StrainEnergyDensity
#: and DevStrainEnergyDensity give it (`energy_kind`).
ENERGY_COUPLED = 0  # W = energy(F); no deviatoric energy
ENERGY_UNCOUPLED = 1  # W_dev = energy(F), the deviatoric part; W = W_dev + U(J)
ENERGY_ZERO = 2  # FEBio's StrainEnergyDensity is 0 for the material

#: FEBio's materials whose StrainEnergyDensity is the base class's, 0:
#: FEViscoElasticMaterial overrides it to return 0 (FEViscoElasticMaterial.h;
#: the full form in the .cpp is commented out) and FEPrestrainElastic does
#: not override FEElasticMaterial::StrainEnergyDensity, which returns 0
#: (FEElasticMaterial.cpp). Read at e4df3f8; both seen as 0 in FEBio 4.13.0
#: (se_biaxial_quad4_viscoelastic, se_biaxial_quad4_prestrain).
ZERO_ENERGY_TYPES = ("viscoelastic", "prestrain elastic")


def energy_kind(bound) -> int | None:
    """How FEBio reports the strain energy of a part's material, or None
    where this code does not produce it.

    None for a material with no energy here (a material with history other
    than `viscoelastic`), for "uncoupled prestrain elastic" (FEBio's sed
    there is U(J) alone, its deviatoric energy being the base class's 0;
    not built, as no case runs it), and for a mixture that holds a
    prestrain or viscoelastic material (FEBio sums the children, those
    giving 0; not built)."""
    febio_type = bound.febio_type
    if febio_type in ZERO_ENERGY_TYPES:
        return ENERGY_ZERO
    name = bound.model.name
    if febio_type == "uncoupled prestrain elastic" or "prestrain" in name or "viscoelastic" in name:
        return None
    if bound.model.energy is None:
        return None
    return ENERGY_UNCOUPLED if bound.model.formulation == "uncoupled" else ENERGY_COUPLED


_ENERGY_KERNELS = {}


def _make_energy_kernels(bound, kind: int, nodes: int, points: int):
    """The strain energy kernels of a domain for one material tree: the
    energy densities at every point, and the element integral.

    FEBio counterpart
        sed (FELogElemStrainEnergyDensity, FEBioMechData.cpp): the mean over
        the points of StrainEnergyDensity(mp).
        devsed (FELogElemDevStrainEnergyDensity): the same with
        DevStrainEnergyDensity of an uncoupled material, 0 for any other.
        element strain energy (FEPlotElementStrainEnergy, FEBioMechPlot.cpp):
        sum over the points of StrainEnergyDensity(mp) detJ0 w, the integral
        over the reference volume of the element; for a shell
        _writeIntegratedElementValueT of FESSIShellDomain.cpp, with detJ0 the
        determinant of the reference covariant basis at the point
        (FESSIShellDomain::detJ0), which is the J0 of the brick here.
        For an uncoupled material StrainEnergyDensity is
        DevStrainEnergyDensity + U(J) with J = det F of the point
        (FEUncoupledMaterial::StrainEnergyDensity), not the element's
        dilatation of the three-field domain.

    The deformation gradient is the one the update kernel forms, at
    State.domain_u, as `lagrange_strain`. Written for reverse mode: the
    launches declare their inputs and outputs, so an objective built on the
    element strain energy is on the tape, through the displacement and the
    material parameters."""
    key = (bound.model.name, kind, nodes, points)
    if key in _ENERGY_KERNELS:
        return _ENERGY_KERNELS[key]
    NODES = nodes
    POINTS = points
    KIND = kind
    pvec = bound.model.param_vector(wp.float64)
    gvec = bound.model.geometry_vector(wp.float64)
    if kind == ENERGY_ZERO:

        @wp.func
        def energy(F: mat33d, g: gvec, p: pvec):
            return wp.float64(0.0)

    else:
        energy = bound.model.energy
    if kind == ENERGY_UNCOUPLED:
        from ..materials.volumetric import make_volumetric

        U, _, _ = make_volumetric(dict(bound.model.options).get("pressure_model", "default"))
        K_INDEX = bound.model.param_names.index("k")
    else:

        @wp.func
        def U(J: wp.float64, k: wp.float64):
            return wp.float64(0.0)

        K_INDEX = 0

    def densities(
        X: wp.array2d(dtype=vec3d),  # (E, nodes) reference positions
        emap: wp.array2d(dtype=wp.int32),
        u: wp.array(dtype=vec3d),
        dN: wp.array3d(dtype=wp.float64),  # (Q, nodes, 3)
        gw: wp.array(dtype=wp.float64),  # (Q,)
        params: wp.array(dtype=pvec),
        geom: wp.array(dtype=gvec),
        by_point: int,
        W: wp.array2d(dtype=wp.float64),  # (E, Q) StrainEnergyDensity
        W_dev: wp.array2d(dtype=wp.float64),  # (E, Q) DevStrainEnergyDensity, 0 for a coupled material
        W_dv: wp.array2d(dtype=wp.float64),  # (E, Q) W detJ0 w
    ):
        """Strain energy per reference volume at one point, W, and W times the
        reference volume of the point. An uncoupled material: W = W_dev + U(J)
        (FEUncoupledMaterial::StrainEnergyDensity). W_dev is 0 for any other."""
        e, q = wp.tid()
        J0 = mat33d()
        Jt = mat33d()
        for i in range(NODES):
            dn = vec3d(dN[q, i, 0], dN[q, i, 1], dN[q, i, 2])
            Xi = X[e, i]
            J0 = J0 + wp.outer(Xi, dn)
            Jt = Jt + wp.outer(Xi + u[emap[e, i]], dn)
        F = Jt * wp.inverse(J0)
        p = params[0]
        w0 = energy(F, geom[e * (1 + by_point * (POINTS - 1)) + q * by_point], p)
        total = w0
        dev = wp.float64(0.0)
        if wp.static(KIND == ENERGY_UNCOUPLED):
            dev = w0
            total = w0 + U(wp.determinant(F), p[K_INDEX])
        W[e, q] = total
        W_dev[e, q] = dev
        W_dv[e, q] = total * wp.determinant(J0) * gw[q]

    def integral(W_dv: wp.array2d(dtype=wp.float64), out: wp.array(dtype=wp.float64)):
        e = wp.tid()
        total = wp.float64(0.0)
        for q in range(POINTS):
            total = total + W_dv[e, q]
        out[e] = total

    kernels = (wp.kernel(densities, module="unique"), wp.kernel(integral, module="unique"))
    _ENERGY_KERNELS[key] = kernels
    return kernels


@wp.kernel
def _shell_thickness(
    X: wp.array2d(dtype=vec3d),  # (E, 2 m): the m nodes of the back face, then those of the front face
    emap: wp.array2d(dtype=wp.int32),
    u: wp.array(dtype=vec3d),
    thickness: wp.array2d(dtype=wp.float64),  # (E, m): 4 for quad4, 3 for tri3
):
    """Current thickness of a shell element at each of its nodes: the length
    of the current director, front face position minus back face position.
    FEBio: FESSIShellDomain::Update sets FEShellElement::m_ht[j] to the norm
    of the director FENode::m_dt of node j, and FEPlotShellThickness writes
    m_ht per element and node."""
    e, j = wp.tid()
    m = thickness.shape[1]
    front = X[e, j + m] + u[emap[e, j + m]]
    back = X[e, j] + u[emap[e, j]]
    thickness[e, j] = wp.length(front - back)


def use_point_geometry(domain) -> None:
    """`geom` of a domain from (E,) to (E Q,), row e Q + q, each point
    starting with the row of its element. Shared by the brick and the
    three-field domains; FEBio keeps all such data at the material point."""
    if domain.geometry_by_point:
        return
    host = np.repeat(domain.geom.numpy(), domain.points, axis=0)
    domain.geom = wp.array(host, dtype=domain.geom.dtype, device=domain.device)
    domain.geometry_by_point = 1


_PRESTRAIN_COPY = {}


def _prestrain_copy_kernel(gvec):
    """The kernel that writes a per-element F0 (mat33d) into the first nine
    numbers of each geometry row, row by row (the layout of the field
    "prestrain", materials/prestrain.py), and keeps the rest of the row.
    `rest` is read and `geom` written, so the launch can sit on a tape: the
    gradient of `geom` passes to F0 (`BrickDomain.prestrain_as_parameter`)."""
    key = gvec
    if key in _PRESTRAIN_COPY:
        return _PRESTRAIN_COPY[key]

    def copy(
        F0: wp.array(dtype=mat33d),  # (E,) the prestrain gradient per element
        rest: wp.array(dtype=gvec),  # (E,) the geometry rows as bound
        geom: wp.array(dtype=gvec),  # (E,) out
    ):
        e = wp.tid()
        g = rest[e]
        F = F0[e]
        for i in range(3):
            for j in range(3):
                g[3 * i + j] = F[i, j]
        geom[e] = g

    kernel = wp.kernel(copy, module="unique")
    _PRESTRAIN_COPY[key] = kernel
    return kernel


def _make_kernels(bound, nodes: int = 8, points: int = 8):
    """The three kernels of a brick domain for one material tree, one
    number of element nodes (8: hex8 and the quad4 shell; 6: penta6) and one
    number of integration points. Both numbers are constants of the kernels,
    so that Warp unrolls the loops over them (see `_make_state_kernels`)."""
    key = (bound.model.name, nodes, points)
    if key in _KERNELS:
        return _KERNELS[key]
    NODES = nodes
    POINTS = points
    history = has_history(bound.model)
    pvec = bound.model.param_vector(wp.float64)
    gvec = bound.model.geometry_vector(wp.float64)

    if history:
        material_update = bound.model.update
        svec = bound.model.state_vector()

        def update(
            X: wp.array2d(dtype=vec3d),  # (E, 8) reference positions
            emap: wp.array2d(dtype=wp.int32),  # (E, 8) entry of each brick node
            u: wp.array(dtype=vec3d),  # solution, one 3-vector per entry
            dN: wp.array3d(dtype=wp.float64),  # (Q, 8, 3) shape derivatives
            gw: wp.array(dtype=wp.float64),  # (Q,) weights
            params: wp.array(dtype=pvec),  # material parameters of the batch
            geom: wp.array(dtype=gvec),  # (E,) material axes and fibers, or (E Q,) by point
            by_point: int,  # 0: one geometry row per element; 1: one per integration point
            dt: wp.float64,  # size of the time step being solved
            committed: wp.array(dtype=svec),  # (E Q,) history at the last converged time step
            sigma: wp.array2d(dtype=mat33d),  # (E, Q) Cauchy stress
            c: wp.array2d(dtype=mat66d),  # (E, Q) spatial tangent, tens4ds order
            grad: wp.array3d(dtype=vec3d),  # (E, Q, 8) spatial gradient of N_i
            w: wp.array2d(dtype=wp.float64),  # (E, Q) current volume weight
            status: wp.array2d(dtype=wp.int32),  # (E, Q)
            trial: wp.array(dtype=svec),  # (E Q,) history of this iterate
        ):
            """Point data at one integration point of a material with
            history. The only call to the material. A point that fails
            keeps its committed history, so the trial array is always
            defined; the status stops the time step from being committed."""
            e, q = wp.tid()
            row = e * POINTS + q
            J0 = mat33d()
            Jt = mat33d()
            for i in range(NODES):
                dn = vec3d(dN[q, i, 0], dN[q, i, 1], dN[q, i, 2])
                Xi = X[e, i]
                J0 = J0 + wp.outer(Xi, dn)
                Jt = Jt + wp.outer(Xi + u[emap[e, i]], dn)
            detJ0 = wp.determinant(J0)
            detJt = wp.determinant(Jt)
            if detJ0 > wp.float64(0.0) and detJt > wp.float64(0.0):
                F = Jt * wp.inverse(J0)
                JtiT = wp.transpose(wp.inverse(Jt))
                s, cc, new_state = material_update(
                    F, geom[e * (1 + by_point * (POINTS - 1)) + q * by_point], params[0], committed[row], dt
                )
                if wp.isfinite(s) and wp.isfinite(cc) and wp.isfinite(new_state):
                    sigma[e, q] = s
                    c[e, q] = cc
                    w[e, q] = detJt * gw[q]
                    for i in range(NODES):
                        grad[e, q, i] = JtiT * vec3d(dN[q, i, 0], dN[q, i, 1], dN[q, i, 2])
                    trial[row] = new_state
                    status[e, q] = wp.static(OK)
                else:
                    trial[row] = committed[row]
                    status[e, q] = wp.static(NON_FINITE)
            else:
                trial[row] = committed[row]
                status[e, q] = wp.static(NEGATIVE_JACOBIAN)

    else:
        stress_and_tangent = bound.stress_and_tangent()

    def update_elastic(
        X: wp.array2d(dtype=vec3d),  # (E, 8) reference positions
        emap: wp.array2d(dtype=wp.int32),  # (E, 8) entry of each brick node
        u: wp.array(dtype=vec3d),  # solution, one 3-vector per entry
        dN: wp.array3d(dtype=wp.float64),  # (Q, 8, 3) shape derivatives
        gw: wp.array(dtype=wp.float64),  # (Q,) weights
        params: wp.array(dtype=pvec),  # material parameters of the batch
        geom: wp.array(dtype=gvec),  # (E,) material axes and fibers, or (E Q,) by point
        by_point: int,  # 0: one geometry row per element; 1: one per integration point
        sigma: wp.array2d(dtype=mat33d),  # (E, Q) Cauchy stress
        c: wp.array2d(dtype=mat66d),  # (E, Q) spatial tangent, tens4ds order
        grad: wp.array3d(dtype=vec3d),  # (E, Q, 8) spatial gradient of N_i
        w: wp.array2d(dtype=wp.float64),  # (E, Q) current volume weight
        status: wp.array2d(dtype=wp.int32),  # (E, Q)
    ):
        """Point data at one integration point. The only call to the material."""
        e, q = wp.tid()
        J0 = mat33d()
        Jt = mat33d()
        for i in range(NODES):
            dn = vec3d(dN[q, i, 0], dN[q, i, 1], dN[q, i, 2])
            Xi = X[e, i]
            J0 = J0 + wp.outer(Xi, dn)
            Jt = Jt + wp.outer(Xi + u[emap[e, i]], dn)
        detJ0 = wp.determinant(J0)
        detJt = wp.determinant(Jt)
        # A kernel cannot throw. FEBio throws NegativeJacobian here; this
        # writes a status code that the host reads after the launch.
        if detJ0 > wp.float64(0.0) and detJt > wp.float64(0.0):
            F = Jt * wp.inverse(J0)
            JtiT = wp.transpose(wp.inverse(Jt))
            s, cc = stress_and_tangent(F, geom[e * (1 + by_point * (POINTS - 1)) + q * by_point], params[0])
            if wp.isfinite(s) and wp.isfinite(cc):
                sigma[e, q] = s
                c[e, q] = cc
                w[e, q] = detJt * gw[q]
                for i in range(NODES):
                    grad[e, q, i] = JtiT * vec3d(dN[q, i, 0], dN[q, i, 1], dN[q, i, 2])
                status[e, q] = wp.static(OK)
            else:
                status[e, q] = wp.static(NON_FINITE)
        else:
            status[e, q] = wp.static(NEGATIVE_JACOBIAN)

    def internal_force(
        emap: wp.array2d(dtype=wp.int32),
        sigma: wp.array2d(dtype=mat33d),
        grad: wp.array3d(dtype=vec3d),
        w: wp.array2d(dtype=wp.float64),
        residual: wp.array(dtype=vec3d),
    ):
        """residual -= f_i, f_i = sum_q sigma grad N_i dv (FEBio's sign)."""
        e, i = wp.tid()
        f = vec3d()
        for q in range(POINTS):
            f = f + sigma[e, q] * grad[e, q, i] * w[e, q]
        wp.atomic_sub(residual, emap[e, i], f)

    def stiffness(
        emap: wp.array2d(dtype=wp.int32),
        sigma: wp.array2d(dtype=mat33d),
        c: wp.array2d(dtype=mat66d),
        grad: wp.array3d(dtype=vec3d),
        w: wp.array2d(dtype=wp.float64),
        scale: wp.float64,
        rows: wp.array(dtype=wp.int32),
        cols: wp.array(dtype=wp.int32),
        vals: wp.array(dtype=mat33d),
    ):
        """One 3x3 block per element node pair: material part
        (grad N_i . c . grad N_j, FEBio's vdotTdotv) plus geometric part
        (grad N_i . sigma grad N_j) I, times `scale`: alpha_f, which FEBio
        puts on the weight of both parts (ElementGeometricalStiffness,
        ElementMaterialStiffness), and which is the derivative of the
        configuration the point data is at with respect to the displacement
        of the time step. 1 unless alpha_f is below 1. Not taped."""
        e, i, j = wp.tid()
        nq = w.shape[1]
        k = mat33d()
        for q in range(nq):
            gi = grad[e, q, i]
            gj = grad[e, q, j]
            cc = c[e, q]
            ww = w[e, q]
            kg = wp.dot(gi, sigma[e, q] * gj) * ww
            for a in range(3):
                for b in range(3):
                    val = wp.float64(0.0)
                    for m in range(3):
                        for n in range(3):
                            val = val + gi[m] * cc[voigt(a, m), voigt(b, n)] * gj[n]
                    k[a, b] = k[a, b] + val * ww
                k[a, a] = k[a, a] + kg
        t = (e * NODES + i) * NODES + j
        rows[t] = emap[e, i]
        cols[t] = emap[e, j]
        vals[t] = scale * k

    functions = (update if history else update_elastic, internal_force, stiffness)
    kernels = tuple(wp.kernel(f, module="unique") for f in functions)
    _KERNELS[key] = kernels
    return kernels


_GRADIENT_KERNELS = {}


def _make_gradient_kernel(nodes: int):
    """Spatial gradients of the shape functions at a displacement, for one
    number of element nodes: what `update` writes to `grad`, alone."""
    if nodes in _GRADIENT_KERNELS:
        return _GRADIENT_KERNELS[nodes]
    NODES = nodes

    def spatial_gradients(
        X: wp.array2d(dtype=vec3d),
        emap: wp.array2d(dtype=wp.int32),
        u: wp.array(dtype=vec3d),
        dN: wp.array3d(dtype=wp.float64),
        grad: wp.array3d(dtype=vec3d),  # (E, Q, nodes)
    ):
        e, q = wp.tid()
        Jt = mat33d()
        for i in range(NODES):
            dn = vec3d(dN[q, i, 0], dN[q, i, 1], dN[q, i, 2])
            Jt = Jt + wp.outer(X[e, i] + u[emap[e, i]], dn)
        if wp.determinant(Jt) > wp.float64(0.0):
            JtiT = wp.transpose(wp.inverse(Jt))
            for i in range(NODES):
                grad[e, q, i] = JtiT * vec3d(dN[q, i, 0], dN[q, i, 1], dN[q, i, 2])

    kernel = wp.kernel(spatial_gradients, module="unique")
    _GRADIENT_KERNELS[nodes] = kernel
    return kernel


_MIDPOINT_KERNELS = {}

#: std::numeric_limits<double>::epsilon(), FEBio's threshold on D : D below.
_EPSILON = float(np.finfo(np.float64).eps)


def _make_midpoint_kernel(bound, nodes: int = 8, points: int = 8):
    """The update kernel of a brick domain for the midpoint rule, alpha_f =
    1/2 (FEBio's rhoi = 1), for one material tree. Built only for a system
    that has such a step."""
    key = (bound.model.name, nodes, points)
    if key in _MIDPOINT_KERNELS:
        return _MIDPOINT_KERNELS[key]
    NODES = nodes
    POINTS = points
    stress_and_tangent = bound.stress_and_tangent()
    energy = bound.model.energy
    pvec = bound.model.param_vector(wp.float64)
    gvec = bound.model.geometry_vector(wp.float64)
    EPSILON = wp.constant(wp.float64(_EPSILON))

    def update_midpoint(
        X: wp.array2d(dtype=vec3d),  # (E, 8) reference positions
        emap: wp.array2d(dtype=wp.int32),  # (E, 8) entry of each brick node
        u_alpha: wp.array(dtype=vec3d),  # (u + u_n) / 2
        u: wp.array(dtype=vec3d),  # at the end of the time step
        u_n: wp.array(dtype=vec3d),  # at its start
        dN: wp.array3d(dtype=wp.float64),
        gw: wp.array(dtype=wp.float64),
        params: wp.array(dtype=pvec),
        geom: wp.array(dtype=gvec),
        by_point: int,  # 0: one geometry row per element; 1: one per integration point
        dt: wp.float64,
        energy_reference: int,  # 1 if FEBio holds the strain energy of the start
        sigma: wp.array2d(dtype=mat33d),
        c: wp.array2d(dtype=mat66d),
        grad: wp.array3d(dtype=vec3d),
        w: wp.array2d(dtype=wp.float64),
        status: wp.array2d(dtype=wp.int32),
    ):
        """Point data at the midpoint configuration, with FEBio's stress
        correction that conserves the strain energy over the time step
        (FEElasticSolidDomain::UpdateElementStress and
        FEElasticShellDomain::UpdateElementStress, "adjust stress for
        strain energy conservation", applied only when alpha_f == 0.5):

            F   = (F_t + F_p) / 2,   J = det F     the midpoint deformation
            L   = (F_t - F_p) F^-1 / dt,   D = sym L
            s   = sigma(F)
            s  += D ((W(F_t) - W_p) / (dt J) - s : D) / (D : D)
                                                   if D : D > epsilon

        so that s : D J dt = W(F_t) - W_p: the work of the stress over the
        time step is the change of the strain energy. W_p is FEBio's stored
        energy of the start of the time step (State.energy_reference). The
        tangent is that of the material at F, as FEBio's: the correction is
        not linearized, by FEBio or here."""
        e, q = wp.tid()
        J0 = mat33d()
        Ja = mat33d()
        Jt = mat33d()
        Jp = mat33d()
        for i in range(NODES):
            dn = vec3d(dN[q, i, 0], dN[q, i, 1], dN[q, i, 2])
            Xi = X[e, i]
            k = emap[e, i]
            J0 = J0 + wp.outer(Xi, dn)
            Ja = Ja + wp.outer(Xi + u_alpha[k], dn)
            Jt = Jt + wp.outer(Xi + u[k], dn)
            Jp = Jp + wp.outer(Xi + u_n[k], dn)
        detJ0 = wp.determinant(J0)
        detJa = wp.determinant(Ja)
        # FEBio throws NegativeJacobian from defgrad (F_t) and from invjact
        # at the midpoint.
        if detJ0 > wp.float64(0.0) and detJa > wp.float64(0.0) and wp.determinant(Jt) > wp.float64(0.0):
            J0i = wp.inverse(J0)
            F = Ja * J0i
            Ft = Jt * J0i
            Fp = Jp * J0i
            JaiT = wp.transpose(wp.inverse(Ja))
            g = geom[e * (1 + by_point * (POINTS - 1)) + q * by_point]
            s, cc = stress_and_tangent(F, g, params[0])
            Wt = energy(Ft, g, params[0])
            Wp = wp.float64(0.0)
            if energy_reference == 1:
                Wp = energy(Fp, g, params[0])
            L = (Ft - Fp) * wp.inverse(F) / dt
            D = wp.float64(0.5) * (L + wp.transpose(L))
            D2 = wp.ddot(D, D)
            if D2 > EPSILON:
                s = s + D * (((Wt - Wp) / (dt * wp.determinant(F)) - wp.ddot(s, D)) / D2)
            if wp.isfinite(s) and wp.isfinite(cc):
                sigma[e, q] = s
                c[e, q] = cc
                w[e, q] = detJa * gw[q]
                for i in range(NODES):
                    grad[e, q, i] = JaiT * vec3d(dN[q, i, 0], dN[q, i, 1], dN[q, i, 2])
                status[e, q] = wp.static(OK)
            else:
                status[e, q] = wp.static(NON_FINITE)
        else:
            status[e, q] = wp.static(NEGATIVE_JACOBIAN)

    kernel = wp.kernel(update_midpoint, module="unique")
    _MIDPOINT_KERNELS[key] = kernel
    return kernel


def _make_newton_tangent_kernel(bound):
    """The kernel that adds a material's `tangent_scale` term to the exact
    spatial tangent, for a material model that has one."""
    key = bound.model.name
    if key in _NEWTON_KERNELS:
        return _NEWTON_KERNELS[key]
    correction = bound.model.newton_tangent_correction
    pvec = bound.model.param_vector(wp.float64)
    gvec = bound.model.geometry_vector(wp.float64)

    def newton_tangent(
        X: wp.array2d(dtype=vec3d),  # (E, 8) reference positions
        emap: wp.array2d(dtype=wp.int32),
        u: wp.array(dtype=vec3d),
        dN: wp.array3d(dtype=wp.float64),
        params: wp.array(dtype=pvec),
        geom: wp.array(dtype=gvec),
        by_point: int,
        tangent_scale: wp.float64,
        status: wp.array2d(dtype=wp.int32),
        c: wp.array2d(dtype=mat66d),  # (E, Q) exact spatial tangent
        c_newton: wp.array2d(dtype=mat66d),  # (E, Q) the tangent FEBio gives Newton
    ):
        """c_newton = c + the material's tangent_scale term, at the
        deformation gradient of `update`. Not taped: Newton only."""
        e, q = wp.tid()
        if status[e, q] != wp.static(OK):
            c_newton[e, q] = c[e, q]
            return
        J0 = mat33d()
        Jt = mat33d()
        for i in range(X.shape[1]):
            dn = vec3d(dN[q, i, 0], dN[q, i, 1], dN[q, i, 2])
            Xi = X[e, i]
            J0 = J0 + wp.outer(Xi, dn)
            Jt = Jt + wp.outer(Xi + u[emap[e, i]], dn)
        F = Jt * wp.inverse(J0)
        row = e * (1 + by_point * (c.shape[1] - 1)) + q * by_point
        c_newton[e, q] = c[e, q] + correction(F, geom[row], params[0], tangent_scale)

    kernel = wp.kernel(newton_tangent, module="unique")
    _NEWTON_KERNELS[key] = kernel
    return kernel


class BrickDomain(Term):
    """One element block with one material: FEBio "elastic-solid" on hex8,
    on penta6 or on tet4, or "elastic-shell" on quad4 or tri3 (front and back face as
    the two faces of the brick or of the wedge).

    The kernels are those of an isoparametric solid with n nodes and Q
    integration points; the element gives the tables (elements/brick8.py,
    `element_tables`). hex8 and the quad4 shell: FEHex8G8, 8 nodes and 8
    points. penta6 and the tri3 shell: FEPenta6G6, 6 nodes and 6 points (the
    dedicated wedge kernel of docs/design/elements.md, section 6). tet4:
    FETet4G1, 4 nodes and FEBio's default of one point.

    A tri3 shell as a wedge. FEBio's shell interpolates the position through
    the thickness between the back face and the front face of the element,
    x = sum_i M_i(r, s) ((1 - t) / 2 x_i^back + (1 + t) / 2 x_i^front), with
    M_i = (1 - r - s, r, s) for tri3. Those are the shape functions of
    penta6 with nodes 0, 1, 2 the back face and 3, 4, 5 the front face, and
    FEShellTri3G6 has the six points and the weight of FEPenta6G6. So the
    shell is evaluated as that wedge, as the quad4 shell is as the brick;
    only the node and entry maps differ (analysis/steps.py, select_domain).
    """

    internal = True
    #: At alpha_f = 1/2 the stress has FEBio's energy-conserving correction,
    #: whose derivative is in no tangent: the adjoint refuses such a step
    #: (sensitivity/adjoint.py).
    midpoint_correction = True

    def __init__(self, name, febio_type, bound, X, emap, n_entries, model, device, element: str = "hex8"):
        self.name = name
        self.febio_type = febio_type
        # A shell part ("elastic-shell" here, or "three-field-shell" through
        # ThreeFieldDomain) is run as the solid its two faces make: quad4 as
        # the brick, tri3 as the wedge.
        self.shell = febio_type != "elastic-solid"
        self.element_type = element if not self.shell else {"hex8": "quad4", "penta6": "tri3"}[element]
        self.element = element
        shape_values, shape_derivatives, weights = element_tables(element)
        self.nodes = shape_derivatives.shape[1]
        self.points = len(weights)
        self.material = bound
        self.model = model
        self.device = device
        self.n = n_entries
        self.count = E = len(X)
        Q = self.points
        self._update, self._force, self._stiffness = _make_kernels(bound, self.nodes, self.points)
        self.pvec = bound.model.param_vector(wp.float64)
        gvec = bound.model.geometry_vector(wp.float64)

        dev = dict(device=device)
        self.X = wp.array(X, dtype=vec3d, **dev)
        self.emap = wp.array(emap.astype(np.int32), dtype=wp.int32, **dev)
        self.dN = wp.array(shape_derivatives, dtype=wp.float64, **dev)
        self.N = wp.array(shape_values, dtype=wp.float64, **dev)
        self.gw = wp.array(weights, dtype=wp.float64, **dev)
        self.geom = wp.array(bound.geometry_array(E), dtype=gvec, **dev)
        #: 0: `geom` has one row per element. 1: one per integration point,
        #: row e Q + q (`use_point_geometry`), for a field that differs
        #: within an element: the prestrain a prestrain constraint updates.
        self.geometry_by_point = 0
        #: F0 of a prestrain part as a parameter array, (E,) mat33d, or None
        #: (`prestrain_as_parameter`).
        self.prestrain = None
        # `params` holds the values of the input, with their gradient; the
        # kernels read `live`, those values times the load curves
        # (material_curves.py). Without a curve the two are one array.
        self.params, self.live = curved_parameters(bound, self.pvec, self.device)
        # Point data. requires_grad lets the adjoint tape pass through it.
        grad_on = dict(requires_grad=True, **dev)
        self.sigma = wp.zeros((E, Q), dtype=mat33d, **grad_on)
        self.c = wp.zeros((E, Q), dtype=mat66d, **grad_on)
        self.grad = wp.zeros((E, Q, self.nodes), dtype=vec3d, **grad_on)
        self.w = wp.zeros((E, Q), dtype=wp.float64, **grad_on)
        self.status = wp.zeros((E, Q), dtype=wp.int32, **dev)
        # Stiffness blocks: fixed count and fixed (row, column) for the mesh.
        # The system hands the term its slice of the block buffer.
        self.block_count = E * self.nodes * self.nodes
        # Reference density, for the mass in a dynamic step. FEBio's default
        # for an elastic material is 1; analysis/steps.py sets the input's.
        self.density = 1.0
        self._X_host = np.asarray(X, dtype=np.float64)
        # FEBio adds the stiffness of a body force (mass damping) to K with
        # opposite signs in its two domains. With K_b = bf.stiffness(mp),
        # which is -C/dt for mass damping:
        #   FEElasticSolidDomain::BodyForceStiffness   Kab = K_b * (-H_a H_b rho J0)
        #   FEElasticShellDomain::ElementBodyForceStiffness
        #                                              ke += K_b * rho J0 * (M_a M_b)
        # so a solid gets +C/dt M and a shell -C/dt M. FELinearTrussDomain
        # subtracts, as the solid. The Newton tangent here follows FEBio per
        # domain, which reproduces its iteration counts (902 of 902 on
        # bk_mass_damping; 1400 against 1397 on sh_lee_sacks_pressure, where
        # +C/dt would take 744). Decision D4 of docs/design/dynamics.md.
        self.body_force_stiffness_sign = -1.0 if self.shell else 1.0
        # FEBio's material setting `tangent_scale` (isotropic Lee-Sacks): a
        # tangent for Newton that is not the derivative of the stress.
        # `tangent_scale` is the input's value. It is applied to the tangent
        # Newton gets only with `apply_tangent_scale`, which the builder of
        # the system sets where a run follows FEBio's iteration path; the
        # tangent of `linearize(exact=True)`, the adjoint's, never has it.
        has_term = bound.model.newton_tangent_correction is not None
        self.tangent_scale = float(getattr(bound, "tangent_scale", 1.0)) if has_term else 1.0
        self.apply_tangent_scale = False
        self._newton_tangent = _make_newton_tangent_kernel(bound) if self.tangent_scale != 1.0 else None
        self.c_newton = None
        self._grad_end = None  # a shell with alpha_f below 1 (`linearize`)
        #: True for a material with history at the integration points
        #: (materials/history.py). See the module docstring.
        self.history = has_history(bound.model)
        if self.history:
            self._svec = bound.model.state_vector()
            #: (E Q,) row e Q + q. `committed` is never written after it is
            #: made: the States of the run hold references to it.
            self.committed = self._virgin()
            self.trial = wp.zeros(E * Q, dtype=self._svec, **grad_on)
            # The State of the last update and the history it was evaluated
            # from, for `commit`.
            self._evaluated = None

    def _virgin(self) -> wp.array:
        """The history of virgin material at every integration point."""
        return wp.array(
            self.material.model.initial_states(self.count * self.points),
            dtype=self._svec,
            requires_grad=True,
            device=self.device,
        )

    def mass_coefficients(self) -> np.ndarray:
        """Consistent mass, one number per stiffness block, in the order of
        the blocks, (e * n + i) * n + j. Computed once on the host."""
        return consistent_mass(self._X_host, self.density, self.element).reshape(-1)

    # -- Term ----------------------------------------------------------------

    def use_point_geometry(self) -> None:
        """Give every integration point its own row of material geometry,
        each starting as the row of its element."""
        if self.prestrain is not None:
            raise NotImplementedError(
                f"{self.name}: F0 is a parameter of this part (prestrain_as_parameter), one per element; a "
                "prestrain held per integration point (a prestrain constraint) is not built with it"
            )
        use_point_geometry(self)

    def prestrain_as_parameter(self) -> wp.array:
        """Make the F0 of this part's "prestrain elastic" material a
        parameter array of the term, `prestrain`: (E,) mat33d, one per
        element, starting as the input gives it (FEBio's `F0` map of
        "prestrain gradient", or the identity). Returns the array.

        F0 is geometry, the first nine numbers of each row of `geom`
        (materials/prestrain.py). From this call on, every `update` first
        copies the parameter array into those numbers by a kernel, so a tape
        over the update carries dJ/dF0 as it carries the gradient of the
        material constants, and the adjoint (sensitivity/adjoint.py) returns
        it under "<part>.prestrain". Write F0 by assigning to the array (or
        by a kernel whose output it is: sensitivity/template.py).

        Not in FEBio, which has no gradient with respect to a prestrain
        (docs/design/beyond_febio.md, A26). A part without the call is run
        as before. Refused for a material without the field and for
        geometry held per integration point (a prestrain constraint, which
        writes a corrected F0 at each point).
        """
        if self.prestrain is not None:
            return self.prestrain
        from ..materials.prestrain import FIELD

        if self.febio_type not in ("elastic-solid", "elastic-shell"):
            # The three-field domain has an update of its own.
            raise NotImplementedError(f"{self.name}: F0 as a parameter is built for {self.febio_type!r} parts")
        fields = [f.name for f in self.material.model.geometry]
        if not fields or fields[0] != FIELD:
            raise ValueError(f"{self.name}: not a prestrain material ({self.material.febio_type!r})")
        if self.geometry_by_point:
            raise NotImplementedError(
                f"{self.name}: F0 as a parameter is one per element; this part holds its prestrain per "
                "integration point (a prestrain constraint)"
            )
        host = self.geom.numpy()
        self.prestrain = wp.array(host[:, :9].reshape(-1, 3, 3), dtype=mat33d, requires_grad=True, device=self.device)
        self._geom_rest = wp.array(host, dtype=self.geom.dtype, device=self.device)
        self.geom = wp.array(host, dtype=self.geom.dtype, requires_grad=True, device=self.device)
        self._copy_prestrain()
        return self.prestrain

    def _copy_prestrain(self) -> None:
        if self.prestrain is None:
            return
        wp.launch(
            _prestrain_copy_kernel(self.geom.dtype),
            dim=self.count,
            inputs=[self.prestrain, self._geom_rest],
            outputs=[self.geom],
            device=self.device,
        )

    def _midpoint(self, state: State) -> bool:
        """Whether `state` is of a time step at alpha_f = 1/2, where FEBio
        corrects the stress (`update_midpoint`)."""
        return state.alpha_f == 0.5 and state.u_previous is not None and state.dt > 0.0

    def update(self, state: State) -> int:
        """Cauchy stress (FEElasticSolidDomain::UpdateElementStress), spatial
        tangent, shape gradients and weight of every point at State.domain_u.
        Returns the largest status. Three routes: a material with history, FEBio's
        energy-conserving stress at alpha_f = 1/2, and every other case."""
        self.apply_curves(state.time)
        self._copy_prestrain()
        if self.history:
            if self._midpoint(state):
                # Reported by the coverage report (analysis/steps.py, midpoint_rows).
                raise NotImplementedError(
                    f"{self.name}: the midpoint rule (alpha_f = 1/2) with a material with history "
                    f"({self.material.febio_type}): FEBio's energy-conserving stress needs its strain energy"
                )
            return self._update_with_history(state)
        if self._midpoint(state):
            wp.launch(
                _make_midpoint_kernel(self.material, self.nodes, self.points),
                dim=(self.count, self.points),
                inputs=[
                    self.X,
                    self.emap,
                    state.u_alpha,
                    state.u,
                    state.u_previous,
                    self.dN,
                    self.gw,
                    self.live,
                    self.geom,
                    self.geometry_by_point,
                    state.dt,
                    int(state.energy_reference),
                ],
                outputs=[self.sigma, self.c, self.grad, self.w, self.status],
                device=self.device,
            )
            return int(self.status.numpy().max()) if self.count else OK
        wp.launch(
            self._update,
            dim=(self.count, self.points),
            inputs=[
                self.X,
                self.emap,
                # Where FEBio evaluates the domain: the end of the time step,
                # or alpha_f x + (1 - alpha_f) x_n when alpha_f is below 1.
                state.domain_u,
                self.dN,
                self.gw,
                self.live,
                self.geom,
                self.geometry_by_point,
            ],
            outputs=[self.sigma, self.c, self.grad, self.w, self.status],
            device=self.device,
        )
        # One small device-to-host read per update, where FEBio would throw.
        return int(self.status.numpy().max()) if self.count else OK

    def _update_with_history(self, state: State) -> int:
        # A converged State is evaluated from the history its time step
        # started from, which it holds; a State that is being solved for,
        # from the committed history of the domain.
        held = state.history.get(self.name)
        start = self.committed if held is None else held[0]
        wp.launch(
            self._update,
            dim=(self.count, self.points),
            inputs=[
                self.X,
                self.emap,
                # As the elastic update: FEBio's material point has the deformation
                # gradient of alpha_f x + (1 - alpha_f) x_n when alpha_f is below 1,
                # and the history that is kept is the one computed there.
                state.domain_u,
                self.dN,
                self.gw,
                self.live,
                self.geom,
                self.geometry_by_point,
                float(state.dt),
                start,
            ],
            outputs=[self.sigma, self.c, self.grad, self.w, self.status, self.trial],
            device=self.device,
        )
        self._evaluated = None if held is not None else (state, start)
        return int(self.status.numpy().max()) if self.count else OK

    def commit(self, trial_history: Any) -> None:
        """A time step has converged: the history of its last iterate is
        the committed one from here on, and the State that converged holds
        the history it started from and the one it ended with. FEBio:
        FEMaterialPointData::Update at the start of the next time step."""
        if not self.history or self._evaluated is None:
            return
        state, start = self._evaluated
        state.history[self.name] = (start, self.trial)
        self.committed = self.trial
        self.trial = wp.zeros(self.count * self.points, dtype=self._svec, requires_grad=True, device=self.device)
        self._evaluated = None

    def restart_data(self) -> dict | None:
        """The committed history, for a run that continues from the State
        that has just converged (FEBio: the Serialize of the material
        points)."""
        if not self.history:
            return None
        return {"committed": self.committed.numpy()}

    def set_restart_data(self, data: dict | None, state: State) -> None:
        if not self.history:
            return
        self._evaluated = None
        if data is None:
            self.committed = self._virgin()
        else:
            self.committed = wp.array(data["committed"], dtype=self._svec, requires_grad=True, device=self.device)

    def residual(self, state: State, history: Any, out: wp.array) -> None:
        wp.launch(
            self._force,
            dim=(self.count, self.nodes),
            inputs=[self.emap, self.sigma, self.grad, self.w],
            outputs=[out],
            device=self.device,
        )

    def linearize(self, state: State, history: Any, exact: bool = False) -> BlockTangent:
        # The exact derivative of the internal force, except where FEBio's
        # `tangent_scale` is applied to the tangent Newton gets.
        c = self.c
        if self.apply_tangent_scale and self._newton_tangent is not None and not exact:
            if self.c_newton is None:
                self.c_newton = wp.zeros_like(self.c, requires_grad=False)
            wp.launch(
                self._newton_tangent,
                dim=(self.count, self.points),
                inputs=[
                    self.X,
                    self.emap,
                    state.domain_u,
                    self.dN,
                    self.live,
                    self.geom,
                    self.geometry_by_point,
                    self.tangent_scale,
                    self.status,
                    self.c,
                ],
                outputs=[self.c_newton],
                device=self.device,
            )
            c = self.c_newton
        grad = self.grad
        if state.alpha_f != 1.0 and self.febio_type == "elastic-shell" and not exact:
            # FEBio's shell stiffness takes the gradients of the shape
            # functions at the end of the time step, also when alpha_f is
            # below 1 (FEElasticShellDomain::ElementStiffness calls
            # ContraBaseVectors(el, n, gcnt) without alpha), with the weight,
            # the stress and the tangent of the intermediate configuration;
            # its internal force takes them at the intermediate
            # configuration (ElementInternalForce). So FEBio's Newton tangent
            # of a shell is not the derivative there. Newton gets FEBio's,
            # which gives FEBio's iterates (suite dy13 and dy14 to round-off;
            # 2e-6 on the norm with the derivative, same counts); the
            # adjoint gets the derivative (exact). The solid domain has the
            # gradients of the intermediate configuration in both.
            if self._grad_end is None:
                self._grad_end = wp.zeros_like(self.grad, requires_grad=False)
            wp.launch(
                _make_gradient_kernel(self.nodes),
                dim=(self.count, self.points),
                inputs=[self.X, self.emap, state.u, self.dN],
                outputs=[self._grad_end],
                device=self.device,
            )
            grad = self._grad_end
        wp.launch(
            self._stiffness,
            dim=(self.count, self.nodes, self.nodes),
            inputs=[self.emap, self.sigma, c, grad, self.w, state.alpha_f],
            outputs=[self.rows, self.cols, self.vals],
            device=self.device,
        )
        return BlockTangent(self.n, self.rows, self.cols, self.vals)

    def parameters(self) -> dict:
        if self.prestrain is not None:
            return {"material": self.params, "prestrain": self.prestrain}
        return {"material": self.params}

    # -- beyond Term ---------------------------------------------------------

    @property
    def parameter_names(self) -> tuple:
        return tuple(self.material.model.param_names)

    def apply_curves(self, time: float) -> None:
        """Write `live` for `time`: `params` times the load curves."""
        apply_material_curves(self.material, self.params, self.live, time)

    def set_parameters(self, values) -> None:
        """Set `params`, in the order of `parameter_names`: the values of the
        input, before the load curves. Not `material.param_values(time)`,
        which has the curve in it. The kernels read them, times the curves,
        from the next `update`."""
        self.params.assign([self.pvec(*[float(v) for v in values])])

    def lagrange_strain(self, state: State):
        """Green-Lagrange strain and its principal values at every
        integration point of `state`, on the device: ((E, Q) mat33d,
        (E, Q) vec3d). Arrays that can sit on a tape. Like the stress, at
        the deformation the domain was evaluated at (State.domain_u): FEBio
        takes its strain and relative volume from the m_F and m_J of the
        material point, which are those of alpha_f F_t + (1 - alpha_f) F_p."""
        Q = self.points
        dev = dict(device=self.device, requires_grad=True)
        strain = wp.zeros((self.count, Q), dtype=mat33d, **dev)
        principal = wp.zeros((self.count, Q), dtype=vec3d, **dev)
        wp.launch(
            _make_state_kernels(self.nodes)[0],
            dim=(self.count, Q),
            inputs=[self.X, self.emap, state.domain_u, self.dN],
            outputs=[strain, principal],
            device=self.device,
        )
        return strain, principal

    def relative_volume(self, state: State):
        """J = det F at every integration point of `state`, on the device:
        (E, Q). An array that can sit on a tape."""
        Q = self.points
        J = wp.zeros((self.count, Q), dtype=wp.float64, device=self.device, requires_grad=True)
        wp.launch(
            _make_state_kernels(self.nodes)[1],
            dim=(self.count, Q),
            inputs=[self.X, self.emap, state.domain_u, self.dN],
            outputs=[J],
            device=self.device,
        )
        return J

    def deformation_gradient(self, state: State):
        """F at every integration point of `state`, on the device: (E, Q)
        mat33d, at the deformation the domain was evaluated at
        (State.domain_u): FEBio's m_F, which is alpha_f F_t + (1 - alpha_f)
        F_p in a dynamic step with alpha_f below 1
        (FEElasticSolidDomain::UpdateElementStress, and the same lines of
        the shell and three-field domains). An array that can sit on a
        tape."""
        F = wp.zeros((self.count, self.points), dtype=mat33d, device=self.device, requires_grad=True)
        wp.launch(
            _make_state_kernels(self.nodes)[2],
            dim=(self.count, self.points),
            inputs=[self.X, self.emap, state.domain_u, self.dN],
            outputs=[F],
            device=self.device,
        )
        return F

    def point_values(self, field: wp.array, reference: bool = False):
        """A nodal field (one 3-vector per entry) at every integration point,
        on the device: (E, Q) vec3d; with `reference`, plus the reference
        position. `point_values(state.domain_u, reference=True)` is FEBio's
        m_rt, the current position of the point (at alpha_f, as m_F)."""
        out = wp.zeros((self.count, self.points), dtype=vec3d, device=self.device, requires_grad=True)
        wp.launch(
            _make_state_kernels(self.nodes)[3],
            dim=(self.count, self.points),
            inputs=[self.X, self.emap, field, self.N, wp.float64(1.0 if reference else 0.0)],
            outputs=[out],
            device=self.device,
        )
        return out

    def shell_thickness(self, state: State):
        """Current thickness at the corner nodes of every shell element of
        `state`, on the device: (E, 4) for quad4, (E, 3) for tri3. Shell
        parts only."""
        if not self.shell:
            raise KeyError("shell thickness: not a shell part")
        corners = self.nodes // 2
        thickness = wp.zeros((self.count, corners), dtype=wp.float64, device=self.device, requires_grad=True)
        wp.launch(
            _shell_thickness,
            dim=(self.count, corners),
            inputs=[self.X, self.emap, state.u],
            outputs=[thickness],
            device=self.device,
        )
        return thickness

    @property
    def energy_kind(self) -> int | None:
        """How FEBio reports this part's strain energy (`energy_kind`), or
        None where it is not produced."""
        return energy_kind(self.material)

    def strain_energy(self, state: State):
        """FEBio's strain energy densities at every integration point of
        `state` and the element integral, on the device: (W, W_dev, element
        strain energy), (E, Q), (E, Q) and (E,). Arrays that can sit on a
        tape (`_make_energy_kernels`). Raises KeyError where the part's
        energy is not produced (`energy_kind` None)."""
        kind = self.energy_kind
        if kind is None:
            raise KeyError(f"strain energy: not produced for {self.material.febio_type!r}")
        # This runs without an `update`, so the parameters may have moved since
        # the last one, and a tape over it alone must reach `params`.
        self.apply_curves(state.time)
        densities, integral = _make_energy_kernels(self.material, kind, self.nodes, self.points)
        Q = self.points
        dev = dict(device=self.device, requires_grad=True)
        W = wp.zeros((self.count, Q), dtype=wp.float64, **dev)
        W_dev = wp.zeros((self.count, Q), dtype=wp.float64, **dev)
        W_dv = wp.zeros((self.count, Q), dtype=wp.float64, **dev)
        element = wp.zeros(self.count, dtype=wp.float64, **dev)
        wp.launch(
            densities,
            dim=(self.count, Q),
            inputs=[
                self.X,
                self.emap,
                state.domain_u,
                self.dN,
                self.gw,
                self.live,
                self.geom,
                self.geometry_by_point,
            ],
            outputs=[W, W_dev, W_dv],
            device=self.device,
        )
        wp.launch(integral, dim=self.count, inputs=[W_dv], outputs=[element], device=self.device)
        return W, W_dev, element

    def plot(self, variable: str, state: State | None = None) -> np.ndarray:
        """Host copy of a plot variable, FEBio's name: "stress" at the last
        update, (E, Q, 3, 3); "Lagrange strain", (E, Q, 3, 3), and
        "principal Lagrange strain", (E, Q, 3) in descending order, at
        `state`; "right stretch", (E, Q, 3, 3), at `state`; "principal
        stress", (E, Q, 3) descending, at the last update; "relative
        volume", (E, Q), and for a shell part "shell thickness", (E, 4) or (E, 3), at
        `state`."""
        if variable == "stress":
            return self.sigma.numpy()
        if variable == "relative volume":
            return self.relative_volume(state).numpy()
        if variable == "shell thickness":
            return self.shell_thickness(state).numpy()
        if variable in ("Lagrange strain", "principal Lagrange strain"):
            strain, principal = self.lagrange_strain(state)
            return (strain if variable == "Lagrange strain" else principal).numpy()
        if variable == "right stretch":
            return self.right_stretch(state).numpy()
        if variable == "principal stress":
            return self.principal_stress().numpy()
        raise KeyError(variable)

    def right_stretch(self, state: State):
        """The right stretch tensor U at every integration point of `state`,
        on the device: (E, Q) mat33d. An output, not on a tape."""
        strain, _ = self.lagrange_strain(state)
        return self.right_stretch_of(strain)

    def right_stretch_of(self, strain):
        """U from the (E, Q) Green-Lagrange strains of `lagrange_strain`."""
        stretch = wp.zeros(strain.shape, dtype=mat33d, device=self.device)
        wp.launch(_right_stretch, dim=strain.shape, inputs=[strain], outputs=[stretch], device=self.device)
        return stretch

    def principal_stress(self):
        """Principal Cauchy stresses at every integration point at the last
        update, descending, on the device: (E, Q) vec3d."""
        principal = wp.zeros(self.sigma.shape, dtype=vec3d, device=self.device)
        wp.launch(_principal_of, dim=self.sigma.shape, inputs=[self.sigma], outputs=[principal], device=self.device)
        return principal
