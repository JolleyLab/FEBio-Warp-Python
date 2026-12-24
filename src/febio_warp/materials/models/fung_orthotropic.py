"""Fung orthotropic, in FEBio's two forms: compressible and uncoupled.

FEBio material types : "Fung-ortho-compressible"  (FEFungOrthoCompressible, coupled)
                       "Fung orthotropic"         (FEFungOrthotropic, uncoupled)
FEBio source         : https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEFungOrthoCompressible.cpp
                       https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEFungOrthotropic.cpp
Used for             : orthotropic planar tissue with an exponential
                       response: pericardium and arterial wall as patch
                       materials, where the circumferential and axial
                       responses differ (Kizilski et al., Ann Biomed Eng
                       2025, doi 10.1007/s10439-025-03870-4, keep the two
                       directions apart as tabulated biaxial data; this is
                       FEBio's nearest constitutive form).

Strain energy, with E the Green-Lagrange strain (of F for the compressible
form, of F~ = J^(-1/3) F for the uncoupled one) and a_i the three material
axes in the reference configuration:

    Q = (1/c) [ sum_i 2 mu_i (a_i . E^2 a_i) + sum_ij lam_ij (a_i . E a_i)(a_j . E a_j) ]

    compressible   W = (c/2)(exp(Q) - 1) + (k/2)(ln J)^2
    uncoupled      W = (c/2)(exp(Q) - 1) + U(J)

The orthotropic Lame-like constants mu_i and lam_ij are not input. FEBio
computes them in Validate() from the nine engineering constants, and
`fung_moduli` below does the same inside the kernel, so that a gradient with
respect to E1 ... v31 is available:

    mu = (G12 + G31 - G23,  G12 - G31 + G23,  -G12 + G31 + G23)
    S  = [[ 1/E1,   -v12/E1, -v31/E3],
          [-v12/E1,  1/E2,   -v23/E2],
          [-v31/E3, -v23/E2,  1/E3 ]]
    lam = inverse(S), with 2 mu_i taken off its diagonal

Parameters, FEBio's names, the same eleven for both forms:
    E1, E2, E3, G12, G23, G31, v12, v23, v31, c, k
For the uncoupled form k is the bulk modulus of the uncoupled base class and
does not enter the deviatoric functions here.

FEBio's checks: E_i > 0 and c > 0; for the uncoupled form G_ij >= 0 and
k >= 0; for the compressible form k > 0 (its shear moduli are unchecked);
and, in Validate(), v12 <= sqrt(E1/E2), v23 <= sqrt(E2/E3),
v31 <= sqrt(E3/E1).

Geometry: the material axes ("mat_axis"), the identity where an input gives
none, as in FEBio (the property is optional there).
"""

from typing import Any

import warp as wp

from ..model import GeometryField, ParamRange, from_spatial, register
from ..voigt import (
    add_dyad1s,
    add_dyad1s_pair,
    add_dyad4s_pair,
    add_identity4s,
    add_identity_dyad,
    contract,
    deviatoric_projection,
    zeros66,
)
from .hgo_uncoupled import deviatoric, isochoric

PARAM_NAMES = ("E1", "E2", "E3", "G12", "G23", "G31", "v12", "v23", "v31", "c", "k")
_C = 9  # index of c
_K = 10  # index of k


@wp.func
def fung_moduli(p: Any):
    """(mu, lam) of FEFungOrthotropic::Validate, from the engineering constants."""
    E1 = p[0]
    E2 = p[1]
    E3 = p[2]
    G12 = p[3]
    G23 = p[4]
    G31 = p[5]
    v12 = p[6]
    v23 = p[7]
    v31 = p[8]
    one = E1 / E1  # 1 in the float type of the parameters
    two = one + one
    mu = wp.vector(G12 + G31 - G23, G12 - G31 + G23, G31 + G23 - G12)
    S = wp.matrix_from_rows(
        wp.vector(one / E1, -v12 / E1, -v31 / E3),
        wp.vector(-v12 / E1, one / E2, -v23 / E2),
        wp.vector(-v31 / E3, -v23 / E2, one / E3),
    )
    # Written as one expression: an entry of a matrix that is read and
    # assigned in place loses its adjoint.
    return mu, wp.inverse(S) - two * wp.diag(mu)


@wp.func
def axis(g: Any, i: int):
    """Material axis i: column i of Q, which g holds row by row."""
    return wp.vector(g[i], g[3 + i], g[6 + i])


@wp.func
def fung_exponent(F: Any, g: Any, p: Any):
    """Q of the strain energy, from the Green-Lagrange strain of F. Mirrors
    the sum in StrainEnergyDensity of both FEBio classes."""
    mu, lam = fung_moduli(p)
    E = (wp.transpose(F) * F - wp.identity(n=3, dtype=F.dtype)) * F.dtype(0.5)
    E2 = E * E
    AE = wp.vector(F.dtype(0.0), F.dtype(0.0), F.dtype(0.0))
    q = F.dtype(0.0)
    for i in range(3):
        a0 = axis(g, i)
        AE[i] = wp.dot(a0, E * a0)
        q = q + F.dtype(2.0) * mu[i] * wp.dot(a0, E2 * a0)
    for i in range(3):
        for j in range(3):
            q = q + lam[i, j] * AE[i] * AE[j]
    return q / p[_C]


@wp.func
def fung_stress_and_tangent(F: Any, J: Any, g: Any, p: Any):
    """The part both FEBio classes share (Stress and Tangent of
    FEFungOrthoCompressible, DevStress and DevTangent of FEFungOrthotropic
    before its projection). F is the deformation gradient the strain is
    taken from; J is the volume ratio of the full deformation. With
    K_i = a_i . C a_i, L_i = a_i . C^2 a_i, the current axes
    a_i = F a0_i / sqrt(K_i) and A_i = a_i (x) a_i:

        eQ = exp( [ sum_i 2 mu_i (L_i - 2 K_i + 1)
                    + sum_ij lam_ij (K_i - 1)(K_j - 1) ] / (4 c) )
        s  = eQ / (2 J) [ sum_i 2 mu_i K_i sym(A_i (b - I))
                          + sum_ij lam_ij ((K_i - 1) K_j A_j + (K_j - 1) K_i A_i) / 2 ]
        C  = eQ / J [ sum_i mu_i K_i dyad4s(A_i, b)
                      + sum_ij lam_ij K_i K_j dyad1s(A_i, A_j) / 2 ]
             + (2 J / (c eQ)) dyad1s(s)
    """
    one = F.dtype(1.0)
    two = F.dtype(2.0)
    half = F.dtype(0.5)
    mu, lam = fung_moduli(p)
    c = p[_C]
    b = F * wp.transpose(F)
    C = wp.transpose(F) * F
    C2 = C * C
    bmi = b - wp.identity(n=3, dtype=F.dtype)

    K = wp.vector(one, one, one)
    L = wp.vector(one, one, one)
    a = wp.identity(n=3, dtype=F.dtype)  # column i will hold the current axis i
    for i in range(3):
        a0 = axis(g, i)
        K[i] = wp.dot(a0, C * a0)
        L[i] = wp.dot(a0, C2 * a0)
        ai = (F * a0) / wp.sqrt(K[i])
        a[0, i] = ai[0]
        a[1, i] = ai[1]
        a[2, i] = ai[2]

    q = F.dtype(0.0)
    for i in range(3):
        q = q + two * mu[i] * (L[i] - two * K[i] + one)
        for j in range(3):
            q = q + lam[i, j] * (K[i] - one) * (K[j] - one)
    eQ = wp.exp(q / (F.dtype(4.0) * c))

    s = bmi - bmi  # zeros
    tangent = zeros66(F)
    for i in range(3):
        ai = wp.vector(a[0, i], a[1, i], a[2, i])
        Ai = wp.outer(ai, ai)
        M = Ai * bmi
        s = s + (M + wp.transpose(M)) * (mu[i] * K[i])  # sym(M) * 2 mu_i K_i
        tangent = add_dyad4s_pair(tangent, Ai, b, mu[i] * K[i])
        for j in range(3):
            aj = wp.vector(a[0, j], a[1, j], a[2, j])
            Aj = wp.outer(aj, aj)
            s = s + (lam[i, j] * half) * ((K[i] - one) * K[j] * Aj + (K[j] - one) * K[i] * Ai)
            tangent = add_dyad1s_pair(tangent, Ai, Aj, lam[i, j] * K[i] * K[j] * half)
    s = s * (eQ / (two * J))
    tangent = tangent * (eQ / J)
    tangent = add_dyad1s(tangent, s, two * J / (c * eQ))
    return s, tangent


# --------------------------------------------------------------------------
# "Fung-ortho-compressible"
# --------------------------------------------------------------------------
@wp.func
def energy(F: Any, g: Any, p: Any):
    """Mirrors FEFungOrthoCompressible::StrainEnergyDensity."""
    lnJ = wp.log(wp.determinant(F))
    half = F.dtype(0.5)
    return half * (p[_C] * (wp.exp(fung_exponent(F, g, p)) - F.dtype(1.0)) + p[_K] * lnJ * lnJ)


@wp.func
def stress_and_tangent(F: Any, g: Any, p: Any):
    """Mirrors FEFungOrthoCompressible::Stress and ::Tangent:

    sigma = s + (k ln J / J) I
    c     = C + (k / J) (dyad1s(I) - 2 ln J dyad4s(I))
    """
    J = wp.determinant(F)
    lnJ = wp.log(J)
    k = p[_K]
    s, tangent = fung_stress_and_tangent(F, J, g, p)
    sigma = s + (k * lnJ / J) * wp.identity(n=3, dtype=F.dtype)
    tangent = add_identity_dyad(tangent, k / J)
    tangent = add_identity4s(tangent, -F.dtype(2.0) * lnJ * k / J)
    return sigma, tangent


@wp.func
def cauchy(F: Any, g: Any, p: Any):
    sigma, tangent = stress_and_tangent(F, g, p)
    return sigma


@wp.func
def spatial_tangent_action(F: Any, d: Any, g: Any, p: Any):
    sigma, tangent = stress_and_tangent(F, g, p)
    return contract(tangent, d)


def _poisson_checks(values):
    """FEBio's Validate(): v12 <= sqrt(E1 / E2) and its two companions."""
    bad = []
    for v, top, bottom in (("v12", "E1", "E2"), ("v23", "E2", "E3"), ("v31", "E3", "E1")):
        if all(n in values for n in (v, top, bottom)) and values[bottom] > 0.0 and values[top] > 0.0:
            if values[v] > (values[top] / values[bottom]) ** 0.5:
                bad.append(f"{v} <= sqrt({top}/{bottom}) (got {values[v]})")
    return "; ".join(bad) or None


_MODULUS_RANGES = tuple(ParamRange(n, low=0.0, low_closed=False) for n in ("E1", "E2", "E3", "c"))

FUNG_ORTHO_COMPRESSIBLE = register(
    from_spatial(
        name="fung_ortho_compressible",
        febio_type="Fung-ortho-compressible",
        param_names=PARAM_NAMES,
        energy=energy,
        cauchy=cauchy,
        spatial_tangent_action=spatial_tangent_action,
        stress_and_tangent=stress_and_tangent,
        geometry=(GeometryField("mat_axis", 9),),
        # FEFungOrthoCompressible.cpp: E1, E2, E3, c and k use
        # FE_RANGE_GREATER(0); the shear moduli and Poisson's ratios are
        # unchecked there, except in Validate().
        param_ranges=(*_MODULUS_RANGES, ParamRange("k", low=0.0, low_closed=False)),
        param_checks=(_poisson_checks,),
        source="https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEFungOrthoCompressible.cpp",
    )
)


# --------------------------------------------------------------------------
# "Fung orthotropic" (uncoupled): the deviatoric part
# --------------------------------------------------------------------------
@wp.func
def dev_energy(F: Any, g: Any, p: Any):
    """Mirrors FEFungOrthotropic::DevStrainEnergyDensity."""
    return F.dtype(0.5) * p[_C] * (wp.exp(fung_exponent(isochoric(F), g, p)) - F.dtype(1.0))


@wp.func
def dev_stress_and_tangent(F: Any, g: Any, p: Any):
    """Mirrors FEFungOrthotropic::DevStress and ::DevTangent, in one pass."""
    s, tangent = fung_stress_and_tangent(isochoric(F), wp.determinant(F), g, p)
    return deviatoric(s), deviatoric_projection(tangent, s)


@wp.func
def dev_cauchy(F: Any, g: Any, p: Any):
    sigma, tangent = dev_stress_and_tangent(F, g, p)
    return sigma


@wp.func
def dev_spatial_tangent_action(F: Any, d: Any, g: Any, p: Any):
    sigma, tangent = dev_stress_and_tangent(F, g, p)
    return contract(tangent, d)


FUNG_ORTHOTROPIC = register(
    from_spatial(
        name="fung_orthotropic",
        febio_type="Fung orthotropic",
        param_names=PARAM_NAMES,
        energy=dev_energy,
        cauchy=dev_cauchy,
        spatial_tangent_action=dev_spatial_tangent_action,
        stress_and_tangent=dev_stress_and_tangent,
        geometry=(GeometryField("mat_axis", 9),),
        formulation="uncoupled",
        # FEUncoupledMaterial's constructor sets m_npmodel = 0.
        options=(("pressure_model", "default"),),
        # FEFungOrthotropic.cpp: E1, E2, E3 and c use FE_RANGE_GREATER(0);
        # G12, G23, G31 use FE_RANGE_GREATER_OR_EQUAL(0).
        # FEUncoupledMaterial.cpp: k uses FE_RANGE_GREATER_OR_EQUAL(0).
        param_ranges=(
            *_MODULUS_RANGES,
            *(ParamRange(n, low=0.0) for n in ("G12", "G23", "G31", "k")),
        ),
        param_checks=(_poisson_checks,),
        source="https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEFungOrthotropic.cpp",
    )
)
