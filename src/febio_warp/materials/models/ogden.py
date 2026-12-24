"""Ogden, in FEBio's two forms: unconstrained and uncoupled.

FEBio material types : "Ogden unconstrained"  (FEOgdenUnconstrained, coupled)
                       "Ogden"                (FEOgdenMaterial, uncoupled)
FEBio source         : https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEOgdenUnconstrained.cpp
                       https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEOgdenMaterial.cpp
Used for             : silicone and soft-tissue patches and vessels. Kizilski
                       et al. (Ann Biomed Eng 2025, doi 10.1007/s10439-025-03870-4)
                       assign "a nearly incompressible Ogden material" in their
                       patch mapping and flattening simulations.

Strain energy, with principal stretches l_i (of F for the unconstrained form,
of F~ = J^(-1/3) F for the uncoupled one) and up to six terms:

    unconstrained   W = cp (J - 1)^2 / 2
                        + sum_j c_j / m_j^2 (l_1^m_j + l_2^m_j + l_3^m_j - 3 - m_j ln J)
    uncoupled       W = sum_j c_j / m_j^2 (l~_1^m_j + l~_2^m_j + l~_3^m_j - 3) + U(J)

One formulation serves both, and the truss law of chordae as well
    Both forms are the same function of the principal stretches. With
    g(l) = sum_j c_j / m_j (l^m_j - 1) the principal Cauchy stresses are

        T_i = cp (J - 1) + g(l_i) / J        (cp = 0 for the uncoupled form)

    and the stress is sum_i T_i n_i (x) n_i (its deviator, for the uncoupled
    form). `ogden_terms` below evaluates g and what the tangent needs for
    one stretch; both solids call it. The "Ogden truss" of chordae
    (ogden_truss.py) is the same energy for an incompressible bar in
    uniaxial stress, tau = g(l) - g(l^(-1/2)), with the same parameter
    names and the same number of terms.

Parameters, FEBio's names and defaults (FEBio's constructors set c_j = 0 and
m_j = 1, so a term that an input does not give contributes nothing):

    "Ogden unconstrained"   cp, c1 ... c6, m1 ... m6
    "Ogden"                 c1 ... c6, m1 ... m6, k (bulk modulus, of the
                            uncoupled base class; it does not enter the
                            deviatoric functions here)

FEBio refuses m_j = 0 (FE_RANGE_NOT_EQUAL) and so does the range check here.

Following FEBio
    FEBio corrects the eigenvalues of b (EigenValues): two that differ by
    less than 1e-12 are set equal, and its tangent then takes the branch
    for equal eigenvalues, the limit of the divided difference. The tangent
    here decides its branch on the corrected values in the same way. The
    stress and the energy are evaluated at the eigenvalues as computed: the
    correction moves a value by less than 1e-12, and a corrected value
    would send the adjoint of one principal stress to the eigenvalue of
    another.

Gradients
    The stress goes through `spectral_apply` (spectral.py), whose adjoint is
    exact where principal stretches coincide. The energy depends on the
    eigenvalues only, which `wp.eig3` differentiates exactly. A gradient
    through the tangent itself is not provided for.

The geometry vector g is ignored; the model is isotropic.
"""

from typing import Any

import warp as wp

from ..model import ParamRange, from_spatial, register
from ..spectral import spectral_apply
from ..voigt import add_dyad1s, add_dyad1s_pair, add_dyad4s_pair, contract, deviatoric_projection, zeros66
from .hgo_uncoupled import deviatoric, isochoric

#: FEBio's MAX_TERMS (FEOgdenMaterial.h, FEOgdenUnconstrained.h).
TERMS = 6
C_NAMES = tuple(f"c{j + 1}" for j in range(TERMS))
M_NAMES = tuple(f"m{j + 1}" for j in range(TERMS))
#: FEBio's defaults: c_j = 0 and m_j = 1.
TERM_DEFAULTS = tuple((name, 0.0) for name in C_NAMES) + tuple((name, 1.0) for name in M_NAMES)
#: FEBio: m_j uses FE_RANGE_NOT_EQUAL(0).
TERM_RANGES = tuple(ParamRange(name, not_equal=0.0) for name in M_NAMES)

# Where the terms sit in each parameter vector.
_UNC_C, _UNC_M = 1, 1 + TERMS  # [cp, c1..c6, m1..m6]
_DEV_C, _DEV_M = 0, TERMS  # [c1..c6, m1..m6, k]

# FEBio's m_eps: eigenvalues of b closer than this are set equal.
EPS = 1.0e-12


@wp.func
def febio_eigenvalues(d: Any):
    """FEBio's correction of the eigenvalues (FEOgdenMaterial::EigenValues):
    the three differences are taken first, then l1 = l0 if they are within
    eps, l2 = l0 likewise, and l2 = l1 last."""
    eps = d.dtype(EPS)
    l0 = d[0]
    l1 = d[1]
    l2 = d[2]
    d01 = wp.abs(l0 - l1)
    d12 = wp.abs(l1 - l2)
    d02 = wp.abs(l0 - l2)
    l1 = wp.where(d01 < eps, l0, l1)
    l2 = wp.where(d02 < eps, l0, l2)
    l2 = wp.where(d12 < eps, l1, l2)
    return wp.vector(l0, l1, l2)


@wp.func
def ogden_terms(lam2: Any, p: Any, c0: int, m0: int):
    """The sums over the Ogden terms for one squared principal stretch.

    Returns (g, gp, h, w):
        g  = sum_j c_j / m_j (l^m_j - 1)               J times a principal stress
        gp = dg / d(l^2) = sum_j c_j l^(m_j - 2) / 2   for the adjoint
        h  = sum_j c_j / m_j ((m_j - 2) l^m_j + 2)     FEBio's D_jj, times J
        w  = sum_j c_j / m_j^2 l^m_j                   the energy sum
    """
    one = lam2.dtype(1.0)
    two = lam2.dtype(2.0)
    lam = wp.sqrt(lam2)
    g = lam2.dtype(0.0)
    gp = lam2.dtype(0.0)
    h = lam2.dtype(0.0)
    w = lam2.dtype(0.0)
    for j in range(TERMS):
        c = p[c0 + j]
        m = p[m0 + j]
        lm = wp.pow(lam, m)
        g = g + c / m * (lm - one)
        gp = gp + c * lm / (two * lam2)
        h = h + c / m * ((m - two) * lm + two)
        w = w + c / (m * m) * lm
    return g, gp, h, w


@wp.func
def principal_stress(b: Any, J: Any, cp: Any, p: Any, c0: int, m0: int):
    """sum_i T_i n_i (x) n_i with T_i = cp (J - 1) + g(l_i) / J."""
    Q, d = wp.eig3(b)
    g0, gp0, h0, w0 = ogden_terms(d[0], p, c0, m0)
    g1, gp1, h1, w1 = ogden_terms(d[1], p, c0, m0)
    g2, gp2, h2, w2 = ogden_terms(d[2], p, c0, m0)
    S = spectral_apply(b, Q, d, wp.vector(g0, g1, g2), wp.vector(gp0, gp1, gp2))
    return S / J + (cp * (J - J.dtype(1.0))) * wp.identity(n=3, dtype=J.dtype)


@wp.func
def principal_stress_and_tangent(b: Any, J: Any, cp: Any, p: Any, c0: int, m0: int):
    """The stress above and the spatial tangent of FEOgdenUnconstrained::Tangent
    (which is FEOgdenMaterial::DevTangent before its projection when cp = 0):

        c = sum_j D_jj dyad1s(N_j)
            + sum_{i > j} D_ij dyad1s(N_i, N_j) + E_ij dyad4s(N_i, N_j)

        D_jj = cp + h(l_j) / J,   D_ij = cp (2 J - 1)
        E_ij = 2 (l_j^2 T_i - l_i^2 T_j) / (l_i^2 - l_j^2)
               or, for equal stretches, 2 cp (1 - J) + h(l_j) / J
    """
    one = J.dtype(1.0)
    two = J.dtype(2.0)
    Q, d = wp.eig3(b)
    lam2 = febio_eigenvalues(d)
    g0, gp0, h0, w0 = ogden_terms(d[0], p, c0, m0)
    g1, gp1, h1, w1 = ogden_terms(d[1], p, c0, m0)
    g2, gp2, h2, w2 = ogden_terms(d[2], p, c0, m0)
    g = wp.vector(g0, g1, g2)
    h = wp.vector(h0, h1, h2)
    S = spectral_apply(b, Q, d, g, wp.vector(gp0, gp1, gp2))
    sigma = S / J + (cp * (J - one)) * wp.identity(n=3, dtype=J.dtype)

    T = g / J + wp.vector(cp * (J - one), cp * (J - one), cp * (J - one))
    c = zeros66(b)
    for j in range(3):
        qj = wp.vector(Q[0, j], Q[1, j], Q[2, j])
        Nj = wp.outer(qj, qj)
        c = add_dyad1s(c, Nj, cp + h[j] / J)
        for i in range(j + 1, 3):
            qi = wp.vector(Q[0, i], Q[1, i], Q[2, i])
            Ni = wp.outer(qi, qi)
            equal = lam2[i] == lam2[j]
            gap = wp.where(equal, one, lam2[i] - lam2[j])
            E = wp.where(
                equal,
                two * cp * (one - J) + h[j] / J,
                two * (lam2[j] * T[i] - lam2[i] * T[j]) / gap,
            )
            c = add_dyad1s_pair(c, Ni, Nj, cp * (two * J - one))
            c = add_dyad4s_pair(c, Ni, Nj, E)
    return sigma, c


@wp.func
def energy_sum(b: Any, p: Any, c0: int, m0: int):
    """sum_j c_j / m_j^2 (l_1^m_j + l_2^m_j + l_3^m_j - 3)."""
    Q, d = wp.eig3(b)
    g0, gp0, h0, w0 = ogden_terms(d[0], p, c0, m0)
    g1, gp1, h1, w1 = ogden_terms(d[1], p, c0, m0)
    g2, gp2, h2, w2 = ogden_terms(d[2], p, c0, m0)
    ga, gpa, ha, at_one = ogden_terms(d.dtype(1.0), p, c0, m0)
    return w0 + w1 + w2 - d.dtype(3.0) * at_one


# --------------------------------------------------------------------------
# "Ogden unconstrained"
# --------------------------------------------------------------------------
@wp.func
def energy(F: Any, g: Any, p: Any):
    """Mirrors FEOgdenUnconstrained::StrainEnergyDensity."""
    J = wp.determinant(F)
    lnJ = wp.log(J)
    sed = F.dtype(0.5) * p[0] * (J - F.dtype(1.0)) * (J - F.dtype(1.0))
    for j in range(TERMS):
        sed = sed - p[_UNC_C + j] / p[_UNC_M + j] * lnJ
    return sed + energy_sum(F * wp.transpose(F), p, _UNC_C, _UNC_M)


@wp.func
def cauchy(F: Any, g: Any, p: Any):
    """Mirrors FEOgdenUnconstrained::Stress."""
    return principal_stress(F * wp.transpose(F), wp.determinant(F), p[0], p, _UNC_C, _UNC_M)


@wp.func
def stress_and_tangent(F: Any, g: Any, p: Any):
    """Mirrors FEOgdenUnconstrained::Stress and ::Tangent, in one pass."""
    return principal_stress_and_tangent(F * wp.transpose(F), wp.determinant(F), p[0], p, _UNC_C, _UNC_M)


@wp.func
def spatial_tangent_action(F: Any, d: Any, g: Any, p: Any):
    sigma, tangent = stress_and_tangent(F, g, p)
    return contract(tangent, d)


OGDEN_UNCONSTRAINED = register(
    from_spatial(
        name="ogden_unconstrained",
        febio_type="Ogden unconstrained",
        param_names=("cp", *C_NAMES, *M_NAMES),
        energy=energy,
        cauchy=cauchy,
        spatial_tangent_action=spatial_tangent_action,
        stress_and_tangent=stress_and_tangent,
        # FEOgdenUnconstrained.cpp: cp and c_j are unchecked; m_j must not be 0.
        param_ranges=TERM_RANGES,
        # m_cp has no initializer in FEBio's constructor; an input gives it.
        param_defaults=TERM_DEFAULTS,
        source="https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEOgdenUnconstrained.cpp",
    )
)


# --------------------------------------------------------------------------
# "Ogden" (uncoupled): the deviatoric part
# --------------------------------------------------------------------------
@wp.func
def dev_energy(F: Any, g: Any, p: Any):
    """Mirrors FEOgdenMaterial::DevStrainEnergyDensity."""
    Ft = isochoric(F)
    return energy_sum(Ft * wp.transpose(Ft), p, _DEV_C, _DEV_M)


@wp.func
def dev_cauchy(F: Any, g: Any, p: Any):
    """Mirrors FEOgdenMaterial::DevStress: the deviator of sum_i T_i N_i,
    with the stretches of the deviatoric deformation."""
    Ft = isochoric(F)
    J = wp.determinant(F)
    return deviatoric(principal_stress(Ft * wp.transpose(Ft), J, F.dtype(0.0), p, _DEV_C, _DEV_M))


@wp.func
def dev_stress_and_tangent(F: Any, g: Any, p: Any):
    """Mirrors FEOgdenMaterial::DevStress and ::DevTangent, in one pass."""
    Ft = isochoric(F)
    J = wp.determinant(F)
    s, c = principal_stress_and_tangent(Ft * wp.transpose(Ft), J, F.dtype(0.0), p, _DEV_C, _DEV_M)
    return deviatoric(s), deviatoric_projection(c, s)


@wp.func
def dev_spatial_tangent_action(F: Any, d: Any, g: Any, p: Any):
    sigma, tangent = dev_stress_and_tangent(F, g, p)
    return contract(tangent, d)


OGDEN_UNCOUPLED = register(
    from_spatial(
        name="ogden_uncoupled",
        febio_type="Ogden",
        param_names=(*C_NAMES, *M_NAMES, "k"),
        energy=dev_energy,
        cauchy=dev_cauchy,
        spatial_tangent_action=dev_spatial_tangent_action,
        stress_and_tangent=dev_stress_and_tangent,
        formulation="uncoupled",
        # FEUncoupledMaterial's constructor sets m_npmodel = 0.
        options=(("pressure_model", "default"),),
        # FEUncoupledMaterial.cpp: k uses FE_RANGE_GREATER_OR_EQUAL(0).
        param_ranges=(*TERM_RANGES, ParamRange("k", low=0.0)),
        param_defaults=TERM_DEFAULTS,
        source="https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEOgdenMaterial.cpp",
    )
)
