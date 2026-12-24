"""Mooney-Rivlin, in FEBio's two forms.

FEBio material types : "Mooney-Rivlin"          (FEMooneyRivlin, uncoupled)
                       "coupled Mooney-Rivlin"  (FECoupledMooneyRivlin)
FEBio source         : https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEMooneyRivlin.cpp
                       https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FECoupledMooneyRivlin.cpp
Used for             : the isotropic ground substance of leaflet and patch
                       models, and rubber-like patch materials.

"Mooney-Rivlin" (uncoupled): the deviatoric part

    W_dev = c1 (I1~ - 3) + c2 (I2~ - 3)

with the invariants of b~ = J^(-2/3) F F^T. The volumetric part U(J) is in
volumetric.py; FEBio's default pressure model for this class is "default".
The bulk modulus k is carried in the parameter vector and does not enter the
functions here.

"coupled Mooney-Rivlin"

    W = c1 (I1 - 3) + c2 (I2 - 3) - 2 (c1 + 2 c2) ln J + (k / 2) (ln J)^2

with the invariants of b = F F^T.

The uncoupled laws of FEBio that depend on (I1~, I2~) with constant dW/dI2
share one stress and one tangent, written here once
(`invariant_dev_stress_and_tangent`) and used by Veronda-Westmann
(veronda_westmann.py), Arruda-Boyce (arruda_boyce.py) and Yeoh (yeoh.py).

Parameters follow FEBio: c1, c2 [pressure], and k [pressure].
"""

from typing import Any

import warp as wp

from ..model import ParamRange, from_spatial, register
from ..voigt import (
    add_dyad1s,
    add_dyad1s_pair,
    add_dyad4s_pair,
    add_identity4s,
    add_identity_dyad,
    contract,
    zeros66,
)
from .hgo_uncoupled import deviatoric, isochoric


@wp.func
def invariant_dev_stress_and_tangent(F: Any, W1: Any, W2: Any, W11: Any):
    """Deviatoric Cauchy stress and spatial tangent of W(I1~, I2~) with
    W1 = dW/dI1~, W2 = dW/dI2~ (a constant) and W11 = d2W/dI1~^2.

    Mirrors FEMooneyRivlin::DevStress and ::DevTangent, which
    FEVerondaWestmann and FEArrudaBoyce repeat with their own W1, W2, W11:

        T      = (W1 + W2 I1) b~ - W2 b~^2
        sigma  = (2 / J) dev T
        WC     = W1 I1 + 2 W2 I2            (dW/dC : C)
        CWWC   = W11 I1^2 + 2 W2 I2         (C : d2W/dCdC : C)
        WCCxC  = (W11 + W2) I1 b~ - W2 b~^2
        J c    = 4 (W11 + W2) dyad1s(b~) - 4 W2 dyad4s(b~)
                 - (4/3) dyad1s(WCCxC, I) + (4/9) CWWC dyad1s(I)
                 - (2/3) J dyad1s(sigma, I) + (4/3) WC (dyad4s(I) - dyad1s(I)/3)
    """
    two = F.dtype(2.0)
    three = F.dtype(3.0)
    four = F.dtype(4.0)
    J = wp.determinant(F)
    Ji = F.dtype(1.0) / J
    Ft = isochoric(F)
    B = Ft * wp.transpose(Ft)
    B2 = B * B
    I = wp.identity(n=3, dtype=F.dtype)
    I1 = wp.trace(B)
    I2 = F.dtype(0.5) * (I1 * I1 - wp.trace(B2))
    T = (W1 + W2 * I1) * B - W2 * B2
    sigma = (two * Ji) * deviatoric(T)
    WC = W1 * I1 + two * W2 * I2
    CWWC = W11 * I1 * I1 + two * W2 * I2
    WCCxC = ((W11 + W2) * I1) * B - W2 * B2
    c = zeros66(F)
    c = add_dyad1s(c, B, (W11 + W2) * four * Ji)
    # FEBio's one-argument dyad4s(B) is half of the two-argument dyad4s(B, B).
    c = add_dyad4s_pair(c, B, B, -W2 * two * Ji)
    c = add_dyad1s_pair(c, WCCxC, I, -four / three * Ji)
    c = add_identity_dyad(c, four / F.dtype(9.0) * Ji * CWWC)
    c = add_dyad1s_pair(c, sigma, I, -two / three)
    c = add_identity4s(c, four / three * Ji * WC)
    c = add_identity_dyad(c, -four / F.dtype(9.0) * Ji * WC)
    return sigma, c


@wp.func
def dev_invariants(F: Any):
    """(I1~, I2~) of b~ = J^(-2/3) F F^T."""
    Ft = isochoric(F)
    B = Ft * wp.transpose(Ft)
    I1 = wp.trace(B)
    return I1, F.dtype(0.5) * (I1 * I1 - wp.ddot(B, B))


# --------------------------------------------------------------------------
# "Mooney-Rivlin" (uncoupled): the deviatoric part
# --------------------------------------------------------------------------
@wp.func
def dev_energy(F: Any, g: Any, p: Any):
    """Mirrors FEMooneyRivlin::DevStrainEnergyDensity."""
    I1, I2 = dev_invariants(F)
    three = F.dtype(3.0)
    return p[0] * (I1 - three) + p[1] * (I2 - three)


@wp.func
def dev_stress_and_tangent(F: Any, g: Any, p: Any):
    """Mirrors FEMooneyRivlin::DevStress and ::DevTangent, in one pass."""
    return invariant_dev_stress_and_tangent(F, p[0], p[1], F.dtype(0.0))


@wp.func
def dev_cauchy(F: Any, g: Any, p: Any):
    sigma, tangent = dev_stress_and_tangent(F, g, p)
    return sigma


@wp.func
def dev_spatial_tangent_action(F: Any, d: Any, g: Any, p: Any):
    sigma, tangent = dev_stress_and_tangent(F, g, p)
    return contract(tangent, d)


MOONEY_RIVLIN = register(
    from_spatial(
        name="mooney_rivlin",
        febio_type="Mooney-Rivlin",
        param_names=("c1", "c2", "k"),
        energy=dev_energy,
        cauchy=dev_cauchy,
        spatial_tangent_action=dev_spatial_tangent_action,
        stress_and_tangent=dev_stress_and_tangent,
        formulation="uncoupled",
        # FEUncoupledMaterial's constructor sets m_npmodel = 0.
        options=(("pressure_model", "default"),),
        # FEMooneyRivlin.cpp: c1 and c2 are unchecked.
        # FEUncoupledMaterial.cpp: k uses FE_RANGE_GREATER_OR_EQUAL(0).
        param_ranges=(ParamRange("k", low=0.0),),
        source="https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEMooneyRivlin.cpp",
    )
)


# --------------------------------------------------------------------------
# "coupled Mooney-Rivlin"
# --------------------------------------------------------------------------
@wp.func
def energy(F: Any, g: Any, p: Any):
    """Mirrors FECoupledMooneyRivlin::StrainEnergyDensity."""
    c1 = p[0]
    c2 = p[1]
    k = p[2]
    two = F.dtype(2.0)
    three = F.dtype(3.0)
    B = F * wp.transpose(F)
    I1 = wp.trace(B)
    I2 = F.dtype(0.5) * (I1 * I1 - wp.ddot(B, B))
    lnJ = wp.log(wp.determinant(F))
    return c1 * (I1 - three) + c2 * (I2 - three) - two * (c1 + two * c2) * lnJ + F.dtype(0.5) * k * lnJ * lnJ


@wp.func
def stress_and_tangent(F: Any, g: Any, p: Any):
    """Mirrors FECoupledMooneyRivlin::Stress and ::Tangent, in one pass:

    sigma = (2 / J) ((c1 + I1 c2) b - c2 b^2 - (c1 + 2 c2) I) + (k ln J / J) I
    J c   = 4 c2 (dyad1s(b) - dyad4s(b)) + 4 (c1 + 2 c2) dyad4s(I)
            + k dyad1s(I) - 2 k ln J dyad4s(I)
    """
    c1 = p[0]
    c2 = p[1]
    k = p[2]
    two = F.dtype(2.0)
    four = F.dtype(4.0)
    J = wp.determinant(F)
    Ji = F.dtype(1.0) / J
    lnJ = wp.log(J)
    B = F * wp.transpose(F)
    I = wp.identity(n=3, dtype=F.dtype)
    I1 = wp.trace(B)
    sigma = (two * Ji) * ((c1 + I1 * c2) * B - c2 * (B * B) - (c1 + two * c2) * I) + (k * lnJ * Ji) * I
    c = zeros66(F)
    c = add_dyad1s(c, B, four * c2 * Ji)
    c = add_dyad4s_pair(c, B, B, -two * c2 * Ji)
    c = add_identity4s(c, (four * (c1 + two * c2) - two * k * lnJ) * Ji)
    c = add_identity_dyad(c, k * Ji)
    return sigma, c


@wp.func
def cauchy(F: Any, g: Any, p: Any):
    sigma, tangent = stress_and_tangent(F, g, p)
    return sigma


@wp.func
def spatial_tangent_action(F: Any, d: Any, g: Any, p: Any):
    sigma, tangent = stress_and_tangent(F, g, p)
    return contract(tangent, d)


COUPLED_MOONEY_RIVLIN = register(
    from_spatial(
        name="coupled_mooney_rivlin",
        febio_type="coupled Mooney-Rivlin",
        param_names=("c1", "c2", "k"),
        energy=energy,
        cauchy=cauchy,
        spatial_tangent_action=spatial_tangent_action,
        stress_and_tangent=stress_and_tangent,
        # FECoupledMooneyRivlin.cpp: c1 and k use FE_RANGE_GREATER(0); c2 is unchecked.
        param_ranges=(
            ParamRange("c1", low=0.0, low_closed=False),
            ParamRange("k", low=0.0, low_closed=False),
        ),
        source="https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FECoupledMooneyRivlin.cpp",
    )
)
