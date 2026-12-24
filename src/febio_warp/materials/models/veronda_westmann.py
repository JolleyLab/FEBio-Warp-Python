"""Veronda-Westmann, in FEBio's two forms.

FEBio material types : "Veronda-Westmann"          (FEVerondaWestmann, uncoupled)
                       "coupled Veronda-Westmann"  (FECoupledVerondaWestmann)
FEBio source         : https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FEVerondaWestmann.cpp
                       https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FECoupledVerondaWestmann.cpp
Used for             : soft tissue with an exponential stiffening in I1
                       (Veronda and Westmann 1970, skin), as an isotropic
                       alternative to Mooney-Rivlin for leaflets and patches.

"Veronda-Westmann" (uncoupled): the deviatoric part

    W_dev = c1 (exp(c2 (I1~ - 3)) - 1) - (c1 c2 / 2) (I2~ - 3)

with the invariants of b~ = J^(-2/3) F F^T; U(J) is in volumetric.py and the
bulk modulus k does not enter the functions here.

"coupled Veronda-Westmann"

    W = c1 (exp(c2 (I1 - 3)) - 1) - (c1 c2 / 2) (I2 - 3) + (k / 2) (ln J)^2

Parameters follow FEBio: c1 [pressure], c2 [none], k [pressure].
"""

from typing import Any

import warp as wp

from ..model import ParamRange, from_spatial, register
from ..voigt import add_dyad1s, add_dyad4s_pair, add_identity4s, add_identity_dyad, contract, zeros66
from .mooney_rivlin import dev_invariants, invariant_dev_stress_and_tangent


# --------------------------------------------------------------------------
# "Veronda-Westmann" (uncoupled): the deviatoric part
# --------------------------------------------------------------------------
@wp.func
def dev_energy(F: Any, g: Any, p: Any):
    """Mirrors FEVerondaWestmann::DevStrainEnergyDensity."""
    c1 = p[0]
    c2 = p[1]
    I1, I2 = dev_invariants(F)
    three = F.dtype(3.0)
    return c1 * (wp.exp(c2 * (I1 - three)) - F.dtype(1.0)) - F.dtype(0.5) * c1 * c2 * (I2 - three)


@wp.func
def dev_stress_and_tangent(F: Any, g: Any, p: Any):
    """Mirrors FEVerondaWestmann::DevStress and ::DevTangent, in one pass:
    W1 = c1 c2 exp(c2 (I1~ - 3)), W2 = -c1 c2 / 2, W11 = c2 W1."""
    c1 = p[0]
    c2 = p[1]
    I1, I2 = dev_invariants(F)
    W1 = c1 * c2 * wp.exp(c2 * (I1 - F.dtype(3.0)))
    return invariant_dev_stress_and_tangent(F, W1, -F.dtype(0.5) * c1 * c2, c2 * W1)


@wp.func
def dev_cauchy(F: Any, g: Any, p: Any):
    sigma, tangent = dev_stress_and_tangent(F, g, p)
    return sigma


@wp.func
def dev_spatial_tangent_action(F: Any, d: Any, g: Any, p: Any):
    sigma, tangent = dev_stress_and_tangent(F, g, p)
    return contract(tangent, d)


VERONDA_WESTMANN = register(
    from_spatial(
        name="veronda_westmann",
        febio_type="Veronda-Westmann",
        param_names=("c1", "c2", "k"),
        energy=dev_energy,
        cauchy=dev_cauchy,
        spatial_tangent_action=dev_spatial_tangent_action,
        stress_and_tangent=dev_stress_and_tangent,
        formulation="uncoupled",
        # FEUncoupledMaterial's constructor sets m_npmodel = 0.
        options=(("pressure_model", "default"),),
        # FEVerondaWestmann.cpp: c1 and c2 use FE_RANGE_GREATER(0).
        # FEUncoupledMaterial.cpp: k uses FE_RANGE_GREATER_OR_EQUAL(0).
        param_ranges=(
            ParamRange("c1", low=0.0, low_closed=False),
            ParamRange("c2", low=0.0, low_closed=False),
            ParamRange("k", low=0.0),
        ),
        source="https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FEVerondaWestmann.cpp",
    )
)


# --------------------------------------------------------------------------
# "coupled Veronda-Westmann"
# --------------------------------------------------------------------------
@wp.func
def energy(F: Any, g: Any, p: Any):
    """Mirrors FECoupledVerondaWestmann::StrainEnergyDensity."""
    c1 = p[0]
    c2 = p[1]
    k = p[2]
    three = F.dtype(3.0)
    half = F.dtype(0.5)
    B = F * wp.transpose(F)
    I1 = wp.trace(B)
    I2 = half * (I1 * I1 - wp.ddot(B, B))
    lnJ = wp.log(wp.determinant(F))
    return c1 * (wp.exp(c2 * (I1 - three)) - F.dtype(1.0)) - half * c1 * c2 * (I2 - three) + half * k * lnJ * lnJ


@wp.func
def stress_and_tangent(F: Any, g: Any, p: Any):
    """Mirrors FECoupledVerondaWestmann::Stress and ::Tangent, in one pass:

    J sigma = c1 c2 (2 exp(c2 (I1 - 3)) - I1) b + c1 c2 b^2 + k ln J I
    J c     = 2 c1 c2 (2 c2 exp(c2 (I1 - 3)) - 1) dyad1s(b) + 2 c1 c2 dyad4s(b)
              + k dyad1s(I) - 2 k ln J dyad4s(I)
    """
    c1 = p[0]
    c2 = p[1]
    k = p[2]
    one = F.dtype(1.0)
    two = F.dtype(2.0)
    J = wp.determinant(F)
    Ji = one / J
    lnJ = wp.log(J)
    B = F * wp.transpose(F)
    I = wp.identity(n=3, dtype=F.dtype)
    I1 = wp.trace(B)
    ex = wp.exp(c2 * (I1 - F.dtype(3.0)))
    sigma = (c1 * c2 * (two * ex - I1) * Ji) * B + (c1 * c2 * Ji) * (B * B) + (k * lnJ * Ji) * I
    c = zeros66(F)
    c = add_dyad1s(c, B, two * c1 * c2 * (two * c2 * ex - one) * Ji)
    # FEBio's one-argument dyad4s(B) is half of the two-argument dyad4s(B, B).
    c = add_dyad4s_pair(c, B, B, c1 * c2 * Ji)
    c = add_identity_dyad(c, k * Ji)
    c = add_identity4s(c, -two * k * lnJ * Ji)
    return sigma, c


@wp.func
def cauchy(F: Any, g: Any, p: Any):
    sigma, tangent = stress_and_tangent(F, g, p)
    return sigma


@wp.func
def spatial_tangent_action(F: Any, d: Any, g: Any, p: Any):
    sigma, tangent = stress_and_tangent(F, g, p)
    return contract(tangent, d)


COUPLED_VERONDA_WESTMANN = register(
    from_spatial(
        name="coupled_veronda_westmann",
        febio_type="coupled Veronda-Westmann",
        param_names=("c1", "c2", "k"),
        energy=energy,
        cauchy=cauchy,
        spatial_tangent_action=spatial_tangent_action,
        stress_and_tangent=stress_and_tangent,
        # FECoupledVerondaWestmann.cpp: c1, c2 and k use FE_RANGE_GREATER(0)
        # (c2 is unchecked in FEBio 4.13.0).
        param_ranges=(
            ParamRange("c1", low=0.0, low_closed=False),
            ParamRange("c2", low=0.0, low_closed=False),
            ParamRange("k", low=0.0, low_closed=False),
        ),
        source="https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FECoupledVerondaWestmann.cpp",
    )
)
