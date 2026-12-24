"""Yeoh, uncoupled: the deviatoric part.

FEBio material type : "Yeoh"  (FEYeoh)
FEBio source        : https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FEYeoh.cpp
Used for            : rubber-like and polymer patch materials; a polynomial
                      in I1 only, which fits a stiffening response with few
                      constants.

    W_dev = sum_{i=1..6} c_i (I1~ - 3)^i

with I1~ the first invariant of b~ = J^(-2/3) F F^T. U(J) is in
volumetric.py and the bulk modulus k does not enter the functions here.

Parameters follow FEBio: c1 .. c6 [pressure] and k [pressure]. A term an
input leaves out is zero.

One difference from FEBio, in the tangent only
    FEYeoh::DevTangent starts from (2 / J) W11 dyad1s(b~), with
    W11 = d2W/dI1~^2, before the deviatoric projection. The derivative of
    FEYeoh::DevStress has 4 / J there (as FEMooneyRivlin, FEVerondaWestmann
    and FEArrudaBoyce have for the same term). The tangent here is the
    derivative of the stress, which the adjoint needs, so a run with c2 ..
    c6 not all zero can take other iterations than FEBio; what it converges
    to is the same (docs/design/deviations.md).
"""

from typing import Any

import warp as wp

from ..model import ParamRange, from_spatial, register
from ..voigt import contract
from .mooney_rivlin import dev_invariants, invariant_dev_stress_and_tangent

TERMS = 6
C_NAMES = tuple(f"c{i}" for i in range(1, TERMS + 1))


@wp.func
def dev_energy(F: Any, g: Any, p: Any):
    """Mirrors FEYeoh::DevStrainEnergyDensity, by Horner's rule."""
    I1, I2 = dev_invariants(F)
    x = I1 - F.dtype(3.0)
    return x * (p[0] + x * (p[1] + x * (p[2] + x * (p[3] + x * (p[4] + x * p[5])))))


@wp.func
def dev_stress_and_tangent(F: Any, g: Any, p: Any):
    """FEYeoh::DevStress, and the derivative of it (see the module note):

    W1  = sum_i i c_i x^(i-1),   W11 = sum_i i (i - 1) c_i x^(i-2),   x = I1~ - 3
    """
    I1, I2 = dev_invariants(F)
    x = I1 - F.dtype(3.0)
    c2 = F.dtype(2.0) * p[1]
    c3 = F.dtype(3.0) * p[2]
    c4 = F.dtype(4.0) * p[3]
    c5 = F.dtype(5.0) * p[4]
    c6 = F.dtype(6.0) * p[5]
    W1 = p[0] + x * (c2 + x * (c3 + x * (c4 + x * (c5 + x * c6))))
    W11 = c2 + x * (F.dtype(2.0) * c3 + x * (F.dtype(3.0) * c4 + x * (F.dtype(4.0) * c5 + x * F.dtype(5.0) * c6)))
    return invariant_dev_stress_and_tangent(F, W1, F.dtype(0.0), W11)


@wp.func
def dev_cauchy(F: Any, g: Any, p: Any):
    sigma, tangent = dev_stress_and_tangent(F, g, p)
    return sigma


@wp.func
def dev_spatial_tangent_action(F: Any, d: Any, g: Any, p: Any):
    sigma, tangent = dev_stress_and_tangent(F, g, p)
    return contract(tangent, d)


YEOH = register(
    from_spatial(
        name="yeoh",
        febio_type="Yeoh",
        param_names=(*C_NAMES, "k"),
        energy=dev_energy,
        cauchy=dev_cauchy,
        spatial_tangent_action=dev_spatial_tangent_action,
        stress_and_tangent=dev_stress_and_tangent,
        formulation="uncoupled",
        # FEUncoupledMaterial's constructor sets m_npmodel = 0.
        options=(("pressure_model", "default"),),
        # FEYeoh.cpp: c1 .. c6 are unchecked.
        # FEUncoupledMaterial.cpp: k uses FE_RANGE_GREATER_OR_EQUAL(0).
        param_ranges=(ParamRange("k", low=0.0),),
        # FEYeoh has no constructor body: a coefficient an input leaves out
        # is a FEParamDouble at its initial value, zero.
        param_defaults=tuple((n, 0.0) for n in C_NAMES),
        source="https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FEYeoh.cpp",
    )
)
