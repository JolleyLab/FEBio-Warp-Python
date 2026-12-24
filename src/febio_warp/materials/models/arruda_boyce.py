"""Arruda-Boyce, uncoupled: the deviatoric part.

FEBio material type : "Arruda-Boyce"  (FEArrudaBoyce)
FEBio source        : https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FEArrudaBoyce.cpp
Used for            : rubber-like and polymer patch materials (the eight-chain
                      model of Arruda and Boyce 1993, in the five-term series
                      FEBio uses).

    W_dev = mu sum_{i=1..5} a_i (I1~^i - 3^i) / N^(i-1)
    a     = 1/2, 1/20, 11/1050, 19/7000, 519/673750

with I1~ the first invariant of b~ = J^(-2/3) F F^T. U(J) is in
volumetric.py and the bulk modulus k does not enter the functions here.

The coefficients are those of the series of the inverse Langevin function, as
FEBio has them since its commit 2be6e71. The source linked
above and FEBio 4.13.0 have i a_i in the place of a_i, so their stress is
larger (docs/design/deviations.md, row 8ab).

Parameters follow FEBio: mu [pressure], N (the number of links per chain,
FEBio's default 1), k [pressure].

"Arruda-Boyce unconstrained" (FEABUnconstrained), the coupled law FEBio also
has, is not ported.
"""

from typing import Any

import warp as wp

from ..model import ParamRange, from_spatial, register
from ..voigt import contract
from .mooney_rivlin import dev_invariants, invariant_dev_stress_and_tangent

_A1 = 0.5
_A2 = 1.0 / 20.0
_A3 = 11.0 / 1050.0
_A4 = 19.0 / 7000.0
_A5 = 519.0 / 673750.0


@wp.func
def dev_energy(F: Any, g: Any, p: Any):
    """Mirrors FEArrudaBoyce::DevStrainEnergyDensity."""
    mu = p[0]
    N = p[1]
    I1, I2 = dev_invariants(F)
    three = F.dtype(3.0)
    I1i = I1
    ti = three
    Ni = F.dtype(1.0)
    sed = F.dtype(_A1) * (I1 - three)
    I1i = I1i * I1
    ti = ti * three
    Ni = Ni * N
    sed = sed + F.dtype(_A2) * (I1i - ti) / Ni
    I1i = I1i * I1
    ti = ti * three
    Ni = Ni * N
    sed = sed + F.dtype(_A3) * (I1i - ti) / Ni
    I1i = I1i * I1
    ti = ti * three
    Ni = Ni * N
    sed = sed + F.dtype(_A4) * (I1i - ti) / Ni
    I1i = I1i * I1
    ti = ti * three
    Ni = Ni * N
    sed = sed + F.dtype(_A5) * (I1i - ti) / Ni
    return mu * sed


@wp.func
def dev_stress_and_tangent(F: Any, g: Any, p: Any):
    """Mirrors FEArrudaBoyce::DevStress and ::DevTangent, in one pass. With
    f = I1~ / N:

        W1  = mu (a1 + (2 a2 + (3 a3 + (4 a4 + 5 a5 f) f) f) f)
        W11 = 2 mu (a2 + (3 a3 + (6 a4 + 10 a5 f) f) f) / N,   W2 = 0
    """
    mu = p[0]
    N = p[1]
    I1, I2 = dev_invariants(F)
    f = I1 / N
    a1 = F.dtype(_A1)
    a2 = F.dtype(_A2)
    a3 = F.dtype(_A3)
    a4 = F.dtype(_A4)
    a5 = F.dtype(_A5)
    W1 = mu * (a1 + (F.dtype(2.0) * a2 + (F.dtype(3.0) * a3 + (F.dtype(4.0) * a4 + F.dtype(5.0) * a5 * f) * f) * f) * f)
    W11 = F.dtype(2.0) * mu * (a2 + (F.dtype(3.0) * a3 + (F.dtype(6.0) * a4 + F.dtype(10.0) * a5 * f) * f) * f) / N
    return invariant_dev_stress_and_tangent(F, W1, F.dtype(0.0), W11)


@wp.func
def dev_cauchy(F: Any, g: Any, p: Any):
    sigma, tangent = dev_stress_and_tangent(F, g, p)
    return sigma


@wp.func
def dev_spatial_tangent_action(F: Any, d: Any, g: Any, p: Any):
    sigma, tangent = dev_stress_and_tangent(F, g, p)
    return contract(tangent, d)


ARRUDA_BOYCE = register(
    from_spatial(
        name="arruda_boyce",
        febio_type="Arruda-Boyce",
        param_names=("mu", "N", "k"),
        energy=dev_energy,
        cauchy=dev_cauchy,
        spatial_tangent_action=dev_spatial_tangent_action,
        stress_and_tangent=dev_stress_and_tangent,
        formulation="uncoupled",
        # FEUncoupledMaterial's constructor sets m_npmodel = 0.
        options=(("pressure_model", "default"),),
        # FEArrudaBoyce.cpp: mu and N use FE_RANGE_GREATER(0).
        # FEUncoupledMaterial.cpp: k uses FE_RANGE_GREATER_OR_EQUAL(0).
        param_ranges=(
            ParamRange("mu", low=0.0, low_closed=False),
            ParamRange("N", low=0.0, low_closed=False),
            ParamRange("k", low=0.0),
        ),
        # FEArrudaBoyce's constructor sets m_N = 1.
        param_defaults=(("N", 1.0),),
        source="https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FEArrudaBoyce.cpp",
    )
)
