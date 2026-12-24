"""Transversely isotropic Mooney-Rivlin, in FEBio's two forms.

FEBio material types : "trans iso Mooney-Rivlin"          (FETransIsoMooneyRivlin, uncoupled)
                       "coupled trans-iso Mooney-Rivlin"  (FECoupledTransIsoMooneyRivlin)
FEBio source         : https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FETransIsoMooneyRivlin.cpp
                       https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FEUncoupledFiberExpLinear.cpp
                       https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FECoupledTransIsoMooneyRivlin.cpp
Used for             : a ground substance with one fiber family, the classic
                       model of ligament, tendon and leaflet tissue (Weiss,
                       Maker and Govindjee 1996), and the material of the
                       FEBio suite's prestrain problems.

Both are a Mooney-Rivlin ground substance (mooney_rivlin.py) plus one fiber
with an exponential toe and a linear continuation. For a fiber stretch lam,

    lam dW/dlam = 0                                    lam below 1
                = c3 (exp(c4 (lam - 1)) - 1)           lam < lam_max
                = c5 lam + c6                          otherwise
    c6          = c3 (exp(c4 (lam_max - 1)) - 1) - c5 lam_max

so the fiber stress is sigma_f = (lam dW/dlam / J) a (x) a with a the unit
vector along F n0, and its tangent has the modulus

    cn = c3 (2 + exp(c4 (lam - 1)) (c4 lam - 2))       lam < lam_max
       = -c5 lam - 2 c6                                otherwise

"coupled trans-iso Mooney-Rivlin"
    lam is the stretch of the fiber, |F n0|, and the fiber carries load for
    lam > 1. The ground substance and the volumetric term are those of
    "coupled Mooney-Rivlin". The fiber is the unit vector of the <fiber>
    property as given: FEBio applies no material axes to it in this class
    (FECoupledTransIsoMooneyRivlin::Stress calls m_fiber->unitVector and not
    GetLocalCS), so the geometry is the one field "fiber".

"trans iso Mooney-Rivlin" (uncoupled): the deviatoric part
    lam is the deviatoric stretch J^(-1/3) |F n0| and the fiber carries load
    for lam >= 1; the stress above is replaced by its deviator and the
    tangent projected (voigt.deviatoric_projection). n0 = Q f as for the
    fiber materials (fiber.py): geometry "mat_axis" and "fiber". Where an
    input gives c3 = 0, FEBio takes c3 = (c5 / c4) exp(-c4 (lam_max - 1)),
    the value that makes the slope continuous at lam_max
    (FEFiberExpLinearUC). U(J) is in volumetric.py; k does not enter here.

The strain energy of the fiber
    FEBio writes it with the exponential integral Ei. It is the integral of
    (lam dW/dlam) / lam from 1 to the stretch, and that is how it is
    evaluated here, by Gauss-Legendre quadrature over the toe region (32
    points, which is exact to round-off for c4 (lam_max - 1) up to about
    30) and in closed form beyond it. The stress is its derivative. In the
    coupled class FEBio's energy beyond lam_max leaves out the energy of
    the toe region, a constant, so its energy jumps at lam_max; the energy
    here does not (docs/design/deviations.md). No stress depends on it.

Not carried over
    <active_contraction> of the uncoupled class. With c3 = 0 and c4 = 0
    FEBio's substitution divides zero by zero; here the fiber is then off.

Parameters follow FEBio: c1, c2 [pressure], c3 [pressure], c4 [none],
c5 [pressure], lam_max [none], k [pressure].
"""

from typing import Any

import numpy as np
import warp as wp

from ..model import GeometryField, ParamRange, from_spatial, register
from ..voigt import add_dyad1s, contract, deviatoric_projection, zeros66
from . import mooney_rivlin
from .fiber import fiber_vector
from .hgo_uncoupled import deviatoric

_POINTS = 32
_HALF = 16
_x, _w = np.polynomial.legendre.leggauss(_POINTS)
_vec = wp.types.vector(length=_POINTS, dtype=wp.float64)
#: Gauss-Legendre points and weights on [0, 1].
GL_X = wp.constant(_vec(*(0.5 * (_x + 1.0))))
GL_W = wp.constant(_vec(*(0.5 * _w)))


@wp.func
def toe_constant(c3: Any, c4: Any, c5: Any, lam1: Any, substitute: bool):
    """c3 as FEBio uses it. FEFiberExpLinearUC replaces c3 = 0 by
    (c5 / c4) exp(-c4 (lam1 - 1)); the coupled class does not."""
    zero = c3.dtype(0.0)
    one = c3.dtype(1.0)
    replace = substitute and c3 == zero and c4 != zero
    c4s = wp.where(c4 != zero, c4, one)
    return wp.where(replace, c5 / c4s * wp.exp(-c4s * (lam1 - one)), c3)


@wp.func
def fiber_stress_and_modulus(lam: Any, c3: Any, c4: Any, c5: Any, lam1: Any):
    """(lam dW/dlam, cn) of the module note, for a stretch on the fiber."""
    one = lam.dtype(1.0)
    two = lam.dtype(2.0)
    ex = wp.exp(c4 * (lam - one))
    c6 = c3 * (wp.exp(c4 * (lam1 - one)) - one) - c5 * lam1
    toe = lam < lam1
    sn = wp.where(toe, c3 * (ex - one), c5 * lam + c6)
    cn = wp.where(toe, c3 * (two + ex * (c4 * lam - two)), -c5 * lam - two * c6)
    return sn, cn


@wp.func
def fiber_energy(lam: Any, c3: Any, c4: Any, c5: Any, lam1: Any):
    """The integral of (s dW/ds) / s from 1 to lam, for lam >= 1."""
    one = lam.dtype(1.0)
    top = wp.where(lam < lam1, lam, lam1)
    span = top - one
    # Two loops of 16: Warp unrolls a loop of up to 16 passes
    # (wp.config.max_unroll), and a sum carried through a loop that is not
    # unrolled has no correct adjoint.
    low = lam.dtype(0.0)
    for i in range(_HALF):
        s = one + span * lam.dtype(GL_X[i])
        low = low + lam.dtype(GL_W[i]) * c3 * (wp.exp(c4 * (s - one)) - one) / s
    high = lam.dtype(0.0)
    for i in range(_HALF):
        s = one + span * lam.dtype(GL_X[i + _HALF])
        high = high + lam.dtype(GL_W[i + _HALF]) * c3 * (wp.exp(c4 * (s - one)) - one) / s
    toe = (low + high) * span
    c6 = c3 * (wp.exp(c4 * (lam1 - one)) - one) - c5 * lam1
    ratio = wp.where(lam > lam1, lam / lam1, one)
    return toe + wp.where(lam > lam1, c5 * (lam - lam1) + c6 * wp.log(ratio), lam.dtype(0.0))


# --------------------------------------------------------------------------
# "coupled trans-iso Mooney-Rivlin"
# --------------------------------------------------------------------------
@wp.func
def coupled_fiber(g: Any):
    return wp.vector(g[0], g[1], g[2])


@wp.func
def energy(F: Any, g: Any, p: Any):
    """Mirrors FECoupledTransIsoMooneyRivlin::StrainEnergyDensity, with the
    fiber energy continuous at lam_max (see the module note)."""
    zero = F.dtype(0.0)
    a = F * coupled_fiber(g)
    lam = wp.length(a)
    ground = mooney_rivlin.energy(F, g, wp.vector(p[0], p[1], p[6]))
    fiber = fiber_energy(wp.max(lam, F.dtype(1.0)), p[2], p[3], p[4], p[5])
    return ground + wp.where(lam > F.dtype(1.0), fiber, zero)


@wp.func
def stress_and_tangent(F: Any, g: Any, p: Any):
    """Mirrors FECoupledTransIsoMooneyRivlin::Stress and ::Tangent: those of
    "coupled Mooney-Rivlin" plus, for lam > 1,

        J sigma_f = (lam dW/dlam) a (x) a,    J c_f = cn dyad1s(a (x) a)

    (FEBio writes cn as 4 W44 I4^2 with W44 = (Fll - Fl / lam) / (4 lam^2).)"""
    zero = F.dtype(0.0)
    one = F.dtype(1.0)
    sigma, c = mooney_rivlin.stress_and_tangent(F, g, wp.vector(p[0], p[1], p[6]))
    a = F * coupled_fiber(g)
    lam = wp.length(a)
    a = a / lam
    A = wp.outer(a, a)
    sn, cn = fiber_stress_and_modulus(lam, p[2], p[3], p[4], p[5])
    active = lam > one
    Ji = one / wp.determinant(F)
    sigma = sigma + (wp.where(active, sn, zero) * Ji) * A
    c = add_dyad1s(c, A, wp.where(active, cn, zero) * Ji)
    return sigma, c


@wp.func
def cauchy(F: Any, g: Any, p: Any):
    sigma, tangent = stress_and_tangent(F, g, p)
    return sigma


@wp.func
def spatial_tangent_action(F: Any, d: Any, g: Any, p: Any):
    sigma, tangent = stress_and_tangent(F, g, p)
    return contract(tangent, d)


PARAM_NAMES = ("c1", "c2", "c3", "c4", "c5", "lam_max", "k")
# The constructors of both classes: every constant 0, lam_max 1. k is 0 as
# well and outside its range in the coupled class, so an input gives it.
_DEFAULTS = (("c1", 0.0), ("c2", 0.0), ("c3", 0.0), ("c4", 0.0), ("c5", 0.0), ("lam_max", 1.0))

COUPLED_TRANS_ISO_MOONEY_RIVLIN = register(
    from_spatial(
        name="coupled_trans_iso_mooney_rivlin",
        febio_type="coupled trans-iso Mooney-Rivlin",
        param_names=PARAM_NAMES,
        energy=energy,
        cauchy=cauchy,
        spatial_tangent_action=spatial_tangent_action,
        stress_and_tangent=stress_and_tangent,
        geometry=(GeometryField("fiber", 3),),
        # FECoupledTransIsoMooneyRivlin.cpp: c1 and k use FE_RANGE_GREATER(0),
        # lam_max FE_RANGE_GREATER_OR_EQUAL(1); the others are unchecked.
        param_ranges=(
            ParamRange("c1", low=0.0, low_closed=False),
            ParamRange("lam_max", low=1.0),
            ParamRange("k", low=0.0, low_closed=False),
        ),
        param_defaults=_DEFAULTS,
        source="https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FECoupledTransIsoMooneyRivlin.cpp",
    )
)


# --------------------------------------------------------------------------
# "trans iso Mooney-Rivlin" (uncoupled): the deviatoric part
# --------------------------------------------------------------------------
@wp.func
def dev_energy(F: Any, g: Any, p: Any):
    """Mirrors FETransIsoMooneyRivlin::DevStrainEnergyDensity."""
    one = F.dtype(1.0)
    J = wp.determinant(F)
    lam = wp.length(F * fiber_vector(g)) * wp.pow(J, -one / F.dtype(3.0))
    c3 = toe_constant(p[2], p[3], p[4], p[5], True)
    fiber = fiber_energy(wp.max(lam, one), c3, p[3], p[4], p[5])
    return mooney_rivlin.dev_energy(F, g, p) + wp.where(lam >= one, fiber, F.dtype(0.0))


@wp.func
def dev_stress_and_tangent(F: Any, g: Any, p: Any):
    """Mirrors FETransIsoMooneyRivlin::DevStress and ::DevTangent: those of
    "Mooney-Rivlin" plus FEFiberExpLinearUC::DevFiberStress and
    ::DevFiberTangent. With T = (lam~ dW/dlam~ / J) a (x) a for lam~ >= 1,

        sigma_f = dev T,   c_f = projection of (cn / J) dyad1s(a (x) a) with T
    """
    zero = F.dtype(0.0)
    one = F.dtype(1.0)
    sigma, c = mooney_rivlin.invariant_dev_stress_and_tangent(F, p[0], p[1], zero)
    J = wp.determinant(F)
    a = F * fiber_vector(g)
    lam = wp.length(a)
    a = a / lam
    lamd = lam * wp.pow(J, -one / F.dtype(3.0))
    A = wp.outer(a, a)
    c3 = toe_constant(p[2], p[3], p[4], p[5], True)
    sn, cn = fiber_stress_and_modulus(lamd, c3, p[3], p[4], p[5])
    active = lamd >= one
    Ji = one / J
    T = (wp.where(active, sn, zero) * Ji) * A
    cf = zeros66(F)
    cf = add_dyad1s(cf, A, wp.where(active, cn, zero) * Ji)
    return sigma + deviatoric(T), c + deviatoric_projection(cf, T)


@wp.func
def dev_cauchy(F: Any, g: Any, p: Any):
    sigma, tangent = dev_stress_and_tangent(F, g, p)
    return sigma


@wp.func
def dev_spatial_tangent_action(F: Any, d: Any, g: Any, p: Any):
    sigma, tangent = dev_stress_and_tangent(F, g, p)
    return contract(tangent, d)


TRANS_ISO_MOONEY_RIVLIN = register(
    from_spatial(
        name="trans_iso_mooney_rivlin",
        febio_type="trans iso Mooney-Rivlin",
        param_names=PARAM_NAMES,
        energy=dev_energy,
        cauchy=dev_cauchy,
        spatial_tangent_action=dev_spatial_tangent_action,
        stress_and_tangent=dev_stress_and_tangent,
        geometry=(GeometryField("mat_axis", 9), GeometryField("fiber", 3)),
        formulation="uncoupled",
        # FEUncoupledMaterial's constructor sets m_npmodel = 0.
        options=(("pressure_model", "default"),),
        # FETransIsoMooneyRivlin.cpp: c1 .. c5 and lam_max are unchecked.
        # FEUncoupledMaterial.cpp: k uses FE_RANGE_GREATER_OR_EQUAL(0).
        param_ranges=(ParamRange("k", low=0.0),),
        param_defaults=_DEFAULTS,
        source="https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FETransIsoMooneyRivlin.cpp",
    )
)
