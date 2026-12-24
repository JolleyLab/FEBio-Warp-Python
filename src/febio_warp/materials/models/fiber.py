"""One fiber family: FEBio's "fiber-exp-pow" and "fiber-pow-linear", coupled and uncoupled.

FEBio material types : "fiber-exp-pow"               (FEElasticFiberExpPow, FEFiberExpPow)
                       "fiber-pow-linear"            (FEElasticFiberPowLinear, FEFiberPowLinear)
                       "fiber-exp-pow-uncoupled"     (FEUncoupledFiberExpPow, FEFiberExpPowUC)
                       "fiber-pow-linear-uncoupled"  (FEUncoupledFiberPowLinear, FEFiberPowLinearUC)
FEBio source         : https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEFiberExpPow.cpp
                       https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEFiberPowLinear.cpp
                       https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEFiberExpPowUncoupled.cpp
                       https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEFiberPowLinearUncoupled.cpp
                       https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEElasticFiberMaterial.cpp
Used for             : the collagen of a leaflet or a patch, as one solid of
                       a "solid mixture" or an "uncoupled solid mixture"
                       beside an isotropic ground substance.

The fiber
    A fiber material has a reference direction n0 and responds to the
    square of the stretch along it, In = n0 . C n0, in tension only. FEBio
    builds n0 = Q f (FEElasticFiberMaterial::FiberVector): f is the unit
    vector of the material's <fiber> property, in the local frame, and Q the
    material axes. Here both are geometry, in this order:

        "mat_axis"  Q row by row (9), the identity where an input gives none
        "fiber"     f (3), a unit vector

    A fiber material has no mat_axis of its own in FEBio (an input that
    gives one is refused). Q is the frame of the mixture the fiber is a
    solid of, or the frame of the element (ElementData of type mat_axis),
    and the binding (materials/febio.py) fills it from those. A gradient
    with respect to either field is available.

"fiber-exp-pow"     parameters alpha, beta, ksi, mu, lam0

    W = ksi / (alpha beta) (exp(alpha x^beta) - 1) + (mu / 4)(n0 . C^2 n0 - 2 (In - 1) - 1)
    x = In - lam0^2,    for x >= 0, else 0

    (ksi / beta) x^beta at alpha = 0. The second term is a shear modulus
    between the fiber and the matrix. FEBio switches the stress and the
    tangent on at x >= epsilon (machine epsilon) and the energy at x >= 0;
    with mu > 0 the stress is not continuous there (FEBio's is not).

"fiber-pow-linear"  parameters E, lam0, beta

    a power law in the toe region 1 <= In < I0 = lam0^2 and a straight line
    of slope E (stress against stretch) beyond it, with the stress and its
    slope continuous at I0:

        W = (ksi / beta)(In - 1)^beta                                    In < I0
          = b (In - I0) - E (sqrt(In) - sqrt(I0)) + (ksi / beta)(I0 - 1)^beta   otherwise
        ksi = E / (4 (beta - 1)) I0^(-3/2) (I0 - 1)^(2 - beta)
        b   = ksi (I0 - 1)^(beta - 1) + E / (2 sqrt(I0))

    FEBio's flag `tension_only` (default 1) is an option of the model: it is
    built with 1, the fiber carries nothing for In < 1.

The uncoupled forms
    evaluate the same laws on the deviatoric deformation F~ = J^(-1/3) F and
    return the deviator of the stress and the tangent of that
    (voigt.deviatoric_projection). "fiber-exp-pow-uncoupled" has no lam0
    (the fiber switches on at In~ = 1, at x >= 0 for the stress as well).
    The bulk modulus k is in the parameter vector and does not enter the
    functions here; FEBio wants it zero for a solid of a mixture.

Not carried over
    FEBio's parameter `m_epsf` is not an input (it is fixed at 1 for
    "fiber-exp-pow" and 0 for "fiber-pow-linear"), and neither is the
    pre-stretch of a multigenerational material (SetPreStretch).
"""

from typing import Any

import warp as wp

from ..model import GeometryField, ParamRange, from_spatial, register
from ..voigt import add_dyad1s, add_dyad4s_pair, contract, deviatoric_projection, zeros66
from .hgo_unconstrained import exp_minus_one_over
from .hgo_uncoupled import deviatoric, isochoric

#: std::numeric_limits<double>::epsilon(), FEBio's threshold for the stress
#: and tangent of "fiber-exp-pow" (m_epsf = 1).
EPSILON = 2.220446049250313e-16
#: A positive number below which the argument of a power is not taken, so
#: that the branch a fiber is not on has a finite value and a finite adjoint.
_TINY = 1.0e-100

GEOMETRY = (GeometryField("mat_axis", 9), GeometryField("fiber", 3))


@wp.func
def fiber_vector(g: Any):
    """n0 = Q f, with Q row by row in g[0:9] and f in g[9:12]
    (FEElasticFiberMaterial::FiberVector)."""
    return wp.vector(
        g[0] * g[9] + g[1] * g[10] + g[2] * g[11],
        g[3] * g[9] + g[4] * g[10] + g[5] * g[11],
        g[6] * g[9] + g[7] * g[10] + g[8] * g[11],
    )


# --------------------------------------------------------------------------
# exponential-power law
# --------------------------------------------------------------------------
@wp.func
def exp_pow_energy(F: Any, n0: Any, alpha: Any, beta: Any, ksi: Any, mu: Any, lam0: Any):
    """FEFiberExpPow::FiberStrainEnergyDensity for the deformation F (the
    deviatoric one for the uncoupled form, with lam0 = 1)."""
    zero = F.dtype(0.0)
    one = F.dtype(1.0)
    C = wp.transpose(F) * F
    Cn = C * n0
    In = wp.dot(n0, Cn)
    x = In - lam0 * lam0
    pw = wp.pow(wp.max(x, F.dtype(_TINY)), beta)
    # ksi / (alpha beta) (exp(alpha x^beta) - 1), which is (ksi / beta) x^beta at alpha = 0.
    sed = ksi / beta * pw * exp_minus_one_over(alpha * pw)
    sed = sed + mu * (wp.dot(Cn, Cn) - F.dtype(2.0) * (In - one) - one) / F.dtype(4.0)
    return wp.where(x >= zero, sed, zero)


@wp.func
def exp_pow_stress_and_tangent(F: Any, J: Any, n0: Any, alpha: Any, beta: Any, ksi: Any, mu: Any, lam0: Any, eps: Any):
    """FEFiberExpPow::FiberStress and ::FiberTangent for the deformation F,
    divided by J (which is that of the whole deformation). With W1l and
    W2l the first and second derivatives of the energy in In:

        W1l   = ksi x^(beta - 1) exp(alpha x^beta)
        W2l   = ksi x^(beta - 2) ((alpha x^beta + 1) beta - 1) exp(alpha x^beta)
        J s   = 2 W1l N + mu sym(N (b - I)),      N = F n0 (x) F n0
        J c   = 4 W2l dyad1s(N) + mu dyad4s(N, b)

    for x = In - lam0^2 >= eps, else zero."""
    zero = F.dtype(0.0)
    one = F.dtype(1.0)
    two = F.dtype(2.0)
    nt = F * n0
    x = wp.dot(nt, nt) - lam0 * lam0
    active = x >= eps
    xs = wp.max(x, F.dtype(_TINY))
    tmp = alpha * wp.pow(xs, beta)
    ex = wp.exp(tmp)
    W1l = wp.where(active, ksi * wp.pow(xs, beta - one) * ex, zero)
    W2l = wp.where(active, ksi * wp.pow(xs, beta - two) * ((tmp + one) * beta - one) * ex, zero)
    shear = wp.where(active, mu, zero)
    N = wp.outer(nt, nt)
    B = F * wp.transpose(F)
    NB = N * (B - wp.identity(n=3, dtype=F.dtype))
    Ji = one / J
    s = (two * W1l * Ji) * N + (F.dtype(0.5) * shear * Ji) * (NB + wp.transpose(NB))
    c = zeros66(F)
    c = add_dyad1s(c, N, F.dtype(4.0) * W2l * Ji)
    c = add_dyad4s_pair(c, N, B, shear * Ji)
    return s, c


@wp.func
def exp_pow_coupled_energy(F: Any, g: Any, p: Any):
    return exp_pow_energy(F, fiber_vector(g), p[0], p[1], p[2], p[3], p[4])


@wp.func
def exp_pow_coupled_stress_and_tangent(F: Any, g: Any, p: Any):
    return exp_pow_stress_and_tangent(
        F, wp.determinant(F), fiber_vector(g), p[0], p[1], p[2], p[3], p[4], F.dtype(EPSILON)
    )


@wp.func
def exp_pow_coupled_cauchy(F: Any, g: Any, p: Any):
    sigma, tangent = exp_pow_coupled_stress_and_tangent(F, g, p)
    return sigma


@wp.func
def exp_pow_coupled_action(F: Any, d: Any, g: Any, p: Any):
    sigma, tangent = exp_pow_coupled_stress_and_tangent(F, g, p)
    return contract(tangent, d)


@wp.func
def exp_pow_dev_energy(F: Any, g: Any, p: Any):
    """Mirrors FEFiberExpPowUC::DevFiberStrainEnergyDensity."""
    return exp_pow_energy(isochoric(F), fiber_vector(g), p[0], p[1], p[2], p[3], F.dtype(1.0))


@wp.func
def exp_pow_dev_stress_and_tangent(F: Any, g: Any, p: Any):
    """Mirrors FEFiberExpPowUC::DevFiberStress and ::DevFiberTangent."""
    s, c = exp_pow_stress_and_tangent(
        isochoric(F), wp.determinant(F), fiber_vector(g), p[0], p[1], p[2], p[3], F.dtype(1.0), F.dtype(0.0)
    )
    return deviatoric(s), deviatoric_projection(c, s)


@wp.func
def exp_pow_dev_cauchy(F: Any, g: Any, p: Any):
    sigma, tangent = exp_pow_dev_stress_and_tangent(F, g, p)
    return sigma


@wp.func
def exp_pow_dev_action(F: Any, d: Any, g: Any, p: Any):
    sigma, tangent = exp_pow_dev_stress_and_tangent(F, g, p)
    return contract(tangent, d)


# FEFiberExpPow.cpp: alpha, ksi, mu use FE_RANGE_GREATER_OR_EQUAL(0), beta
# FE_RANGE_GREATER_OR_EQUAL(2), lam0 FE_RANGE_GREATER_OR_EQUAL(1).
_EXP_POW_RANGES = (
    ParamRange("alpha", low=0.0),
    ParamRange("beta", low=2.0),
    ParamRange("ksi", low=0.0),
    ParamRange("mu", low=0.0),
)
# FEFiberExpPow's constructor: alpha = 0, beta = 2, ksi = 0, mu = 0, lam0 = 1.
_EXP_POW_DEFAULTS = (("alpha", 0.0), ("beta", 2.0), ("ksi", 0.0), ("mu", 0.0))

FIBER_EXP_POW = register(
    from_spatial(
        name="fiber_exp_pow",
        febio_type="fiber-exp-pow",
        param_names=("alpha", "beta", "ksi", "mu", "lam0"),
        energy=exp_pow_coupled_energy,
        cauchy=exp_pow_coupled_cauchy,
        spatial_tangent_action=exp_pow_coupled_action,
        stress_and_tangent=exp_pow_coupled_stress_and_tangent,
        geometry=GEOMETRY,
        param_ranges=(*_EXP_POW_RANGES, ParamRange("lam0", low=1.0)),
        param_defaults=(*_EXP_POW_DEFAULTS, ("lam0", 1.0)),
        source="https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEFiberExpPow.cpp",
    )
)

FIBER_EXP_POW_UNCOUPLED = register(
    from_spatial(
        name="fiber_exp_pow_uncoupled",
        febio_type="fiber-exp-pow-uncoupled",
        param_names=("alpha", "beta", "ksi", "mu", "k"),
        energy=exp_pow_dev_energy,
        cauchy=exp_pow_dev_cauchy,
        spatial_tangent_action=exp_pow_dev_action,
        stress_and_tangent=exp_pow_dev_stress_and_tangent,
        geometry=GEOMETRY,
        formulation="uncoupled",
        # FEUncoupledMaterial's constructor sets m_npmodel = 0.
        options=(("pressure_model", "default"),),
        # FEUncoupledMaterial.cpp: k uses FE_RANGE_GREATER_OR_EQUAL(0).
        param_ranges=(*_EXP_POW_RANGES, ParamRange("k", low=0.0)),
        param_defaults=_EXP_POW_DEFAULTS,
        source="https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEFiberExpPowUncoupled.cpp",
    )
)


# --------------------------------------------------------------------------
# power law with a linear continuation
# --------------------------------------------------------------------------
@wp.func
def pow_linear_constants(E: Any, lam0: Any, beta: Any):
    """(I0, ksi, b) of FEFiberPowLinear::FiberStress."""
    one = E.dtype(1.0)
    two = E.dtype(2.0)
    I0 = lam0 * lam0
    ksi = E / E.dtype(4.0) / (beta - one) * wp.pow(I0, -E.dtype(1.5)) * wp.pow(I0 - one, two - beta)
    b = ksi * wp.pow(I0 - one, beta - one) + E / two / wp.sqrt(I0)
    return I0, ksi, b


@wp.func
def pow_linear_energy(F: Any, n0: Any, E: Any, lam0: Any, beta: Any):
    """FEFiberPowLinear::FiberStrainEnergyDensity for the deformation F."""
    zero = F.dtype(0.0)
    one = F.dtype(1.0)
    I0, ksi, b = pow_linear_constants(E, lam0, beta)
    nt = F * n0
    In = wp.dot(nt, nt)
    xs = wp.max(In - one, F.dtype(_TINY))
    toe = ksi / beta * wp.pow(xs, beta)
    line = b * (In - I0) - E * (wp.sqrt(In) - wp.sqrt(I0)) + ksi / beta * wp.pow(I0 - one, beta)
    return wp.where(In - one >= zero, wp.where(In < I0, toe, line), zero)


@wp.func
def pow_linear_stress_and_tangent(F: Any, J: Any, n0: Any, E: Any, lam0: Any, beta: Any):
    """FEFiberPowLinear::FiberStress and ::FiberTangent for the deformation
    F, divided by J (which is that of the whole deformation):

        sn  = 2 In ksi (In - 1)^(beta - 1)                  In < I0
            = 2 b In - E sqrt(In)                           otherwise
        cn  = 4 In^2 ksi (beta - 1)(In - 1)^(beta - 2)      In < I0
            = E sqrt(In)                                    otherwise
        J s = sn N,   J c = cn dyad1s(N),   N = F n0 (x) F n0 / In

    for In >= 1, else zero."""
    zero = F.dtype(0.0)
    one = F.dtype(1.0)
    two = F.dtype(2.0)
    I0, ksi, b = pow_linear_constants(E, lam0, beta)
    nt = F * n0
    In = wp.dot(nt, nt)
    active = In - one >= zero
    toe = In < I0
    xs = wp.max(In - one, F.dtype(_TINY))
    root = wp.sqrt(In)
    sn = wp.where(toe, two * In * ksi * wp.pow(xs, beta - one), two * b * In - E * root)
    cn = wp.where(toe, F.dtype(4.0) * In * In * ksi * (beta - one) * wp.pow(xs, beta - two), E * root)
    N = wp.outer(nt, nt) / In
    Ji = one / J
    c = zeros66(F)
    c = add_dyad1s(c, N, wp.where(active, cn, zero) * Ji)
    return (wp.where(active, sn, zero) * Ji) * N, c


@wp.func
def pow_linear_coupled_energy(F: Any, g: Any, p: Any):
    return pow_linear_energy(F, fiber_vector(g), p[0], p[1], p[2])


@wp.func
def pow_linear_coupled_stress_and_tangent(F: Any, g: Any, p: Any):
    return pow_linear_stress_and_tangent(F, wp.determinant(F), fiber_vector(g), p[0], p[1], p[2])


@wp.func
def pow_linear_coupled_cauchy(F: Any, g: Any, p: Any):
    sigma, tangent = pow_linear_coupled_stress_and_tangent(F, g, p)
    return sigma


@wp.func
def pow_linear_coupled_action(F: Any, d: Any, g: Any, p: Any):
    sigma, tangent = pow_linear_coupled_stress_and_tangent(F, g, p)
    return contract(tangent, d)


@wp.func
def pow_linear_dev_energy(F: Any, g: Any, p: Any):
    """Mirrors FEFiberPowLinearUC::DevFiberStrainEnergyDensity."""
    return pow_linear_energy(isochoric(F), fiber_vector(g), p[0], p[1], p[2])


@wp.func
def pow_linear_dev_stress_and_tangent(F: Any, g: Any, p: Any):
    """Mirrors FEFiberPowLinearUC::DevFiberStress and ::DevFiberTangent."""
    s, c = pow_linear_stress_and_tangent(isochoric(F), wp.determinant(F), fiber_vector(g), p[0], p[1], p[2])
    return deviatoric(s), deviatoric_projection(c, s)


@wp.func
def pow_linear_dev_cauchy(F: Any, g: Any, p: Any):
    sigma, tangent = pow_linear_dev_stress_and_tangent(F, g, p)
    return sigma


@wp.func
def pow_linear_dev_action(F: Any, d: Any, g: Any, p: Any):
    sigma, tangent = pow_linear_dev_stress_and_tangent(F, g, p)
    return contract(tangent, d)


# FEFiberPowLinear.cpp: E uses FE_RANGE_GREATER(0), lam0 FE_RANGE_GREATER(1),
# beta FE_RANGE_GREATER_OR_EQUAL(2).
_POW_LINEAR_RANGES = (
    ParamRange("E", low=0.0, low_closed=False),
    ParamRange("lam0", low=1.0, low_closed=False),
    ParamRange("beta", low=2.0),
)
# FEFiberPowLinear's constructor sets beta = 2; its E = 0 and lam0 = 1 are
# outside their ranges, so an input must give those two.
_POW_LINEAR_DEFAULTS = (("beta", 2.0),)

FIBER_POW_LINEAR = register(
    from_spatial(
        name="fiber_pow_linear",
        febio_type="fiber-pow-linear",
        param_names=("E", "lam0", "beta"),
        energy=pow_linear_coupled_energy,
        cauchy=pow_linear_coupled_cauchy,
        spatial_tangent_action=pow_linear_coupled_action,
        stress_and_tangent=pow_linear_coupled_stress_and_tangent,
        geometry=GEOMETRY,
        # FEFiberPowLinear's constructor sets m_tension_only = true.
        options=(("tension_only", "1"),),
        param_ranges=_POW_LINEAR_RANGES,
        param_defaults=_POW_LINEAR_DEFAULTS,
        source="https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEFiberPowLinear.cpp",
    )
)

FIBER_POW_LINEAR_UNCOUPLED = register(
    from_spatial(
        name="fiber_pow_linear_uncoupled",
        febio_type="fiber-pow-linear-uncoupled",
        param_names=("E", "lam0", "beta", "k"),
        energy=pow_linear_dev_energy,
        cauchy=pow_linear_dev_cauchy,
        spatial_tangent_action=pow_linear_dev_action,
        stress_and_tangent=pow_linear_dev_stress_and_tangent,
        geometry=GEOMETRY,
        formulation="uncoupled",
        # FEUncoupledMaterial's constructor sets m_npmodel = 0.
        options=(("pressure_model", "default"),),
        # FEUncoupledMaterial.cpp: k uses FE_RANGE_GREATER_OR_EQUAL(0).
        param_ranges=(*_POW_LINEAR_RANGES, ParamRange("k", low=0.0)),
        param_defaults=_POW_LINEAR_DEFAULTS,
        source="https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEFiberPowLinearUncoupled.cpp",
    )
)
