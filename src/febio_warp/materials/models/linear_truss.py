"""FEBio's linear truss material.

FEBio material type : "linear truss"
FEBio source        : https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FETrussMaterial.cpp
Used by             : the "linear-truss" domain, FEBioMech/FELinearTrussDomain.cpp

The Kirchhoff stress of the truss is linear in the logarithmic stretch,

    tau = E ln(lambda),        lambda = l / L,        d(tau)/d(ln lambda) = E,

which is FELinearTrussMaterial::Stress and ::Tangent. As a uniaxial model its
"strain" is therefore ln(lambda), supplied by the element, and its "stress" is
the Kirchhoff stress.

Parameters: E (> 0) and v, Poisson's ratio in [-1, 0.5], FEBio default 0.5.
v does not enter the stress. The linear-truss domain uses it for the volume
ratio J = lambda^(1 - 2 v) when it reports Cauchy stress tau / J.

Scope
-----
This file holds the material law, and `make_truss_function`, which writes out
how FELinearTrussDomain turns that law into the axial force and 3x3 stiffness
block of one two-node element (static case). It is here so the law can be
checked against its own derivative; the truss element itself (mass,
assembly) is elements/truss_domain.py.

FEBio also has an "elastic-truss" domain (FEElasticTrussDomain.cpp) that
evaluates any solid material at F = diag(lambda, lambda^-v, lambda^-v). It is
not implemented here: in FEBio develop at 552138d its stiffness uses k = E with
the expression used by the linear-truss domain commented out, so what the
consistent tangent should be is a question for the FEBio team first.
"""

from typing import Any

import warp as wp

from ..uniaxial import UniaxialModel

SOURCE = "FEBioMech/FETrussMaterial.cpp, FEBioMech/FELinearTrussDomain.cpp (FEBio develop)"


@wp.func
def linear_truss_update(log_stretch: Any, p: Any, committed: Any):
    """tau = E ln(lambda). No history; the state is returned unchanged."""
    return p[0] * log_stretch, p[0], committed


@wp.func
def tension_only_linear_truss_update(log_stretch: Any, p: Any, committed: Any):
    """tau = E ln(lambda) for lambda >= 1, and zero below it.

    Not a FEBio material. It is FEBio's linear truss with the compressive
    branch removed, in the way FEBio's "tension-only linear spring" removes
    it from the linear spring: a chord shorter than its rest length is slack
    and carries nothing. The stress is continuous at lambda = 1 and the
    tangent is not (E on one side, zero on the other), so a gradient taken
    exactly there is one-sided.

    At lambda = 1 the member is active, with stiffness E, as FEBio's
    tension-only spring is at its slack length (extension >= 0 in
    FETensionOnlyLinearSpring::stiffness). That matters at the start of a
    run: an unstressed chord then has stiffness in the first iteration.
    """
    zero = log_stretch.dtype(0.0)
    active = log_stretch >= zero
    return wp.where(active, p[0] * log_stretch, zero), wp.where(active, p[0], zero), committed


@wp.func
def smooth_tension_only_linear_truss_update(log_stretch: Any, p: Any, committed: Any):
    """The tension-only linear truss with a rounded corner. FEBio-Warp only.

    With x = ln(lambda) and w the smoothing strain (p[2]):

        x <= -w          tau = 0                      d(tau)/dx = 0
        -w < x < w       tau = E (x + w)^2 / (4 w)    d(tau)/dx = E (x + w) / (2 w)
        x >= w           tau = E x                    d(tau)/dx = E

    The stress and its slope are both continuous, and the slope is the exact
    derivative of the stress. Outside the band the law is the tension-only
    linear truss, so above it FEBio's "linear truss"; with w = 0 it is the
    tension-only linear truss everywhere, active at lambda = 1. It is the
    form of the "smooth tension-only linear spring"
    (materials/models/linear_spring.py), with the logarithmic stretch in the
    place of the elongation, since that is the strain of FEBio's truss law.

    Why: the tension-only law has a jump in its slope at lambda = 1, where a
    gradient with respect to the rest length is one-sided and a finite
    difference misleads. A chord near its rest length is the common case in
    a valve, so optimization over chord lengths meets that corner.

    What the rounding costs: inside the band the stress differs from the
    tension-only law by at most E w / 4, reached at lambda = 1, where this
    truss pulls with E w / 4 and the tension-only one with nothing. So w is
    chosen small against the strains of interest, and a truss at its rest
    length carries a small tension.

    Written without a data-dependent branch, as the smooth spring is.
    """
    zero = log_stretch.dtype(0.0)
    w = p[2]
    w_safe = wp.where(w > zero, w, log_stretch.dtype(1.0))
    t = wp.clamp(log_stretch + w, zero, log_stretch.dtype(2.0) * w)
    beyond = log_stretch >= w
    tau = wp.where(beyond, p[0] * log_stretch, p[0] * t * t / (log_stretch.dtype(4.0) * w_safe))
    slope = wp.where(beyond, p[0], p[0] * t / (log_stretch.dtype(2.0) * w_safe))
    return tau, slope, committed


LINEAR_TRUSS = UniaxialModel(
    name="linear_truss",
    param_names=("E", "v"),
    state_names=("unused",),
    update=linear_truss_update,
    initial_state=(0.0,),
    source=SOURCE,
    febio_type="linear truss",
)


# FEBio-Warp only: FEBio has no tension-only truss material. The type string
# follows FEBio's "tension-only linear spring". An input that uses it is not
# a valid FEBio input, and the coverage report says so.
TENSION_ONLY_LINEAR_TRUSS = UniaxialModel(
    name="tension_only_linear_truss",
    param_names=("E", "v"),
    state_names=("unused",),
    update=tension_only_linear_truss_update,
    initial_state=(0.0,),
    source="FEBio-Warp; the tension branch is FEBioMech/FETrussMaterial.cpp",
    febio_type="tension-only linear truss",
)


# FEBio-Warp only, as the tension-only truss is. The third parameter is the
# half-width of the rounded band, in logarithmic stretch.
SMOOTH_TENSION_ONLY_LINEAR_TRUSS = UniaxialModel(
    name="smooth_tension_only_linear_truss",
    param_names=("E", "v", "smoothing_strain"),
    state_names=("unused",),
    update=smooth_tension_only_linear_truss_update,
    initial_state=(0.0,),
    source="FEBio-Warp; above the band it is FEBioMech/FETrussMaterial.cpp",
    febio_type="smooth tension-only linear truss",
)


def make_truss_function(model: UniaxialModel = LINEAR_TRUSS):
    """Axial force and stiffness of one truss, as FELinearTrussDomain forms them.

        force_and_stiffness(r0, rt, area, p) -> (force, stiffness block, tau)

    r0, rt : vector from the first to the second node, reference and current
    area   : reference cross-sectional area (the domain's cross_sectional_area)

    With V = L * area the reference volume, n the current unit axis and l the
    current length:

        force     = (tau V / l) n                       on the second node
        stiffness = k n (x) n + (T / l) I,   k = V / l^2 (E - 2 tau),   T = tau V / l
    """
    update = model.update

    @wp.func
    def force_and_stiffness(r0: Any, rt: Any, area: Any, p: Any):
        """The internal force +T n on the second node, positive in tension
        (FELinearTrussDomain::ElementInternalForces writes the residual, -T n
        there), its derivative with respect to rt (ElementStiffness, without its
        alpha_f), and the Kirchhoff stress tau."""
        zero = r0.dtype(0.0)
        two = r0.dtype(2.0)
        L = wp.length(r0)
        l = wp.length(rt)
        n = rt / l
        tau, E, unused = update(wp.log(l / L), p, wp.vector(zero, length=1))
        V = L * area
        T = tau * V / l
        k = V / (l * l) * (E - two * tau)
        K = k * wp.outer(n, n) + (T / l) * wp.identity(n=3, dtype=r0.dtype)
        return T * n, K, tau

    return force_and_stiffness
