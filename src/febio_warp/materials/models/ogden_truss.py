"""A one-term Ogden law for trusses. FEBio-Warp only.

FEBio material type : none. The type strings here are "Ogden truss",
                      "tension-only Ogden truss" and "smooth tension-only
                      Ogden truss"; FEBio reads none of them.
Nearest in FEBio    : the solid material "Ogden" (FEBioMech/FEOgdenMaterial.cpp)
                      https://github.com/febiosoftware/FEBio/blob/develop/FEBioMech/FEOgdenMaterial.cpp
Used by             : the truss domain (elements/truss_domain.py), in the
                      structure of FEBio's "linear-truss" domain

Why
    Chordae have a toe region and then stiffen. FEBio's truss material is
    linear in the logarithmic stretch, and its "elastic-truss" domain, which
    would take a solid material, is read as unfinished (item G5 and question
    7 of docs/design/trusses_and_springs.md and materials.md). This is the
    law of FEBio's Ogden solid for a bar in uniaxial stress, with FEBio's
    parameter names, so one hex8 of "Ogden" with free sides is its check.

The law
    FEBio's Ogden strain energy, one term, with principal stretches l_i:

        W = c1 / m1^2 (l_1^m1 + l_2^m1 + l_3^m1 - 3)

    For an incompressible bar in uniaxial stress, l_1 = lambda and
    l_2 = l_3 = lambda^(-1/2), and with x = ln(lambda):

        tau       = c1 / m1 (exp(m1 x) - exp(-m1 x / 2))
        d(tau)/dx = c1 (exp(m1 x) + exp(-m1 x / 2) / 2)

    The volume ratio is 1, so the Kirchhoff stress tau is also the Cauchy
    stress the truss reports. At x = 0 the stress is zero and the slope is
    3 c1 / 2, the small-strain Young's modulus.

Parameters: c1 (> 0) and m1 (not zero), FEBio's names for the first Ogden
term. FEBio's k (bulk modulus) has no counterpart: the bar is incompressible.

Tension-only forms
    Chordae carry no compression, and the Ogden law does. The two other
    types are the law evaluated at a ramp s(x) of the logarithmic stretch,
    tau = f(s(x)), with f the law above:

        tension-only   s = max(x, 0)
        smooth         s = 0 for x <= -w, (x + w)^2 / (4 w) for -w < x < w,
                       x for x >= w, with w the smoothing strain

    Above the band the stress is the Ogden law's. For the linear truss,
    f(s) = E s, the same construction gives the "tension-only linear truss"
    and the "smooth tension-only linear truss" exactly
    (materials/models/linear_truss.py). Inside the band the smooth form
    differs from the tension-only one by at most f(w / 4), reached at
    lambda = 1.
"""

from typing import Any

import numpy as np
import warp as wp

from ..uniaxial import UniaxialModel

SOURCE = "FEBio-Warp; the uniaxial stress of FEBioMech/FEOgdenMaterial.cpp with one term, incompressible"


@wp.func
def _ogden(x: Any, c: Any, m: Any):
    """Stress and slope of the one-term Ogden bar at logarithmic stretch x."""
    half = x.dtype(0.5)
    a = wp.exp(m * x)
    b = wp.exp(-half * m * x)
    return c / m * (a - b), c * (a + half * b)


@wp.func
def ogden_truss_update(log_stretch: Any, p: Any, committed: Any):
    """tau = c1 / m1 (lambda^m1 - lambda^(-m1 / 2)). No history."""
    tau, slope = _ogden(log_stretch, p[0], p[1])
    return tau, slope, committed


@wp.func
def tension_only_ogden_truss_update(log_stretch: Any, p: Any, committed: Any):
    """The Ogden truss with nothing below a stretch of 1. At a stretch of 1
    the member is active, as the tension-only linear truss is."""
    zero = log_stretch.dtype(0.0)
    active = log_stretch >= zero
    tau, slope = _ogden(wp.max(log_stretch, zero), p[0], p[1])
    return tau, wp.where(active, slope, zero), committed


@wp.func
def smooth_tension_only_ogden_truss_update(log_stretch: Any, p: Any, committed: Any):
    """The tension-only Ogden truss with a rounded corner: the law at the
    ramp s(x) of the module docstring, with w = p[2]. The slope is the exact
    derivative, f'(s) s'(x). Written without a data-dependent branch."""
    zero = log_stretch.dtype(0.0)
    w = p[2]
    w_safe = wp.where(w > zero, w, log_stretch.dtype(1.0))
    t = wp.clamp(log_stretch + w, zero, log_stretch.dtype(2.0) * w)
    beyond = log_stretch >= w
    s = wp.where(beyond, log_stretch, t * t / (log_stretch.dtype(4.0) * w_safe))
    ds = wp.where(beyond, log_stretch.dtype(1.0), t / (log_stretch.dtype(2.0) * w_safe))
    tau, slope = _ogden(s, p[0], p[1])
    return tau, slope * ds, committed


OGDEN_TRUSS = UniaxialModel(
    name="ogden_truss",
    param_names=("c1", "m1"),
    state_names=("unused",),
    update=ogden_truss_update,
    initial_state=(0.0,),
    source=SOURCE,
    febio_type="Ogden truss",
)

TENSION_ONLY_OGDEN_TRUSS = UniaxialModel(
    name="tension_only_ogden_truss",
    param_names=("c1", "m1"),
    state_names=("unused",),
    update=tension_only_ogden_truss_update,
    initial_state=(0.0,),
    source=SOURCE,
    febio_type="tension-only Ogden truss",
)

SMOOTH_TENSION_ONLY_OGDEN_TRUSS = UniaxialModel(
    name="smooth_tension_only_ogden_truss",
    param_names=("c1", "m1", "smoothing_strain"),
    state_names=("unused",),
    update=smooth_tension_only_ogden_truss_update,
    initial_state=(0.0,),
    source=SOURCE,
    febio_type="smooth tension-only Ogden truss",
)


def ogden_stress(log_stretch, c1: float, m1: float):
    """The law on the host (NumPy), for closed-form checks and for notes."""
    x = np.asarray(log_stretch, dtype=np.float64)
    return c1 / m1 * (np.exp(m1 * x) - np.exp(-0.5 * m1 * x))
