"""An Ogden law for trusses, with FEBio's six terms. FEBio-Warp only.

FEBio material type : none. The type strings here are "Ogden truss",
                      "tension-only Ogden truss" and "smooth tension-only
                      Ogden truss"; FEBio reads none of them.
Nearest in FEBio    : the solid material "Ogden" (FEBioMech/FEOgdenMaterial.cpp)
                      https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FEOgdenMaterial.cpp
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
    FEBio's Ogden strain energy, with principal stretches l_i and up to six
    terms (the solids "Ogden" and "Ogden unconstrained" of ogden.py are the
    same energy in three dimensions):

        W = sum_j c_j / m_j^2 (l_1^m_j + l_2^m_j + l_3^m_j - 3)

    For an incompressible bar in uniaxial stress, l_1 = lambda and
    l_2 = l_3 = lambda^(-1/2), and with x = ln(lambda):

        tau       = sum_j c_j / m_j (exp(m_j x) - exp(-m_j x / 2))
        d(tau)/dx = sum_j c_j (exp(m_j x) + exp(-m_j x / 2) / 2)

    The volume ratio is 1, so the Kirchhoff stress tau is also the Cauchy
    stress the truss reports. At x = 0 the stress is zero and the slope is
    3/2 of the sum of the c_j, the small-strain Young's modulus.

Parameters: c1 ... c6 and m1 ... m6, FEBio's names and FEBio's defaults
(c_j = 0, m_j = 1), so an input gives only the terms it uses and the one-term
inputs written before the other terms existed read as they did. No m_j may
be zero, as in FEBio, and the sum of the c_j must be positive: a chord with
no stiffness at zero strain is refused. FEBio's k (bulk modulus) has no
counterpart: the bar is incompressible.

What is and is not verified against FEBio
    One term: the hex8 of FEBio's "Ogden" in uniaxial stress,
    `ch_ogden_uniaxial`. Three terms: the same cube with three terms,
    `ch_ogden3_uniaxial` (tests/test_ogden_truss.py). The tension-only and
    smooth forms have no FEBio counterpart and are checked against the
    closed form only.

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
from .ogden import C_NAMES, M_NAMES, TERMS

SOURCE = "FEBio-Warp; the uniaxial stress of FEBioMech/FEOgdenMaterial.cpp, incompressible"

#: The parameter vector: c1 ... c6, m1 ... m6, as in the solids of ogden.py.
PARAM_NAMES = (*C_NAMES, *M_NAMES)
#: Index of the smoothing strain in the vector of the smooth form.
_W = 2 * TERMS


def ogden_truss_values(c, m, smoothing_strain=None) -> list:
    """The parameter row of an Ogden truss from its terms: `c` and `m` are
    one value each or up to six, and the terms not given take FEBio's
    defaults (c_j = 0, m_j = 1)."""
    c = list(np.atleast_1d(np.asarray(c, dtype=np.float64)))
    m = list(np.atleast_1d(np.asarray(m, dtype=np.float64)))
    if len(c) != len(m) or not 1 <= len(c) <= TERMS:
        raise ValueError(f"an Ogden truss takes 1 to {TERMS} terms, each with a c and an m")
    row = c + [0.0] * (TERMS - len(c)) + m + [1.0] * (TERMS - len(m))
    return row if smoothing_strain is None else [*row, float(smoothing_strain)]


@wp.func
def _ogden(x: Any, p: Any):
    """Stress and slope of the Ogden bar at logarithmic stretch x."""
    half = x.dtype(0.5)
    tau = x.dtype(0.0)
    slope = x.dtype(0.0)
    for j in range(TERMS):
        c = p[j]
        m = p[TERMS + j]
        a = wp.exp(m * x)
        b = wp.exp(-half * m * x)
        tau = tau + c / m * (a - b)
        slope = slope + c * (a + half * b)
    return tau, slope


@wp.func
def ogden_truss_update(log_stretch: Any, p: Any, committed: Any):
    """tau = sum_j c_j / m_j (lambda^m_j - lambda^(-m_j / 2)). No history."""
    tau, slope = _ogden(log_stretch, p)
    return tau, slope, committed


@wp.func
def tension_only_ogden_truss_update(log_stretch: Any, p: Any, committed: Any):
    """The Ogden truss with nothing below a stretch of 1. At a stretch of 1
    the member is active, as the tension-only linear truss is."""
    zero = log_stretch.dtype(0.0)
    active = log_stretch >= zero
    tau, slope = _ogden(wp.max(log_stretch, zero), p)
    return tau, wp.where(active, slope, zero), committed


@wp.func
def smooth_tension_only_ogden_truss_update(log_stretch: Any, p: Any, committed: Any):
    """The tension-only Ogden truss with a rounded corner: the law at the
    ramp s(x) of the module docstring, with w the last parameter. The slope is the exact
    derivative, f'(s) s'(x). Written without a data-dependent branch."""
    zero = log_stretch.dtype(0.0)
    w = p[_W]
    w_safe = wp.where(w > zero, w, log_stretch.dtype(1.0))
    t = wp.clamp(log_stretch + w, zero, log_stretch.dtype(2.0) * w)
    beyond = log_stretch >= w
    s = wp.where(beyond, log_stretch, t * t / (log_stretch.dtype(4.0) * w_safe))
    ds = wp.where(beyond, log_stretch.dtype(1.0), t / (log_stretch.dtype(2.0) * w_safe))
    tau, slope = _ogden(s, p)
    return tau, slope * ds, committed


OGDEN_TRUSS = UniaxialModel(
    name="ogden_truss",
    param_names=PARAM_NAMES,
    state_names=("unused",),
    update=ogden_truss_update,
    initial_state=(0.0,),
    source=SOURCE,
    febio_type="Ogden truss",
)

TENSION_ONLY_OGDEN_TRUSS = UniaxialModel(
    name="tension_only_ogden_truss",
    param_names=PARAM_NAMES,
    state_names=("unused",),
    update=tension_only_ogden_truss_update,
    initial_state=(0.0,),
    source=SOURCE,
    febio_type="tension-only Ogden truss",
)

SMOOTH_TENSION_ONLY_OGDEN_TRUSS = UniaxialModel(
    name="smooth_tension_only_ogden_truss",
    param_names=(*PARAM_NAMES, "smoothing_strain"),
    state_names=("unused",),
    update=smooth_tension_only_ogden_truss_update,
    initial_state=(0.0,),
    source=SOURCE,
    febio_type="smooth tension-only Ogden truss",
)


def ogden_stress(log_stretch, c, m):
    """The law on the host (NumPy), for closed-form checks and for notes.
    `c` and `m` are one value each, or one per term."""
    x = np.asarray(log_stretch, dtype=np.float64)
    tau = np.zeros_like(x)
    for cj, mj in zip(np.atleast_1d(c), np.atleast_1d(m), strict=True):
        tau = tau + cj / mj * (np.exp(mj * x) - np.exp(-0.5 * mj * x))
    return tau
