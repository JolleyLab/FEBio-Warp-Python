"""Nitinol at two levels of fidelity (draft v0.3).

Level 1: effective modulus
--------------------------
The model used in the published transcatheter pulmonary valve simulations
(Zelonis et al., arXiv 2507.06337; sensitivity study arXiv 2601.05410). The
frame is an elastic solid, and a step load curve on Young's modulus stands in
for the change of effective stiffness between compression and release. It has
no hysteresis and no stress plateau. It is fast, differentiable in E, and
matches what the published FEBio input files do.

It needs no constitutive code of its own: it is an existing elastic model plus
a parameter schedule. `effective_modulus_nitinol` builds that pairing.

The paper's text describes the device law as FEBio "isotropic elastic" (its
Eq. 4) while its Table 1 lists neo-Hookean. The six open input files in the
FEBio model repository (files 3598 to 3603) settle it: the frame is
"isotropic elastic" with E = 4.0e7, v = 0.33, density = 6.45e-6 and a load
curve on E, and the two crimping tubes are "neo-Hookean" shells with the same
constants and no load curve. The load curve is the same in all six files:

    <interpolate>STEP</interpolate> <extend>CONSTANT</extend>
    <points> <pt>0.998063,1</pt> <pt>1,0.75</pt> </points>

so E is 4.0e7 through t = 0.998063 and 3.0e7 after it (see schedule.LoadCurve
for FEBio's step rule). `published_tpvr_frame` returns exactly that.

Level 2: superelastic, uniaxial, for beam cross-sections (SHELL)
----------------------------------------------------------------
This level fixes the interface a superelastic law plugs into (a uniaxial
model with committed and trial history, a consistent tangent, and gradients
through the history) and carries the simplest published law, so that the
interface can be exercised and tested. Do not use it for device results.

A stress-induced austenite to martensite transformation with a single internal
variable, the martensite fraction xi, written for the fibers of a beam
cross-section. Wire-frame devices deform mostly in bending, and a beam with a
fiber-integrated section needs only this uniaxial law.

Constitutive equations (isothermal, one elastic modulus):

    sigma = E (eps - eps_L xi sgn(eps)),      0 <= xi <= 1

    forward (austenite to martensite), while |sigma| rises between s_AM_s and s_AM_f:
        d(xi) = (1 - xi) d|sigma| / (s_AM_f - |sigma|)
    reverse (martensite to austenite), while |sigma| falls between s_MA_s and s_MA_f:
        d(xi) = xi d|sigma| / (|sigma| - s_MA_f)

with s_MA_f < s_MA_s < s_AM_s < s_AM_f.

Source, and what was checked against it (December 2, 2026)
    Auricchio and Taylor, "Shape-memory alloys: modelling and numerical
    simulations of the finite-strain superelastic behavior", Comput. Methods
    Appl. Mech. Engrg. 143 (1997) 175-194 (reference 56 of Zelonis et al.),
    read in full. The two rules above are its linear flow rules, equations
    (10) and (19), for uniaxial stress at one temperature: there the
    loading function is F = |sigma| (sqrt(2/3) + alpha) ((3), (12)), and
    the factor drops out of the ratio. The conditions under which each rule
    runs are its (11) and (20). The stress is its (38) in uniaxial stress,
    tau = E (e - eps_L xi), with e the logarithmic strain, tau the Kirchhoff
    stress and eps_L its uniaxial transformation strain (the paper's
    epsilon_L with a tilde, (46)): the truss domain gives this law the
    logarithmic stretch and takes the Kirchhoff stress, as the paper does.
    The paper integrates with backward Euler, (52) and (53); for the linear
    rules that is exact, and the closed form below satisfies both equations
    to round-off for a step of any size (tests/test_superelastic_against_paper.py,
    with the paper's constants).

    Differences from the paper, each a restriction and not a change:
    - alpha = 0. The paper's alpha (0.15 in its examples) makes the start
      and finish stresses and the transformation strain differ between
      tension and compression. Here they are the same.
    - The linear rule only; the paper also has an exponential one.
    - Uniaxial only: no three-dimensional form and no reorientation of
      martensite (its S -> S process).
    - A step that enters a plateau from below its start stress counts the
      transformation from the start stress (s_0 below), which integrates
      the rate equation exactly. The paper's discrete equation counts from
      the stress of the last step, F_n in (52), so for such a step its
      result depends on the step size and this one does not.
    - Which transformation is active is decided as in the algorithm of the
      paper's reference [3] (Auricchio, Taylor and Lubliner, CMAME 146
      (1997) 281-312, section 5.3, steps 3 to 5, read in full): the trial
      stress past the start stress, moving away from the stress of the
      last step, and the fraction not yet at its end; the complete
      transformation is taken where the solution would pass it.
    - The sign: sgn(eps) here, the direction of the stress in the paper.
      They agree whenever xi > 0, since the reverse transformation is
      complete at s_MA_f > 0, before the stress can change sign.

    So the equations of the law are those of the paper for this case. It is
    still not for device results: no constants of a device alloy, no
    comparison with a measured curve, one modulus, and no asymmetry. The
    second law of this file, `NITINOL_SUPERELASTIC_TWO_MODULI`, has two
    moduli and the asymmetry.

Both rules integrate exactly over a step. xi is linear in |sigma| along each
branch, so with sigma linear in xi the update is one linear equation, with no
local Newton iteration and no dependence on the step size:

    forward:  xi = [1 - A (s_AM_f - E e)] / (1 + A E eps_L),  A = (1 - xi_n) / (s_AM_f - s_0)
    reverse:  xi = B (E e - s_MA_f) / (1 + B E eps_L),        B = xi_n / (s_0 - s_MA_f)

where e = |eps| and s_0 is the stress at which the branch becomes active in this
step: max(|sigma_n|, s_AM_s) on the forward branch, min(|sigma_n|, s_MA_s) on
the reverse branch.

Simplifications to remove later, in this order: equal moduli for austenite and
martensite; symmetric tension and compression (the paper's alpha); isothermal.
There is no FEBio counterpart to verify against. FEBio has no shape-memory
material, and adding one there is deferred.
"""

from typing import Any

import warp as wp

from ..model import Material
from ..schedule import LoadCurve
from ..uniaxial import UniaxialModel
from . import isotropic_elastic, neo_hookean


def effective_modulus_nitinol(E, v, density, release_time, release_factor, law="isotropic elastic"):
    """Level 1 nitinol: an elastic law with a step load curve on E.

    E, v, density: as in the FEBio input.
    release_time: E keeps its value through this time.
    release_factor: multiplier applied to E after release_time.
    law: "isotropic elastic" (what the open TPVR inputs use for the frame) or
        "neo-Hookean".
    """
    model = {
        "neo-Hookean": neo_hookean.NEO_HOOKEAN,
        "isotropic elastic": isotropic_elastic.ISOTROPIC_ELASTIC,
    }[law]
    # A FEBio STEP curve takes the later point's value between two points, so
    # the second point only has to lie after release_time.
    curve = LoadCurve(
        times=(release_time, release_time + 1.0),
        values=(1.0, release_factor),
        interpolate="step",
    )
    return Material(model=model, params={"E": E, "v": v}, density=density, schedules={"E": curve})


def effective_modulus_nitinol_beam(system, part: str, release_time: float, release_factor: float):
    """Level 1 nitinol on a beam: E and G of the part's section step to
    `release_factor` times their value after `release_time` (v held, as
    `effective_modulus_nitinol` holds it for a solid).

    Acts on a built system (analysis/steps.py, `build_system`), on either
    beam (`linear-beam` or `invariant-beam`); E and G may carry load curves
    of the input as well, and the factor multiplies them. On the
    `invariant-beam` the factor is a parameter with a gradient,
    "<part>.release_factor" of `system.parameters()`. FEBio's form of the
    same run is a STEP load curve with the points (release_time, 1) and
    (a later time, release_factor) on E and on G (elements/beam_domain.py,
    `SectionCurves`). Returns the beam term.
    """
    term = next((t for t in system.terms if t.name == part and hasattr(t, "set_release")), None)
    if term is None:
        raise ValueError(f"{part!r} is not a beam part of the system")
    if getattr(term, "law", None) is not None:
        raise ValueError(f"{part!r} has a section of fibers with a law, which does not read E: no release")
    term.set_release(release_time, release_factor)
    return term


def round_wire(system, part: str, radius: float):
    """The section of a beam part as a round wire of `radius`: A, A1, A2 =
    pi r^2 (shear areas equal to A, as the baseline TPVR frame has them) and
    I1, I2 = pi r^4 / 4. On the `invariant-beam` the radius is a parameter
    with a gradient through all five, "<part>.wire_radius" of
    `system.parameters()`. FEBio's form is the five numbers in the input.

    Static analyses without a body force on the part only: the mass reads A,
    I1 and I2, and its dependence on the radius carries no gradient. Returns the beam term.
    """
    from ...analysis.dynamics import is_dynamic

    term = next((t for t in system.terms if t.name == part and hasattr(t, "set_wire_radius")), None)
    if term is None:
        raise ValueError(f"{part!r} is not a beam part of the system")
    if getattr(term, "law", None) is not None:
        raise ValueError(f"{part!r} has a section of fibers with a law, whose radius is its own: no round wire")
    if is_dynamic(system.model):
        raise ValueError("a round wire by its radius is for a static analysis: the mass reads A, I1 and I2")
    from ...analysis.steps import body_force_on

    if body_force_on(system.model, part):
        raise ValueError("a round wire by its radius: a body force on the part reads the mass at the input's A")
    term.set_wire_radius(radius)
    return term


def published_tpvr_frame():
    """The device frame material of the six open TPVR inputs (kPa, mm, kg/mm^3)."""
    return Material(
        model=isotropic_elastic.ISOTROPIC_ELASTIC,
        params={"E": 4.0e7, "v": 0.33},
        density=6.45e-6,
        schedules={"E": LoadCurve(times=(0.998063, 1.0), values=(1.0, 0.75), interpolate="step")},
    )


@wp.func
def superelastic_update(strain: Any, p: Any, committed: Any):
    """One step of the uniaxial superelastic law. See the module docstring.

    Two points matter for differentiation and are checked by a test of the
    gradient through a strain history against finite differences
    (tests/test_material_architecture.py):

    - The new state is built with a constructor. An earlier version copied the
      committed state and wrote its components (trial = committed;
      trial[0] = xi). That gave wrong reverse-mode gradients through the
      history in Warp 1.19, while forward values were correct.
    - Candidate values for each branch are computed and chosen with wp.where.
      Denominators of branches that are not taken are replaced by 1 so they
      cannot produce infinities in the adjoint.
    """
    E = p[0]
    eps_L = p[1]  # maximum transformation strain
    s_AM_s = p[2]  # forward transformation start stress
    s_AM_f = p[3]  # forward transformation finish stress
    s_MA_s = p[4]  # reverse transformation start stress
    s_MA_f = p[5]  # reverse transformation finish stress
    xi_n = committed[0]  # martensite fraction at the last converged step
    s_n = committed[1]  # |stress| at the last converged step

    zero = strain.dtype(0.0)
    one = strain.dtype(1.0)
    sign = wp.where(strain < zero, -one, one)
    e = wp.abs(strain)

    # Elastic trial with the martensite fraction frozen.
    s_trial = E * (e - eps_L * xi_n)

    # Forward transformation (austenite to martensite). s_0 is where the branch
    # becomes active in this step: the previous stress if already on the
    # plateau, otherwise s_AM_s.
    forward = (s_trial > s_n) and (s_trial > s_AM_s) and (xi_n < one)
    gap_f = s_AM_f - wp.max(s_n, s_AM_s)
    A = (one - xi_n) / wp.where(gap_f > zero, gap_f, one)
    den_f = one + A * E * eps_L
    xi_f = wp.where(gap_f > zero, (one - A * (s_AM_f - E * e)) / den_f, one)
    # Inside the plateau the fraction moves and the tangent is reduced. Once
    # the fraction reaches 1 the material is fully martensitic and elastic.
    moving_f = (xi_f < one) and (xi_f > xi_n)
    xi_forward = wp.where(xi_f >= one, one, wp.where(xi_f > xi_n, xi_f, xi_n))
    tangent_forward = wp.where(moving_f, E / den_f, E)

    # Reverse transformation (martensite to austenite).
    reverse = (s_trial < s_n) and (s_trial < s_MA_s) and (xi_n > zero)
    gap_r = wp.min(s_n, s_MA_s) - s_MA_f
    B = xi_n / wp.where(gap_r > zero, gap_r, one)
    den_r = one + B * E * eps_L
    xi_r = wp.where(gap_r > zero, B * (E * e - s_MA_f) / den_r, zero)
    moving_r = (xi_r > zero) and (xi_r < xi_n)
    xi_reverse = wp.where(xi_r <= zero, zero, wp.where(xi_r < xi_n, xi_r, xi_n))
    tangent_reverse = wp.where(moving_r, E / den_r, E)

    xi = wp.where(forward, xi_forward, wp.where(reverse, xi_reverse, xi_n))
    tangent = wp.where(forward, tangent_forward, wp.where(reverse, tangent_reverse, E))
    s = E * (e - eps_L * xi)
    # A new state vector is constructed; the committed one is never modified.
    return sign * s, tangent, wp.vector(xi, s)


NITINOL_SUPERELASTIC_UNIAXIAL = UniaxialModel(
    name="nitinol_superelastic_uniaxial",
    param_names=("E", "eps_L", "s_AM_s", "s_AM_f", "s_MA_s", "s_MA_f"),
    state_names=("martensite_fraction", "abs_stress"),
    update=superelastic_update,
    initial_state=(0.0, 0.0),
    source="Auricchio and Taylor, CMAME 143 (1997) 175-194: linear flow rule, uniaxial, alpha = 0",
)


# Tension and compression: sqrt(2/3), the norm of the deviator of a unit
# uniaxial stress divided by the stress.
_ROOT_2_3 = 0.816496580927726


def asymmetry_from_alpha(alpha: float) -> tuple:
    """(r_stress, r_strain) of the two-moduli law for the alpha of
    Auricchio, Taylor and Lubliner: the loading function is
    |sigma| (sqrt(2/3) + alpha) in tension and |sigma| (sqrt(2/3) - alpha)
    in compression."""
    r = (_ROOT_2_3 + alpha) / (_ROOT_2_3 - alpha)
    return r, 1.0 / r


@wp.func
def superelastic_two_moduli_update(strain: Any, p: Any, committed: Any):
    """One step of the uniaxial superelastic law with different moduli of
    austenite and martensite and different behavior in tension and
    compression.

    Sources (both read in full, December 2, 2026)
        AS97  Auricchio and Sacco, Int. J. Non-Linear Mech. 32 (1997)
              1101-1114: the one-dimensional model with two moduli.
        ATL97 Auricchio, Taylor and Lubliner, Comput. Methods Appl. Mech.
              Engrg. 146 (1997) 281-312: the loading function with alpha.

    Equations
        kinetic rules          AS97 (1) to (4), linear in |sigma|, as the
                               law above
        strain                 eps = sigma / E(xi) + eps_L xi sgn(eps)
                               AS97 (5), (6), (28)
        modulus                1 / E = (1 - xi) / E_A + xi / E_S
                               AS97 (21): the Reuss scheme, which the paper
                               settles on
        time-discrete form     AS97 (24), (25), backward Euler, which is
                               exact for these rules: along a branch xi is
                               linear in |sigma|, whatever the modulus
        which branch           AS97 tables 1 to 3 and ATL97 section 5.3:
                               loading or unloading, the trial stress with
                               the fraction held against the start stress,
                               and the trial stress of the complete
                               transformation against the finish stress
        tension, compression   two ratios: in compression every
                               transformation stress is multiplied by
                               r_stress and the transformation strain by
                               r_strain. Auricchio and Sacco's beam paper
                               (J. Intell. Mater. Syst. Struct. 8 (1997)
                               489-501) gives a wire separate constants in
                               compression and needs them to match a
                               bending test (stresses doubled, a strain of
                               7 % against 10 %). The loading function of
                               ATL97, F = ||t|| + 3 alpha p, is the case
                               r_stress = (sqrt(2/3) + alpha) /
                               (sqrt(2/3) - alpha), r_strain = 1 / r_stress
                               (`asymmetry_from_alpha`); alpha back from
                               the start stresses is ATL97 (82)

    With xi = a + k s along the active branch (s = |sigma|), the strain
    relation is one quadratic in s,

        k c s^2 + b s + (eps_L a - e) = 0,   c = 1 / E_S - 1 / E_A,
        b = 1 / E_A + a c + eps_L k,

    and the root taken is the one that stays finite as c goes to zero (the
    admissible root of AS97 (33)), written so that no difference of nearly
    equal numbers is formed. The tangent is 1 / (2 k c s + b), the
    derivative of that relation.

    Differences from the papers
        - A step that enters a plateau counts the transformation from the
          start stress, which integrates the rate equations exactly. The
          papers' discrete equations count from the stress of the last
          step, which for such a step depends on its size.
        - Two moduli (AS97) with different tension and compression are in
          neither of the two papers: AS97 has no asymmetry, and the model
          of ATL97 has one modulus. The beam paper has both.
        - AS97 allows a start stress equal to the finish stress (a flat
          plateau). Here the finish stress must be the larger.

    The same two points about differentiation as for the law above: the
    state is built with a constructor, and branches not taken have their
    denominators replaced by 1.
    """
    E_A = p[0]
    E_S = p[1]
    zero = strain.dtype(0.0)
    one = strain.dtype(1.0)
    two = strain.dtype(2.0)
    four = strain.dtype(4.0)
    # Compression: stresses times r_stress, transformation strain times r_strain.
    r = wp.where(strain < zero, p[7], one)
    eps_L = p[2] * wp.where(strain < zero, p[8], one)
    s_AM_s = p[3] * r
    s_AM_f = p[4] * r
    s_MA_s = p[5] * r
    s_MA_f = p[6] * r
    xi_n = committed[0]
    s_n = committed[1]

    sign = wp.where(strain < zero, -one, one)
    e = wp.abs(strain)
    c = one / E_S - one / E_A

    # Elastic trial with the fraction held (AS97, first trial state).
    E_n = one / ((one - xi_n) / E_A + xi_n / E_S)
    s_trial = E_n * (e - eps_L * xi_n)

    # Forward. Complete if the stress with xi = 1 is past the finish
    # stress (AS97, second trial state).
    forward = (s_trial > s_n) and (s_trial > s_AM_s) and (xi_n < one)
    gap_f = s_AM_f - wp.max(s_n, s_AM_s)
    k_f = (one - xi_n) / wp.where(gap_f > zero, gap_f, one)
    a_f = one - k_f * s_AM_f
    full_f = (E_S * (e - eps_L) >= s_AM_f) or (gap_f <= zero)

    # Reverse. Complete if the stress with xi = 0 is under the finish stress.
    reverse = (s_trial < s_n) and (s_trial < s_MA_s) and (xi_n > zero)
    gap_r = wp.min(s_n, s_MA_s) - s_MA_f
    k_r = xi_n / wp.where(gap_r > zero, gap_r, one)
    a_r = -k_r * s_MA_f
    full_r = (E_A * e <= s_MA_f) or (gap_r <= zero)

    # The quadratic of the active branch.
    k = wp.where(forward, k_f, k_r)
    a = wp.where(forward, a_f, a_r)
    b = one / E_A + a * c + eps_L * k
    rhs = e - eps_L * a
    disc = wp.max(b * b + four * k * c * rhs, zero)
    den = b + wp.sqrt(disc)
    s_branch = two * rhs / wp.where(den > zero, den, one)
    xi_branch = a + k * s_branch
    slope = two * k * c * s_branch + b
    tangent_branch = one / wp.where(slope > zero, slope, one)

    moving_f = forward and (not full_f) and (xi_branch > xi_n) and (xi_branch < one)
    moving_r = reverse and (not full_r) and (xi_branch < xi_n) and (xi_branch > zero)
    done_f = forward and (full_f or xi_branch >= one)
    done_r = reverse and (full_r or xi_branch <= zero)

    xi = wp.where(moving_f or moving_r, xi_branch, wp.where(done_f, one, wp.where(done_r, zero, xi_n)))
    E_now = one / ((one - xi) / E_A + xi / E_S)
    s = E_now * (e - eps_L * xi)
    tangent = wp.where(moving_f or moving_r, tangent_branch, E_now)
    return sign * s, tangent, wp.vector(xi, s)


NITINOL_SUPERELASTIC_TWO_MODULI = UniaxialModel(
    name="nitinol_superelastic_two_moduli",
    param_names=("E_A", "E_S", "eps_L", "s_AM_s", "s_AM_f", "s_MA_s", "s_MA_f", "r_stress", "r_strain"),
    state_names=("martensite_fraction", "abs_stress"),
    update=superelastic_two_moduli_update,
    initial_state=(0.0, 0.0),
    source=(
        "Auricchio and Sacco, Int J Non-Linear Mech 32 (1997) 1101-1114 (two moduli, Reuss); "
        "Auricchio, Taylor and Lubliner, CMAME 146 (1997) 281-312 (alpha); "
        "Auricchio and Sacco, J Intell Mater Syst Struct 8 (1997) 489-501 (tension and compression apart)"
    ),
)
