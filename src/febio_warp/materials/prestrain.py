"""Prestrain: a material evaluated at the deformation composed with a prestrain gradient.

FEBio material types : "prestrain elastic"            (FEPrestrainElastic, coupled)
                       "uncoupled prestrain elastic"  (FEPreStrainUncoupledElastic)
                       with the prestrain generator "prestrain gradient"
                       (FEConstPrestrainGradient)
FEBio source         : https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FEPreStrainElastic.cpp
                       https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FEPreStrainUncoupledElastic.cpp
                       https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FEConstPrestrain.cpp
Used for             : tissue that is under strain in the configuration the
                       mesh was made in: a vessel held at an axial
                       prestretch (Kizilski et al., Ann Biomed Eng 2025,
                       doi 10.1007/s10439-025-03870-4, plan patches on a
                       vessel at a fixed axial prestretch of about 1.3).

What FEBio does
    The material holds a child material (`elastic`) and a prestrain
    gradient Fp. For the stress and the tangent it replaces the deformation
    gradient F by F Fp, calls the child, and returns what the child returns:

        sigma(F) = sigma_child(F Fp),   c(F) = c_child(F Fp)

    Both are spatial quantities of the same current configuration, so
    nothing is pushed forward. The generator "prestrain gradient" gives

        Fp = (1 - ramp) I + ramp F0

    with F0 a 3 x 3 matrix, constant or one per element (a map), and `ramp`
    a number that an input may put on a load curve to apply the prestrain
    gradually.

    The uncoupled form does the same for the child's deviatoric stress and
    tangent. The volumetric part stays that of the wrapper: its own bulk
    modulus k and pressure model, evaluated at the J of F, not of F Fp
    (FEUncoupledMaterial calls DevStress and adds U'(J) itself). The bulk
    modulus of the child is not used.

Here
    `prestrain_elastic(child)` returns a MaterialModel built from the
    child's functions, as compose.solid_mixture does for a mixture, so the
    material tree is still one kernel.

        parameters   ramp, [k for the uncoupled form], then the child's,
                     prefixed "elastic."
        geometry     "prestrain": F0 row by row (9), the identity where an
                     input gives none; then the child's fields, prefixed
                     "elastic."

    F0 is geometry and not a parameter because it is reference-configuration
    data that may differ by element, like material axes. It carries a
    gradient the same way.

Not in FEBio
    The strain energy. FEBio defines none for these two materials
    (StrainEnergyDensity is not overridden, so it reports zero). Here it is
    the child's energy at F Fp divided by det Fp, the energy per volume of
    the mesh's reference configuration, of which the stress above is the
    derivative. The conformance checks need it; it changes no stress.

The generator "in-situ stretch"
    FEInSituStretchGradient gives Fp = lam A + li (I - A), with A = a (x) a
    for the fiber a of the child and li = 1 / sqrt(lam) when `isochoric`
    (FEBio's default) or 1. It is the gradient above with ramp = 1 and
    that F0, so the binding builds F0 from the stretch (a number, or one
    per element from a map) and the fiber, and this file needs nothing
    more. A gradient with respect to the stretch goes through F0.

F0 from a flat template
    materials/template_prestrain.py writes F0 per tri3 element from the
    element's triangle in a flat template and on the 3D mesh, as the map
    above (a patch sewn onto a planned surface).

The "prestrain" and "in-situ stretch" constraints
    (FEGPAConstraint, FEInSituStretchConstraint) replace a correction Fc to
    Fp = Fc F0 at every integration point after a converged step
    (constraints/prestrain.py). They write the corrected Fp into the field
    "prestrain", by point, so the functions here are unchanged.
"""

from dataclasses import replace
from typing import Any

import warp as wp

from .model import GeometryField, MaterialModel, ParamRange, from_spatial

COUPLED_TYPE = "prestrain elastic"
UNCOUPLED_TYPE = "uncoupled prestrain elastic"
TYPES = (COUPLED_TYPE, UNCOUPLED_TYPE)
#: The prestrain generator that is read (FEConstPrestrainGradient).
GRADIENT_TYPE = "prestrain gradient"
#: The generator that is turned into a prestrain gradient when the material
#: is bound (FEInSituStretchGradient; materials/febio.py).
IN_SITU_TYPE = "in-situ stretch"
#: The geometry field that holds F0, and the label of the child.
FIELD = "prestrain"
CHILD = "elastic"

_MODELS = {}


def prestrain_elastic(child: MaterialModel) -> MaterialModel:
    """The prestrain material around `child`: coupled for a coupled child,
    uncoupled for an uncoupled one. One model per child, so that two parts
    with the same material tree share their kernels."""
    if child in _MODELS:
        return _MODELS[child]
    uncoupled = child.formulation == "uncoupled"
    first = 2 if uncoupled else 1  # ramp, and k for the uncoupled form
    last = first + len(child.param_names)
    child_geometry = sum(f.size for f in child.geometry)
    g_last = 9 + child_geometry
    child_energy, child_cauchy, child_action = child.energy, child.cauchy, child.spatial_tangent_action

    @wp.func
    def child_params(p: Any):
        return p[first:last]

    # A child with no geometry ignores g, so it is handed the whole vector
    # (a zero-length slice is not a valid Warp type), as in compose.py.
    if child_geometry > 0:

        @wp.func
        def child_geom(g: Any):
            return g[9:g_last]

    else:

        @wp.func
        def child_geom(g: Any):
            return g

    @wp.func
    def gradient(g: Any, p: Any):
        """Fp = (1 - ramp) I + ramp F0 (FEConstPrestrainGradient::Prestrain)."""
        ramp = p[0]
        F0 = wp.matrix_from_rows(
            wp.vector(g[0], g[1], g[2]),
            wp.vector(g[3], g[4], g[5]),
            wp.vector(g[6], g[7], g[8]),
        )
        I = wp.identity(n=3, dtype=F0.dtype)
        return I + ramp * (F0 - I)

    @wp.func
    def energy(F: Any, g: Any, p: Any):
        Fp = gradient(g, p)
        return child_energy(F * Fp, child_geom(g), child_params(p)) / wp.determinant(Fp)

    @wp.func
    def cauchy(F: Any, g: Any, p: Any):
        return child_cauchy(F * gradient(g, p), child_geom(g), child_params(p))

    @wp.func
    def spatial_tangent_action(F: Any, d: Any, g: Any, p: Any):
        return child_action(F * gradient(g, p), d, child_geom(g), child_params(p))

    combined = None
    if child.stress_and_tangent is not None:
        child_combined = child.stress_and_tangent

        @wp.func
        def stress_and_tangent(F: Any, g: Any, p: Any):
            return child_combined(F * gradient(g, p), child_geom(g), child_params(p))

        combined = stress_and_tangent

    def prefixed(name):
        return f"{CHILD}.{name}"

    def strip(values):
        return {k[len(CHILD) + 1 :]: v for k, v in values.items() if k.startswith(CHILD + ".")}

    def checks(check):
        return lambda values: check(strip(values))

    own = ("ramp", "k") if uncoupled else ("ramp",)
    model = from_spatial(
        f"{'uncoupled_' if uncoupled else ''}prestrain({child.name})",
        UNCOUPLED_TYPE if uncoupled else COUPLED_TYPE,
        own + tuple(prefixed(n) for n in child.param_names),
        energy,
        cauchy,
        spatial_tangent_action,
        geometry=(GeometryField(FIELD, 9),) + tuple(GeometryField(prefixed(f.name), f.size) for f in child.geometry),
        # FEUncoupledMaterial.cpp: k uses FE_RANGE_GREATER_OR_EQUAL(0). ramp is unchecked.
        param_ranges=((ParamRange("k", low=0.0),) if uncoupled else ())
        + tuple(replace(r, name=prefixed(r.name)) for r in child.param_ranges),
        # FEConstPrestrainGradient's constructor sets ramp = 1.
        param_defaults=(("ramp", 1.0),) + tuple((prefixed(n), v) for n, v in child.param_defaults),
        param_checks=tuple(checks(c) for c in child.param_checks),
        stress_and_tangent=combined,
        formulation=child.formulation,
        # FEUncoupledMaterial's constructor sets m_npmodel = 0. The pressure
        # model is the wrapper's own, whatever the child's class sets.
        options=(("pressure_model", "default"),) if uncoupled else (),
        authored="composed",
        source="https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FEPreStrainElastic.cpp",
    )
    _MODELS[child] = model
    return model
