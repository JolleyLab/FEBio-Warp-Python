"""From a FEBio truss or discrete material record to a uniaxial law.

DRAFT (chordae elements, November 2026). Structure for discussion, not final.

The counterpart of materials/febio.py (`bind_material`) for the materials of
two-node elements. FEBio reads these from two places:

    <Material>   type "linear truss"                      (FETrussMaterial)
                 type "tension-only linear truss"         (FEBio-Warp only)
                 type "smooth tension-only linear truss"  (FEBio-Warp only)
                 type "Ogden truss", "tension-only Ogden truss",
                 "smooth tension-only Ogden truss"        (FEBio-Warp only)
    <Discrete>   <discrete_material> of type "linear spring",
                 "tension-only linear spring", "nonlinear spring"
                                                          (FEDiscreteElasticMaterial)

Each resolver returns (law, values, issues): the uniaxial model, its parameter
values in the order of `law.param_names`, and findings for the coverage report
under FEBio's names. A material that cannot be evaluated returns law None and
an issue with status "not yet supported"; nothing is dropped silently.

Defaults are FEBio's (FETrussMaterial.cpp, FESpringMaterial.h,
FENonlinearSpring.cpp): truss v = 0.5 and density = 1; linear spring E = 1;
tension-only linear spring E = 0 and slack_length = 0; nonlinear spring
scale = 1 and measure = elongation.
"""

from __future__ import annotations

import numpy as np

from .febio import IMPLEMENTED, NOT_SUPPORTED, MaterialIssue
from .models.linear_spring import LINEAR_SPRING, SMOOTH_TENSION_ONLY_LINEAR_SPRING, TENSION_ONLY_LINEAR_SPRING
from .models.linear_truss import LINEAR_TRUSS, SMOOTH_TENSION_ONLY_LINEAR_TRUSS, TENSION_ONLY_LINEAR_TRUSS
from .models.nonlinear_spring import EXTENSIONS, MEASURES, nonlinear_spring
from .models.ogden import C_NAMES, M_NAMES
from .models.ogden_truss import OGDEN_TRUSS, SMOOTH_TENSION_ONLY_OGDEN_TRUSS, TENSION_ONLY_OGDEN_TRUSS


def _unknown_children(record, known, febio_type, issues):
    for c in record.children:
        if c.tag not in known:
            issues.append(MaterialIssue("material parameter", f"{febio_type}.{c.tag}", NOT_SUPPORTED, "not read"))
        elif "lc" in c.attrs:
            issues.append(
                MaterialIssue("material parameter", f"{febio_type}.{c.tag}", NOT_SUPPORTED, "load curve on a parameter")
            )


def _failed(issues) -> bool:
    return any(i.status == NOT_SUPPORTED for i in issues)


# Truss material type strings and their laws. "tension-only linear truss" is
# not a FEBio type: it has the parameters of "linear truss" and no stress in
# compression. "smooth tension-only linear truss" is not one either: the
# same with the corner at a stretch of 1 rounded over `smoothing_strain`
# (materials/models/linear_truss.py). The three Ogden types are not FEBio
# types: the uniaxial stress of FEBio's solid "Ogden", with its six terms,
# and its tension-only forms (materials/models/ogden_truss.py).
TRUSS_LAWS = {
    "linear truss": LINEAR_TRUSS,
    "tension-only linear truss": TENSION_ONLY_LINEAR_TRUSS,
    "smooth tension-only linear truss": SMOOTH_TENSION_ONLY_LINEAR_TRUSS,
    "Ogden truss": OGDEN_TRUSS,
    "tension-only Ogden truss": TENSION_ONLY_OGDEN_TRUSS,
    "smooth tension-only Ogden truss": SMOOTH_TENSION_ONLY_OGDEN_TRUSS,
}
OGDEN_TRUSS_TYPES = ("Ogden truss", "tension-only Ogden truss", "smooth tension-only Ogden truss")
FEBIO_WARP_ONLY = "not a FEBio material: FEBio-Warp only, FEBio will not read this input"
#: The material types of two-node elements that FEBio does not have. Each
#: has a row in docs/design/beyond_febio.md (tests/test_beyond_febio.py).
FEBIO_WARP_ONLY_TYPES = (
    "tension-only linear truss",
    "smooth tension-only linear truss",
    "smooth tension-only linear spring",
    *OGDEN_TRUSS_TYPES,
)


def resolve_truss_material(material):
    """A truss material -> (law, values, density, issues).

    The values are [E, v] for the linear laws and [c1 ... c6, m1 ... m6]
    for the Ogden ones, in both cases followed by smoothing_strain for a
    smooth law."""
    record = getattr(material, "params", material)
    febio_type = record.attrs.get("type")
    issues = []
    if febio_type not in TRUSS_LAWS:
        issues.append(MaterialIssue("material", str(febio_type), NOT_SUPPORTED, "not a truss material"))
        return None, None, None, issues
    smooth = febio_type.startswith("smooth ")
    ogden = febio_type in OGDEN_TRUSS_TYPES
    names = (*C_NAMES, *M_NAMES, "density") if ogden else ("E", "v", "density")
    _unknown_children(record, names + (("smoothing_strain",) if smooth else ()), febio_type, issues)
    w = float(record.get("smoothing_strain", 0.0)) if smooth else 0.0
    if w < 0.0:
        issues.append(
            MaterialIssue("material parameter", f"{febio_type}.smoothing_strain", NOT_SUPPORTED, "must not be negative")
        )
    if ogden:
        # FEBio's names and defaults for the Ogden terms: c_j = 0 and
        # m_j = 1 (FEOgdenMaterial), so an input gives the terms it uses.
        # FEBio refuses m_j = 0. A truss whose c_j sum to nothing or less
        # has no stiffness at zero strain (the modulus there is 3/2 of the
        # sum), so that is refused here, under the first term's name.
        c = [float(record.get(name, 0.0)) for name in C_NAMES]
        m = [float(record.get(name, 1.0)) for name in M_NAMES]
        if not sum(c) > 0.0:
            issues.append(
                MaterialIssue(
                    "material parameter", f"{febio_type}.c1", NOT_SUPPORTED, "the sum of c1 ... c6 must be positive"
                )
            )
        for name, value in zip(M_NAMES, m, strict=True):
            if value == 0.0:
                issues.append(
                    MaterialIssue("material parameter", f"{febio_type}.{name}", NOT_SUPPORTED, f"{name} must not be 0")
                )
        if _failed(issues):
            return None, None, None, issues
        issues.insert(0, MaterialIssue("material", febio_type, IMPLEMENTED, FEBIO_WARP_ONLY))
        values = [*c, *m, w] if smooth else [*c, *m]
        return TRUSS_LAWS[febio_type], values, float(record.get("density", 1.0)), issues
    E = record.get("E")
    v = float(record.get("v", 0.5))
    if E is None or not float(E) > 0.0:
        issues.append(MaterialIssue("material parameter", f"{febio_type}.E", NOT_SUPPORTED, "E must be positive"))
    if not -1.0 <= v <= 0.5:
        issues.append(MaterialIssue("material parameter", f"{febio_type}.v", NOT_SUPPORTED, "v must be in [-1, 0.5]"))
    if _failed(issues):
        return None, None, None, issues
    note = FEBIO_WARP_ONLY if febio_type in FEBIO_WARP_ONLY_TYPES else ""
    issues.insert(0, MaterialIssue("material", febio_type, IMPLEMENTED, note))
    values = [float(E), v, w] if smooth else [float(E), v]
    return TRUSS_LAWS[febio_type], values, float(record.get("density", 1.0)), issues


def resolve_discrete_material(record):
    """One <discrete_material> -> (law, parameter values, issues)."""
    febio_type = record.attrs.get("type")
    issues = []
    law, values = None, None
    if febio_type == "linear spring":
        _unknown_children(record, ("E",), febio_type, issues)
        law, values = LINEAR_SPRING, [float(record.get("E", 1.0))]
    elif febio_type == "tension-only linear spring":
        _unknown_children(record, ("E", "slack_length"), febio_type, issues)
        law = TENSION_ONLY_LINEAR_SPRING
        values = [float(record.get("E", 0.0)), float(record.get("slack_length", 0.0))]
    elif febio_type == "smooth tension-only linear spring":
        # Not a FEBio type (materials/models/linear_spring.py).
        names = ("E", "slack_length", "smoothing_length")
        _unknown_children(record, names, febio_type, issues)
        law = SMOOTH_TENSION_ONLY_LINEAR_SPRING
        values = [float(record.get(name, 0.0)) for name in names]
        if values[2] < 0.0:
            issues.append(
                MaterialIssue(
                    "material parameter", f"{febio_type}.smoothing_length", NOT_SUPPORTED, "must not be negative"
                )
            )
    elif febio_type == "nonlinear spring":
        _unknown_children(record, ("scale", "measure", "force"), febio_type, issues)
        measure = str(record.get("measure", "elongation"))
        force = record.child("force")
        if measure not in MEASURES:
            issues.append(MaterialIssue("material parameter", "nonlinear spring.measure", NOT_SUPPORTED, measure))
        if force is None or force.attrs.get("type") != "point":
            kind = None if force is None else force.attrs.get("type")
            issues.append(
                MaterialIssue("material parameter", "nonlinear spring.force", NOT_SUPPORTED, f"function type {kind!r}")
            )
        else:
            # FEPointFunction defaults: linear interpolation, constant extension.
            interpolate = str(force.get("interpolate", "linear")).lower()
            extend = str(force.get("extend", "constant")).lower()
            points = force.child("points")
            pts = [] if points is None else [np.atleast_1d(p.value) for p in points.all("pt")]
            if interpolate != "linear":
                issues.append(
                    MaterialIssue(
                        "material parameter", "nonlinear spring.force.interpolate", NOT_SUPPORTED, interpolate
                    )
                )
            if extend not in EXTENSIONS:
                issues.append(
                    MaterialIssue("material parameter", "nonlinear spring.force.extend", NOT_SUPPORTED, extend)
                )
            if len(pts) < 2:
                issues.append(
                    MaterialIssue("material parameter", "nonlinear spring.force.points", NOT_SUPPORTED, "two or more")
                )
            if not _failed(issues):
                law = nonlinear_spring(len(pts), measure, extend)
                values = [float(record.get("scale", 1.0))]
                for p in pts:
                    values += [float(p[0]), float(p[1])]
    else:
        issues.append(MaterialIssue("discrete material", str(febio_type), NOT_SUPPORTED))
    if _failed(issues):
        return None, None, issues
    note = FEBIO_WARP_ONLY if febio_type in FEBIO_WARP_ONLY_TYPES else ""
    issues.insert(0, MaterialIssue("discrete material", febio_type, IMPLEMENTED, note))
    return law, values, issues


def chord_curve_closed_form(values):
    """(E, slack_length) of a "nonlinear spring" row that is the chord curve
    of the valve inputs, or None if it is not.

    `values` is the parameter row of a nonlinear spring on the elongation:
    scale, then the curve points as x, y pairs. The chord curve is zero up to
    a knot and a straight line after it, so with the `extrapolate` extension
    it is FEBio's "tension-only linear spring" with E = scale times the slope
    and slack_length = the knot. That form has the stiffness and the slack
    length as its parameters, and it is the one the smooth law rounds.
    """
    scale, points = float(values[0]), np.asarray(values[1:], dtype=np.float64).reshape(-1, 2)
    if len(points) < 2 or np.any(np.diff(points[:, 0]) <= 0.0):
        return None
    if np.any(points[:-1, 1] != 0.0) or not points[-1, 1] > 0.0:
        return None
    knot = points[-2, 0]
    return scale * points[-1, 1] / (points[-1, 0] - knot), float(knot)
