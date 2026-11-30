"""Output registry: FEBio's plot variable names, how each is typed, and
the producer that returns it.

TEMPLATE (output registry, November 2026). Structure for discussion, not
final. Design note: docs/design/output.md.

FEBio counterpart
    The plot variable classes of FEBioMech/FEBioMechPlot.h, registered by
    name in FEBioMech/FEBioMechModule.cpp (REGISTER_FECORE_CLASS). Each class
    states its data class (FEPlotNodeData, FEPlotDomainData or
    FEPlotSurfaceData), its type (`Var_Type`) and its storage format
    (`Storage_Fmt`) in its constructor, and fills a data stream in `Save`.
    https://github.com/febiosoftware/FEBio/blob/develop/FEBioMech/FEBioMechPlot.h

What an entry holds
    name        FEBio's name, as an input writes it in <plotfile>
    febio_class the FEBio class it follows
    category    "nodal", "domain" or "surface": the dictionary section of the
                plot file, and so the kind of item a value belongs to
    type, fmt   FEBio's Var_Type and Storage_Fmt, read from the constructor
                of the FEBio class
    values      the producer: values(model, state) for one StateResult

What a producer returns
    nodal       an array (nodes, components)
    domain      {part or discrete set name: array}; the array is
                (elements, components) with FMT_ITEM and
                (elements, nodes of an element, components) with FMT_MULT.
                A part that does not have the variable is left out, as FEBio
                leaves out a domain whose `Save` returns false
    surface     {surface name: array}; (facets, components) with FMT_ITEM, or
                (components,) with FMT_REGION, one value for the surface
    or None when the state does not have the variable at all.

A producer reads a StateResult, which is on the host. The values in it come
from the terms that own them (a domain, a contact term, the system), which
compute on the device and copy once per output state
(analysis/steps.py, `collect`). The plot file writer, the VTKHDF writer and
the coverage report read this table; log data has its own table of FEBio's
log names in output/logdata.py, served by the same StateResult.

A name that is not registered is not an error: the coverage report lists it
as "not written" and the run proceeds (docs/design/output.md, section 4).

Uses only the standard library and NumPy, so the file layers and the coverage
report do not need Warp.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

# Var_Type and Storage_Fmt (FECore/fecore_enum.h).
PLT_FLOAT, PLT_VEC3F, PLT_MAT3FS, PLT_MAT3FD, PLT_TENS4FS, PLT_MAT3F = range(6)
VAR_SIZE = {
    PLT_FLOAT: 1,
    PLT_VEC3F: 3,
    PLT_MAT3FS: 6,
    PLT_MAT3FD: 3,
    PLT_TENS4FS: 21,
    PLT_MAT3F: 9,
}
FMT_NODE, FMT_ITEM, FMT_MULT, FMT_REGION = range(4)

CATEGORIES = ("nodal", "domain", "surface")


@dataclass(frozen=True)
class PlotVariable:
    """One plot variable. See the module docstring for the fields."""

    name: str
    febio_class: str
    category: str
    type: int
    fmt: int
    values: Callable
    #: Optional note(model) for the coverage report: where the variable is
    #: produced for part of a model only. Returns a string, or "".
    note: Callable | None = None

    @property
    def size(self) -> int:
        """Number of components of one value."""
        return VAR_SIZE[self.type]


#: FEBio's name -> PlotVariable, in the order registered.
PLOT_VARIABLES: dict[str, PlotVariable] = {}


def register(variable: PlotVariable) -> PlotVariable:
    if variable.category not in CATEGORIES:
        raise ValueError(f"plot variable {variable.name!r}: category must be one of {CATEGORIES}")
    PLOT_VARIABLES[variable.name] = variable
    return variable


def plot_variable(name: str) -> PlotVariable | None:
    """The entry for FEBio's name, or None if no producer is registered."""
    return PLOT_VARIABLES.get(name)


def requested(model) -> list:
    """The registered plot variables a model requests, in the order of its
    <plotfile> (displacement and stress without one, as FEBio)."""
    return [PLOT_VARIABLES[n] for n in model.plot_variables() if n in PLOT_VARIABLES]


def produced(model, results) -> list:
    """The requested variables that the results hold, each with its values
    per state: [(PlotVariable, [values of state 0, ...])].

    A variable whose producer returns None for every state is left out: the
    results do not hold it (the reaction forces of a `Results` built by hand
    or by the older path analysis/static.py). A file then does not list a
    variable it has no data for. An empty dictionary is not None: FEBio also
    lists a domain variable that no domain of the model has.
    """
    out = []
    for variable in requested(model):
        values = [variable.values(model, state) for state in results.states]
        if values and all(v is None for v in values):
            continue
        out.append((variable, values))
    return out


# ---------------------------------------------------------------------------
# producers


def _displacement(model, state):
    return state.displacement


def _by_part(field: str):
    """Producer for element values kept by part name in `state.<field>`. A
    part without the variable is left out: a rigid part has no stress and no
    strain in FEBio's plot file either (FEPlotElementStress::Save and
    FEPlotLagrangeStrain::Save return false for a rigid material)."""

    def values(model, state):
        kept = getattr(state, field)
        return {block.name: kept[block.name] for block in model.mesh.blocks if block.name in kept}

    return values


def _strain_note(model) -> str:
    missing = [b.name for b in model.mesh.blocks if b.febio_type == "tet4"]
    return f"not for tet4 part(s) {', '.join(missing)}: not produced for tet4 yet" if missing else ""


def _reaction_forces(model, state):
    return state.reaction_force


def _velocity(model, state):
    return np.zeros_like(state.displacement) if state.velocity is None else state.velocity


def _discrete(variable: str):
    """Producer for a spring variable kept by discrete set name."""

    def values(model, state):
        return {name: kept[variable] for name, kept in state.discrete.items() if variable in kept}

    return values


def _relative_volume(model, state):
    return {name: values[:, None] for name, values in state.relative_volume.items()}


def _shell_thickness(model, state):
    return dict(state.shell_thickness)


def _surface(variable: str):
    """Producer for a surface variable kept by surface name."""

    def values(model, state):
        return {
            name: np.asarray(kept[variable]).reshape(-1, 1) for name, kept in state.surface.items() if variable in kept
        }

    return values


# FEPlotNodeDisplacement(PLT_VEC3F, FMT_NODE).
register(PlotVariable("displacement", "FEPlotNodeDisplacement", "nodal", PLT_VEC3F, FMT_NODE, _displacement))
# FEPlotElementStress(PLT_MAT3FS, FMT_ITEM): the mean over the integration
# points (writeAverageElementValue). Not written for a rigid part.
register(PlotVariable("stress", "FEPlotElementStress", "domain", PLT_MAT3FS, FMT_ITEM, _by_part("stress")))
# FEPlotLagrangeStrain(PLT_MAT3FS, FMT_ITEM): the mean over the integration
# points of E = (F^T F - 1) / 2. Produced by the brick domain (hex8 and quad4
# shells); other parts are left out.
register(
    PlotVariable(
        "Lagrange strain",
        "FEPlotLagrangeStrain",
        "domain",
        PLT_MAT3FS,
        FMT_ITEM,
        _by_part("lagrange_strain"),
        note=_strain_note,
    )
)
# FEPlotNodeReactionForces(PLT_VEC3F, FMT_NODE): the nodal load of the
# degrees of freedom x, y, z (FENode::get_load3), which FESolidSolver2 fills
# with minus the internal force at a prescribed or free component. Kept by
# the run path for every state (analysis/steps.py, `collect`).
register(PlotVariable("reaction forces", "FEPlotNodeReactionForces", "nodal", PLT_VEC3F, FMT_NODE, _reaction_forces))
# FEPlotDiscreteElementForce(PLT_VEC3F, FMT_ITEM): the force vector of each
# spring, F e (FEDiscreteElasticMaterialPoint::m_Ft), on the discrete
# domains only; Save returns false for every other domain. The log variable
# of the same name is the scalar F (output/logdata.py).
register(
    PlotVariable(
        "discrete element force",
        "FEPlotDiscreteElementForce",
        "domain",
        PLT_VEC3F,
        FMT_ITEM,
        _discrete("discrete element force"),
    )
)
# FEPlotRelativeVolume(PLT_FLOAT, FMT_ITEM): the mean over the integration
# points of J = det F (FEElasticMaterialPoint::m_J), for solid and shell
# domains. Save returns false for any other domain (a truss, a spring).
register(PlotVariable("relative volume", "FEPlotRelativeVolume", "domain", PLT_FLOAT, FMT_ITEM, _relative_volume))
# FEPlotShellThickness(PLT_FLOAT, FMT_MULT): for shell domains, the current
# thickness FEShellElement::m_ht at each node of each element, which
# FESSIShellDomain::Update sets to the length of the node's current
# director. One value per element and node, not per element.
register(PlotVariable("shell thickness", "FEPlotShellThickness", "domain", PLT_FLOAT, FMT_MULT, _shell_thickness))
# FEPlotContactGap and FEPlotContactPressure (PLT_FLOAT, FMT_ITEM): one value
# per facet of every surface of a contact interface, the mean over its
# integration points of FEContactMaterialPoint::m_gap and m_Ln. What the
# point values are is the interface's business: contact/gap.py for a contact
# potential, contact/sliding_elastic.py for sliding-elastic.
register(PlotVariable("contact gap", "FEPlotContactGap", "surface", PLT_FLOAT, FMT_ITEM, _surface("contact gap")))
register(
    PlotVariable(
        "contact pressure", "FEPlotContactPressure", "surface", PLT_FLOAT, FMT_ITEM, _surface("contact pressure")
    )
)
# FEPlotContactArea(PLT_FLOAT, FMT_REGION): one number per contact surface,
# FEContactSurface::GetContactArea. For a contact potential, the current
# area of the points with a nonzero traction.
register(PlotVariable("contact area", "FEPlotContactArea", "surface", PLT_FLOAT, FMT_REGION, _surface("contact area")))
# The other spring variables (FEPlotDiscreteElement*, FMT_ITEM, discrete
# domains only). Lengths are between the node positions; the percent
# elongation is the fraction (L - L0) / L0; the signed force is F . e.
for _name, _class, _type in (
    ("discrete element stretch", "FEPlotDiscreteElementStretch", PLT_FLOAT),
    ("discrete element elongation", "FEPlotDiscreteElementElongation", PLT_FLOAT),
    ("discrete element percent elongation", "FEPlotDiscreteElementPercentElongation", PLT_FLOAT),
    ("discrete element direction", "FEPlotDiscreteElementDirection", PLT_VEC3F),
    ("discrete element length", "FEPlotDiscreteElementLength", PLT_FLOAT),
    ("discrete element signed force", "FEPlotDiscreteElementSignedForce", PLT_FLOAT),
):
    register(PlotVariable(_name, _class, "domain", _type, FMT_ITEM, _discrete(_name)))
# FEPlotRightStretch(PLT_MAT3FS, FMT_ITEM): the mean over the integration
# points of U = sqrt(F^T F), for the parts with an elastic material.
register(PlotVariable("right stretch", "FEPlotRightStretch", "domain", PLT_MAT3FS, FMT_ITEM, _by_part("right_stretch")))
# FEPlotNodeVelocity(PLT_VEC3F, FMT_NODE): zero in a static step.
register(PlotVariable("nodal velocity", "FEPlotNodeVelocity", "nodal", PLT_VEC3F, FMT_NODE, _velocity))
# FEPlotTrussStretch(PLT_FLOAT, FMT_ITEM): current over reference length, on
# truss domains only.
register(PlotVariable("truss stretch", "FEPlotTrussStretch", "domain", PLT_FLOAT, FMT_ITEM, _by_part("truss_stretch")))
