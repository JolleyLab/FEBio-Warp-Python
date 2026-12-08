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
from dataclasses import dataclass, replace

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
    #: The surface a request names (`<var type="..." surface="name"/>`), on
    #: the copy of the entry that `requested` makes for that request; None
    #: on the registered entry and for a request that names none. FEBio
    #: then writes the variable for that surface alone
    #: (FEBioPlotFile::WriteSurfaceDataField compares the name).
    surface: str | None = None
    #: True for a surface variable that exists only for a surface a request
    #: names: FEBio builds the surface from the request
    #: (FEBioOutputSection, the `surface` attribute of <var>), and without
    #: one finds no surface to write it for unless another feature has built
    #: one of the same name as a facet set.
    named_surface_only: bool = False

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


def plot_requests(model) -> list:
    """(name, surface or None) of every <var> of the model's <plotfile>, in
    order; displacement and stress without one, as FEBio."""
    out = []
    if model.output is not None:
        for plotfile in model.output.all("plotfile"):
            out += [(v.attrs.get("type"), v.attrs.get("surface")) for v in plotfile.all("var")]
    return out or [("displacement", None), ("stress", None)]


def _on_surface(variable: PlotVariable, surface: str | None) -> PlotVariable:
    """The entry for one request of a surface variable: its values on the
    surface the request names alone; none at all if the variable needs a
    named surface and the request names none."""
    produce = variable.values

    def values(model, state):
        everywhere = produce(model, state)
        if everywhere is None:
            return None
        if surface is None:
            return {}
        return {name: v for name, v in everywhere.items() if name == surface}

    return replace(variable, values=values, surface=surface)


def requested(model) -> list:
    """The registered plot variables a model requests, in the order of its
    <plotfile> (displacement and stress without one, as FEBio). One entry
    per request: a surface variable requested for two surfaces is listed
    twice, each with the values of its surface, as FEBio's dictionary lists
    it."""
    out = []
    for name, surface in plot_requests(model):
        variable = PLOT_VARIABLES.get(name)
        if variable is None:
            continue
        if variable.category == "surface" and (surface is not None or variable.named_surface_only):
            variable = _on_surface(variable, surface)
        out.append(variable)
    return out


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


def _element_strain_energy(model, state):
    return {name: values[:, None] for name, values in state.element_strain_energy.items()}


def _strain_energy_density(model, state):
    """FEPlotStrainEnergyDensity::Save: the mean over the points of
    StrainEnergyDensity, for a domain of class FE_DOMAIN_SOLID with an
    elastic material; it returns false for a shell domain, so a shell part
    is left out (FEBio lists the variable and writes no value for it)."""
    return {
        name: values[:, None]
        for name, values in state.strain_energy_density.items()
        if model.domain_of(name).kind == "SolidDomain"
    }


def _shell_thickness(model, state):
    return dict(state.shell_thickness)


def _surface(variable: str):
    """Producer for a surface variable kept by surface name."""

    def values(model, state):
        return {
            name: np.asarray(kept[variable]).reshape(-1, 1) for name, kept in state.surface.items() if variable in kept
        }

    return values


def _surface_reaction_force(model, state):
    """FEPlotNetSurfaceReactionForce::Save: the sum over the nodes of a
    surface, each once, of the nodal reaction load of x, y and z
    (FENode::get_load3), for every surface of the mesh. `requested` keeps
    the one a request names."""
    reaction = state.reaction_force
    if reaction is None:
        return None
    out = {}
    for name, surface in model.mesh.surfaces.items():
        if surface.facets:
            nodes = np.unique(np.concatenate(surface.facets))
            out[name] = reaction[nodes].sum(axis=0)
    return out


def _surface_reaction_note(model) -> str:
    notes = []
    if any(name == "surface reaction force" and surface is None for name, surface in plot_requests(model)):
        notes.append(
            'written for the surface a request names (surface="..."); a request without one is listed with no '
            "values (FEBio then writes it only for a surface another feature has built)"
        )
    notes.append(
        "the sum of FEBio's nodal reaction forces, which are zero at a fixed component: a face held by "
        "`zero displacement` sums to zero, one held by a prescribed displacement to its reaction"
    )
    return "; ".join(notes)


def _acceleration(model, state):
    return np.zeros_like(state.displacement) if state.acceleration is None else state.acceleration


def _rotation(model, state):
    return state.rotation


def _beam(variable: str):
    """Producer for a beam variable kept by part name."""

    def values(model, state):
        return {name: kept[variable] for name, kept in state.beam.items() if variable in kept}

    return values


# FEPlotNodeDisplacement(PLT_VEC3F, FMT_NODE).
register(PlotVariable("displacement", "FEPlotNodeDisplacement", "nodal", PLT_VEC3F, FMT_NODE, _displacement))
# FEPlotElementStress(PLT_MAT3FS, FMT_ITEM): the mean over the integration
# points (writeAverageElementValue). Not written for a rigid part.
register(PlotVariable("stress", "FEPlotElementStress", "domain", PLT_MAT3FS, FMT_ITEM, _by_part("stress")))
# FEPlotLagrangeStrain(PLT_MAT3FS, FMT_ITEM): the mean over the integration
# points of E = (F^T F - 1) / 2. Produced by the brick domain (hex8, penta6
# and tet4 solids and the shells); other parts are left out: a rigid part, and
# a solid through warp.fem (build_system(model, solids="warp.fem")).
register(
    PlotVariable(
        "Lagrange strain",
        "FEPlotLagrangeStrain",
        "domain",
        PLT_MAT3FS,
        FMT_ITEM,
        _by_part("lagrange_strain"),
    )
)
# FEPlotNodeReactionForces(PLT_VEC3F, FMT_NODE): the nodal load of the
# degrees of freedom x, y, z (FENode::get_load3), which FESolidSolver2 fills
# with minus the internal force at a prescribed or free component. Kept by
# the run path for every state (analysis/steps.py, `collect`).
register(PlotVariable("reaction forces", "FEPlotNodeReactionForces", "nodal", PLT_VEC3F, FMT_NODE, _reaction_forces))
# FEPlotNetSurfaceReactionForce(PLT_VEC3F, FMT_REGION): one vector per
# surface, the sum of the nodal reaction forces above over its nodes.
register(
    PlotVariable(
        "surface reaction force",
        "FEPlotNetSurfaceReactionForce",
        "surface",
        PLT_VEC3F,
        FMT_REGION,
        _surface_reaction_force,
        note=_surface_reaction_note,
        named_surface_only=True,
    )
)
# FEPlotNodeAcceleration(PLT_VEC3F, FMT_NODE): FENode::m_at; zero in a static step.
register(PlotVariable("nodal acceleration", "FEPlotNodeAcceleration", "nodal", PLT_VEC3F, FMT_NODE, _acceleration))
# FEPlotNodeRotation(PLT_VEC3F, FMT_NODE): the nodal rotation vector u, v, w
# of a model with beams, as FEBio holds it (zero at a node without one).
register(PlotVariable("rotation", "FEPlotNodeRotation", "nodal", PLT_VEC3F, FMT_NODE, _rotation))
# The beam variables (FEPlotBeamStress, FEPlotBeamStressCouple,
# FEPlotBeamStrain, FEPlotBeamCurvature; PLT_VEC3F, FMT_ITEM), on beam
# domains only: the mean over the two integration points of the spatial
# stress t, the stress couple m, and the strain and curvature measures
# turned to the current frame, R Gamma and R Kappa (elements/beam_domain.py).
for _name, _class in (
    ("beam stress", "FEPlotBeamStress"),
    ("beam stress couple", "FEPlotBeamStressCouple"),
    ("beam strain", "FEPlotBeamStrain"),
    ("beam curvature", "FEPlotBeamCurvature"),
):
    register(PlotVariable(_name, _class, "domain", PLT_VEC3F, FMT_ITEM, _beam(_name)))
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
# FEPlotElementStrainEnergy(PLT_FLOAT, FMT_ITEM): per element, the sum over
# the integration points of StrainEnergyDensity detJ0 w, the integral over
# the reference volume (writeIntegratedElementValue; for a shell
# _writeIntegratedElementValueT of FESSIShellDomain.cpp). Produced by the
# brick and three-field domains (elements/brick_domain.py,
# _make_energy_kernels); 0 for `viscoelastic` and `prestrain elastic`,
# whose StrainEnergyDensity is FEBio's base class's 0. FEBio's "strain
# energy density" plot variable is for solid domains only and is not this.
register(
    PlotVariable(
        "element strain energy",
        "FEPlotElementStrainEnergy",
        "domain",
        PLT_FLOAT,
        FMT_ITEM,
        _element_strain_energy,
    )
)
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
# FEPlotContactForce(PLT_VEC3F, FMT_REGION): one vector per contact surface,
# FEContactSurface::GetContactForce. For `sliding-elastic` m_Ft, the sum of
# the forces LoadVector assembles at the surface's nodes
# (contact/sliding_elastic.py); the nodal forces themselves are
# `Term.nodal_force`, which FEBio does not write.
register(
    PlotVariable("contact force", "FEPlotContactForce", "surface", PLT_VEC3F, FMT_REGION, _surface("contact force"))
)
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
# FEPlotElementVelocity and FEPlotElementAcceleration (PLT_VEC3F, FMT_ITEM):
# the mean over the integration points of FEElasticMaterialPoint::m_v and
# m_a, for a domain whose material is a solid material and not rigid (solid
# and shell parts; Save returns false for a rigid part, a truss, a beam and
# a spring). Set by the domain's update in a dynamic step only, to
# alpha_f v + (1 - alpha_f) v_n and alpha_m a + (1 - alpha_m) a_n; zero in
# a static step, and in a static step after a dynamic one what that step
# left. These are element variables: the nodal ones are "nodal velocity"
# and "nodal acceleration".
register(PlotVariable("velocity", "FEPlotElementVelocity", "domain", PLT_VEC3F, FMT_ITEM, _by_part("element_velocity")))
register(
    PlotVariable(
        "acceleration", "FEPlotElementAcceleration", "domain", PLT_VEC3F, FMT_ITEM, _by_part("element_acceleration")
    )
)
# FEPlotStrainEnergyDensity(PLT_FLOAT, FMT_ITEM): the mean over the
# integration points of StrainEnergyDensity, the log's `sed`, on solid parts
# only (not shells; see _strain_energy_density).
register(
    PlotVariable(
        "strain energy density",
        "FEPlotStrainEnergyDensity",
        "domain",
        PLT_FLOAT,
        FMT_ITEM,
        _strain_energy_density,
    )
)
# FEPlotTrussStretch(PLT_FLOAT, FMT_ITEM): current over reference length, on
# truss domains only.
register(PlotVariable("truss stretch", "FEPlotTrussStretch", "domain", PLT_FLOAT, FMT_ITEM, _by_part("truss_stretch")))
# FEPlotContactTraction(PLT_VEC3F, FMT_ITEM): per facet of every surface of
# an active contact interface, FEContactSurface::GetContactTraction. What it
# is depends on the interface: for a contact potential the mean over the
# facet's points of the traction m_tc (FEContactPotentialSurface), for
# `sticky` and `tied` the mean over the facet's nodes of the nodal traction
# (FEStickySurface, FETiedContactSurface), for `sliding-elastic` the mean
# over the points of m_tr (FESlidingElasticSurface). The contact terms
# compute it (contact/in_run.py, contact/anchored.py, ...).
register(
    PlotVariable(
        "contact traction", "FEPlotContactTraction", "surface", PLT_VEC3F, FMT_ITEM, _surface("contact traction")
    )
)


def _rigid(key: str):
    """Producer of a rigid plot variable (output/rigid_data.py)."""
    from .rigid_data import plot_values

    return plot_values(key)


# The rigid body variables FEPlotRigid* (PLT_VEC3F, FMT_REGION): one vector
# per part of a rigid material, that of its body. `rigid position` is the
# center of mass m_rt; `rigid angular position` and `rigid rotation vector`
# are both the rotation vector of m_qt (FEBioMechPlot.cpp); `Euler angle` is
# m_euler; `rigid force` and `rigid torque` the reaction m_Fr, m_Mr.
for _name, _class, _key in (
    ("rigid position", "FEPlotRigidDisplacement", "position"),
    ("rigid velocity", "FEPlotRigidVelocity", "velocity"),
    ("rigid acceleration", "FEPlotRigidAcceleration", "acceleration"),
    ("rigid angular position", "FEPlotRigidRotation", "rotation vector"),
    ("rigid angular velocity", "FEPlotRigidAngularVelocity", "angular velocity"),
    ("rigid angular acceleration", "FEPlotRigidAngularAcceleration", "angular acceleration"),
    ("Euler angle", "FEPlotRigidEuler", "Euler angle"),
    ("rigid rotation vector", "FEPlotRigidRotationVector", "rotation vector"),
    ("rigid force", "FEPlotRigidReactionForce", "force"),
    ("rigid torque", "FEPlotRigidReactionTorque", "torque"),
):
    register(PlotVariable(_name, _class, "domain", PLT_VEC3F, FMT_REGION, _rigid(_key)))
