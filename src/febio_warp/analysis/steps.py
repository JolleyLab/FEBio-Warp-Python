"""The run path: build a system from a Model, then drive it through its steps.

It runs the same inputs as the fixture of analysis/static.py and is checked
against it and against the stored FEBio results.

FEBio counterpart
    FEModel::Init builds the domains and numbers the equations; FEAnalysis
    activates a step's features and loops over time; FETimeStepController
    adapts the step size.
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FECore/FEModel.cpp
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FECore/FEAnalysis.cpp

Same as FEBio
    Steps, control settings and their names; load controllers evaluated at
    the time being solved; the time step controller with retries and must
    points (the class of analysis/static.py is reused unchanged).

Different, and why
    `build_system` returns a field table and a list of terms; `run` knows
    nothing else about the model. A step moves from one State to the next
    and keeps the previous State until the new one converges, so a failed
    attempt needs no undo and a converged State can be handed to the adjoint.

Where the next features attach
    build_system    one branch per domain type (select_domain), one per load,
                    one per contact interface; each returns a Term
    run             the analysis type (dynamic adds inertia through the
                    same terms)

Several steps (docs/design/steps.md)
    One system for the whole run. `build_system` builds every term of every
    step and marks each with the steps in which it acts, from the activity
    table of the model (model/activity.py); the terms themselves do not know
    about steps. `run` goes through the steps in order: `System.set_step`
    switches the mask, the acting terms and the time integration, and the
    State of one step is handed to the next.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from ..assembly.node_positions import refuse_moved
from ..assembly.system import RestartRecord, SolveError, State, System
from ..compiled import inspect, shell_directors, shell_thickness, shell_uncoupled_domain
from ..constraints import (
    linear_constraint_set,
    linear_constraints,
    nodal_tether,
    node_distance,
    rigid,
    rigid_cylinder,
    rigid_lock,
    rigid_revolute,
    rigid_system,
    rigid_wall,
    slide_line,
)
from ..constraints import prestrain as prestrain_constraint
from ..constraints.rigid_parts import RigidRevoluteJoint, body_nodes, rigid_locks, rigid_unknowns, step_ties
from ..contact import (
    edge_sliding,
    edge_to_surface,
    edge_to_surface_sliding,
    sliding_elastic,
    sticky,
    tied,
    tied_elastic,
)
from ..contact.in_run import SMOOTH_TYPE as SMOOTH_POTENTIAL_TYPE
from ..contact.in_run import TYPE as POTENTIAL_TYPE
from ..contact.in_run import ContactPotentialInRun, inspect_contact, tier_of
from ..contact.pattern import effective as effective_pattern
from ..coverage import IMPLEMENTED, NO_EFFECT, NOT_SUPPORTED, CoverageError
from ..discretization.fields import FIXED, PRESCRIBED, build_field_table, is_beam_material
from ..elements import beam_domain, fiber_beam_domain, invariant_beam_domain, three_field_domain
from ..elements.brick_domain import BrickDomain, point_mean
from ..elements.fem_domain import ELEMENTS as FEM_ELEMENTS
from ..elements.fem_domain import FemSolidDomain
from ..elements.line_builders import (
    build_discrete_domains,
    build_truss_domain,
    discrete_coverage,
    is_truss,
    rest_length_rows,
    set_rest_lengths,
    slack_junction_note,
    smooth_spring_report,
    truss_coverage,
    truss_mode_report,
)
from ..loads import body_force, mass_damping, nodal_load, pressure, traction
from ..loads.body_load import parts_of
from ..materials.discrete import SUPERELASTIC_BEAM, resolve_superelastic_law
from ..materials.febio import MaterialIssue, bind_material, with_element_axes
from ..model.activity import records_and_steps
from ..output import rigid_data
from ..output.logdata import exact_eigen, symmetric_components
from ..results import PlotStride, Results, StateResult, StepCounts, TimeStepConverged, TimeStepFailed
from ..solvers.linear.warp_linear import (
    CUDSS_METHODS,
    check_available,
    check_cudss_factors,
    cudss_attempt_failed,
    cudss_factors,
    cudss_gate_summary,
    cudss_refinement_summary,
    cudss_step_converged,
    is_registered,
    registered_precision,
    resolve,
)
from ..solvers.nonlinear.newton import (
    QN_METHODS,
    STATS,
    FullNewton,
    NewtonSettings,
    solve_step,
    strategy_from_settings,
)
from . import initial
from .choices import DEFAULTS, FEBIO, FEBIO_4_13, LinearSettings, line_search_in_use, linear_line
from .choices import check as check_choice
from .dynamics import TimeIntegration, initial_state, is_dynamic
from .static import TimeStepController


def domain_support(kind, element_type, domain_type) -> bool:
    """Element types this run path has beyond the fixture's hex8 and quad4."""
    solid = element_type in FEM_ELEMENTS or element_type == "penta6"
    if kind == "ShellDomain":
        # A tri3 shell with a coupled material runs as "elastic-shell", the
        # domain quad4 uses (an uncoupled one is refused by the material
        # binding there; "three-field-shell" is reported by is_three_field).
        return element_type == "tri3" and domain_type in (None, "elastic-shell")
    return kind == "SolidDomain" and solid and domain_type in (None, "elastic-solid")


def is_beam(model, block, dom) -> bool:
    """A part FEBio runs as FEElasticBeamDomain: a line part whose material
    is "linear-beam" (FEBio chooses the domain from the material class)."""
    return dom.kind == "BeamDomain" and block.febio_type in beam_domain.ELEMENTS and is_beam_material(model, dom)


INVARIANT_BEAM_NOTE = (
    "not a FEBio domain: FEBio-Warp only, FEBio will not read this input. A two-node beam whose state is a "
    "function of its nodal rotation vectors, for gradients; with FEBio's linear-beam material it converges to "
    "FEBio's beam under mesh refinement"
)


def is_invariant_beam(block, dom, beams: str = "febio") -> bool:
    """A beam part run as the strain-invariant element: its domain asks for
    it, or the run does (beams="invariant") and the domain is FEBio's beam.
    Line2 only."""
    asked = dom.params.attrs.get("type")
    if block.febio_type != "line2":
        return False
    return asked == invariant_beam_domain.TYPE or (beams == "invariant" and asked in (None, beam_domain.TYPE))


def body_force_on(model, part: str) -> bool:
    """Whether a body force of the model, or of one of its steps, acts on the part."""
    records = [*model.loads, *(r for step in model.steps for r in step.loads)]
    return any(
        r.type in (body_force.TYPE, body_force.GENERIC_TYPE) and part in (parts_of(r, model) or ()) for r in records
    )


def beam_coverage(model, block, dom, beams: str = "febio") -> list:
    """Coverage rows of a beam part: the domain, its settings, its material.
    `beams` is the choice of the run (analysis/choices.py)."""
    where = f"part {block.name}"
    material = model.material(dom.material)
    if is_invariant_beam(block, dom, beams):
        note = INVARIANT_BEAM_NOTE
        if dom.params.attrs.get("type") != invariant_beam_domain.TYPE:
            note = (
                "beams=\"invariant\": the input's linear-beam run as the invariant-beam of this code. Not FEBio's "
                "element: a two-node beam whose state is a function of its nodal rotation vectors, for gradients; "
                "with FEBio's linear-beam material it converges to FEBio's beam under mesh refinement. For FEBio's "
                'element: beams="febio"'
            )
        rows = [("domain", f"{invariant_beam_domain.TYPE}, {block.febio_type}", IMPLEMENTED, where, note)]
        if material.type not in (beam_domain.TYPE, SUPERELASTIC_BEAM):
            rows.append(("material", material.type, NOT_SUPPORTED, where, f"on an {invariant_beam_domain.TYPE} part"))
        for step in model.steps:
            ti = TimeIntegration.from_control(step.control)
            if ti is not None and ti.alpha_f != 1.0:
                rows.append(
                    (
                        "analysis",
                        "DYNAMIC",
                        NOT_SUPPORTED,
                        f"step {step.id}: {where}",
                        "alpha_f below 1 is not built for it",
                    )
                )
        if is_dynamic(model):
            rows.append(
                (
                    "domain",
                    "rotary inertia",
                    IMPLEMENTED,
                    where,
                    "one number at each node, on the rotation vector (no gyroscopic term): for slender wire",
                )
            )
    else:
        note = ""
        if beams == "invariant" and dom.params.attrs.get("type") in (None, beam_domain.TYPE):
            note = f'beams="invariant": FEBio\'s element kept, the {invariant_beam_domain.TYPE} is line2 only'
        rows = [("domain", f"linear-beam, {block.febio_type}", IMPLEMENTED, where, note)]
    if dom.params.attrs.get("type") not in (None, beam_domain.TYPE, invariant_beam_domain.TYPE):
        rows.append(("domain", str(dom.params.attrs.get("type")), NOT_SUPPORTED, where, "with a linear-beam material"))
    if dom.params.attrs.get("type") == invariant_beam_domain.TYPE and block.febio_type != "line2":
        rows.append(("domain", f"{invariant_beam_domain.TYPE}, {block.febio_type}", NOT_SUPPORTED, where, "line2 only"))
    for c in dom.params.children:
        rows.append(("domain setting", c.tag, NOT_SUPPORTED, where, ""))
    dynamic = is_dynamic(model)
    if material.type == SUPERELASTIC_BEAM:
        return rows + fiber_beam_coverage(material, dynamic, body_force_on(model, block.name))
    rows.append(("material", material.type, IMPLEMENTED, f"material {material.name}", ""))
    for c in material.params.children:
        lc = c.attrs.get("lc")
        if c.tag not in beam_domain.PARAMETERS or not isinstance(c.value, (int, float)):
            rows.append(("material parameter", c.tag, NOT_SUPPORTED, f"material {material.name}", ""))
        elif lc and not str(lc).isdigit():
            rows.append(("material parameter", c.tag, NOT_SUPPORTED, f"material {material.name}", f"load curve {lc!r}"))
        elif lc and not any(curve.id == int(lc) for curve in model.load_controllers):
            rows.append(
                ("material parameter", c.tag, NOT_SUPPORTED, f"material {material.name}", f"load curve {lc} not found")
            )
        elif lc and c.tag == "A" and body_force_on(model, block.name):
            # The body force reads the mass at the input's A, not the curve's.
            rows.append(
                (
                    "material parameter",
                    c.tag,
                    NOT_SUPPORTED,
                    f"material {material.name}",
                    "on a load curve with a body force on the part: the force would not follow it",
                )
            )
        elif lc and (c.tag == "density" or (dynamic and c.tag in ("A", "I1", "I2"))):
            # The mass reads the input's values (beam_domain.SectionCurves).
            rows.append(
                (
                    "material parameter",
                    c.tag,
                    NOT_SUPPORTED,
                    f"material {material.name}",
                    "on a load curve: the mass would follow it",
                )
            )
        elif lc:
            rows.append(("material parameter", c.tag, IMPLEMENTED, f"material {material.name}", f"on load curve {lc}"))
        elif c.tag == "density" and not dynamic:
            used = body_force_on(model, block.name)
            status, note = (IMPLEMENTED, "through the body force") if used else (NO_EFFECT, "static analysis")
            rows.append(("material parameter", c.tag, status, f"material {material.name}", note))
        else:
            rows.append(("material parameter", c.tag, IMPLEMENTED, f"material {material.name}", ""))
    return rows


#: What a "superelastic beam" material gives beside the law: FEBio's beam
#: parameters (E is the law's modulus of austenite) and the section rule.
FIBER_BEAM_SECTION = ("G", "A", "A1", "A2", "I1", "I2", "section", "section_points")


def fiber_beam_material(material):
    """A "superelastic beam" material -> (beam parameters in FEBio's order,
    law, law values, section shape, section points, issues)."""
    issues = []
    record = material.params
    law, values, density, issues = resolve_superelastic_law(
        record, issues, SUPERELASTIC_BEAM, also=FIBER_BEAM_SECTION, two_moduli=True
    )
    refuse = lambda name, why: issues.append(
        MaterialIssue("material parameter", f"{SUPERELASTIC_BEAM}.{name}", NOT_SUPPORTED, why)
    )
    numbers = {name: float(record.get(name, 0.0)) for name in ("G", "A", "A1", "A2", "I1", "I2")}
    for name in ("A", "I1", "I2"):
        if not numbers[name] > 0.0:
            refuse(name, f"{name} must be positive: the fibers are placed from A, I1 and I2")
    shape = str(record.get("section", "round"))
    if shape not in fiber_beam_domain.SHAPES:
        refuse("section", f"must be one of {fiber_beam_domain.SHAPES}")
    points = int(record.get("section_points", 4))
    if points < 1 or (shape == "rectangular" and points < 2):
        refuse("section_points", "must be at least 1, and at least 2 for a rectangular section")
    if law is None or any(i.status == NOT_SUPPORTED for i in issues):
        return None, None, None, shape, points, issues
    params = [density, values[0], *[numbers[name] for name in ("G", "A", "A1", "A2", "I1", "I2")]]
    return params, law, values, shape, points, issues


def fiber_beam_coverage(material, dynamic: bool, body_force: bool = False) -> list:
    where = f"material {material.name}"
    *_, issues = fiber_beam_material(material)
    rows = [(i.category, i.febio_name, i.status, where, i.note) for i in issues]
    if not dynamic and not body_force:
        rows.append(("material parameter", "density", NO_EFFECT, where, "static analysis"))
    return rows


def is_three_field(model, block, dom) -> bool:
    """A part FEBio runs as "three-field-solid" or "three-field-shell".

    A solid part of hex8 or penta6 with an uncoupled material, unless its
    domain names another type (FESolidDomainFactory: three_field is on by
    default for these shapes, and never for tet4). A shell part with an
    uncoupled material where its domain names "three-field-shell", or a
    quad4 shell that names no type: FEBio's default is the three-field shell
    for quad4 and "elastic-shell" for tri3 (compiled.shell_uncoupled_domain;
    decision E7 of docs/design/elements.md)."""
    if dom.kind == "ShellDomain":
        if shell_uncoupled_domain(block, dom) != three_field_domain.SHELL_TYPE:
            return False
    elif dom.kind != "SolidDomain" or block.febio_type not in three_field_domain.ELEMENTS:
        return False
    elif dom.params.attrs.get("type") not in (None, three_field_domain.TYPE):
        return False
    try:
        bound, _ = bind_material(model.material(dom.material), model, uncoupled=True)
    except KeyError:
        return False
    return bound is not None and bound.model.formulation == "uncoupled"


def line_support(model, block, dom, beams: str = "febio"):
    """Coverage rows of a truss or a beam part, or None for any other part."""
    if is_beam(model, block, dom):
        return beam_coverage(model, block, dom, beams)
    return truss_coverage(model, block, dom, body_force_on(model, block.name)) if is_truss(block, dom) else None


def discrete_support(model):
    """Coverage rows of the Discrete section (springs)."""
    return discrete_coverage(model)


def dynamic_support(control):
    """Coverage of a DYNAMIC step: (status, note). FEBio's scheme, for every
    alpha_f its rules give (TimeIntegration): 1 with the defaults and with
    rhoi = 0 or -1, below 1 with rhoi above 0 or with `alpha` below 1. Below
    1 the elastic domains and the trusses are evaluated at an interpolated
    configuration (analysis/dynamics.py, `interpolate`)."""
    ti = TimeIntegration.from_control(control)
    note = f"alpha_f {ti.alpha_f:g}, alpha_m {ti.alpha_m:g}, beta {ti.beta:g}, gamma {ti.gamma:g}"
    if ti.alpha_f == 0.5:
        note += (
            ": the midpoint rule, with FEBio's stress correction that conserves the strain energy; no gradients "
            "through such a step (the correction is in no tangent)"
        )
    elif ti.alpha_f != 1.0:
        note += ": domains at the configuration alpha_f x + (1 - alpha_f) x_n, as FEBio"
    return IMPLEMENTED, note


def beam_alpha_rows(model) -> list:
    """Coverage rows for a beam part in a dynamic step with alpha_f below 1
    and alpha_m other than 1 (rhoi above 0 and not 0.5): refused.

    FEBio's beam takes its translational inertia on the acceleration of the
    end of the time step (FEElasticBeamDomain: `mp.m_dpt = mp.m_at * A_rho`,
    with no alpha_m), where this code applies the mass of every domain to
    alpha_m a + (1 - alpha_m) a_n. With alpha_m = 1 the two are the same,
    and bm_spun_arm at rhoi 0.5 then gives FEBio's 585 iterations and its
    displacements to 2e-12. At rhoi 1 (alpha_m 1/2) the end state is 3e-3
    from FEBio's. The same holds at rhoi 0 (alpha_m 2, 7e-3 on that input),
    which ran before alpha_f below 1 was built and is left as it was: it is
    a matter of the beam's mass, not of alpha_f."""
    rows = []
    for step in model.steps:
        ti = TimeIntegration.from_control(step.control)
        if ti is None or ti.alpha_f == 1.0 or ti.alpha_m == 1.0:
            continue
        for block in model.mesh.blocks:
            dom = model.domain_of(block.name)
            if dom is not None and is_beam(model, block, dom):
                rows.append(
                    (
                        "analysis",
                        "DYNAMIC",
                        NOT_SUPPORTED,
                        f"step {step.id}: part {block.name}",
                        f"a beam with alpha_m {ti.alpha_m:g}: FEBio's beam takes its inertia on the acceleration of "
                        "the end of the time step, which is built for alpha_m = 1 only (rhoi 0.5, or the defaults)",
                    )
                )
    return rows


def three_field_shell_rows(model) -> list:
    """Coverage rows for a "three-field-shell" part in a dynamic step: refused.

    FE3FieldElasticShellDomain differs from the three-field solid where the
    step is dynamic: it takes the element's dilatation at the end of the
    time step and not at alpha_f, its stiffness has no alpha_f factors, at
    the midpoint rule its pressure stays U'(eJ), and it sets the velocity of
    a material point only when the domain updates for dynamics (read at
    e4df3f8). None of this is built or compared with FEBio, so such a part
    runs in static steps only (decision E7 of docs/design/elements.md)."""
    if not any(str(s.control.get("analysis", "STATIC")).upper() == "DYNAMIC" for s in model.steps):
        return []
    rows = []
    for block in model.mesh.blocks:
        dom = model.domain_of(block.name)
        if dom is not None and dom.kind == "ShellDomain" and is_three_field(model, block, dom):
            rows.append(
                (
                    "analysis",
                    "DYNAMIC",
                    NOT_SUPPORTED,
                    f"part {block.name}",
                    "three-field-shell in a dynamic step: FEBio's dynamic terms of this domain are not built",
                )
            )
    return rows


def midpoint_rows(model) -> list:
    """Coverage rows for what the midpoint rule (alpha_f = 1/2, rhoi = 1)
    is not built for: a part whose material has history at the integration
    points. Empty for a model without such a step. (A solid through
    warp.fem has no place for FEBio's energy-conserving stress either; that
    path is a choice of `build_system`, solids="warp.fem", not of the
    input, so the report does not know of it and the domain raises,
    elements/fem_domain.py. On the dedicated kernels hex8, penta6, tet4 and
    the shells have the correction.)

    FEBio corrects the stress of the midpoint rule with the strain energy
    density of the material at the end of the time step and of the one
    before (FEElasticSolidDomain::UpdateElementStress), which for its
    viscoelastic material is a function of the history
    (FEViscoElasticMaterial::StrainEnergyDensity). The materials with
    history here give a stress and a tangent and no energy
    (materials/history.py), so the correction cannot be formed. With rhoi
    below 1 such a part runs: its history is updated from the deformation
    gradient at alpha_f, as FEBio's."""
    midpoint = any(
        ti is not None and ti.alpha_f == 0.5 for ti in (TimeIntegration.from_control(s.control) for s in model.steps)
    )
    if not midpoint:
        return []
    rows = []
    for domain in model.domains:
        try:
            bound, _ = bind_material(model.material(domain.material), model)
        except (KeyError, NotImplementedError, ValueError):
            continue  # reported where the material is inspected
        if bound is not None and bound.has_history:
            rows.append(
                (
                    "analysis",
                    "DYNAMIC",
                    NOT_SUPPORTED,
                    f"part {domain.name}",
                    f"alpha_f = 1/2 (rhoi = 1) with {bound.febio_type}: FEBio's energy-conserving stress of the "
                    "midpoint rule needs the strain energy of the material, which a material with history does "
                    "not give here. rhoi below 1 runs",
                )
            )
    return rows


def rigid_body_rows(model) -> list:
    """Coverage rows for what a rigid body with unknowns
    (constraints/rigid_system.py) is not built for in time: refused.

    Static and dynamic steps in one run are built: FEBio's rigid solver updates the velocities and
    accelerations of a body by Newmark in every step, static ones included
    (FERigidSolverNew::UpdateRigidBodies), with the static step's own beta
    and gamma, and the rigid system does the same.

    alpha_f below 1. FEBio assembles the residual of a rigid node with the
    arm interpolated between the last state and the current one
    (FEResidualVector::Assemble), and the rigid terms would take alpha_f as
    the domains do. Built at alpha_f = 1 only."""
    unknowns = rigid_unknowns(model)
    if not unknowns:
        return []
    rows = []
    integration = [TimeIntegration.from_control(s.control) for s in model.steps]
    for name in unknowns:
        for step, ti in zip(model.steps, integration):
            if ti is not None and ti.alpha_f != 1.0:
                rows.append(
                    (
                        "analysis",
                        "DYNAMIC",
                        NOT_SUPPORTED,
                        f"step {step.id}: rigid body {name}",
                        f"alpha_f {ti.alpha_f:g} with a rigid body that has open components: built for alpha_f = 1 "
                        "only (FEBio takes the arm of a rigid node at the interpolated configuration)",
                    )
                )
    return rows


def part_nodal_mass(model, block, fields) -> tuple:
    """(entries, nodal mass) of one part of a rigid body with unknowns: the
    integral of the density times each shape function
    (rigid_parts.mass_properties, restricted to the part)."""
    from ..constraints.rigid_parts import _quadrature

    density = float(model.material(model.domain_of(block.name).material).params.get("density", 1.0))
    _, H, w = _quadrature(block, model.mesh.nodes, model)
    nodal = np.zeros(len(model.mesh.nodes))
    np.add.at(nodal, block.connectivity, density * np.einsum("eq,qn->en", w, H))
    nodes = np.unique(block.connectivity)
    return fields.entries_of("displacement", nodes), nodal[nodes]


def contact_support(record, model):
    """Coverage of one contact record, by its type."""
    known = None
    for module in (sliding_elastic, sticky, tied, tied_elastic):
        known = module.inspect_contact(record, model)
        if known is not None:
            break
    if known is None:
        known = inspect_contact(record, model)
    if known is not None and known[0] == IMPLEMENTED and record.type not in (sticky.TYPE, "contact potential"):
        # Carried for every term (System.constrained_matrix), and compared
        # with FEBio for the sticky interface (`st_grasp_free_arm`) and the
        # contact potential (`cp_strip_joined_block`); the other interfaces
        # are refused on such a body until each is compared.
        on_body = _surface_on_a_body_with_unknowns(record, model)
        if on_body:
            return NOT_SUPPORTED, on_body
    if known is not None and known[0] == IMPLEMENTED:
        # Nodes that a "rigid" condition of a step ties to such a body are
        # dependent entries in that step only, which no interface was
        # compared with FEBio on (the contact potential drops its force on
        # the nodes of a body, and would have to by step).
        on_body = _surface_on_a_body_with_unknowns(record, model, tied_in_a_step=True)
        if on_body:
            return NOT_SUPPORTED, on_body
    return known


def _surface_on_a_body_with_unknowns(record, model, tied_in_a_step: bool = False) -> str:
    """The reason a contact interface is refused for a rigid body with
    unknowns, or "". The nodes of such a body are dependent entries
    (assembly/reduction.py), and the stiffness a contact term keeps in a
    matrix of its own is carried to the entries of the body by the system
    (Reduction.transform). That is compared with FEBio for the sticky
    interface; an interface of another type with a surface on such a body
    is refused until it is (docs/design/rigid_bodies.md, section 6)."""
    unknowns = rigid_unknowns(model)
    if not unknowns:
        return ""
    names = model.mesh.surface_pair(record.attrs.get("surface_pair")) or ()
    names = [*names, record.attrs.get("surface")]
    bodies = body_nodes(model, list(unknowns))
    if tied_in_a_step:
        # Instead: the nodes a "rigid" condition of a step ties to the body.
        bodies = {}
        for tie in step_ties(model):
            if tie.material in unknowns:
                bodies[tie.material] = np.union1d(bodies.get(tie.material, np.zeros(0, np.int32)), tie.nodes)
    for name in names:
        surface = model.mesh.surfaces.get(name) if name else None
        if surface is None or not surface.facets:
            continue
        nodes = np.unique(np.concatenate(surface.facets))
        for body, of_body in bodies.items():
            if np.isin(nodes, of_body).any():
                if tied_in_a_step:
                    return (
                        f'surface {name!r} has nodes that a "rigid" condition of a step ties to rigid body '
                        f"{body!r}, which has unknowns: contact on such nodes is not built"
                    )
                return (
                    f"surface {name!r} is on rigid body {body!r}, which has unknowns: this interface is not yet "
                    "compared with FEBio on such a body"
                )
    edge = record.get("edgelist") if tied_in_a_step else None
    if edge is not None:
        try:
            nodes = np.unique(np.ravel(model.mesh.edge(str(edge))))
        except (KeyError, ValueError):
            nodes = np.zeros(0, np.int32)
        for body, of_body in bodies.items():
            if np.isin(nodes, of_body).any():
                return (
                    f'edge {str(edge)!r} has nodes that a "rigid" condition of a step ties to rigid body '
                    f"{body!r}, which has unknowns: contact on such nodes is not built"
                )
    return ""


def constraint_support(record, model):
    """Coverage of one record of a Constraints section: (status, note), or
    None for a constraint this run path does not know."""
    modules = (
        slide_line,
        edge_to_surface,
        edge_sliding,
        edge_to_surface_sliding,
        prestrain_constraint,
        node_distance,
        linear_constraint_set,
        rigid_wall,
        rigid_cylinder,
        nodal_tether,
    )
    for module in modules:
        known = module.inspect_constraint(record, model)
        if known is not None:
            if known[0] == IMPLEMENTED and record.get("edgelist") is not None:
                # Edge contact: the nodes a "rigid" condition of a step ties to
                # a body with unknowns are refused, as for contact_support.
                on_body = _surface_on_a_body_with_unknowns(record, model, tied_in_a_step=True)
                if on_body:
                    return NOT_SUPPORTED, on_body
            return known
    return None


#: The constraint types that may be declared in a step: activated when the
#: step starts, at the state it starts from, and not acting after it.
STEP_CONSTRAINTS = (node_distance.TYPE, linear_constraint_set.TYPE, edge_to_surface_sliding.TYPE, slide_line.TYPE)


def contact_records(model) -> list:
    """The contact interfaces of the model and of its steps."""
    return [record for record, _ in records_and_steps(model, "contact")]


def inspect_model(model, beams: str = "febio"):
    """The coverage report of this run path: what `build_system` can build.
    `beams` is the choice of the run (analysis/choices.py): with
    "invariant" the rows of the beam parts are those of that element."""
    check_choice("beams", beams)
    report = inspect(
        model,
        load_support=load_support,
        domain_support=domain_support,
        line_support=lambda model, block, dom: line_support(model, block, dom, beams),
        discrete_support=discrete_support,
        dynamic_support=dynamic_support,
        contact_support=contact_support,
        constraint_support=constraint_support,
        initial_support=initial.inspect_condition,
        several_steps=True,
        tied_rigid_nodes=True,
        rigid_body_unknowns=True,
        surface_conditions=True,
        deformation_conditions=True,
        linear_constraints=linear_constraints.inspect_condition,
        three_field_support=is_three_field,
        step_constraints=STEP_CONSTRAINTS,
    )
    for row in midpoint_rows(model) + beam_alpha_rows(model) + rigid_body_rows(model) + three_field_shell_rows(model):
        report.add(*row)
    return report


def select_domain(
    model,
    block,
    fields,
    directors,
    device,
    solids="dedicated",
    trusses="febio",
    truss_smoothing_strain=0.0,
    beams="febio",
):
    """The domain term for one element block.

    FEBio counterpart: FESolidDomainFactory, which picks the domain class
    from the element shape, the material class and the domain settings.

        quad4 shell   BrickDomain (warp.fem has no thick shell)
        tri3 shell    BrickDomain with the wedge's tables
        hex8 solid    BrickDomain, or FemSolidDomain with solids="warp.fem"
        penta6 solid  BrickDomain with the wedge's tables (warp.fem has no wedge)
        tet4 solid    BrickDomain with the tables of FEBio's one-point rule
                      (FE_TET4G1), or FemSolidDomain with solids="warp.fem"
        line2 truss   TrussDomain

    penta6, tri3 and three-field domains are further branches that return
    other Terms. Springs are not parts: `build_system` adds them from the
    Discrete section.
    """
    dom = model.domain_of(block.name)
    if rigid.is_geometry_rigid_part(model, block.name):
        return rigid.RigidGeometryPart(block.name)
    if dom.material in rigid_unknowns(model):
        # A part of a rigid body with unknowns: nothing of its own but the
        # mass a body force acts through (constraints/rigid_system.py).
        return rigid.RigidBodyPart(block.name, *part_nodal_mass(model, block, fields))
    if is_beam(model, block, dom):
        material = model.material(dom.material)
        if material.type == SUPERELASTIC_BEAM and is_invariant_beam(block, dom, beams):
            params, law, values, shape, points, _ = fiber_beam_material(material)
            return invariant_beam_domain.InvariantBeamDomain(
                block.name,
                model.mesh.nodes[block.connectivity],
                fields.entries_of("displacement", block.connectivity),
                fields.entries_of("rotation", block.connectivity),
                params,
                fields.count,
                device,
                law=law,
                law_params=values,
                shape=shape,
                points=points,
            )
        if material.type == SUPERELASTIC_BEAM:
            params, law, values, shape, points, _ = fiber_beam_material(material)
            return fiber_beam_domain.FiberBeamDomain(
                block.name,
                block.febio_type,
                model.mesh.nodes[block.connectivity],
                fields.entries_of("displacement", block.connectivity),
                fields.entries_of("rotation", block.connectivity),
                params,
                fields.count,
                device,
                law=law,
                law_params=values,
                shape=shape,
                points=points,
            )
        # FEElasticBeamMaterial: density 1 and everything else 0 unless given.
        defaults = dict.fromkeys(beam_domain.PARAMETERS, 0.0) | {"density": 1.0}
        params = [float(material.params.get(name, defaults[name])) for name in beam_domain.PARAMETERS]
        if is_invariant_beam(block, dom, beams):
            beam = invariant_beam_domain.InvariantBeamDomain(
                block.name,
                model.mesh.nodes[block.connectivity],
                fields.entries_of("displacement", block.connectivity),
                fields.entries_of("rotation", block.connectivity),
                params,
                fields.count,
                device,
            )
        else:
            beam = beam_domain.BeamDomain(
                block.name,
                block.febio_type,
                model.mesh.nodes[block.connectivity],
                fields.entries_of("displacement", block.connectivity),
                fields.entries_of("rotation", block.connectivity),
                params,
                fields.count,
                device,
            )
        # FEBio's load curves on the section (beam_domain.SectionCurves).
        beam.set_curves(
            {
                beam_domain.PARAMETERS.index(c.tag): model.load_controller(int(c.attrs["lc"]))
                for c in material.params.children
                if c.tag in beam_domain.PARAMETERS and c.attrs.get("lc")
            }
        )
        return beam
    if is_truss(block, dom):
        return build_truss_domain(model, block, fields, device, trusses, truss_smoothing_strain)
    three_field = is_three_field(model, block, dom)
    bound, _ = bind_material(model.material(dom.material), model, uncoupled=three_field)
    # Axes per element from <ElementData type="mat_axis">, where given.
    bound = with_element_axes(bound, model, block)
    conn = block.connectivity
    nodes = model.mesh.nodes
    if three_field and dom.kind == "SolidDomain":
        return with_augmentation(
            three_field_domain.ThreeFieldDomain(
                block.name,
                bound,
                nodes[conn],
                fields.entries_of("displacement", conn),
                fields.count,
                model,
                device,
                element=block.febio_type,
            ),
            dom,
        )
    if dom.kind == "SolidDomain":
        if block.febio_type == "penta6":
            # The six-node wedge on the dedicated kernel, with FEBio's six
            # points (FEPenta6G6): warp.fem has no wedge mesh. With a coupled
            # material FEBio runs it as "elastic-solid"; an uncoupled one,
            # which FEBio runs on the three-field domain, is refused by the
            # material binding.
            return BrickDomain(
                block.name,
                "elastic-solid",
                bound,
                nodes[conn],
                fields.entries_of("displacement", conn),
                fields.count,
                model,
                device,
                element="penta6",
            )
        if solids == "warp.fem":
            # hex8 or tet4 through warp.fem: the second implementation of
            # the same element, kept as the cross-check of the dedicated
            # kernels (tests/test_run_path_fem.py, tests/test_tet4_dedicated.py).
            return FemSolidDomain(
                block.name,
                block.febio_type,
                bound,
                nodes,
                conn,
                fields.entries_of("displacement"),
                fields.count,
                device,
            )
        X = nodes[conn]  # (E, 8, 3), or (E, 4, 3) for tet4
        emap = fields.entries_of("displacement", conn)
        febio_type = "elastic-solid"
        if block.febio_type == "tet4":
            # tet4 on the dedicated kernels, with FEBio's default rule of one
            # point (FE_TET4G1; elements/brick8.py, element_tables): what
            # gives a tet4 part FEBio's `tangent_scale`, material geometry at
            # the integration point and the strain outputs, as hex8 has them.
            return BrickDomain(block.name, febio_type, bound, X, emap, fields.count, model, device, element="tet4")
    else:
        # Shell as a brick: nodes 0..3 are the back face (X - d0, shell
        # displacement), nodes 4..7 the front face (X, displacement).
        front = nodes[conn]
        X = np.concatenate([front - directors[conn], front], axis=1)
        emap = np.concatenate(
            [
                fields.entries_of("shell displacement", conn),
                fields.entries_of("displacement", conn),
            ],
            axis=1,
        )
        febio_type = "elastic-shell"
    # quad4 as the brick of its two faces; tri3 as their wedge (FEShellTri3G6
    # has the points of FEPenta6G6).
    element = "penta6" if block.febio_type == "tri3" else "hex8"
    if three_field:
        # "three-field-shell" (FE3FieldElasticShellDomain), static steps only.
        return with_augmentation(
            three_field_domain.ThreeFieldDomain(
                block.name, bound, X, emap, fields.count, model, device, element=element, shell=True
            ),
            dom,
        )
    return BrickDomain(block.name, febio_type, bound, X, emap, fields.count, model, device, element=element)


def with_augmentation(term, dom):
    """A three-field domain with the augmented Lagrangian of its domain
    record (`laugon`, `atol`, `minaug`, `maxaug`; FEBio's defaults where
    not given)."""
    get = dom.params.get
    term.set_augmentation(
        int(float(get("laugon", 0))) != 0,
        float(get("atol", 0.01)),
        int(float(get("minaug", 0))),
        int(float(get("maxaug", 0))),
    )
    return term


# Loads this run path can build: FEBio type -> module with inspect_load and a Term.
LOADS = {
    pressure.TYPE: pressure,
    traction.TYPE: traction,
    nodal_load.TYPE: nodal_load,
    nodal_load.FORCE_TYPE: nodal_load,
    mass_damping.TYPE: mass_damping,
    body_force.TYPE: body_force,
    body_force.GENERIC_TYPE: body_force,
}


def load_support(record, model):
    """Coverage of one load record, for the coverage report."""
    module = LOADS.get(record.type)
    if module is mass_damping and not is_dynamic(model):
        return NO_EFFECT, "static analysis"
    return module.inspect_load(record, model) if module is not None else None


def select_load(record, model, fields, directors, device, domains=None):
    """The term for one load record (FEBio: the FEModelLoad class by type).
    domains: the domain term of each part by name, for a body load."""
    if record.type in (body_force.TYPE, body_force.GENERIC_TYPE):
        if domains is None:
            raise ValueError(f"load {record.type!r}: a body load needs the domain terms of the parts (domains)")
        return body_force.BodyForce(record, model, fields, domains, device)
    if record.type in (nodal_load.TYPE, nodal_load.FORCE_TYPE):
        return nodal_load.NodalLoad(record, model, fields, directors, device)
    if record.type == traction.TYPE:
        return traction.TractionLoad(record, model, fields, directors, device)
    return pressure.PressureLoad(record, model, fields, directors, device)


def beam_retry_note(system) -> str:
    """What to add to the message of a time step that failed in every retry
    when a linear-beam part keeps what failed attempts left (FEBio's rule,
    `beam_retry="febio"`), or "". Not FEBio's message."""
    names = [t.name for t in system.terms if isinstance(t, beam_domain.BeamDomain) and t.retry_history == "febio"]
    if not names:
        return ""
    return (
        f"The points of the linear-beam part(s) {', '.join(names)} keep the rotation and the curvature a failed "
        "attempt left, as in FEBio, and a retry that starts from them may not converge where the first attempt "
        'nearly did. build_system(model, beam_retry="restored") returns them to the last converged state'
    )


#: A first increment at most this fraction of the displacement is round-off:
#: the time step started at rest (`at_rest_note`).
AT_REST = 1e-12


def at_rest(err) -> bool:
    """Whether a failed attempt ended in max_refs with its first increment at
    round-off against the displacement it started from (solvers/nonlinear/
    newton.py, the reformation limit, which records both norms)."""
    increment = getattr(err, "first_increment", None)
    norm = getattr(err, "displacement_norm", None)
    return increment is not None and norm is not None and norm > 0 and increment <= AT_REST * norm


def at_rest_note(attempts: list) -> str:
    """What to add to the message of a time step that failed when every
    attempt at it ended in max_refs at rest, or "". Not FEBio's message.

    At rest the residual is round-off and so is every increment; the
    relative tests (dtol, etol, rtol) compare round-off with round-off and
    are met only by chance, and FEBio's absolute test, min_residual, is the
    one that ends such a time step (tests/test_idle_dynamic_step.py). The
    convergence tests are FEBio's, unchanged (docs/design/run_path.md,
    section 3, "A time step at rest")."""
    if not attempts or not all(attempts):
        return ""
    return (
        "The model was at rest when the time step began: the first increment of every attempt was at round-off "
        "against the displacement, and the relative convergence tests cannot be met there. End the step when the "
        "motion ends, set a min_residual above the round-off of the residual, or ramp a load to the end of the step"
    )


def build_system(
    model,
    device=None,
    solids: str = DEFAULTS["solids"],
    contact: str = DEFAULTS["contact"],
    contact_step_limit: str = DEFAULTS["contact_step_limit"],
    springs: str = DEFAULTS["springs"],
    spring_smoothing_length: float | None = None,
    trusses: str = DEFAULTS["trusses"],
    truss_smoothing_strain: float | None = None,
    damping_tangent: str = DEFAULTS["damping_tangent"],
    slide_line_tangent: str = DEFAULTS["slide_line_tangent"],
    nonlinear: str = DEFAULTS["nonlinear"],
    material_tangent: str = DEFAULTS["material_tangent"],
    beam_retry: str = DEFAULTS["beam_retry"],
    beams: str = DEFAULTS["beams"],
    edge_contact: str = DEFAULTS["edge_contact"],
    line_search: str = DEFAULTS["line_search"],
    contact_pattern: str = DEFAULTS["contact_pattern"],
    rest_length: dict | None = None,
) -> System:
    """Check coverage, then build the field table and the term list.

    Raises CoverageError, carrying the report, if the model needs a feature
    that is not supported. The coverage rules are those of the fixture
    (analysis/static.py), extended by what this run path adds.

    Where this code has a form of its own beside FEBio's, one argument per
    area chooses, with FEBio's behavior as one of its values
    (analysis/choices.py lists them; `build_system(model, **FEBIO)` gives
    FEBio's in every area):

    solids: "dedicated" (the default: hex8 and tet4 on the kernels of
    elements/brick_domain.py, tet4 with FEBio's one-point rule) or
    "warp.fem" (hex8 and tet4 through warp.fem, the second implementation
    that cross-checks the first). penta6 and the shells are dedicated only.
    contact: "febio-dev" (the default: the interfaces as the input has them.
    A `contact potential` runs FEBio's law as on FEBio develop since commit
    95d1998a, with weights of the reference surface, and a `smooth contact
    potential`, a type of this code, the smooth form), "febio-4.13" (the
    same as FEBio 4.13.0 has it, for the stored references: weights of the
    current surface, and `R0_min` a test of the element pair only, where the
    default also leaves out a point pair closer than it) or "smooth" (every contact
    potential of the input as the smooth form, the one of the preset of
    this code and the one for gradients; contact/in_run.py, TIERS). The
    smooth form is not FEBio's model: the coverage report has a row for
    each interface that runs it.
    contact_step_limit: "febio" (the default: no limit for FEBio's
    interfaces, where the line search decides the step as in FEBio; the
    smooth form keeps its limit) or "R_out" (for every contact potential,
    a step in which a node moves farther than R_out in one iterate is
    rejected and cut).
    springs: "febio" (the springs as the input has them, the default) or
    "smooth" (every tension-only spring with the corner at its slack length
    rounded over `spring_smoothing_length`, a length in the units of the
    input, which must then be given; elements/line_builders.py,
    SPRING_MODES). For optimization. Not FEBio's model: the coverage report
    lists the springs it changes and by how much the force can differ.
    trusses: "febio" (the trusses as the input has them, the default: FEBio's
    linear truss carries compression), "tension-only" (every linear truss
    part carries nothing below a stretch of 1, as a chord does) or "smooth"
    (the same with the corner rounded over `truss_smoothing_strain`, a
    logarithmic strain, which must then be given; for optimization);
    elements/line_builders.py, TRUSS_MODES. Not FEBio's model: the coverage
    report lists the parts it changes.
    damping_tangent: "febio" (the default: FEBio's stiffness since its
    commit 95263fa, C gamma / (beta dt), times alpha_f on solids and shells
    and not on trusses, and added in a static step too), "exact" (the
    derivative of the mass damping force on every domain; the preset of
    this code) or "febio-4.13" (the stiffness of FEBio through 4.13.0,
    which reproduces the iteration counts of that version);
    System.damping_tangent. The adjoint always has the derivative.
    slide_line_tangent: "exact" (the default: the second derivative of the
    energy of a slide-line constraint, FEBio's stiffness since its commit
    e71ed38) or "febio-4.13" (the stiffness of FEBio through 4.13.0);
    SlideLine.tangent. The adjoint always has the exact one.
    nonlinear: the strategy of the Newton loop, which `run` follows.
    "input" (the default: what the input asks in `qn_method`, as FEBio runs
    it: BFGS or Broyden updates between reformations with FEBio's rules,
    which gives FEBio's iteration counts and so the step sizes of its
    automatic time stepper), "newton" (full Newton, the tangent reformed in
    every iteration, whatever the input asks) or "reuse" (full Newton with
    the linear solver "cudss-reuse"). solvers/nonlinear/newton.py. The converged states agree
    within the convergence tolerances, and the adjoint is the same for all.
    material_tangent: "febio" (the default: FEBio's tangent, which adds the
    term of a material's `tangent_scale`, isotropic Lee-Sacks, where the
    input states one; without it the value is 1 and the two are one) or
    "exact" (the derivative of the stress in the tangent of the iteration,
    whatever the input states). It is independent of `nonlinear`:
    any strategy runs with either tangent. BrickDomain.apply_tangent_scale. The
    converged states agree within the convergence tolerances, and the
    adjoint always has the exact tangent. Solids through warp.fem (hex8
    and tet4 with solids="warp.fem") have the exact tangent only; the
    coverage report says so where a material sets `tangent_scale`.
    beam_retry: "febio" (the default: after a failed time step the points
    of a linear-beam part keep the rotation and the curvature the failed
    attempt left, as in FEBio, which does not write them to its dump) or
    "restored" (they return to the last converged state). Iterates, time
    steps and the nodal rotations after a retry differ; the displacements
    of the converged states agree in the cases measured, which bend in one
    plane. BeamDomain.retry_history.
    beams: "febio" (the default: the beam parts as the input has them,
    FEBio's linear-beam unless the input names the invariant-beam domain)
    or "invariant" (every line2 part with a beam material as the
    invariant-beam of this code, the frame of the preset of this code; a
    line3 part keeps FEBio's element). Not FEBio's element: the coverage
    report has a row for each part it changes
    (elements/invariant_beam_domain.py; docs/design/beams.md, section 12).
    edge_contact: "febio" (the default: FEBio's `edge-to-surface sliding
    contact`, contact/edge_to_surface_sliding.py) or "closest" (each such
    interface as this code's `edge-to-surface sliding`,
    contact/edge_sliding.py: the closest point of the surface, a force that
    turns continuously across facet edges, the exact tangent; the preset of
    this code). Not FEBio's interface: the coverage report has a row for
    each interface it changes (docs/design/beams.md, 'Robustness').
    line_search: "febio" (the default: FEBio's line search, FELineSearch)
    or "bracket" (where the full step overshoots, so that the work along it
    changes sign, the root of the work is bracketed:
    solvers/nonlinear/newton.py, bracket_line_search) or "edge-contact"
    (the preset of this code: "bracket" in a model with an edge-to-surface
    sliding contact, "febio" in any other; `system.line_search` is the one
    in use). The step length only: the converged states and the adjoint are
    those of the model.
    contact_pattern: "pairs" (the default: the blocks of the pairs in hand,
    as FEBio assembles them), "neighbours" (the same values on a wider
    pattern, for the linear solver "cudss-lazy": contact/pattern.py) or "near"
    (wider still, built only when that solver makes a new analysis). Either
    form of the edge-to-surface sliding contact; the same matrix and run.

    rest_length: rest lengths of trusses and springs other than their node
    distances, as {truss part name or discrete set name: one length per
    element, or one number}. Not a FEBio input (FEBio takes the length from
    the reference node positions); for a chord made longer or shorter
    without moving a node. The coverage report has a row for each part or
    set it changes, and says what the outputs then mean
    (elements/line_builders.py, set_rest_lengths).

    `system.choices` holds the values in use, and
    `analysis.choices.describe(system.choices)` prints them.
    """
    chosen = dict(
        solids=solids,
        contact=contact,
        contact_step_limit=contact_step_limit,
        springs=springs,
        trusses=trusses,
        damping_tangent=damping_tangent,
        slide_line_tangent=slide_line_tangent,
        nonlinear=nonlinear,
        material_tangent=material_tangent,
        beam_retry=beam_retry,
        beams=beams,
        edge_contact=edge_contact,
        line_search=line_search,
        contact_pattern=contact_pattern,
    )
    for argument, value in chosen.items():
        check_choice(argument, value)
    if springs == "smooth" and (spring_smoothing_length is None or spring_smoothing_length < 0.0):
        raise ValueError(
            'springs="smooth" needs spring_smoothing_length: the length, in the units of the input, over which '
            "the corner of a tension-only spring is rounded (0 gives FEBio's law)"
        )
    if springs == "febio" and spring_smoothing_length is not None:
        raise ValueError('spring_smoothing_length has no effect without springs="smooth"')
    if trusses == "smooth" and (truss_smoothing_strain is None or truss_smoothing_strain < 0.0):
        raise ValueError(
            'trusses="smooth" needs truss_smoothing_strain: the logarithmic strain over which the corner of a '
            "tension-only truss is rounded (0 gives the tension-only law)"
        )
    if trusses != "smooth" and truss_smoothing_strain is not None:
        raise ValueError('truss_smoothing_strain has no effect without trusses="smooth"')
    report = inspect_model(model, beams)
    if not report.runnable:
        raise CoverageError(report)
    for row in truss_mode_report(model, trusses, float(truss_smoothing_strain or 0.0)):
        report.add(*row)
    if springs == "smooth":
        for row in smooth_spring_report(model, float(spring_smoothing_length)):
            report.add(*row)
    # A choice that is not FEBio's, where it applies to this model, is said
    # in the report.
    # Only for the contact potential: the argument does not apply to another
    # kind of interface. An interface of a step counts too. (An interface the
    # input itself names as the smooth type has its row from `inspect_model`.)
    if contact != FEBIO["contact"]:
        for record in contact_records(model):
            if record.type != POTENTIAL_TYPE:
                continue
            if contact == FEBIO_4_13["contact"]:
                what = (
                    ": FEBio's law through 4.13.0, with weights of the current surface that are not differentiated, "
                    "for the stored references and the iteration counts of that version. FEBio uses weights of the "
                    "reference surface since its commit 95d1998a; for that law: "
                )
            else:
                what = (
                    f': run as "{SMOOTH_POTENTIAL_TYPE}", the smooth form of the law, not FEBio\'s model (no normal '
                    "test w_tol, reference weights, contact points by facet size). For FEBio's contact potential: "
                )
            report.add(
                "contact",
                record.type,
                IMPLEMENTED,
                record.name or record.attrs.get("surface_pair", ""),
                f'contact="{contact}"'
                + (" (the default)" if contact == DEFAULTS["contact"] else "")
                + what
                + f'build_system(model, contact="{FEBIO["contact"]}")',
            )
    if damping_tangent != FEBIO["damping_tangent"] and is_dynamic(model) and mass_damping.damping_by_part(model):
        report.add(
            "load",
            mass_damping.TYPE,
            IMPLEMENTED,
            "Newton tangent",
            f'damping_tangent="{damping_tangent}"'
            + (" (the default)" if damping_tangent == DEFAULTS["damping_tangent"] else "")
            + (
                ": the stiffness of FEBio through 4.13.0, for the iteration counts of that version. The same "
                "solution as with FEBio's stiffness since its commit 95263fa, which takes fewer iterations: "
                if damping_tangent == FEBIO_4_13["damping_tangent"]
                else ": not FEBio's stiffness (FEBio leaves alpha_f out on trusses and adds a stiffness in a static "
                "step). The same solution; the iteration counts can differ from FEBio's: "
            )
            + f'build_system(model, damping_tangent="{FEBIO["damping_tangent"]}")',
        )
    if (
        damping_tangent == FEBIO_4_13["damping_tangent"]
        and not is_dynamic(model)
        and mass_damping.damping_by_part(model)
    ):
        # FEBio asks every active body load for its stiffness whatever the
        # analysis type, so mass damping adds C M / dt to the tangent of a
        # static step although its force is zero there. With a dynamic step
        # in the model the system has the mass and does the same
        # (System.tangent). A model whose steps are all static has no mass
        # here, so its tangent is without that part.
        report.add(
            "load",
            mass_damping.TYPE,
            NO_EFFECT,
            "Newton tangent",
            'damping_tangent="febio-4.13" in a model without a dynamic step: FEBio adds the stiffness of mass damping '
            "to the tangent of a static step, which is not built here without the mass. The same solution; "
            "iteration counts can differ from FEBio's",
        )
    if (
        damping_tangent not in (FEBIO_4_13["damping_tangent"], FEBIO["damping_tangent"])
        and mass_damping.damping_by_part(model)
        and any(str(s.control.get("analysis", "STATIC")).upper() != "DYNAMIC" for s in model.steps)
    ):
        # The derivative of the damping force is zero in a static step, and
        # that is what "exact" adds; "febio" adds FEBio's stiffness there. FEBio, before and after that commit, adds
        # the stiffness of the load there too: on sh_two_step_pressure its static
        # step takes 54 iterations at e71ed38 and 33 here, to the same state.
        report.add(
            "load",
            mass_damping.TYPE,
            NO_EFFECT,
            "Newton tangent, static step",
            f'damping_tangent="{damping_tangent}": in a static step the damping force is zero and nothing is added '
            "to the tangent. FEBio adds the stiffness of the load there too. The same solution; the iteration "
            "counts of a static step can differ from FEBio's",
        )
    # Each step has its own solver settings (FEBio: its own solver object).
    every_step = [NewtonSettings.from_record(step.control.child("solver")) for step in model.steps]
    for settings in every_step:
        if nonlinear == "input" and settings.qn_method not in QN_METHODS:
            raise NotImplementedError(
                f'nonlinear="input": qn_method "{settings.qn_method}" is not built (built: {", ".join(QN_METHODS)}). '
                'To run the input with full Newton instead: build_system(model, nonlinear="newton")'
            )
    # The first step that asks for updates between reformations, if any: one
    # row in the report says what this run does instead.
    asks = [s for s in every_step if s.max_ups > 0 or s.qn_method == "modified Newton"]
    settings = asks[0] if asks else every_step[0]
    if nonlinear != FEBIO["nonlinear"] and asks:
        # The input asks for updates between reformations, and this run
        # reforms in every iteration.
        report.add(
            "solver setting",
            "qn_method",
            IMPLEMENTED,
            "Newton strategy",
            f'nonlinear="{nonlinear}"'
            + (" (the default)" if nonlinear == DEFAULTS["nonlinear"] else "")
            + f": full Newton, where the input asks for {settings.qn_method}"
            + (f" with max_ups {settings.max_ups}" if settings.max_ups > 0 else "")
            + ". "
            "The same solution within the convergence tolerances; iteration counts and automatic step sizes "
            'can differ. For what the input asks, FEBio\'s iteration path: nonlinear="input"',
        )
    device = wp.get_device(device)
    fields = build_field_table(model)
    directors = shell_directors(model)
    terms = [
        select_domain(model, b, fields, directors, device, solids, trusses, float(truss_smoothing_strain or 0.0), beams)
        for b in model.mesh.blocks
    ]
    # Springs of the Discrete section: one term per spring law in use.
    terms += build_discrete_domains(model, fields, device, springs, float(spring_smoothing_length or 0.0))
    # Reference density of each part (FEBio: FEElasticMaterial::Density, 1
    # unless the input gives it): for the mass of a dynamic step and for a
    # body force, which acts in a static step too.
    domains = {}
    for term, block in zip(terms, model.mesh.blocks):
        if isinstance(term, rigid.RigidBodyPart):
            domains[block.name] = term  # carries a body force to its body
            continue
        if isinstance(term, rigid.FixedRigidPart):
            continue  # no mass: the body is fixed, or placed by the input
        material = model.material(model.domain_of(block.name).material)
        term.density = float(material.params.get("density", 1.0))
        domains[block.name] = term
    # The loads of the model and of every step. Activity by step is set here,
    # on what a builder returns, and nowhere else: the builders are not told
    # about steps (docs/design/steps.md, section 8).
    for record, steps in records_and_steps(model, "load"):
        if record.type == mass_damping.TYPE:
            continue  # not a term: applied through the mass blocks, below
        terms.append(select_load(record, model, fields, directors, device, domains))
        terms[-1].steps = steps
    # Contact interfaces, after the domains and loads as in FEBio's solver.
    for record, steps in records_and_steps(model, "contact"):
        if record.type == sliding_elastic.TYPE:
            terms.append(sliding_elastic.term(record, model, fields, device))
            terms[-1].steps = steps
            continue
        if record.type == sticky.TYPE:
            terms.append(sticky.term(record, model, fields, device))
            terms[-1].steps = steps
            continue
        if record.type == tied.TYPE:
            terms.append(tied.TiedNodeOnFacet(record, model, fields, device))
            terms[-1].steps = steps
            continue
        if record.type == tied_elastic.TYPE:
            terms.append(tied_elastic.TiedElastic(record, model, fields, device))
            terms[-1].steps = steps
            continue
        terms.append(ContactPotentialInRun(record, model, fields, device, tier=tier_of(record, contact)))
        terms[-1].steps = steps
        if steps is not None and 0 not in steps:
            continue  # it does not act at time zero
        # A look at the undeformed state: pairs that act there mean surfaces
        # that start in contact, or an exclusion rule that does not fit the
        # input. Either is said in the report.
        at_rest = terms[-1].pairs_in_reference_state()
        if at_rest:
            report.add(
                "contact",
                record.type,
                IMPLEMENTED,
                terms[-1].name,
                f"{at_rest} point pairs are within R_out in the undeformed configuration and act from time zero: "
                "the surfaces start in contact, or pairs within one surface are not excluded (R0_min, exclude_neighbors)",
            )
    # Nonlinear constraints of the Constraints section (FEBio: FENLConstraint,
    # which the solver takes after the contact interfaces).
    augmentations = []
    for section in model.other_sections:
        if section.tag == "Constraints":
            for r in section.children:
                if r.type in prestrain_constraint.TYPES:
                    # No force of its own: an update of the prestrain after
                    # a converged step (System.augmentations).
                    constraint = prestrain_constraint.build(r, model, terms, device)
                    if constraint is not None:
                        augmentations.append(constraint)
                if r.type == edge_sliding.TYPE:
                    terms.append(edge_sliding.EdgeSliding(r, model, fields, device))
                    terms[-1].pattern = contact_pattern
                if r.type in edge_to_surface.TYPES:
                    tier = edge_to_surface.tier_of(r, contact)
                    terms.append(edge_to_surface.EdgeToSurfacePotential(r, model, fields, device, tier=tier))
                if r.type == rigid_wall.TYPE:
                    terms.append(rigid_wall.RigidWall(r, model, fields, device))
                if r.type == rigid_cylinder.TYPE:
                    terms.append(rigid_cylinder.RigidCylinder(r, model, fields, device))
                if r.type == nodal_tether.TYPE:
                    terms.append(nodal_tether.NodalTether(r, model, fields, device))
    # The node distance, the linear constraint set, FEBio's edge-to-surface
    # sliding contact and the slide line (FEDistanceConstraint,
    # FELinearConstraintSet, FEEdgeToSurfaceSlidingContact,
    # FESlideLineConstraint), at the top level or declared in a step: with the
    # steps in which each acts (model/activity.py).
    for r, steps in records_and_steps(model, "constraint"):
        made = None
        if r.type == edge_to_surface_sliding.TYPE and edge_contact == "closest":
            made = edge_sliding.EdgeSliding.from_febio_form(r, model, fields, device)
            # The coverage row of the interface says what runs: this code's
            # interface in place of FEBio's (one row, not two).
            note = (
                'edge_contact="closest": run as the edge-to-surface sliding of this code (the closest point of the '
                "surface: a force that turns continuously across a valley between facets, the exact tangent; radius "
                f"0, reach {made._reach:.4g}; search_tol, seg_up and search_radius not read). Not FEBio's interface: "
                'edge_contact="febio"'
            )
            rows = [
                e
                for e in report.entries
                if e.febio_name == r.type and (e.where == made.name or e.where.endswith(f": {made.name}"))
            ]
            for e in rows:
                # What FEBio's row says of rigid nodes holds for this form too;
                # its remarks on FEBio's parameters do not.
                kept = [part for part in e.note.split("; ")[1:] if "rigid body" in part]
                e.note = "; ".join([note, *kept])
            if not rows:
                report.add("contact", r.type, IMPLEMENTED, made.name, note)
        elif r.type == edge_to_surface_sliding.TYPE:
            made = edge_to_surface_sliding.EdgeToSurfaceSliding(r, model, fields, device)
        elif r.type == node_distance.TYPE:
            made = node_distance.NodeDistance(r, model, fields, device)
        elif r.type == linear_constraint_set.TYPE:
            made = linear_constraint_set.LinearConstraintSet(r, model, fields, device)
        elif r.type == slide_line.TYPE:
            cls = slide_line.SlideLineAugmented if slide_line.augmented(r) else slide_line.SlideLine
            made = cls(r, model, fields, device)
            made.tangent = slide_line_tangent
            if slide_line_tangent != FEBIO["slide_line_tangent"]:
                report.add(
                    "constraint",
                    r.type,
                    IMPLEMENTED,
                    made.name,
                    f'slide_line_tangent="{slide_line_tangent}"'
                    + (" (the default)" if slide_line_tangent == DEFAULTS["slide_line_tangent"] else "")
                    + ": the stiffness of FEBio through 4.13.0, for the iteration counts of that version. "
                    "The same solution as with FEBio's stiffness since its commit e71ed38, which takes "
                    f'fewer iterations: build_system(model, slide_line_tangent="{FEBIO["slide_line_tangent"]}")',
                )
        if made is not None:
            if hasattr(made, "pattern"):
                made.pattern = contact_pattern
            made.steps = steps
            terms.append(made)
    if rest_length:
        set_rest_lengths(terms, rest_length)
        for row in rest_length_rows(terms):
            report.add(*row)
    rigid_bodies = None
    if fields.bodies:
        # Rigid bodies with unknowns: one term for all of them, which also
        # owns the dependent entries (their nodes).
        rigid_bodies = rigid_system.RigidSystem(model, fields, device)
        # The contact potentials put no force on the nodes of these bodies,
        # as in FEBio (contact/in_run.py, add_force_off_rigid_nodes).
        for term in terms:
            if isinstance(term, (ContactPotentialInRun, edge_to_surface.EdgeToSurfacePotential)):
                term.rigid_node_entries = rigid_bodies.node_entry
        terms.append(rigid_bodies)
        # The reaction of the bodies is taken at every residual where a load
        # reads it, and where the output asks for it (`rigid force`, Fx ...).
        from ..output.rigid_data import needs_reaction

        rigid_bodies._uses_reaction = rigid_bodies._uses_reaction or needs_reaction(model)
        # The `rigid lock` connectors between them (constraints/rigid_lock.py),
        # after the rigid system, which takes the reaction of the bodies first.
        # Its bodies have unknowns, which the coverage report refuses where
        # alpha_f is below 1, and so the lock as well.
        # The `rigid revolute joint` connectors are the same term with their
        # own angle (constraints/rigid_revolute.py).
        for lock in rigid_locks(model):
            kind = (
                rigid_revolute.RigidRevoluteJointTerm
                if isinstance(lock, RigidRevoluteJoint)
                else rigid_lock.RigidLockTerm
            )
            made = kind(lock, rigid_bodies, device)
            made.steps = lock.steps
            terms.append(made)
    # Linear constraints of the Boundary section (FELinearConstraint): the
    # owner of the system's table of dependent entries. The coverage report
    # refuses a model that has both (one table per system).
    eliminated = None
    if linear_constraints.records(model):
        eliminated = linear_constraints.LinearConstraints(model, fields, device)
        terms.append(eliminated)
    system = System(model, fields, terms, device)
    if rigid_bodies is not None:
        system.rigid = rigid_bodies
        system.rigid.system = system
        system.set_reduction(system.rigid.reduction)
    elif eliminated is not None:
        system.set_reduction(eliminated.reduction)
    if system.reduction is not None:
        for term in terms:
            if hasattr(term, "pattern"):
                term.pattern = effective_pattern(term.pattern, True)
    #: What the Newton loop calls after a converged iteration (FEBio's
    #: augmentations): the prestrain constraints of the input.
    system.augmentations = augmentations
    system.report = report
    system.springs = springs
    system.choices = chosen
    #: The line search the Newton loop uses: the choice, with "edge-contact"
    #: resolved on this model (analysis/choices.py, line_search_in_use).
    system.line_search = line_search_in_use(
        line_search, (r.type for family in ("contact", "constraint") for r, _ in records_and_steps(model, family))
    )
    system.damping_tangent = damping_tangent
    system.nonlinear = nonlinear
    #: The linear solve the system is run with, where a caller set one up
    #: (choices.LinearSettings: a linear preset of the command line or a
    #: tool); `run` checks its arguments against it and names it in its log.
    system.linear_settings = None
    # The step limit of the contact potentials (a rule of this code, row 6 of
    # docs/design/deviations.md): each interface has its own, on for the
    # smooth form and off for FEBio's; "R_out" turns it on for all.
    if contact_step_limit == "R_out":
        for term in terms:
            if hasattr(term, "step_rule"):
                term.step_rule = True
    # What a linear-beam part starts a retried time step from (BeamDomain.
    # retry_history; docs/design/deviations.md, section 0). FEBio's: what
    # the failed attempt left. The strain-invariant beam is not FEBio's
    # element and has its own history (PointHistory).
    for term in terms:
        if isinstance(term, beam_domain.BeamDomain):
            term.retry_history = beam_retry
            if beam_retry != FEBIO["beam_retry"]:
                report.add(
                    "element",
                    beam_domain.TYPE,
                    IMPLEMENTED,
                    term.name,
                    f'beam_retry="{beam_retry}": after a failed time step the points of this part return to the '
                    "last converged state. FEBio keeps what the failed attempt left: after a retry its iterates "
                    "and time steps differ, and so do the nodal rotations of the part; the displacements agreed in the "
                    "cases measured (bending in one plane). "
                    f'For FEBio\'s: build_system(model, beam_retry="{FEBIO["beam_retry"]}")',
                )
    # FEBio's `tangent_scale` (isotropic Lee-Sacks) changes the tangent Newton
    # gets and not what Newton converges to. It is applied with
    # material_tangent="febio", the default, and not with "exact"
    # (docs/design/deviations.md, row 3). Where a model has the setting and
    # a part does not get it, the report says so: by choice, or because the
    # domain cannot apply it.
    for term in terms:
        scale = float(getattr(getattr(term, "material", None), "tangent_scale", 1.0))
        if hasattr(term, "apply_tangent_scale"):
            term.apply_tangent_scale = material_tangent == "febio"
            if not term.apply_tangent_scale and term.tangent_scale != 1.0:
                report.add(
                    "material parameter",
                    "tangent_scale",
                    IMPLEMENTED,
                    term.name,
                    f'material_tangent="{material_tangent}"'
                    + (" (the default)" if material_tangent == DEFAULTS["material_tangent"] else "")
                    + f": tangent_scale {term.tangent_scale:g} is not applied; the exact tangent is used. The same "
                    "solution within the convergence tolerances; iteration counts and automatic step sizes can "
                    'differ. For FEBio\'s iteration path: build_system(model, material_tangent="febio")',
                )
        elif scale != 1.0:
            report.add(
                "material parameter",
                "tangent_scale",
                NO_EFFECT,
                term.name,
                f"tangent_scale {scale:g} is not applied in this part, whatever material_tangent is: solids through "
                'warp.fem (hex8 and tet4 with solids="warp.fem") have the exact tangent only. The same solution '
                "within the convergence tolerances; iteration counts and automatic step sizes can differ from FEBio's",
            )
    if is_dynamic(model):
        # The mass of every term and the mass damping coefficients, once
        # (analysis/dynamics.py).
        for term, block in zip(terms, model.mesh.blocks):
            if term.mass_coefficients() is None:
                # Every domain of a part gives its mass today; kept for one
                # that is added before its mass.
                raise NotImplementedError(
                    f"part {block.name!r}: the mass of this domain is not built, so it cannot run in a dynamic step"
                )
        # Each step has its own time integration, or none if it is static
        # (FESolidSolver2::Init reads the analysis type of the step). The
        # mass is that of the model and is collected once.
        per_step = [TimeIntegration.from_control(step.control) for step in model.steps]
        system.set_dynamics(next(ti for ti in per_step if ti is not None), mass_damping.damping_loads(model))
        system.step_time_integration = per_step
    for term in terms:
        if isinstance(term, beam_domain.BeamDomain):
            term.system = system  # for the time integration of a dynamic step
    system.set_step(0)
    return system


def _surface_owners(system: System) -> dict:
    """Surface name -> the contact term whose surface FEBio's outputs find
    under that name, or None where that surface is not a contact surface.

    FEBio makes a surface for every feature that names one, in the order it
    reads them: the Boundary, Loads and Contact sections of the model, then
    those of each step (a surface load before a contact interface, as the
    sections come in a FEBio 4 file), and FEMesh::FindSurface returns the
    first of a name. A contact interface is matched to its term by its name
    (or its surface pair where it has none): the k-th interface of a name to
    the k-th contact term of that name, in the order both are made, or to
    the first where there are fewer terms of the name than interfaces. Names
    no record gives are left to the term that has them.

    By name alone (the first term of the name for every interface), a second
    interface of one name on a surface pair of its own gave its surfaces to
    the first interface, which has no values on them, and they had none.
    FEBio finds the values of a surface through the interface that made it.
    Several interfaces of one name on one surface pair (one per step, as
    FEBio Studio writes the mini clip) are matched as before: the surfaces
    go to the first of them, the first claim of a surface name."""
    cached = getattr(system, "_owners_of_surfaces", None)
    if cached is not None:
        return cached
    model = system.model
    claims = []
    seen = {}  # interface name -> how many interfaces of the name came before
    for section in [(model.boundary, model.loads, model.contact)] + [
        (s.boundary, s.loads, s.contact) for s in model.steps
    ]:
        boundary, loads, contact = section
        for r in list(boundary) + list(loads):
            if r.attrs.get("surface"):
                claims.append((r.attrs["surface"], None))
        for r in contact:
            interface = r.name or r.attrs.get("surface_pair", "")
            k = seen.get(interface, 0)
            seen[interface] = k + 1
            for name in model.mesh.surface_pair(r.attrs.get("surface_pair")) or ():
                claims.append((name, (interface, k)))
    by_name = {}
    contact_terms = [t for t in system.all_terms if getattr(t, "element_type", "") == "contact"]
    for term in contact_terms:
        by_name.setdefault(getattr(term, "name", None), []).append(term)

    def term_of(interface, k):
        terms = by_name.get(interface)
        return None if not terms else terms[k] if k < len(terms) else terms[0]

    owners = {}
    for surface, interface in claims:
        if surface not in owners:
            owners[surface] = None if interface is None else term_of(*interface)
    for term in contact_terms:
        for name in getattr(term, "surface_names", ()) or ():
            owners.setdefault(name, term)
    system._owners_of_surfaces = owners
    return owners


def collect(system: System, state: State, iterations: int = 0, initial: bool = False) -> StateResult:
    """Copy one state to the host in the form the writers use.

    ``initial`` marks the state at time zero, which FEBio writes before the
    first step activates its own interfaces."""
    fields = system.fields
    u = state.u.numpy()
    out = StateResult(
        time=state.time,
        displacement=u[fields.entries_of("displacement")],
        iterations=iterations,
    )
    # FEBio's nodal data "R" (log data Rx, Ry, Rz; plot variable "reaction
    # forces"): minus the internal force at every component that is free or
    # prescribed (FESolidSolver2::Residual takes it after InternalForces),
    # and zero at fixed components, which have no equation in FEBio. The
    # terms' data is current, since a converged step ends with an update.
    internal = wp.zeros(system.n, dtype=wp.vec3d, device=system.device)
    for term in system.terms:
        if term.internal:
            term.residual(state, None, internal)  # adds minus the internal force
    # A linear constraint boundary condition carries what lands on a parent
    # to its children, and its parent has no equation, as in FEBio
    # (constraints/linear_constraints.py, `carry_reaction`).
    for term in system.terms:
        carry = getattr(term, "carry_reaction", None)
        if carry is not None:
            carry(internal)
    reaction = internal.numpy() * (fields.bc != FIXED)
    prescribed = fields.bc == PRESCRIBED
    if prescribed.any():
        # FEBio counts what it assembles through FEResidualVector::Assemble
        # at a prescribed component (m_Fr[-I - 2] -= fe[i]): a body force
        # (loads/body_force.py), in a static step as in a dynamic one, and
        # the force of the terms that say so (`counts_in_reaction`: the
        # edge-to-surface sliding of either form). FEBio's other contact
        # interfaces go through it too and are not counted here yet
        # (deviations.md, section 4).
        body = wp.zeros(system.n, dtype=wp.vec3d, device=system.device)
        for term in system.terms:
            if getattr(term, "counts_in_reaction", False):
                term.residual(state, None, body)
        reaction[prescribed] += body.numpy()[prescribed]
    if system.time_integration is not None and state.a_mass is not None and prescribed.any():
        # At a prescribed component FEBio also counts what its domains
        # assemble element by element after the internal forces: the inertial
        # force and body forces such as mass damping (FEResidualVector::
        # Assemble, m_Fr[-I - 2] -= fe[i]). The edge-to-surface sliding
        # force is counted above; other contact forces are not
        # (sh_self_contact_fold agrees with FEBio without them).
        # Whether surface loads are is not yet checked against a FEBio run.
        dynamic = wp.zeros(system.n, dtype=wp.vec3d, device=system.device)
        system._dynamic_residual(state, dynamic)
        reaction[prescribed] += dynamic.numpy()[prescribed]
    elif state.v_material is not None and system.damping_loads and prescribed.any():
        # A static step after a dynamic one: the mass damping force FEBio's
        # domains still assemble there (System._static_damping_residual).
        damping = wp.zeros(system.n, dtype=wp.vec3d, device=system.device)
        system._static_damping_residual(state, damping)
        reaction[prescribed] += damping.numpy()[prescribed]
    out.reaction_force = reaction[fields.entries_of("displacement")]
    if rigid_data.keeper_of(system) is not None:
        # FEBio's rigid body and connector data (output/rigid_data.py). The
        # reaction of a body the input moves counts what is assembled on its
        # nodes: the internal forces above and the contact interfaces FEBio
        # assembles through FEResidualVector, not a contact potential, which
        # skips rigid nodes (contact/in_run.py, add_force_off_rigid_nodes).
        assembled = wp.clone(internal)
        for term in system.terms:
            potential = isinstance(term, (ContactPotentialInRun, edge_to_surface.EdgeToSurfacePotential))
            if getattr(term, "element_type", "") == "contact" and not potential:
                term.residual(state, None, assembled)
        rigid_data.collect(system, state, out, assembled.numpy())
    if state.v is not None:
        out.velocity = state.v.numpy()[fields.entries_of("displacement")]
        out.acceleration = state.a.numpy()[fields.entries_of("displacement")]
    turned = fields.entries_of("rotation")
    if (turned >= 0).any():
        # FEBio's nodal variable "rotation": zero at a node without one.
        out.rotation = np.zeros((len(turned), 3))
        out.rotation[turned >= 0] = u[turned[turned >= 0]]
    shell = fields.entries_of("shell displacement")
    if (shell >= 0).any():
        out.shell_displacement = np.zeros((len(shell), 3))
        out.shell_displacement[shell >= 0] = u[shell[shell >= 0]]
    # The surface a name stands for in FEBio's outputs is the first one of
    # that name the model made (FEMesh::FindSurface, which the plot file and
    # the face data records use; `_surface_owners`). Where it is not a
    # contact surface, or its interface does not act at this state, the
    # surface has no values (Save returns false), even if a later interface
    # on a surface of the same name acts (seen in FEBio develop a2a2bdac on
    # the mini clip).
    owner = _surface_owners(system)
    keys = system.restart_keys()
    for term in system.terms:
        if getattr(term, "element_type", "") == "contact":
            # FEBio's surface outputs of the interface, by surface name,
            # evaluated at this state.
            # An interface of a step, the first included, has no values in
            # the state at time zero: FEBio writes that state before the
            # step activates it (ou_clip_a, FEBio develop a2a2bda).
            if hasattr(term, "surface_data") and not (initial and getattr(term, "steps", None) is not None):
                for name, values in term.surface_data(state).items():
                    if owner.get(name, term) is term:  # see _surface_owners
                        out.surface.setdefault(name, {}).update(values)
            # By restart key: the interface's name, numbered from the second
            # of one name (System.restart_keys). By name alone, two
            # interfaces of one name that act together kept one entry.
            out.contact[keys[id(term)]] = term.results()
            continue
        if isinstance(term, rigid.FixedRigidPart):
            # A rigid part has no stress or strain in FEBio's plot file
            # (FEPlotElementStress::Save returns false for a rigid
            # material). It does have a relative volume, 1, and, if it is a
            # shell part, the thickness of the input (zero where the input
            # gives none): seen in a FEBio 4.13.0 plot file of
            # se_patch_to_target.
            block = system.model.mesh.block(term.name)
            out.relative_volume[term.name] = np.ones(block.count)
            # Its material points are never updated (FERigidSolidDomain::
            # Update and FERigidShellDomain::Update do nothing): F stays the
            # identity and the position the reference one, which
            # FEDomain::CreateMaterialPointData sets to the shape functions
            # at the point times the reference nodes. The mean of that over
            # FEBio's rules of these elements is the mean of the nodes.
            out.deformation_gradient[term.name] = np.tile(np.eye(3).ravel(), (block.count, 1))
            out.element_position[term.name] = system.model.mesh.nodes[block.connectivity].mean(axis=1)
            if system.model.domain_of(block.name).kind == "ShellDomain":
                try:
                    out.shell_thickness[term.name] = shell_thickness(system.model, block)
                except ValueError:
                    out.shell_thickness[term.name] = np.zeros(block.connectivity.shape)
            continue
        if not hasattr(term, "plot"):
            continue
        if term.element_type == "discrete":
            # Springs have no stress. Their outputs are kept by discrete set
            # name, under FEBio's plot variable names.
            for variable in (
                "discrete element force",
                "discrete element signed force",
                "discrete element elongation",
                "discrete element stretch",
                "discrete element percent elongation",
                "discrete element length",
                "discrete element direction",
            ):
                for name, values in term.plot_by_set(variable).items():
                    out.discrete.setdefault(name, {})[variable] = values
            continue
        if getattr(term, "febio_type", "") in (beam_domain.TYPE, invariant_beam_domain.TYPE):
            # A beam has section resultants, kept under FEBio's plot
            # variable names, and no stress tensor here.
            out.beam[term.name] = {name: term.plot(name) for name in beam_domain.PLOT_VARIABLES}
            continue
        if term.element_type == "line2":
            out.truss_stretch[term.name] = term.plot("truss stretch")
            out.axial_force[term.name] = term.plot("axial force")
        # A copy: on the CPU `numpy()` is a view of the device array, which
        # the next step overwrites.
        s = np.array(term.plot("stress"))  # (E, Q, 3, 3)
        mean = s.mean(axis=1)
        out.stress_points[term.name] = s
        # FEBio's order xx, yy, zz, xy, yz, xz; plain mean over points, as
        # FEBio's plot variable "stress".
        out.stress[term.name] = np.stack(
            [mean[:, i, j] for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))],
            axis=1,
        )
        # FEBio's log variables s1, s2, s3 (FELogElemStress1 ...): the mean
        # of the principal values at the points, by FEBio's closed form.
        if hasattr(term, "principal_stress"):  # the brick domain: on the device
            out.principal_stress[term.name] = point_mean(term.principal_stress())
        else:
            out.principal_stress[term.name] = exact_eigen(s).mean(axis=1)
        # FEBio's "relative volume" (FEPlotRelativeVolume) and log variable
        # J: the mean of det F over the integration points.
        if hasattr(term, "relative_volume"):  # the brick domain: a kernel on the State
            out.relative_volume[term.name] = point_mean(term.relative_volume(state))
        elif hasattr(term, "detF"):  # solids through warp.fem: det F of the last update
            out.relative_volume[term.name] = term.plot("relative volume").mean(axis=1)
        if getattr(term, "shell", False):
            # FEBio's "shell thickness": per element and node.
            out.shell_thickness[term.name] = np.array(term.plot("shell thickness", state))
        if hasattr(term, "lagrange_strain"):
            # FEBio's "Lagrange strain" (FEPlotLagrangeStrain, and the log
            # variables Ex ... Exz): the mean over the integration points.
            # E1, E2, E3 of the log: the mean of each principal value.
            # One launch of the strain kernel serves the three.
            at_points, principal = term.lagrange_strain(state)
            strain = point_mean(at_points)
            # FEBio's log variables Ux ... Uxz (FELogElemRightStretchX ...)
            # and plot variable "right stretch": the mean over the points of
            # U = sqrt(1 + 2 E), taken on the device (it was a host
            # eigenvalue problem per point, a quarter of the closure's run).
            out.right_stretch[term.name] = symmetric_components(point_mean(term.right_stretch_of(at_points)))
            out.lagrange_strain[term.name] = np.stack(
                [strain[:, i, j] for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))],
                axis=1,
            )
            out.principal_strain[term.name] = point_mean(principal)
        if hasattr(term, "deformation_gradient"):
            # FEBio's log variables Fxx ... Fzz and x, y, z of element_data
            # (FELogElemDeformationGradientXX ..., FELogElemPosX ...): the
            # mean over the points of m_F and m_rt, at the configuration the
            # domain was evaluated at, alpha_f x + (1 - alpha_f) x_n.
            out.deformation_gradient[term.name] = point_mean(term.deformation_gradient(state)).reshape(-1, 9)
            out.element_position[term.name] = point_mean(term.point_values(state.domain_u, reference=True))
            # FEBio's plot variables "velocity" and "acceleration"
            # (FEPlotElementVelocity, FEPlotElementAcceleration): the mean
            # over the points of m_v and m_a. UpdateElementStress sets them
            # in a dynamic step only, to alpha_f v + (1 - alpha_f) v_n and
            # alpha_m a + (1 - alpha_m) a_n; a static step leaves what the
            # last dynamic one set, or the zero of FEElasticMaterialPoint::Init
            # (and so at time zero: `run`). The three-field solid sets them
            # in every analysis type (Term.static_velocity_update), so in a
            # static step after a dynamic one it has the nodal values of
            # FEBio's predictor.
            if state.v_material is not None and getattr(term, "static_velocity_update", False):
                v, a = state.v, state.a
            elif state.v_material is not None:
                v, a = state.v_material, state.a_material
            elif state.v is not None and state.a_mass is not None:
                v, a = state.domain_v, state.a_mass
            else:
                v = a = None
            for kept, values in ((out.element_velocity, v), (out.element_acceleration, a)):
                kept[term.name] = np.zeros((term.count, 3)) if values is None else point_mean(term.point_values(values))
        if getattr(term, "febio_type", None) == "linear-truss":
            # Fxx ... Fzz and x, y, z of element_data on a linear truss:
            # FELinearTrussDomain::Update sets m_rt, the point between the
            # ends at alpha_f x + (1 - alpha_f) x_n (one integration point,
            # the middle), and never m_F, which stays the identity of
            # FEElasticMaterialPoint::Init.
            ends = term.X.numpy() + state.domain_u.numpy()[term.emap.numpy()]
            out.element_position[term.name] = ends.mean(axis=1)
            out.deformation_gradient[term.name] = np.tile(np.eye(3).ravel(), (term.count, 1))
        if getattr(term, "energy_kind", None) is not None:
            # FEBio's log variables sed and devsed (the mean over the
            # points of the strain energy density and of its deviatoric
            # part) and plot variable "element strain energy" (its integral
            # over the reference volume); brick_domain._make_energy_kernels.
            W, W_dev, element = term.strain_energy(state)
            out.strain_energy_density[term.name] = point_mean(W)
            out.dev_strain_energy_density[term.name] = point_mean(W_dev)
            out.element_strain_energy[term.name] = np.array(element.numpy())
    return out


def check_linear_solver(system: System | None, linear_solver: str, nonlinear: str | None = None) -> None:
    """Stop now if the linear solver of a run is not installed, and not at
    the first solve, after the model has been built and its kernels compiled
    (warp_linear.check_available: "direct" needs SciPy, the cuDSS methods
    nvmath-python and CuPy; there is no dense solve to fall back on). "auto"
    is checked as the method it stands for on the system's device.

    `run` and `equilibrate` ask with their system. A caller that has not
    built one yet passes None and the choice `nonlinear` it will build with,
    because with nonlinear="reuse" the solver is "cudss-reuse" whatever
    `linear_solver` says (newton_strategy)."""
    if nonlinear is None:
        nonlinear = getattr(system, "nonlinear", DEFAULTS["nonlinear"])
    if nonlinear == "reuse" and is_registered(linear_solver):
        raise ValueError(
            f'nonlinear="reuse" solves with "cudss-reuse" and cannot use the registered linear solver {linear_solver!r}; '
            'choose nonlinear="newton" or "input" with it'
        )
    check_available("cudss-reuse" if nonlinear == "reuse" else linear_solver, getattr(system, "device", None))


def chosen_linear_solver(system: System, linear_solver: str, say=None) -> str:
    """The linear solver of a run after `check_linear_solver`: "auto" as the
    method it stands for on the system's device (warp_linear.resolve: cuDSS
    on a CUDA device where it is installed, the sparse LU of SciPy on the
    host otherwise), with a line in the log that names it."""
    chosen = resolve(linear_solver, system.device)
    asked = getattr(system, "choices", {}).get("contact_pattern")
    pattern = effective_pattern(asked, getattr(system, "reduction", None) is not None)
    if say is not None and linear_solver == "auto" and getattr(system, "nonlinear", None) != "reuse":
        where = "on the device" if chosen == "cudss" else "on the host"
        say(f'linear solver: "{chosen}" ({where}; chosen for {system.device})')
    used = "cudss-reuse" if getattr(system, "nonlinear", None) == "reuse" else chosen
    if say is not None and pattern in ("neighbours", "near") and used != "cudss-lazy" and not is_registered(used):
        say(
            f'note: contact_pattern="{pattern}" pays only with the linear solver "cudss-lazy"; with "{used}" '
            + ("it adds fill" if pattern == "neighbours" else "its zero blocks are not used")
            + " (the same matrix and run)"
        )
    if say is not None and asked != pattern:
        say(
            'note: contact_pattern="near" is not built for a model with rigid bodies or eliminated constraints; '
            'its edge contacts use "neighbours"'
        )
    return chosen


def check_linear_settings(
    system: System,
    linear_solver: str,
    factor_dtype,
    refine,
    pivot=None,
    symmetric=None,
    analysis_gate=None,
    pattern_pad=None,
    stagnation_fp64_after=None,
    nd_nlevels=None,
    constrained_rows=None,
) -> None:
    """Raise ValueError where a run's linear solve is not the one its system
    says it was built for. A caller that ran a linear preset sets
    `system.linear_settings` (choices.LinearSettings; the command line and
    the tools do) and passes its `run_arguments()`: other arguments would
    make the log line name what did not run. Also refuses a linear preset
    beside nonlinear="reuse" (LinearSettings.check)."""
    settings = getattr(system, "linear_settings", None)
    if settings is None:
        return
    given = {
        "linear_solver": linear_solver,
        "factor_dtype": factor_dtype,
        "refine": refine,
        "pivot": pivot,
        "symmetric": symmetric,
        "analysis_gate": analysis_gate,
        "pattern_pad": pattern_pad,
        "stagnation_fp64_after": stagnation_fp64_after,
        "nd_nlevels": nd_nlevels,
        "constrained_rows": constrained_rows,
    }
    if settings.run_arguments() != given:
        raise ValueError(
            f"run: the system was set up for the linear solve {settings.run_arguments()} "
            f"(system.linear_settings), and run was given {given}"
        )
    pattern = getattr(system, "choices", {}).get("contact_pattern", DEFAULTS["contact_pattern"])
    if pattern != settings.contact_pattern:
        raise ValueError(
            f'run: the system was built with contact_pattern "{pattern}", and system.linear_settings has '
            f'"{settings.contact_pattern}"'
        )
    settings.check(getattr(system, "nonlinear", DEFAULTS["nonlinear"]))


def linear_solve_line(
    system: System,
    asked: str,
    used: str,
    factor_dtype,
    refine,
    pivot=None,
    symmetric=None,
    analysis_gate=None,
    pattern_pad=None,
    stagnation_fp64_after=None,
    nd_nlevels=None,
    constrained_rows=None,
) -> str:
    """The run's one line on its linear solve (choices.linear_line): the
    linear preset with its settings and any given over it, or the settings
    and "no linear preset" where the system has none (`linear_settings`).
    With a solver added by name (warp_linear.register) the precision is the
    one it declares (warp_linear.registered_precision), or said to be its
    own: the run's `factor_dtype`, `refine`, `pivot` and `symmetric` do
    not reach it. The pivoting (None: cudss.pivot_in_force) is said where
    it is not "AUTO", the type (None: cudss.symmetric_in_force) where
    it is the symmetric one, and the gate, padding (None:
    cudss.gate_in_force), count of "stagnation", dissection levels and
    identity rows (None: those in force) where they are not the defaults."""
    from ..solvers.linear import cudss

    settings = getattr(system, "linear_settings", None) or LinearSettings(
        preset=None,
        linear_solver=asked,
        contact_pattern=getattr(system, "choices", {}).get("contact_pattern", DEFAULTS["contact_pattern"]),
        factor_dtype=factor_dtype,
        refine=refine,
        pivot=pivot,
        symmetric=symmetric,
        analysis_gate=analysis_gate,
        pattern_pad=pattern_pad,
        stagnation_fp64_after=stagnation_fp64_after,
        nd_nlevels=nd_nlevels,
        constrained_rows=constrained_rows,
    )
    if is_registered(used):
        return linear_line(settings, used, *(registered_precision(used) or (None, None)), registered=True)
    pivot = cudss.pivot_in_force() if pivot is None else pivot
    symmetric = cudss.symmetric_in_force() if symmetric is None else symmetric
    gate, pad = cudss.gate_in_force()
    return linear_line(
        settings,
        used,
        *cudss.resolve_factor_options(factor_dtype, refine),
        pivot=pivot,
        symmetric=symmetric,
        analysis_gate=gate if analysis_gate is None else analysis_gate,
        pattern_pad=pad if pattern_pad is None else pattern_pad,
        stagnation_fp64_after=stagnation_fp64_after,
        nd_nlevels=cudss.nd_nlevels_in_force() if nd_nlevels is None else nd_nlevels,
        constrained_rows=cudss.constrained_rows_in_force() if constrained_rows is None else constrained_rows,
    )


def newton_strategy(system: System, settings: NewtonSettings, linear_solver: str):
    """The Strategy object of a run, from the system's choice `nonlinear`
    (analysis/choices.py), and the linear solver it runs with."""
    nonlinear = getattr(system, "nonlinear", DEFAULTS["nonlinear"])
    if nonlinear == "input":
        return strategy_from_settings(settings, linear_solver), linear_solver
    if nonlinear == "reuse":
        # Full Newton whose linear solve reuses older factors.
        return FullNewton("cudss-reuse"), "cudss-reuse"
    return FullNewton(linear_solver), linear_solver


def enter_step(system: System, state: State) -> State:
    """The State a step starts from, given the last State of the step before.

    FEBio keeps the state on its nodes and does not reset it between steps
    (FEModel::Solve), so displacement, velocity and acceleration carry over.
    One case needs something here.

    A dynamic step after a static one: the static step has no velocity or
    acceleration, and the dynamic step starts with both zero. FEBio solves
    for initial accelerations (M a = F) only when a dynamic step starts at
    time zero (FESolidSolver2::Init), so none is solved here either
    (decision ST4 of docs/design/steps.md; seen in a FEBio 4.13.0 run of
    suite input ms03).

    The State of the step before is not changed: a new State shares its
    displacement array, which no step writes to.
    """
    if system.time_integration is not None and state.v is None:
        zeros = lambda: wp.zeros(system.n, dtype=wp.vec3d, device=system.device)
        state = State(state.time, state.u, v=zeros(), a=zeros(), a_mass=zeros(), dt=0.0, step=state.step)
        # A rigid body with unknowns does have a velocity: FEBio updates
        # its bodies by Newmark in a static step too (rigid_bodies.md, section 17).
        for term in system.all_terms:
            if hasattr(term, "enter_dynamic"):
                term.enter_dynamic(state)
    return state


def restart_record(system: System, completed: int, iterations: int, step_end: float, controller) -> RestartRecord:
    """The restart record of a State that has just converged, with the
    system and the time step controller as that time step left them
    (docs/design/restart.md, section 3)."""
    values = None
    if controller is not None:
        # Plain numbers, so the record can go to a file as it is.
        plain = lambda value: value.item() if hasattr(value, "item") else value
        values = {name: plain(getattr(controller, name)) for name in CONTROLLER_STATE}
    terms, keys = {}, system.restart_keys()

    def keep(term, data):
        # One entry per term: a key taken twice would lose a term's history.
        if keys[id(term)] in terms:
            raise ValueError(f"the restart record has the key {keys[id(term)]!r} twice")
        terms[keys[id(term)]] = data

    for term in system.terms:
        data = term.restart_data()
        if data is not None:
            keep(term, data)
    # And a term that does not act in this step but has acted before and
    # acts again later: its history is kept over the steps between, and a
    # run continued from here needs it. (An input gives a term every step or
    # the one step that declares it, so no input has such a term; the steps
    # of a term can be set on the built system.)
    acting = {id(term) for term in system.terms}
    for term in system.all_terms:
        steps = term.steps
        if steps is not None and id(term) not in acting and min(steps) < system.step < max(steps):
            data = term.restart_data()
            if data is not None:
                keep(term, data)
    # And the prestrain constraints, which are not terms and act in every step.
    for constraint in getattr(system, "augmentations", ()):
        data = constraint.restart_data()
        if data is not None:
            keep(constraint, data)
    return RestartRecord(
        completed,
        iterations,
        step_end,
        values,
        terms,
        system.fields.offsets(system.step),
        rigid_outputs=rigid_data.record(system),
    )


def roll_back(system: System) -> None:
    """Return every term that acts, and every prestrain constraint, to the
    last converged state, after a time step attempt that failed (docs/design/restart.md, section 10).

    The one place a failed attempt is undone, reached by every failure that
    `solve_step` raises: the reformation limit, the step limit of a contact
    potential, a residual or solution that is not finite, max_residual, and
    a failure below Newton (a negative Jacobian, the line search). FEBio
    counterpart: the dump that FEAnalysis::Solve reads back after a failed
    time step. A retried attempt also begins each term's time step anew
    (`Term.begin_time_step`). What FEBio's dump leaves out stays as the
    failed attempt left it, where this code follows FEBio: the points of a
    `linear-beam` with beam_retry="febio", and the facet of an edge node of
    the edge-to-surface sliding contact. The rigid lock and the revolute
    joint keep the failed attempt's multipliers too, which FEBio's dump
    restores: held for a decision (docs/design/restart.md, section 10, D2)."""
    for term in system.terms:
        term.rollback()
    # And what is augmented that is not a term: a prestrain constraint
    # (System.augmentations), whose corrections FEBio's dump holds.
    for augmented in getattr(system, "augmentations", ()):
        augmented.rollback()


#: What a time step controller keeps from one time step to the next
#: (FETimeStepController::Serialize: m_dtp, m_ddt, m_next_must,
#: m_mp_toff; `at_must` is FEBio's m_nmust >= 0).
CONTROLLER_STATE = ("dtp", "ddt", "next_must", "must_offset", "at_must")


def check_start(system: System, start: State) -> RestartRecord:
    """That `start` can start a run of `system`; returns its restart record."""
    record = start.restart
    if record is None:
        raise ValueError(
            "start: the State has no restart record. A run continues from a State kept by "
            "run(system, keep_states=True), returned by equilibrate, or read by read_state"
        )
    if start.u.shape[0] != system.n:
        raise ValueError(f"start: the State has {start.u.shape[0]} entries and the system {system.n}")
    if start.u.device != system.device:
        raise ValueError(f"start: the State is on {start.u.device} and the system on {system.device}")
    if not 0 <= start.step < len(system.model.steps):
        raise ValueError(f"start: the State is of step index {start.step}; the model has {len(system.model.steps)}")
    return record


def run(
    system: System,
    log=None,
    linear_solver: str = "auto",
    keep_states: bool = False,
    start: State | None = None,
    on_state=None,
    results: Results | None = None,
    factor_dtype: str | None = None,
    refine: int | None = None,
    pivot: str | None = None,
    symmetric: bool | None = None,
    analysis_gate: float | None = None,
    pattern_pad: str | None = None,
    stagnation_fp64_after: int | None = None,
    nd_nlevels: int | None = None,
    constrained_rows: str | None = None,
):
    """Run the model's steps in order. Returns Results (the states FEBio
    would plot, and the counts of each step); with keep_states=True, also
    the list of converged device States, each with the index of its step
    and a restart record. With PLOT_MUST_POINTS that list holds the state
    at time zero and the must points.

    on_state: called with each converged device State, the state at time
    zero included, once its restart record (`State.restart`) is made: at
    every converged time step, where FEBio writes its dump. An exception it
    raises ends the run as any other does (below). Without keep_states the
    run holds the last converged State and no list of them.

    results: an empty Results for the run to fill and return, for a caller
    that reads the states so far while the run goes on (the command line's
    --dump writes them at each dump); by default a new one.

    Every exit that is not a normal end hands back what the run had
    (docs/design/run_path.md, section 3, "What a run hands back"). The
    exception, a SolveError or any other (an interrupt, an error of the
    callback, a device out of memory), goes on to the caller with:

        state           the last converged State, with its restart record:
                        `run(system, start=err.state)` continues from it
                        (None if nothing had converged)
        converged_time  its time
        failed_time     the time of the attempt that was being solved, or
                        None where the exception came between time steps
        counts          Results.counts so far
        results         the Results so far: the states FEBio's plot file
                        of a failed run would hold

    Nothing is caught and dropped. After an exception inside a time step the
    terms are returned to the last converged state, as after a failed one.

    FEBio counterpart: FEModel::Solve, which activates each step, solves it
    and deactivates it, and FEAnalysis::Solve for the time steps of one step.
    Time runs on from one step to the next; each step has its own Control
    (time steps, time stepper, plot level, solver settings).

    The Newton strategy is the system's choice `nonlinear` (build_system).
    With nonlinear="reuse" the linear solver is "cudss-reuse", whatever
    `linear_solver` says. Older factors are reused only by full Newton
    (nonlinear="reuse" or "newton"): a strategy of the input decides itself
    when to factor, and with "cudss-reuse" it factors on the grow-only
    pattern and reuses nothing.

    linear_solver: a method of solvers/linear/warp_linear.py, or a name added
    there by `register` (a solver of one's own; not with nonlinear="reuse"). The default,
    "auto", is the direct solve that suits the system's device: "cudss"
    (NVIDIA cuDSS, on the device) on a CUDA device where the "gpu" extra is
    installed, and "direct" (the sparse LU of SciPy on the host) on the CPU.
    On a CUDA device without cuDSS it is "direct" as well, with a warning
    that the solves are on one CPU core. The log names the one chosen. A
    method asked for by name whose package is not installed stops the run here, before anything is solved, with an
    error that says what to install or choose instead (SolverUnavailable,
    CudssUnavailable); no method falls back on a dense matrix. To ask before
    the model is built: `check_linear_solver(None, linear_solver, nonlinear)`.

    factor_dtype, refine: the precision of the factors of a cuDSS linear
    solver ("float64", or "float32" for exploration, gradients refused) and the steps of
    refinement with an FP64 residual of every back-solve (0 or 1, or "auto"
    with "float32": refined until the forward error estimate is within 1e-6,
    and FP64 factors for the rest of the run where the refinement stalls; or
    "stagnation" with "float32": refined until the row-wise backward error stops
    improving, a stalled solve redone on FP64 factors, and the retries of a
    failed time step on FP64 factors), for the
    solves of this run, held for the run only (warp_linear.cudss_factors;
    solvers/linear/cudss.py, RunOptions). None keeps the setting in force,
    the module's FACTOR_DTYPE and REFINE outside another run: "float64"
    and 0 unless changed; a refinement not given with "float32" given is 1
    (cudss.default_refine), so FP32 without refinement is asked for by name. Other than those defaults, the linear solver must
    be a cuDSS method, and the log says which ("FP32 factors, no
    refinement"). FP32 factors are for exploration: a result to report is
    made with FP64 (docs/design/linear_solve.md, "FP32 factors").

    pivot: cuDSS's pivoting for the solves of this run, a name of
    cudss.PIVOTS ("NONE": no pivoting), held for the run only as
    factor_dtype is. None keeps the pivoting in force, the module's PIVOT
    ("AUTO" unless changed). Other than "AUTO", the linear solver must be
    a cuDSS method, and the log says so ("no pivoting, exploration only").
    Exploration only, with FP64 or FP32 factors and any refinement: the
    backward error test is then the only guard of a solve, and
    several right-hand sides on such factors (an adjoint, a sensitivity)
    are refused (docs/design/linear_solve.md, "Pinned cuDSS settings").

    symmetric: True factors with cuDSS's symmetric indefinite type (LDL^T
    of the lower triangle) for the solves of this run, held for the run
    only as pivot is; None or False: GENERAL (LU). For a model whose
    stiffness is symmetric; the linear solver must be a cuDSS method. A
    matrix that is not symmetric (to cudss.SYMMETRY_TOL) is refused with a
    ValueError, which ends the run (cudss.check_symmetry), not solved.

    analysis_gate, pattern_pad: the analysis gate (a number >= 0) and the
    padding ("none" or "keep_last") of the linear solver "cudss-lazy" for
    this run, held for the run only as pivot is (cudss.ANALYSIS_GATE,
    cudss.PATTERN_PAD); None: 0 and "none", the lazy rule, exact. Other
    values need "cudss-lazy". A gate above 0 is exploration only: the
    matrix factored can leave out small blocks of the tangent, so
    gradients and several right-hand sides on its factors are refused, and
    the log says so. "keep_last" alone adds only zero blocks: the matrix
    factored is the tangent, and gradients are allowed.

    stagnation_fp64_after: with refine="stagnation", the failed attempts of
    a time step after which its retries solve on FP64 factors, a whole
    number >= 1; None: cudss.STAGNATION_FP64_AFTER (2). Refused with any
    other refinement. Exploration only, as "stagnation" is.

    nd_nlevels: the levels of cuDSS's nested dissection for this run, held
    for the run only as pivot is, a whole number from 2 to 20; None: cuDSS's
    default, 10. It changes the ordering and so the time, not the solution
    beyond round-off. Any cuDSS method takes it.

    constrained_rows: "leave_out" gives cuDSS the matrix without the rows of
    the nodes constrained in all three components, which are equations by
    themselves; "keep", or None, factors them with the others. The linear
    solver must be "cudss-lazy" (cudss_reuse.LazyCudssSolver). The solution
    is the same beyond round-off, and gradients are allowed.

    start: a State an earlier run of this system kept (keep_states=True), or
    one from `equilibrate` (analysis/restart.py) or `read_state`
    (io/state_file.py). The run then continues from it to the end of the
    model's steps, and the Results and the States hold what follows it: the
    start is not in the list, and a gradient over the continued run takes
    [start, *states] (sensitivity/over_steps.py).
    FEBio counterpart: a restart
    (FEBioRestart, `febio4 -r`), for which FEModel::Solve starts at the
    current step and does not activate it again, and FEAnalysis::Solve asks
    the time step controller for the next step size with the iterations of
    the last time step. Carried by the State: time, step, displacement,
    velocity and acceleration, the time steps completed, the controller's
    values, the history of the terms that have any. Computed again: point
    data, contact pairing, the tangent and its factors, and the updates of a
    quasi-Newton strategy, so that with nonlinear="input" the iteration
    counts of a continued run can differ from those of the run it continues
    (docs/design/restart.md)."""
    say = log or (lambda *_: None)
    asked = linear_solver
    lazy = (analysis_gate, pattern_pad, stagnation_fp64_after, nd_nlevels, constrained_rows)
    check_linear_settings(system, linear_solver, factor_dtype, refine, pivot, symmetric, *lazy)
    check_linear_solver(system, linear_solver)
    linear_solver = chosen_linear_solver(system, linear_solver, say)
    used = "cudss-reuse" if getattr(system, "nonlinear", None) == "reuse" else linear_solver
    check_cudss_factors(used, factor_dtype, refine, pivot, symmetric, *lazy)
    say(linear_solve_line(system, asked, used, factor_dtype, refine, pivot, symmetric, *lazy))
    refuse_moved(system, "run")
    model = system.model
    # Rest lengths can also be changed on the parameter arrays after the
    # system is built (a design variable). The report of the run says so.
    report = getattr(system, "report", None)
    if report is not None:
        report.entries = [e for e in report.entries if e.febio_name not in ("rest length", "reference position")]
        for row in rest_length_rows(system.all_terms):
            report.add(*row)
    asked_solver = linear_solver
    if results is None:
        results = Results(log_states=[])
    elif results.states or results.iterations or results.counts or results.log_states:
        raise ValueError("run: results must be empty; the run fills it")
    else:
        results.log_states = []
    # The converged States, kept only when asked for (restart.md, D6):
    # without them the run holds the last one, `last`.
    states = [] if keep_states else None
    resumed = check_start(system, start) if start is not None else None
    run_state = {"last": start, "attempt": None}
    try:
        with cudss_factors(factor_dtype, refine, pivot, symmetric, *lazy) as label:
            if used in CUDSS_METHODS and label != "FP64 factors, no refinement":
                say(f'linear solver "{used}": {label}')
            _run_steps(system, model, results, states, run_state, resumed, start, on_state, say, asked_solver)
            if used in CUDSS_METHODS:
                for summary in (cudss_refinement_summary(), cudss_gate_summary()):
                    if summary is not None:
                        say(f'linear solver "{used}": {summary}')
    except BaseException as exc:
        # Every exit that is not a normal end hands back the last converged
        # State and what the run had, and the exception goes on.
        last = run_state["last"]
        exc.state = last
        exc.converged_time = last.time if last is not None else None
        exc.failed_time = run_state["attempt"]
        exc.counts = results.counts
        exc.results = results
        raise
    return (results, states) if keep_states else results


def _run_steps(system, model, results, states, run_state, resumed, start, on_state, say, asked_solver):
    """The loop over the steps of `run`; `run_state` holds the last converged
    State and the time of the attempt being solved, for an exit that is not
    a normal end."""
    state = None
    time = 0.0
    linear_solver = asked_solver
    # Of a continued run: where it started, until a State of it is kept.
    follows = None if start is None else (start.step, start.time)
    plot_stride = PlotStride()
    # The rigid outputs an earlier run of this system left.
    rigid_data.clear(system)

    def converged(state, kept):
        """A converged State with its restart record: the last one, kept if
        asked for, and handed to the callback."""
        nonlocal follows
        run_state["last"] = state
        state.follows = follows
        if kept:
            follows = None
        if kept and states is not None:
            states.append(state)
        if on_state is not None:
            on_state(state)

    for index, step in enumerate(model.steps):
        if resumed is not None and index < start.step:
            continue  # solved before the start
        resume = resumed is not None and index == start.step
        system.set_step(index)
        # The counts of this step, in the Results as they grow.
        counts = StepCounts(step.id)
        results.counts.append(counts)
        control = step.control
        settings = NewtonSettings.from_record(control.child("solver"))
        settings.line_search = getattr(system, "line_search", "febio")
        # A failure made on request, for the tests of the retry path
        # (solvers/nonlinear/newton.py, Fault); None in a run.
        settings.fault = getattr(system, "fault", None)
        # One strategy object per step, as FEBio has one solver per step: it
        # keeps factors, and its request for a reformation after a failed
        # time step, from one time step to the next, and starts afresh with
        # the mask and the terms of a new step. A continued run starts with
        # a new one too (FEBio makes its solver again at a restart).
        strategy, linear_solver = newton_strategy(system, settings, asked_solver)
        nsteps = int(control.get("time_steps", 10))
        dt0 = float(control.get("step_size", 0.1))
        if resume:
            state, time = start, start.time
        # FEAnalysis::Activate: the step ends time_steps * step_size after
        # its start; FEAnalysis::Solve takes its tolerance from the end time.
        # A continued step keeps the end time it had (FEBio's m_tend).
        tend = resumed.step_end if resume else time + nsteps * dt0
        eps = tend * 1e-12
        plot_level = str(control.get("plot_level", "PLOT_MAJOR_ITRS")).strip()
        output_level = str(control.get("output_level", "OUTPUT_MAJOR_ITRS")).strip()
        plot_stride.start_step(control)
        must_only = plot_level == "PLOT_MUST_POINTS"
        last_step = index == len(model.steps) - 1
        stepper = control.child("time_stepper")
        controller = TimeStepController(stepper, model, dt0, tend) if stepper is not None else None

        if resume:
            say(f"continuing step {step.id} from time {time:.6g}")
            # The history of the terms, as it was at the start state.
            keys = system.restart_keys()
            for term in system.history_holders():
                term.set_restart_data(resumed.terms.get(keys[id(term)]), state)
            # And the offsets of the step's `relative` conditions, which
            # were taken where the step started.
            system.fields.set_offsets(index, resumed.offsets)
            # And the places of the nodes a "rigid" condition of the step
            # ties, which follow their body at the start state.
            system.fields.tie(model, index, state.u.numpy(), index, time)
            rigid_data.restore(system, state, resumed.rigid_outputs)
            if system.time_integration is not None and not system._blocks_placed:
                # A system that has not run yet (the State came from a
                # file): the mass goes through the block positions, which
                # the terms write when they first linearize.
                system.update(state)
                system.tangent(state)
        elif index == 0:
            if system.time_integration is not None:
                # A system that has run before: the initial accelerations read
                # what the terms hold (the spin of a rigid body, multipliers,
                # attachments), so every term returns to how it was built first.
                rest = system.state()
                for term in system.history_holders():
                    term.set_restart_data(None, rest)
                # At rest, with FEBio's initial accelerations if a load acts at time 0.
                state = initial_state(system, linear_solver)
            else:
                state = system.state()
            # The initial velocities of the Initial section (FENodalIC::Activate).
            initial.apply(system, state)
            # A system that has run before: a term with history returns to
            # how it was built (sticky contact would otherwise start with
            # the attachments the last run ended with). After a dynamic start
            # this is the second time: the rigid system takes its velocities
            # to the State and its angular acceleration from it, and the
            # update above has activated the interfaces with history.
            for term in system.history_holders():
                term.set_restart_data(None, state)
            # A "rigid" boundary condition of the first step takes its nodes
            # in the reference state (FERigidNodeSet::Activate).
            system.fields.tie(model, 0, state.u.numpy(), None)
            system.update(state)  # stresses of the reference state (zero)
            rigid_data.advance(system, state)
            # After the update, which activates an interface with history.
            state.restart = restart_record(system, 0, 0, tend, None)
            converged(state, True)
            # FEBioModel::WritePlot: the state at time zero is written when
            # the first step is activated (a run of several steps) or at
            # CB_INIT (one step), whatever the plot level other than
            # PLOT_NEVER, and whatever plot_zero_state while the step has a
            # time stepper or plot_range starts at 0 (a run of several steps
            # does not look at either). Seen with FEBio 4.13.0 on a two-step
            # case with plot_zero_state 0 and 1 (tests/test_output_levels.py).
            # FEBioModel::WriteData: a log record at CB_INIT for
            # OUTPUT_MAJOR_ITRS of the first step.
            zero = collect(system, state, initial=True)
            if plot_level != "PLOT_NEVER":
                results.states.append(zero)
            if output_level not in ("OUTPUT_NEVER", "OUTPUT_FINAL", "OUTPUT_MUST_POINTS"):
                results.log_states.append(zero)
            # In the state at time zero FEBio's "shell thickness" is the
            # thickness of the input (FEShellElement::m_ht starts as m_h0),
            # not the length of the director: FESSIShellDomain::Update,
            # which sets it from the director, has not run yet. The two
            # differ where the nodal director is an average over elements
            # that meet at an angle. Seen in a FEBio 4.13.0 plot file.
            # Likewise FEBio's "nodal acceleration" at time zero is zero:
            # the state is written before the initial accelerations are
            # solved for (FESolidSolver2::InitAccelerations is called from
            # the first time step). The State keeps them; the output of the
            # state at time zero follows FEBio's file. Seen in a FEBio
            # 4.13.0 plot file of bm_spun_arm.
            if results.states[-1].acceleration is not None:
                results.states[-1].acceleration = np.zeros_like(results.states[-1].acceleration)
            rigid_parts = {t.name for t in system.terms if isinstance(t, rigid.FixedRigidPart)}
            for name in results.states[-1].shell_thickness:
                if name not in rigid_parts:
                    block = system.model.mesh.block(name)
                    results.states[-1].shell_thickness[name] = shell_thickness(system.model, block)
            # The material points hold what FEDomain::CreateMaterialPointData
            # and FEElasticMaterialPoint::Init gave them, since no update has
            # run: F the identity, velocity and acceleration zero, and the
            # position the shape functions at the point times the reference
            # nodes, whose mean over FEBio's rules is the mean of the nodes.
            # For a shell that is the mean of its nodes, not of the points
            # through the thickness, which are half the thickness away when
            # the nodes are on the front face. Seen in FEBio develop plot
            # files and logs (tests/test_element_outputs.py).
            for name in zero.deformation_gradient:
                block = system.model.mesh.block(name)
                zero.deformation_gradient[name] = np.tile(np.eye(3).ravel(), (block.count, 1))
                zero.element_position[name] = system.model.mesh.nodes[block.connectivity].mean(axis=1)
            for kept in (zero.element_velocity, zero.element_acceleration):
                for name in kept:
                    kept[name] = np.zeros_like(kept[name])
        else:
            say(f"step {step.id} starts at time {time:.6g}")
            state = enter_step(system, state)
            # FEAnalysis::Activate activates the components of the step, at
            # the state the step starts from. A term of the whole model was
            # activated by the update of the state at time zero, above.
            for term in system.terms:
                if term.steps is not None and index in term.steps and index - 1 not in term.steps:
                    term.activate(state)
            # A prescribed condition of the step with `relative` keeps the
            # displacement its components have now (FieldTable.activate).
            if any(p.relative for p in system.fields.steps[index].prescribed):
                system.fields.activate(index, state.u.numpy())
            # A "rigid" boundary condition of the step takes its nodes where
            # they are, in the frame of the body as the step before left it,
            # and those of a condition that ended with that step are free
            # (FERigidNodeSet::Activate, Deactivate): for a body kept as
            # geometry in the field table, for one with unknowns in the
            # rigid system.
            system.fields.tie(model, index, state.u.numpy(), index - 1, time)
            for term in system.terms:
                if hasattr(term, "tie_nodes"):
                    term.tie_nodes(state)
        # Components a fixed condition of this step has just taken are
        # brought to zero in its first time step (FieldTable.set_step). A
        # step that is continued has had its first time step.
        first_time_step = index > 0 and not resume and system.fields.steps[index].first is not None
        if first_time_step:
            system.set_step(index, first_time_step=True)

        dt = dt0
        completed = 0  # time steps of this analysis step (FEBio's m_ntimesteps)
        if resume and resumed.completed > 0:
            # FEAnalysis::Solve, "if we restarted we need to update the
            # timestep before continuing": the controller as the last time
            # step left it, and the call a run makes after that time step.
            completed = resumed.completed
            if controller is not None:
                for name, value in (resumed.controller or {}).items():
                    setattr(controller, name, value)
                if time + eps < tend:
                    dt = controller.auto(resumed.iterations, time, dt)
        elif controller is not None:
            dt = controller.auto(0, time, dt)
        # Whether each failed attempt at the time step being solved was at
        # rest (`at_rest_note`).
        rest = []
        while tend - time > eps:
            if controller is not None:
                counts.sizes_from_iterations = controller.sizes_from_iterations
            new_time = min(time + dt, tend)
            run_state["attempt"] = new_time
            before = STATS["iterations"]
            try:
                new_state, iterations = solve_step(system, state, new_time, settings, linear_solver, say, strategy)
            except SolveError as err:
                counts.iterations += STATS["iterations"] - before
                # Whatever failed, the terms return to the last converged
                # state here, before a retry or the end of the run.
                roll_back(system)
                rest.append(at_rest(err))
                if controller is not None and controller.retries < controller.max_retries:
                    # refine="stagnation": the retries of this time step on
                    # FP64 factors, after its second failed attempt
                    # (cudss.STAGNATION_FP64_AFTER), and always on its last
                    # allowed retry. Where the FP32 solvers are dropped, the
                    # strategy's factors from them are void: the retry
                    # reforms, also after an attempt that failed before
                    # Newton began it (Strategy.begin_step forces a
                    # reformation only after an attempt it began).
                    last_retry = controller.retries + 1 >= controller.max_retries
                    if cudss_attempt_failed(str(err), last_retry):
                        strategy.force_reform = True
                    dt = controller.retry(dt)
                    counts.retries += 1
                    say(TimeStepFailed(new_time, err, dt, controller.retries, controller.max_retries))
                    continue
                # Not FEBio's message: a likely cause this package can name.
                note = slack_junction_note(system, state) or at_rest_note(rest)
                if not note and controller is not None and controller.retries > 0:
                    note = beam_retry_note(system)
                failure = SolveError(f"{err}. {note}") if note else err
                # The states converged so far, as FEBio's plot file of a
                # failed run holds them (it writes each state as it
                # converges), go with the error (`run`): the command line
                # writes them before it stops (docs/design/output.md,
                # section 3.8).
                if note:
                    raise failure from err
                raise
            except BaseException as exc:
                # Anything else inside the time step (an interrupt, a device
                # out of memory): the terms return to the last converged
                # state too, and the exception goes on.
                counts.iterations += STATS["iterations"] - before
                try:
                    roll_back(system)
                except Exception as inner:
                    exc.add_note(f"The terms could not be returned to the last converged state: {inner!r}")
                raise
            counts.iterations += STATS["iterations"] - before
            run_state["attempt"] = None
            # refine="stagnation": back to FP32 factors after retries on
            # FP64. The FP64 solvers are dropped, so the next time step
            # reforms, also with reform_each_time_step 0 and max_ups > 0.
            if cudss_step_converged():
                strategy.force_reform = True
            rest = []
            if first_time_step:
                first_time_step = False
                system.set_step(index)
            at_must = controller.at_must if controller is not None else True
            new_state.step = index
            state, time = new_state, new_time
            say(TimeStepConverged(time, iterations))
            completed += 1
            counts.time_steps += 1
            results.iterations.append(iterations)
            plot_stride.time_step_converged()
            # FEBio updates its rigid bodies in every time step, output or
            # not; before the restart record below, which holds them.
            rigid_data.advance(system, state)
            # Which states go to the plot file and to the log, by the levels
            # of this step (FEBioModel::WritePlot and WriteData). The step's
            # end is CB_STEP_SOLVED; the run's end is CB_SOLVED, which reads
            # the levels of the last step.
            step_end = not tend - time > eps
            run_end = step_end and last_step
            plot_out = {
                "PLOT_MAJOR_ITRS": True,
                # isMustPoint needs a time controller: without one FEBio
                # writes no state of the step (only the state at time zero).
                "PLOT_MUST_POINTS": controller is not None and at_must,
                "PLOT_STEP_FINAL": step_end,
                "PLOT_FINAL": run_end,
                "PLOT_NEVER": False,
            }.get(plot_level, True)  # the levels not built are refused by the report
            log_out = {
                "OUTPUT_MAJOR_ITRS": True,
                "OUTPUT_MUST_POINTS": controller is not None and at_must,
                "OUTPUT_FINAL": run_end,
                "OUTPUT_NEVER": False,
            }.get(output_level, True)  # OUTPUT_MINOR_ITRS: reported as not followed
            if plot_out or log_out:
                out = collect(system, state, iterations=iterations)
                out.time_step = completed
                if plot_out:
                    plot_stride.add(out, completed, controller is not None and at_must)
                    results.states.append(out)
                if log_out:
                    results.log_states.append(out)
            # Taken where FEBio writes its dump (CB_MAJOR_ITERS): before the
            # controller chooses the next step size. At every converged time
            # step, so that the last converged State of a run that stops has
            # one (restart.md, D5); with PLOT_MUST_POINTS the kept list
            # holds the must points.
            state.restart = restart_record(system, completed, iterations, tend, controller)
            converged(state, not must_only or at_must)
            if controller is not None:
                controller.retries = 0
                if time + eps < tend:
                    # FEBio passes m_niter, the number of Newton iterations of
                    # the converged step (FEAnalysis.cpp, AutoTimeStep call).
                    dt = controller.auto(iterations, time, dt)
