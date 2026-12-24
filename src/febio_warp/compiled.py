"""Compile a Model for Warp: coverage report, numbering and device arrays.

FEBio counterpart: FEModel::Init, which builds domains from the mesh, numbers
the equations and initializes shells
(https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FECore/FEModel.cpp).

Data movement, stated once:
    host -> device   here, once, when the Model is compiled
    device -> host   the states at output steps; and in the loop of
                     analysis/static.py, every iteration, the vectors of the
                     convergence tests, and the matrix with the linear solver
                     "direct"

`CompiledModel` owns the device arrays. `State` holds the solution at one time
and is separate from the model, so several states can exist for one compiled
model (output history now; reverse-mode differentiation later).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

try:
    import warp as wp
except ImportError as err:  # the model and I/O layers work without Warp
    raise ImportError(
        "Compiling and running a model needs Warp. Install it with "
        "pip install 'febio_warp[warp]'. Reading and writing FEBio files "
        "(febio_warp.io, febio_warp.model) does not need it."
    ) from err

from .constraints import normal_displacement, prescribed_deformation
from .constraints.prescribed import PrescribedValueError, nodal_scale
from .constraints.rigid_parts import DISPLACEMENT as RIGID_DISPLACEMENT
from .constraints.rigid_parts import FIXED as RIGID_FIXED
from .constraints.rigid_parts import LOCK as RIGID_LOCK
from .constraints.rigid_parts import REVOLUTE as RIGID_REVOLUTE
from .constraints.rigid_parts import ROTATION as RIGID_ROTATION
from .constraints.rigid_parts import TIED as RIGID_TIED
from .constraints.rigid_parts import _body_name as _rigid_body_name
from .constraints.rigid_parts import (
    fixed_rigid_materials,
    rigid_materials,
    rigid_motions,
    rigid_part_nodes,
    rigid_unknowns,
    rotations_returned_to_zero,
    step_tie_problem,
    step_tied_records,
)
from .coverage import (
    CONTROL_IMPLEMENTED,
    CONTROL_NO_EFFECT,
    IMPLEMENTED,
    NO_EFFECT,
    NOT_SUPPORTED,
    NOT_WRITTEN,
    QN_METHODS,
    QN_SETTINGS,
    SOLVER_IMPLEMENTED,
    SOLVER_NO_EFFECT,
    SOLVER_WITH_INPUT,
    CoverageError,
    CoverageReport,
)
from .elements.brick8 import GAUSS_WEIGHTS, make_brick_kernel, shape_derivatives
from .loads.body_load import parts_of
from .materials.febio import (
    ELEMENT_AXES,
    bind_material,
    element_axes,
    element_maps,
    map_record_names,
    prestrain_changes_volume,
    with_element_axes,
)
from .model import Model
from .model.activity import build_activity
from .model.activity import coverage_rows as activity_rows
from .model.model import EXTEND_MODES
from .output.logdata import log_records
from .output.registry import plot_variable

# Degrees of freedom per node, FEBio names
# (FEBioMech::InitModule: "displacement" x, y, z; "shell displacement" sx, sy, sz).
DOF_NAMES = ("x", "y", "z", "sx", "sy", "sz")


# Contact interfaces that are built for a start at time zero only: declared in
# a step after the first, they are refused (docs/design/steps.md, section 9).
ACTIVATED_AT_TIME_ZERO_ONLY = ("sliding-elastic",)


def _fixed_rigid_target(record, model) -> bool:
    """Whether a sliding-elastic record is read by the term against a fixed
    rigid target (contact/sliding_elastic.py), which may be declared in a
    later step."""
    from .contact.sliding_pair import secondary_is_fixed_rigid

    return record.type == "sliding-elastic" and secondary_is_fixed_rigid(record, model)


def _open_components(unknown, model) -> str:
    """The open components of a body with unknowns, step by step, in words."""
    names = ("x", "y", "z", "Ru", "Rv", "Rw")
    parts = []
    for s, plan in enumerate(unknown.steps):
        open_ = [names[c] for c, how in enumerate(plan) if how is None]
        parts.append(f"step {model.steps[s].id}: {', '.join(open_) if open_ else 'none'}")
    return "; ".join(parts)


def _rigid_support(record, model, moved: dict, fixed: set, unknowns: dict | None = None) -> tuple:
    """(status, note) of one entry of a Rigid section: read when every body
    it names is kept as geometry, or has unknowns that the run path solves
    for (`unknowns`; constraints/rigid_parts.py)."""
    by_id = {str(m.id): m.name for m in model.materials}
    unknowns = unknowns or {}

    def body(tag):
        rb = str(record.get(tag))
        return rb if rb in moved or rb in unknowns else by_id.get(rb.split(".", maxsplit=1)[0])

    if record.tag == "rigid_bc" and record.type in (RIGID_FIXED, RIGID_DISPLACEMENT, RIGID_ROTATION):
        name = body("rb")
        if name in fixed:
            return IMPLEMENTED, "the body is fixed in all six components"
        if name in moved:
            return IMPLEMENTED, "the body is moved by the input: no unknowns"
        if name in unknowns:
            return IMPLEMENTED, "the body has unknowns; open components, " + _open_components(unknowns[name], model)
        return NOT_SUPPORTED, ""
    if record.tag == "rigid_load" and record.type in ("rigid_force", "rigid_moment"):
        name = body("rb")
        load = (
            next((x for x in unknowns[name].loads if x.name == (record.name or "")), None) if name in unknowns else None
        )
        if load is not None and load.kind == "FOLLOW":
            return IMPLEMENTED, (
                "load_type FOLLOW: the force along its axis turned by the current rotation of the body, on its "
                "three translations, with no stiffness (as in FEBio)"
            )
        if load is not None and load.kind == "TARGET":
            return IMPLEMENTED, (
                "load_type TARGET: over the step, from the reaction of the body when the step starts to the value"
            )
        if load is not None:
            return IMPLEMENTED, "load_type LOAD: the value times its load curve on one component of the body" + (
                ", plus the reaction of the body when the load is activated (relative)" if load.relative else ""
            )
        if name in moved:
            return IMPLEMENTED, "no effect: the body has no open component"
        return NOT_SUPPORTED, ""
    if record.tag == "rigid_ic" and record.type in ("initial_rigid_velocity", "initial_rigid_angular_velocity"):
        name = body("rb")
        if name in unknowns:
            what = "velocity of the center" if record.type == "initial_rigid_velocity" else "angular velocity"
            return IMPLEMENTED, f"the {what} of the body at time zero, before the initial accelerations"
        return NOT_SUPPORTED, ""
    if record.tag == "rigid_connector" and record.type == RIGID_LOCK:
        if body("body_a") in unknowns and body("body_b") in unknowns:
            laugon = str(record.get("laugon", 1)).strip().upper()
            form = "penalty" if laugon in ("0", "PENALTY") else "augmented Lagrangian"
            return IMPLEMENTED, (
                f"{form}: holds body_b to body_a as they were at time zero, with FEBio's tangent "
                "(constraints/rigid_lock.py)"
            )
        return NOT_SUPPORTED, ""
    if record.tag == "rigid_connector" and record.type == RIGID_REVOLUTE:
        if body("body_a") in unknowns and body("body_b") in unknowns:
            laugon = str(record.get("laugon", 1)).strip().upper()
            form = "penalty" if laugon in ("0", "PENALTY") else "augmented Lagrangian"
            what = (
                "the axis and the prescribed angle" if int(float(record.get("prescribed_rotation", 0))) else "the axis"
            )
            return IMPLEMENTED, f"{form}: holds {what}, with FEBio's tangent (constraints/rigid_revolute.py)"
        return NOT_SUPPORTED, ""
    return NOT_SUPPORTED, ""


#: Shell shapes and the domain FEBio gives an uncoupled material on each
#: when the ShellDomain names no type (FESolidDomainFactory::CreateDomain
#: with FEModelBuilder's defaults: m_b3field_quad true, m_b3field_tri and
#: m_b3field_shell false).
SHELL_UNCOUPLED_DEFAULT = {"quad4": "three-field-shell", "tri3": "elastic-shell"}


def shell_uncoupled_domain(block, dom):
    """The domain class FEBio runs an uncoupled material on for a shell
    part: "elastic-shell" or "three-field-shell", or None for a part that is
    not a tri3 or quad4 shell. A `type` on the ShellDomain is taken as it is
    (FEBioMeshDomainsSection4::ParseShellDomainSection, CreateDomainExplicit);
    without one, FEBio's default for the shape. Decision E7 of
    docs/design/elements.md."""
    if dom.kind != "ShellDomain" or block.febio_type not in SHELL_UNCOUPLED_DEFAULT:
        return None
    return dom.params.attrs.get("type") or SHELL_UNCOUPLED_DEFAULT[block.febio_type]


#: The refusal of an uncoupled material on a shell part FEBio runs as
#: "elastic-shell" (by name, or tri3 without a type): FEBio takes the pressure
#: U'(J) at each point there (FEUncoupledMaterial::Stress), which locks
#: (docs/design/elements.md, section 5). Not built (decision E7).
SHELL_POINTWISE_NOTE = (
    "uncoupled on elastic-shell: FEBio's pressure at each point, which locks, is not built; "
    'name type="three-field-shell" on the ShellDomain to run it'
)


def inspect(
    model: Model,
    load_support=None,
    domain_support=None,
    line_support=None,
    discrete_support=None,
    dynamic_support=None,
    contact_support=None,
    constraint_support=None,
    initial_support=None,
    several_steps: bool = False,
    tied_rigid_nodes: bool = False,
    rigid_body_unknowns: bool = False,
    surface_conditions: bool = False,
    deformation_conditions: bool = False,
    linear_constraints=None,
    three_field_support=None,
    step_constraints: tuple = (),
) -> CoverageReport:
    """Coverage report for a Model. Allocates nothing on the device.

    load_support: optional function (record, model) -> (status, note) or None,
    through which a run path says which loads it can build. Without it every
    load is reported as not supported, as this fixture has none.
    domain_support: optional function (kind, element type, domain type) ->
    bool, for element types a run path has beyond this fixture's two.
    line_support: optional function (model, block, domain) -> list of report
    rows or None, for parts of two-node elements (trusses). It reports the
    domain, its settings and its material itself, since a truss material is
    not a solid material.
    discrete_support: optional function (model) -> list of report rows for the
    Discrete section (springs). Without it the section is not supported.
    initial_support: optional function (record, model) -> (status, note) for
    an initial condition of the top-level Initial section. Without it every
    initial condition is reported as not supported.
    step_constraints: the types of constraint a run path can activate in a
    step (a Constraints section inside a <step>). A type not named is
    reported as not supported there, and with none named the whole section is.
    dynamic_support: optional function (control record) -> (status, note), by
    which a run path says whether it can run a DYNAMIC step with that step's
    time integration settings. Without it a dynamic step is not supported.
    several_steps: True if the run path runs the steps of a model in
    sequence with activation by step (analysis/steps.py). Without it a model
    with more than one step is not supported.
    surface_conditions: True if the run path reads the prescribed conditions
    on a surface (`normal displacement`, constraints/normal_displacement.py).
    linear_constraints: optional function (record, model, in_step) ->
    (supported, note), by which a run path says whether it can build a
    `linear constraint` boundary condition (FELinearConstraint, enforced by
    elimination). Without it the condition is not supported.
    deformation_conditions: True if the run path reads the boundary condition
    `prescribed deformation` (constraints/prescribed_deformation.py).
    three_field_support: optional function (model, block, domain) -> bool,
    True for a part the run path runs as FEBio's three-field solid.
    rigid_body_unknowns: True if the run path solves for the open components
    of a rigid body (constraints/rigid_system.py), in static steps.

    tied_rigid_nodes: True if the run path reads the boundary condition
    "rigid", which ties a node set to a rigid body that is read (fixed,
    moved by the input, or with unknowns), declared in the model or in a
    step.
    """
    rep = CoverageReport()
    axis_parts = set()  # parts whose mat_axis element data is reported with their material
    map_records = set()  # (ElementData name, part) of the maps a material reads, reported the same way
    for issue in model.issues:
        rep.add("input", issue.where, NOT_SUPPORTED, issue.where, issue.message)
    # Part lists. A sound list needs no entry: it is read where an input
    # names it (Mesh.add_part_list). A name in a list that is not a part is
    # refused, whether or not anything uses the list. FEBio's source asserts
    # on it (FEBModel::BuildPart, `assert(dom)`) and stops when a surface
    # pair names the list, but a build without assertions otherwise leaves
    # the name out without a message: a body load on the list then misses
    # that part, or acts on every part when no name is left
    # (FEBodyLoad::Init). Not followed: docs/design/deviations.md, row 8g.
    # An empty name is no misspelling and is left out as FEBio leaves it
    # out: a comma followed by a line break at the end of a list gives one
    # (FEBio's reader does not trim the text of a tag). A list that is left
    # with no part at all is refused like a wrong name.
    for name in model.mesh.part_lists:
        unknown = [u for u in model.mesh.unknown_parts(name) if u != ""]
        if unknown:
            note = f"part list {name!r} names {', '.join(repr(u) for u in unknown)}, not a part of the model. "
        elif not model.mesh.domain_list(name):
            note = f"part list {name!r} names no part of the model. "
        else:
            continue
        note += "FEBio leaves such a name out without a message; correct the list"
        rep.add("mesh", "PartList", NOT_SUPPORTED, f"part list {name}", note)
    rep.add(
        "module",
        model.module,
        IMPLEMENTED if model.module == "solid" else NOT_SUPPORTED,
    )
    if model.globals is not None:
        rep.add(
            "globals",
            "Constants",
            NO_EFFECT,
            note="not used by the features implemented",
        )

    # Domains, elements and materials.
    fixed_rigid = fixed_rigid_materials(model)
    rigid_moved, rigid_problems = rigid_motions(model)
    unknown_bodies = rigid_unknowns(model) if rigid_body_unknowns else {}
    # The parts a body force acts on, in any step. It is density times the
    # force per unit mass, in a static analysis too (loads/body_force.py). A
    # load whose element set is not in the model counts for every part.
    weighted = set()
    for r in (*model.loads, *(r for s in model.steps for r in s.loads)):
        if r.type in ("const", "body force"):
            named = parts_of(r, model)
            weighted.update([b.name for b in model.mesh.blocks] if named is None else named)
    for block in model.mesh.blocks:
        try:
            dom = model.domain_of(block.name)
        except KeyError:
            rep.add(
                "domain",
                block.name,
                NOT_SUPPORTED,
                note="part has no MeshDomains entry",
            )
            continue
        dtype = dom.params.attrs.get("type")
        where = f"part {block.name}"
        if dom.material in rigid_materials(model):
            # A rigid body: read as geometry when it is fixed in all six
            # components, or when the input sets all six in every step
            # (constraints/rigid_parts.py).
            fixed = dom.material in fixed_rigid
            moved = dom.material in rigid_moved and not fixed
            unknown = dom.material in unknown_bodies
            rep.add(
                "domain",
                f"rigid, {block.febio_type}",
                IMPLEMENTED if fixed or moved or unknown else NOT_SUPPORTED,
                where,
                "fixed rigid body: geometry only, nodes fixed"
                if fixed
                else "rigid body moved by the input: geometry only, nodes prescribed"
                if moved
                else "rigid body with unknowns: its nodes follow it; open components, "
                + _open_components(unknown_bodies[dom.material], model)
                if unknown
                else "a rigid body that can move: " + rigid_problems.get(dom.material, ""),
            )
            rep.add(
                "material",
                "rigid body",
                IMPLEMENTED if fixed or moved or unknown else NOT_SUPPORTED,
                f"material {dom.material}",
                "its parameters have no effect on a fixed body"
                if fixed
                else "only center_of_mass is used: the body has no unknowns, so no mass"
                if moved
                else "density, and center_of_mass or the center of mass of its parts"
                if unknown
                else "",
            )
            density = model.material(dom.material).params.child("density")
            if unknown and block.name in weighted and density is not None and density.attrs.get("lc"):
                # FERigidSolidDomain::BodyForce reads the density at every
                # evaluation. The mass is computed once in FEBio too, so
                # without a body force the curve has no effect.
                rep.add(
                    "material parameter",
                    "density",
                    NOT_SUPPORTED,
                    f"material {dom.material}",
                    "of a rigid body, on a load curve, with a body force: the weight is computed once and would not "
                    "follow it; give a constant",
                )
            continue
        rows = line_support(model, block, dom) if line_support is not None else None
        if rows is not None:
            for row in rows:
                rep.add(*row)
            continue
        three_field = three_field_support is not None and three_field_support(model, block, dom)
        if three_field:
            # An uncoupled material on hex8 or penta6, or on a quad4 or tri3
            # shell: FEBio's three-field solid or shell, by default or by
            # name (elements/three_field_domain.py).
            kind = "three-field-shell" if dom.kind == "ShellDomain" else "three-field-solid"
            rep.add("domain", f"{kind}, {block.febio_type}", IMPLEMENTED, where)
        elif dom.kind == "SolidDomain" and block.febio_type == "hex8" and dtype in (None, "elastic-solid"):
            rep.add("domain", "elastic-solid, hex8", IMPLEMENTED, where)
        elif dom.kind == "ShellDomain" and block.febio_type == "quad4" and dtype in (None, "elastic-shell"):
            rep.add("domain", "elastic-shell, quad4", IMPLEMENTED, where)
        elif domain_support is not None and domain_support(dom.kind, block.febio_type, dtype):
            rep.add(
                "domain",
                f"{dtype or ('elastic-shell' if dom.kind == 'ShellDomain' else 'elastic-solid')}, {block.febio_type}",
                IMPLEMENTED,
                where,
            )
        else:
            rep.add(
                "domain",
                f"{dom.kind} {dtype or '(default)'}, {block.febio_type}",
                NOT_SUPPORTED,
                where,
            )
        for c in dom.params.children:
            if three_field and c.tag in ("laugon", "atol", "minaug", "maxaug"):
                # The settings of the augmented Lagrangian
                # (elements/three_field_domain.py). Off (laugon 0, FEBio's
                # default) the other three have no effect.
                on = int(float(dom.params.get("laugon", 0))) != 0
                rep.add(
                    "domain setting",
                    c.tag,
                    IMPLEMENTED if on or c.tag == "laugon" else NO_EFFECT,
                    where,
                    (
                        "augmented Lagrangian of the element pressure"
                        + (
                            "; not compared with FEBio on a shell (the comparison is a hex8 block)"
                            if dom.kind == "ShellDomain"
                            else ""
                        )
                    )
                    if on
                    else "laugon is 0",
                )
            elif dom.kind == "ShellDomain" and c.tag == "shell_thickness":
                rep.add("domain setting", c.tag, IMPLEMENTED, where)
            elif dom.kind == "ShellDomain" and c.tag == "shell_normal_nodal" and c.value == 1:
                rep.add("domain setting", c.tag, IMPLEMENTED, where)
            elif c.tag in ("secant_stress", "secant_tangent") and c.value == 0:
                # FEBio's default (FEElasticShellDomain, FEElasticSolidDomain):
                # the stress and the tangent of the material, which is what
                # is computed here. With 1 FEBio takes the material's secant
                # forms, which are not built.
                rep.add(
                    "domain setting", c.tag, IMPLEMENTED, where, "0, FEBio's default: the material's stress and tangent"
                )
            else:
                rep.add("domain setting", c.tag, NOT_SUPPORTED, where)
        try:
            mat = model.material(dom.material)
        except KeyError:
            rep.add("material", dom.material, NOT_SUPPORTED, where, "material not found")
            continue
        # One interpretation of a FEBio material, shared with the tests and
        # with compile: materials/febio.py. A solid mixture is reported with
        # its children's parameters under FEBio-style names (solid[0].E).
        bound, issues = bind_material(mat, model, uncoupled=bool(three_field))
        if shell_uncoupled_domain(block, dom) == "elastic-shell":
            issues = [
                replace(i, note=SHELL_POINTWISE_NOTE) if i.note == "uncoupled; needs a multi-field element" else i
                for i in issues
            ]
        # Axes per element from mesh data, for this part (materials/febio.py,
        # element_axes).
        _, axis_issues = element_axes(model, block, bound)
        axis_issues = axis_issues + element_maps(model, block, bound)[1]
        if bound is not None and bound.has_history and block.febio_type not in ("hex8", "penta6", "quad4", "tri3"):
            # History at the integration points is in the dedicated kernels
            # only (elements/brick_domain.py). tet4 runs on them by default,
            # but has no FEBio comparison with history yet, so it stays
            # refused.
            rep.add(
                "material",
                f"{bound.febio_type} on {block.febio_type}",
                NOT_SUPPORTED,
                where,
                "a material with history runs on hex8, penta6 and shell parts only",
            )
        if bound is not None:
            map_records.update((name, block.name) for name in map_record_names(bound))
        axis_parts.add(block.name)
        for issue in issues + axis_issues:
            rep.add(
                issue.category,
                issue.febio_name,
                issue.status,
                f"material {mat.name}",
                issue.note,
            )
        dynamic = dynamic_support is not None and any(
            str(s.control.get("analysis", "STATIC")).upper() == "DYNAMIC" for s in model.steps
        )
        used = dynamic or block.name in weighted
        density = mat.params.child("density")
        if density is not None:
            curve = used and bool(density.attrs.get("lc"))
            rep.add(
                "material parameter",
                "density",
                NOT_SUPPORTED if curve else IMPLEMENTED if used else NO_EFFECT,
                f"material {mat.name}",
                "on a load curve, with inertia or a body force: the mass is computed once and would not follow it; "
                "give a constant"
                if curve
                else ("" if dynamic else "through the body force")
                if used
                else "static analysis",
            )
        if used and prestrain_changes_volume(model, block, bound):
            # FEPrestrainElastic::Density. The mass is built from the number
            # of the input (build_system, `term.density`).
            rep.add(
                "material parameter",
                "density",
                NOT_SUPPORTED,
                f"material {mat.name}",
                "of a prestrain that changes volume, with inertia or a body force: FEBio divides the density by "
                "det Fp, and the mass here is not divided; give a prestrain with det Fp = 1 within 1e-6 at "
                "every time, or run static steps without a body force on this part",
            )

    # Shells that share nodes with solid elements. FEBio then ties the solid to
    # the shell's back face (FESSIShellDomain::FindSSI), which is not done here.
    shell_nodes, solid_nodes = set(), set()
    rigid_names = set(rigid_materials(model))
    for block in model.mesh.blocks:
        try:
            kind = model.domain_of(block.name).kind
        except KeyError:
            continue
        nodes = set(np.unique(block.connectivity).tolist())
        if kind == "ShellDomain":
            # A rigid shell part (FERigidShellDomain) is not an SSI shell
            # domain and ties nothing: a body of solid and shell parts.
            if model.domain_of(block.name).material not in rigid_names:
                shell_nodes |= nodes
        elif kind == "SolidDomain":
            # FindSSI looks at solid domains only. A truss or a spring that
            # shares a node with a shell acts on the node's `displacement`
            # degrees of freedom (the front face) and ties nothing.
            solid_nodes |= nodes
    if shell_nodes & solid_nodes:
        rep.add(
            "domain",
            "shell attached to solid elements",
            NOT_SUPPORTED,
            note="shell-solid interface (FESSIShellDomain::FindSSI)",
        )

    for r in model.mesh_data:
        if r.tag == "ElementData" and r.attrs.get("type") == "shell thickness" and isinstance(r.value, np.ndarray):
            rep.add(
                "mesh data",
                "shell thickness",
                IMPLEMENTED,
                f"part {r.attrs.get('elem_set')}",
            )
        elif r.tag == "NodeData" and isinstance(r.value, np.ndarray) and r.attrs.get("data_type", "scalar") == "scalar":
            rep.add(
                "mesh data",
                "NodeData, scalar",
                IMPLEMENTED,
                f"{r.attrs.get('name')} on {r.attrs.get('node_set')}",
                "a nodal map; where it is used is listed separately",
            )
        elif (
            r.tag == "SurfaceData"
            and isinstance(r.value, np.ndarray)
            and r.attrs.get("type") is None
            and r.attrs.get("data_type", "scalar") == "scalar"
        ):
            rep.add(
                "mesh data",
                "SurfaceData, scalar",
                IMPLEMENTED,
                f"{r.attrs.get('name')} on {r.attrs.get('surface')}",
                "a surface map; where it is used is listed separately",
            )
        elif r.tag == "ElementData" and r.attrs.get("type") == ELEMENT_AXES and r.attrs.get("elem_set") in axis_parts:
            pass  # reported with the part's material, above
        elif r.tag == "ElementData" and (r.attrs.get("name"), r.attrs.get("elem_set")) in map_records:
            pass  # a map a material reads (a prestrain gradient): reported with the part's material, above
        else:
            rep.add("mesh data", f"{r.tag} {r.attrs.get('type') or r.attrs.get('name')}", NOT_SUPPORTED)
    for r in model.mesh.other:
        if r.tag == "Edge":
            try:
                segments = len(model.mesh.edge(r.attrs.get("name")))
                rep.add(
                    "mesh",
                    "Edge",
                    IMPLEMENTED,
                    r.attrs.get("name", ""),
                    f"{segments} line2 segments; a boundary condition uses it as a node set",
                )
            except (ValueError, KeyError) as err:
                rep.add("mesh", "Edge", NOT_SUPPORTED, r.attrs.get("name", ""), str(err))
        else:
            rep.add(
                "mesh",
                r.tag,
                NO_EFFECT,
                r.attrs.get("name", ""),
                "definition only; features that use it are listed separately",
            )

    # Steps.
    if len(model.steps) != 1 and not (several_steps and model.steps):
        rep.add(
            "analysis",
            f"{len(model.steps)} steps",
            NOT_SUPPORTED,
            note="this run path runs one step only",
        )
    elif len(model.steps) > 1:
        rep.add(
            "analysis",
            f"{len(model.steps)} steps",
            IMPLEMENTED,
            note="run in sequence, each with its own Control and with its own conditions, loads and "
            "interfaces acting while it runs (listed step by step below)",
        )
    if len(model.steps) > 1:
        # Which record acts in which step, and the kind of every component
        # per step by FEBio's order of activation (model/activity.py). The
        # report prints it after its rows, and lists here what the steps ask
        # for beyond being run in sequence.
        rep.activity = build_activity(model)
        for category, name, supported, where, note in activity_rows(model, rep.activity):
            rep.add(category, name, IMPLEMENTED if supported else NOT_SUPPORTED, where, note)
    for step in model.steps:
        _inspect_control(step.control, rep, f"step {step.id}", dynamic_support)
        # A feature of a step is reported for what it is, whether or not the
        # model has other steps: with several, the row above is what keeps
        # the model from running, and these rows say what else is missing.
        for r in step.loads:
            known = load_support(r, model) if load_support is not None else None
            status, note = known if known is not None else (NOT_SUPPORTED, "")
            rep.add("load", r.type or r.tag, status, f"step {step.id}: {r.name or ''}", note)
        for r in step.contact:
            known = contact_support(r, model) if contact_support is not None else None
            status, note = known if known is not None else (NOT_SUPPORTED, "")
            if (
                status == IMPLEMENTED
                and r.type in ACTIVATED_AT_TIME_ZERO_ONLY
                and step is not model.steps[0]
                and not _fixed_rigid_target(r, model)
            ):
                # FESlidingElasticInterface::Activate projects its surfaces
                # when the interface is activated (it calls Update). The term
                # against a fixed rigid target projects in every update, the
                # first of its step included, and was compared with FEBio
                # declared in step 2 (se_al_two_steps); the
                # term between two surfaces that move was not
                # (docs/design/steps.md, section 9).
                status = NOT_SUPPORTED
                note = (
                    "declared in a step after the first: what FEBio does when it activates this interface in a "
                    "deformed state is not built"
                )
            rep.add("contact", r.type or r.tag, status, f"step {step.id}: {r.name or ''}", note)
        for r in step.other:
            if r.tag == "Rigid":
                for c in r.children:
                    status, note = _rigid_support(c, model, rigid_moved, fixed_rigid, unknown_bodies)
                    rep.add("Rigid", c.type or c.tag, status, f"step {step.id}: {c.name or ''}", note)
                continue
            if r.tag == "Constraints" and step_constraints:
                # A Constraints section in a step: each constraint is
                # activated when the step starts and deactivated when it
                # ends (FEStepComponent). Built for the types the run path
                # names in `step_constraints`.
                for c in r.children:
                    known = constraint_support(c, model) if constraint_support else None
                    status, note = known if known is not None else (NOT_SUPPORTED, "")
                    if status == IMPLEMENTED and c.type not in step_constraints:
                        status, note = NOT_SUPPORTED, "declared in a step: activation by step is not built for it"
                    rep.add("Constraints", c.type or c.tag, status, f"step {step.id}: {c.name or ''}", note)
                continue
            note = ""
            if r.tag == "Initial":
                # FENodalIC::Activate writes its values when the step starts.
                note = "initial conditions declared in a step: only those of the top-level Initial section are built"
            rep.add(r.tag, r.type or r.tag, NOT_SUPPORTED, f"step {step.id}", note)
    for name, step_id, lost in rotations_returned_to_zero(model):
        # FEBio's rule, followed; said out loud because it moves the body.
        rep.add(
            "Rigid",
            "rigid_rotation",
            IMPLEMENTED,
            f"step {step_id}: body {name}",
            f"this step prescribes a rotation, so the fixed rotation component(s) {', '.join(lost)} return to zero "
            "from the value the body had, as in FEBio. To keep them, prescribe all three rotation components "
            "with relative 1 (zero for those to keep)",
        )
    tied = {**rigid_moved, **unknown_bodies} if tied_rigid_nodes else None
    for r in model.boundary:
        _inspect_bc(
            r,
            model,
            rep,
            tied=tied,
            vector_conditions=surface_conditions,
            deformation_conditions=deformation_conditions,
            linear_constraints=linear_constraints,
        )
    for step in model.steps:
        for r in step.boundary:
            # With several steps, the row says which step declares it.
            _inspect_bc(
                r,
                model,
                rep,
                f"step {step.id}: " if len(model.steps) > 1 else "",
                tied=tied,
                in_step=True,
                vector_conditions=surface_conditions,
                deformation_conditions=deformation_conditions,
                linear_constraints=linear_constraints,
            )
    for r in model.loads:
        known = load_support(r, model) if load_support is not None else None
        status, note = known if known is not None else (NOT_SUPPORTED, "")
        rep.add("load", r.type or r.tag, status, r.name or "", note)
    for r in model.contact:
        # contact_support: optional function (record, model) -> (status, note).
        status, note = contact_support(r, model) if contact_support is not None else (NOT_SUPPORTED, "")
        rep.add("contact", r.type or r.tag, status, r.name or "", note)
    for r in model.other_sections:
        if r.tag == "Discrete" and discrete_support is not None:
            for row in discrete_support(model):
                rep.add(*row)
            continue
        if r.tag == "Rigid":
            for c in r.children:
                status, note = _rigid_support(c, model, rigid_moved, fixed_rigid, unknown_bodies)
                rep.add("Rigid", c.type or c.tag, status, c.name or "", note)
            continue
        if r.children:
            for c in r.children:
                # constraint_support: optional function (record, model) ->
                # (status, note), or None for a constraint it does not know.
                known = None
                if r.tag == "Constraints" and constraint_support:
                    known = constraint_support(c, model)
                elif r.tag == "Initial" and initial_support:
                    known = initial_support(c, model)
                status, note = known if known is not None else (NOT_SUPPORTED, "")
                rep.add(r.tag, c.type or c.tag, status, c.name or "", note)
    for lc in model.load_controllers:
        if lc.type == "math":
            # FEMathController: a function of time given as an expression.
            try:
                lc.math_function()
            except ValueError as err:
                rep.add("load controller", "math", NOT_SUPPORTED, f"id {lc.id}", str(err))
            else:
                rep.add("load controller", "math", IMPLEMENTED, f"id {lc.id}", "a function of t")
            continue
        interp, extend = lc.interpolate, lc.extend
        ok = (
            lc.type == "loadcurve"
            and interp in ("LINEAR", "STEP", "SMOOTH", "SMOOTH STEP")
            and extend in EXTEND_MODES
            and lc.points is not None
            and len(lc.points) >= 2
        )
        note = ""
        if ok and extend in ("REPEAT", "REPEAT OFFSET") and lc.points[-1, 0] < lc.points[0, 0]:
            # The period would be negative: FEBio's loop in
            # PointCurve::ExtendValue would not end, and LoadController.value
            # raises. Said here, before a run.
            ok = False
            note = f"{extend} needs the last point later than the first"
        elif ok and not lc.points_in_order:
            # FEBio does not sort the points; neither does this code.
            note = (
                "the points are not in time order: evaluated in file order by FEBio's search, as FEBio does, "
                "which is not the curve through the sorted points"
            )
        rep.add(
            "load controller",
            f"{lc.type}, {interp}, {extend}",
            IMPLEMENTED if ok else NOT_SUPPORTED,
            f"id {lc.id}",
            note,
        )

    # Output requests.
    if model.output is not None:
        for sec in model.output.children:
            if sec.tag == "plotfile":
                for v in sec.all("var"):
                    # A name with a producer in the output registry is
                    # written; any other is not, and the run proceeds.
                    name = v.attrs.get("type")
                    variable = plot_variable(name)
                    if variable is None:
                        rep.add("plot variable", name, NOT_WRITTEN)
                    else:
                        note = variable.note(model) if variable.note else ""
                        rep.add("plot variable", name, IMPLEMENTED, note=note)
            elif sec.tag != "logfile":
                for c in sec.children or [sec]:
                    rep.add(
                        "output",
                        f"{sec.tag}/{c.tag}",
                        NOT_WRITTEN,
                        note=str(c.attrs.get("data", "")),
                    )
        # Log data: a record is written when every name of its `data` has a
        # producer and its items resolve (output/logdata.py).
        for record in log_records(model):
            where = record.file or (record.surface or "")
            if record.problem:
                rep.add("output", f"logfile/{record.kind}", NOT_WRITTEN, where, f"{record.title}: {record.problem}")
            else:
                rep.add("output", f"logfile/{record.kind}", IMPLEMENTED, where, record.title)
    return rep


TIME_INTEGRATION_SETTINGS = ("rhoi", "alpha", "beta", "gamma")


def _inspect_control(control, rep, where, dynamic_support=None):
    """Report the settings of one Control section and of its solver as followed,
    without effect or not supported. The time stepper and qn_method have one
    row each; of the settings inside them only one of the time stepper that is
    not known gets a row. `dynamic_support` answers for a DYNAMIC analysis."""
    dynamic = str(control.get("analysis", "STATIC")).upper() == "DYNAMIC"
    for c in control.children:
        if c.tag == "analysis":
            if dynamic and dynamic_support is not None:
                status, note = dynamic_support(control)
                rep.add("analysis", c.value, status, where, note)
            else:
                ok = str(c.value).upper() == "STATIC"
                rep.add("analysis", c.value, IMPLEMENTED if ok else NOT_SUPPORTED, where)
        elif c.tag == "plot_range":
            # FEBioModel::Write (FEBioLib/FEBioModel.cpp). The range is two
            # step numbers, nmin and nmax, with -1 for nmax meaning no upper
            # limit. FEBio tests a step against them only when the step has
            # no time stepper (`m_timeController == nullptr`); with one,
            # every converged step is in range and the initial state is
            # written whatever nmin is. Without one, the steps from nmin to
            # nmax are written and the last step always, and the initial
            # state only for nmin 0 or plot_zero_state. Seen with FEBio
            # 4.13.0 (tests/test_plot_range.py). Every converged time step is
            # a candidate here, as the plot level selects (`plot_level`
            # below), so a range FEBio applies is not followed and is refused.
            everything = list(np.atleast_1d(c.value)) == [0, -1]
            stepper = control.child("time_stepper") is not None
            if everything:
                note = "0,-1: no limit; the plot level selects the states"
            elif stepper:
                note = "FEBio applies the range only without a time stepper: the plot level selects the states"
                if float(control.get("plot_stride", 1)) != 1:
                    note += "; plot_stride counts from its first number, as in FEBio"
            else:
                note = "without a time stepper FEBio writes only the steps of the range and the last one: not followed"
            rep.add("control", "plot_range", NO_EFFECT if everything or stepper else NOT_SUPPORTED, where, note)
        elif c.tag == "plot_stride":
            # FEBioModel::WritePlot (results.py, PlotStride). FEAnalysis::Init
            # stops the run for a stride below 1.
            stride = float(c.value)
            if stride >= 1:
                note = "" if stride == 1 else "the plot file only; every state stays in Results.states"
                rep.add("control", c.tag, IMPLEMENTED, where, note)
            else:
                rep.add("control", c.tag, NOT_SUPPORTED, where, "FEBio refuses a stride below 1")
        elif c.tag in CONTROL_IMPLEMENTED:
            rep.add("control", c.tag, IMPLEMENTED, where)
        elif c.tag == "output_level":
            # FEBioModel::WriteData, with the level of the step that runs:
            # the run selects the states the log is written for
            # (analysis/steps.py, Results.log_states; output/logdata.py).
            level = str(c.value).strip()
            notes = {
                "OUTPUT_MAJOR_ITRS": "",
                "OUTPUT_MUST_POINTS": "a record at each must point of the time stepper; none without one",
                "OUTPUT_FINAL": "one record when the whole run ends, as FEBio (CB_SOLVED; the last step's level)",
                "OUTPUT_NEVER": "no record in this step",
            }
            if level in notes:
                rep.add("control", f"output_level {level}", IMPLEMENTED, where, notes[level])
            else:
                rep.add(
                    "control",
                    f"output_level {level}",
                    NO_EFFECT,
                    where,
                    "not followed: log data is written for every converged time step",
                )
        elif c.tag == "output_stride":
            followed = str(c.value) == "1"
            note = "" if followed else "not followed: log data is written for every converged time step"
            rep.add("control", c.tag, IMPLEMENTED if followed else NO_EFFECT, where, note)
        elif c.tag in CONTROL_NO_EFFECT:
            rep.add("control", c.tag, NO_EFFECT, where, CONTROL_NO_EFFECT[c.tag])
        elif c.tag == "solver":
            if c.type not in (None, "solid"):
                rep.add("solver", c.type, NOT_SUPPORTED, where)
            for s in c.children:
                if s.tag in SOLVER_IMPLEMENTED:
                    rep.add("solver setting", s.tag, IMPLEMENTED, where)
                elif s.tag in SOLVER_WITH_INPUT:
                    method = s.type or s.value or "BFGS"  # FEBio's default for no type
                    known = s.tag != "qn_method" or method in QN_METHODS
                    note = SOLVER_WITH_INPUT[s.tag]
                    if not known:
                        # Not a reason to refuse the model here: a run built
                        # as full Newton does not follow qn_method.
                        note = (
                            f'"{method}" is not built: a run refuses it (nonlinear="input"); '
                            'nonlinear="newton" runs the input with full Newton'
                        )
                    rep.add("solver setting", s.tag, IMPLEMENTED if known else NO_EFFECT, where, note)
                    for q in s.children if s.tag == "qn_method" else ():
                        if q.tag == "jfnk_eps" and method == "JFNK":
                            rep.add("solver setting", "qn_method jfnk_eps", NO_EFFECT, where, "of JFNK, not built")
                        elif q.tag not in QN_SETTINGS:
                            note = "not a setting of qn_method: FEBio does not read the input"
                            rep.add("solver setting", f"qn_method {q.tag}", NOT_SUPPORTED, where, note)
                        elif method not in ("BFGS", "Broyden"):
                            note = "of BFGS and Broyden; with this type FEBio does not read the input"
                            rep.add("solver setting", f"qn_method {q.tag}", NO_EFFECT, where, note)
                elif dynamic and dynamic_support is not None and s.tag in TIME_INTEGRATION_SETTINGS:
                    rep.add("solver setting", s.tag, IMPLEMENTED, where, "time integration")
                elif s.tag == "arc_length" and s.value != 0:
                    rep.add("solver setting", "arc_length", NOT_SUPPORTED, where)
                elif s.tag == "logSolve" and s.value != 0:
                    # FESolidSolver2::Residual: a transformation of the
                    # residual from the second step on (Aggarwal's method),
                    # which lets FEBio take steps this code cannot.
                    rep.add("solver setting", "logSolve", NOT_SUPPORTED, where, "the residual transformation")
                elif s.tag in SOLVER_NO_EFFECT:
                    rep.add(
                        "solver setting",
                        s.tag,
                        NO_EFFECT,
                        where,
                        SOLVER_NO_EFFECT[s.tag],
                    )
                else:
                    rep.add("solver setting", s.tag, NOT_SUPPORTED, where)
        elif c.tag == "plot_level":
            # FEBioModel::WritePlot, with the level of the step that runs
            # (analysis/steps.py, `run`).
            notes = {
                "PLOT_MAJOR_ITRS": "",
                "PLOT_MUST_POINTS": "a state at each must point of the time stepper; none without one",
                "PLOT_STEP_FINAL": "one state when the step ends (CB_STEP_SOLVED), and the state at time zero",
                "PLOT_FINAL": "one state when the whole run ends (CB_SOLVED; the last step's level), "
                "and the state at time zero",
            }
            level = str(c.value).strip()
            rep.add(
                "control",
                f"plot_level {level}",
                IMPLEMENTED if level in notes else NOT_SUPPORTED,
                where,
                notes.get(level, ""),
            )
        elif c.tag == "time_stepper":
            ok = c.type in (None, "default")
            rep.add(
                "control",
                "time_stepper",
                IMPLEMENTED if ok else NOT_SUPPORTED,
                where,
                "step sizes follow the iteration count, which can differ from FEBio's (full Newton here)",
            )
            for s_ in c.children:
                if s_.tag not in (
                    "max_retries",
                    "opt_iter",
                    "dtmin",
                    "dtmax",
                    "aggressiveness",
                    "cutback",
                    "dtforce",
                ):
                    rep.add("time stepper setting", s_.tag, NOT_SUPPORTED, where)
        else:
            rep.add("control", c.tag, NOT_SUPPORTED, where)


_BC_FLAGS = {
    "zero displacement": ("x_dof", "y_dof", "z_dof"),
    "zero shell displacement": ("sx_dof", "sy_dof", "sz_dof"),
    "zero rotation": ("u_dof", "v_dof", "w_dof"),
}
_BC_PRESCRIBED = {
    "prescribed displacement": ("x", "y", "z"),
    "prescribed shell displacement": ("sx", "sy", "sz"),
    "prescribed rotation": ("u", "v", "w"),
}


def _tied_support(r, model, tied, in_step) -> tuple:
    """Coverage of a "rigid" boundary condition (FERigidNodeSet), which makes
    the nodes of a node set nodes of a rigid body. `tied` holds the bodies
    that are read: those kept as geometry (fixed, or moved by the input) and
    those with unknowns; it is None for a run path that does not read the
    condition. Declared in a step (`in_step`), the condition holds while
    that step runs, from where its nodes are when the step starts
    (constraints/rigid_parts.py, StepTie)."""
    if tied is None:
        return NOT_SUPPORTED, ""
    step = next((s for s, other in step_tied_records(model) if other is r), None) if in_step else None
    try:
        nodes = set(np.asarray(model.mesh.node_set_indices(r.attrs.get("node_set", ""))).tolist())
    except KeyError:
        return NOT_SUPPORTED, f"node set {r.attrs.get('node_set')!r} not resolved"
    # `clamp_shells` (hidden in FEBio, on by default) acts on shell nodes
    # only, which are refused below whatever it says.
    extra = [c.tag for c in r.children if c.tag not in ("rb", "clamp_shells")]
    if extra:
        return NOT_SUPPORTED, f"setting {extra[0]!r}"
    body = _rigid_body_name(model, r.get("rb"))
    if body is None:
        return NOT_SUPPORTED, f"rigid body {r.get('rb')!r} not found"
    if body not in tied:
        return NOT_SUPPORTED, f"rigid body {body!r} can move under the loads"
    for b in model.mesh.blocks:
        try:
            shell = model.domain_of(b.name).kind == "ShellDomain"
        except KeyError:
            continue
        if shell and nodes & set(np.unique(b.connectivity).tolist()):
            return NOT_SUPPORTED, f"nodes of shell part {b.name!r} (their shell displacements are clamped in FEBio)"
    when = ""
    if step is not None:
        problem = step_tie_problem(model, step, r)
        if problem:
            return NOT_SUPPORTED, problem
        when = f", while step {model.steps[step].id} runs, from where they are when it starts"
    if not hasattr(tied[body], "moves"):
        return IMPLEMENTED, f"{len(nodes)} nodes follow rigid body {body!r}, which has unknowns{when}"
    how = "moved by the input" if tied[body].moves else "fixed"
    return IMPLEMENTED, f"{len(nodes)} nodes follow rigid body {body!r}, which is {how}{when}"


def _inspect_bc(
    r,
    model,
    rep,
    prefix="",
    tied=None,
    in_step=False,
    vector_conditions=False,
    deformation_conditions=False,
    linear_constraints=None,
):
    """Report one boundary condition: whether it runs, and the note of the
    module that reads it. `in_step`: declared in a step. The other
    arguments after `prefix` say which conditions the run path reads (see
    `inspect`)."""
    where = prefix + (r.name or "")
    if r.tag == "bc" and r.type == "linear constraint" and linear_constraints is not None:
        # FELinearConstraint: a degree of freedom that follows others, by
        # elimination (constraints/linear_constraints.py).
        supported, note = linear_constraints(r, model, in_step)
        rep.add("boundary condition", r.type, IMPLEMENTED if supported else NOT_SUPPORTED, where, note)
        return
    if r.tag == "bc" and r.type == RIGID_TIED:
        status, note = _tied_support(r, model, tied, in_step)
        rep.add("boundary condition", r.type, status, where, note)
        return
    # Prescribed conditions with a module of their own: the condition's type
    # -> (module, whether the run path reads it).
    own_module = {
        normal_displacement.TYPE: (normal_displacement, vector_conditions),
        prescribed_deformation.TYPE: (prescribed_deformation, deformation_conditions),
    }
    if r.tag == "bc" and r.type in own_module:
        module, read = own_module[r.type]
        if not read:
            # A run path that does not read the condition.
            rep.add("boundary condition", r.type, NOT_SUPPORTED, where)
            return
        supported, note = module.inspect_condition(r, model)
        if supported:
            # As for a prescribed displacement: FEBio stops with "Rigid
            # nodes cannot be prescribed".
            if module is normal_displacement:
                nodes = normal_displacement.surface_nodes(normal_displacement.surface_of(model, r))
            else:
                nodes = model.mesh.node_set_indices(r.attrs["node_set"])
            for material, rigid_nodes in rigid_part_nodes(model).items():
                shared = int(np.isin(nodes, rigid_nodes).sum())
                if shared:
                    supported = False
                    note = (
                        f"{shared} of its nodes belong to rigid body {material!r}: FEBio stops with "
                        '"Rigid nodes cannot be prescribed"'
                    )
        rep.add("boundary condition", r.type, IMPLEMENTED if supported else NOT_SUPPORTED, where, note)
        return
    if r.tag != "bc" or r.type not in {**_BC_FLAGS, **_BC_PRESCRIBED}:
        rep.add("boundary condition", r.type or r.tag, NOT_SUPPORTED, where)
        return
    try:
        model.mesh.node_set_indices(r.attrs.get("node_set", ""))
    except KeyError:
        rep.add(
            "boundary condition",
            r.type,
            NOT_SUPPORTED,
            where,
            f"node set {r.attrs.get('node_set')!r} not resolved",
        )
        return
    known = set(_BC_FLAGS.get(r.type, ())) | ({"dof", "value", "relative"} if r.type in _BC_PRESCRIBED else set())
    status, note = IMPLEMENTED, ""
    for c in r.children:
        if c.tag not in known:
            status, note = NOT_SUPPORTED, f"setting {c.tag!r}"
    if r.type in _BC_PRESCRIBED:
        if r.get("relative", 0) != 0 and r.type == "prescribed rotation":
            # Built for displacement and shell displacement only: FEBio's
            # rotation of a beam node across steps has not been compared.
            status, note = NOT_SUPPORTED, "relative = 1"
        if r.get("dof") not in _BC_PRESCRIBED[r.type]:
            status, note = NOT_SUPPORTED, f"dof {r.get('dof')!r}"
        try:
            nodal_scale(model, r)
        except PrescribedValueError as err:
            status, note = NOT_SUPPORTED, str(err)
        else:
            if status == IMPLEMENTED and r.child("value").attrs.get("type") in ("map", "math"):
                note = "one value per node, from a NodeData map"
    # A node of a rigid body follows the body. FEBio 4.13.0: a fixed
    # condition on such a node changes nothing (the same result with and
    # without it), and a prescribed one stops the run at initialization
    # with "Rigid nodes cannot be prescribed."
    nodes = model.mesh.node_set_indices(r.attrs["node_set"])
    for material, rigid_nodes in rigid_part_nodes(model).items():
        shared = int(np.isin(nodes, rigid_nodes).sum())
        if not shared:
            continue
        if r.type in _BC_PRESCRIBED:
            status = NOT_SUPPORTED
            note = (
                f"{shared} of its nodes belong to rigid body {material!r}: FEBio stops with "
                '"Rigid nodes cannot be prescribed"'
            )
        elif status == IMPLEMENTED:
            note = (note + "; " if note else "") + (
                f"no effect on {shared} node(s) of rigid body {material!r}, which follow the body, as in FEBio"
            )
    rep.add("boundary condition", r.type, status, where, note)


# ---------------------------------------------------------------------------
# compiled model and state


@dataclass
class CompiledDomain:
    """One part on the device: brick geometry, maps, material and work arrays."""

    def update_parameters(self, time: float):
        """Material parameters at `time`, for parameters on a load curve.

        FEBio evaluates load curves at the time of the step being solved and
        multiplies the parameter by the curve value. Parameters live in a
        device array here, so this is one small host-to-device write per step.
        """
        if self.material.time_dependent:
            pvec = self.material.model.param_vector(wp.float64)
            self.params.assign([pvec(*self.material.param_values(time))])

    name: str
    kind: str  # "SolidDomain" or "ShellDomain"
    material: Any  # BoundMaterial (materials/febio.py)
    kernel: Any
    count: int
    X: wp.array  # (E, 8) vec3d reference positions of the brick nodes
    dofmap: wp.array  # (E, 24) int32
    params: wp.array
    geom: wp.array
    fe: wp.array  # (E, 24)
    ke: wp.array  # (E, 24, 24)
    sigma: wp.array  # (E, Q) mat33d
    status: wp.array  # (E,)


@dataclass
class Prescribed:
    dofs: np.ndarray  # global degrees of freedom
    scale: np.ndarray  # (n,) value at each degree of freedom, before the load curve
    load_controller: int | None  # id, or None for a constant


@dataclass
class CompiledModel:
    model: Model
    report: CoverageReport
    device: Any
    dof_index: np.ndarray  # (N, 6) global degree of freedom, or -1
    ndof: int
    domains: list
    fixed: np.ndarray  # (ndof,) bool
    prescribed: list  # Prescribed
    free: np.ndarray  # indices of the equations to solve
    dN: wp.array  # (Q, 8, 3)
    gw: wp.array  # (Q,)
    directors: np.ndarray | None = None  # (N, 3) shell directors d0, host
    constrained_device: Any = None  # (ndof,) int32 on the device: 1 = fixed or prescribed

    def prescribed_values(self, time: float):
        """(dofs, values) of all prescribed degrees of freedom at `time`."""
        dofs, vals = [], []
        for p in self.prescribed:
            f = 1.0 if p.load_controller is None else self.model.load_controller(p.load_controller).value(time)
            dofs.append(p.dofs)
            vals.append(p.scale * f)
        if not dofs:
            return np.zeros(0, np.int64), np.zeros(0)
        return np.concatenate(dofs), np.concatenate(vals)

    def state(self, requires_grad: bool = False) -> State:
        """A zero state (reference configuration) for this model.

        The call mirrors Newton's `Model.state(requires_grad=...)`.
        """
        u = wp.zeros(self.ndof, dtype=wp.float64, device=self.device, requires_grad=requires_grad)
        return State(time=0.0, u=u)


@dataclass
class State:
    """The solution at one time. FEBio keeps this on nodes and material points."""

    time: float
    u: wp.array  # (ndof,) float64 global displacement vector


def shell_directors(model: Model) -> np.ndarray | None:
    """Initial nodal directors d0, as FEModel::InitShells computes them:
    at each shell node, the average over the attached element corners of the
    corner normal times the thickness there.
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FECore/FEModel.cpp
    """
    mesh = model.mesh
    D = np.zeros((len(mesh.nodes), 3))
    count = np.zeros(len(mesh.nodes), dtype=int)
    any_shell = False
    for block in mesh.blocks:
        dom = model.domain_of(block.name)
        if dom.kind != "ShellDomain" or dom.material in rigid_materials(model):
            # A rigid shell part has no director (FERigidShellDomain adds no
            # shell unknowns); one that shares nodes with a deformable shell
            # and moves is refused (constraints/rigid_parts.py).
            continue
        any_shell = True
        h = shell_thickness(model, block)
        n = block.connectivity.shape[1]
        for e, conn in enumerate(block.connectivity):
            r0 = mesh.nodes[conn]
            for j in range(n):
                a, b, c = r0[j], r0[(j + 1) % n], r0[j - 1]
                d = np.cross(b - a, c - a)
                D[conn[j]] += d / np.linalg.norm(d) * h[e, j]
                count[conn[j]] += 1
    if not any_shell:
        return None
    nz = count > 0
    D[nz] /= count[nz, None]
    return D


def shell_thickness(model: Model, block) -> np.ndarray:
    """Thickness at each node of each shell element, shape (E, nodes).

    From <ElementData type="shell thickness"> if present, otherwise from the
    domain's <shell_thickness> (FEBio ignores a domain value of 0).
    """
    n = block.connectivity.shape[1]
    data = model.element_data("shell thickness", block.name)
    dom = model.domain_of(block.name)
    h_dom = float(dom.params.get("shell_thickness", 0.0))
    # When both are given, FEBio uses the element data. Checked by running
    # FEBio 4.13.0 on the single-shell reference with each one and with both.
    if data is not None:
        return np.asarray(data.value, dtype=np.float64).reshape(block.count, n)
    if h_dom > 0.0:
        # FEShellDomainNew::AssignDefaultShellThickness
        return np.full((block.count, n), h_dom)
    raise ValueError(f"shell part {block.name!r} has no thickness")


def compile(model: Model, device=None) -> CompiledModel:
    """Check coverage, then build the device representation of a Model.

    Raises CoverageError, carrying the report, if the model needs a feature
    that is not yet supported.
    """
    report = inspect(model)
    if not report.runnable:
        raise CoverageError(report)
    device = wp.get_device(device)
    mesh = model.mesh
    N = len(mesh.nodes)

    # Degrees of freedom: x, y, z at every node; sx, sy, sz at shell nodes.
    active = np.zeros((N, 6), dtype=bool)
    active[:, :3] = True
    for block in mesh.blocks:
        if model.domain_of(block.name).kind == "ShellDomain":
            active[np.unique(block.connectivity), 3:] = True
    dof_index = np.full((N, 6), -1, dtype=np.int32)
    dof_index[active] = np.arange(active.sum(), dtype=np.int32)
    ndof = int(active.sum())

    directors = shell_directors(model)
    dN = wp.array(shape_derivatives(), dtype=wp.float64, device=device)
    gw = wp.array(GAUSS_WEIGHTS, dtype=wp.float64, device=device)

    domains = []
    for block in mesh.blocks:
        dom = model.domain_of(block.name)
        mat = model.material(dom.material)
        bound, _ = bind_material(mat, model)
        pvec = bound.model.param_vector(wp.float64)
        gvec = bound.model.geometry_vector(wp.float64)
        conn = block.connectivity
        E = block.count
        if dom.kind == "SolidDomain":
            X = mesh.nodes[conn]  # (E, 8, 3)
            dofmap = dof_index[conn][:, :, :3].reshape(E, 24)
        else:
            # Shell as a brick: nodes 0..3 are the back face (X - d0, shell
            # degrees of freedom), nodes 4..7 the front face (X, displacement
            # degrees of freedom). See elements/brick8.py.
            front = mesh.nodes[conn]
            back = front - directors[conn]
            X = np.concatenate([back, front], axis=1)
            dofmap = np.concatenate([dof_index[conn][:, :, 3:], dof_index[conn][:, :, :3]], axis=1).reshape(E, 24)
        nq = len(GAUSS_WEIGHTS)
        # One geometry row per element: material axes from the input's
        # mat_axis (identity where a model declares axes and the input has
        # none), or from <ElementData type="mat_axis"> for the part.
        geometry = with_element_axes(bound, model, block).geometry_array(E)
        domains.append(
            CompiledDomain(
                name=block.name,
                kind=dom.kind,
                material=bound,
                kernel=make_brick_kernel(bound),
                count=E,
                X=wp.array(X, dtype=wp.vec3d, device=device),
                dofmap=wp.array(dofmap.astype(np.int32), dtype=wp.int32, device=device),
                params=wp.array([pvec(*bound.param_values(0.0))], dtype=pvec, device=device),
                geom=wp.array(geometry, dtype=gvec, device=device),
                fe=wp.zeros((E, 24), dtype=wp.float64, device=device),
                ke=wp.zeros((E, 24, 24), dtype=wp.float64, device=device),
                sigma=wp.zeros((E, nq), dtype=wp.mat33d, device=device),
                status=wp.zeros(E, dtype=wp.int32, device=device),
            )
        )

    # Boundary conditions. FEBio counterparts: FEFixedDisplacement,
    # FEFixedShellDisplacement, FEPrescribedDisplacement, FEPrescribedShellDisplacement.
    fixed = np.zeros(ndof, dtype=bool)
    prescribed = []
    for r in model.boundary + [b for s in model.steps for b in s.boundary]:
        nodes = mesh.node_set_indices(r.attrs["node_set"])
        if r.type in _BC_FLAGS:
            for flag in _BC_FLAGS[r.type]:
                if r.get(flag, 0):
                    d = dof_index[nodes, DOF_NAMES.index(flag[: -len("_dof")])]
                    fixed[d[d >= 0]] = True
        else:
            d = dof_index[nodes, DOF_NAMES.index(r.get("dof"))]
            lc = r.child("value").attrs.get("lc")
            prescribed.append(
                Prescribed(
                    dofs=d[d >= 0],
                    scale=nodal_scale(model, r)[d >= 0],
                    load_controller=int(lc) if lc else None,
                )
            )
    constrained = fixed.copy()
    for p in prescribed:
        constrained[p.dofs] = True
    free = np.flatnonzero(~constrained)

    return CompiledModel(
        model=model,
        report=report,
        device=device,
        dof_index=dof_index,
        ndof=ndof,
        domains=domains,
        fixed=fixed,
        prescribed=prescribed,
        free=free,
        constrained_device=wp.array(constrained.astype(np.int32), dtype=wp.int32, device=device),
        dN=dN,
        gw=gw,
        directors=directors,
    )
