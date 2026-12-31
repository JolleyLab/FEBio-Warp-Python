"""Log data: FEBio's <logfile> records, written as FEBio writes them.

Design note: docs/design/output.md.

FEBio counterpart
    The data records of FECore (DataRecord and NodeDataRecord,
    ElementDataRecord, FaceDataRecord, FESurfaceDataRecord), as
    FEBioOutputSection::ParseLogfile reads them from the input, and the log
    data classes of FEBioMech/FEBioMechData.cpp, registered by name in
    FEBioMech/FEBioMechModule.cpp.
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FECore/DataRecord.cpp
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioXML/FEBioOutputSection.cpp
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEBioMechData.cpp

Same as FEBio
    A record is one child of <logfile>: `node_data`, `element_data`,
    `face_data` or `surface_data`, with `data` a list of names separated by
    semicolons. For every output state it writes one row per item: the item
    number, then one value per name.

    Where it goes (DataRecord::Write). With `file="name"` the rows go to
    that file, beside the log file, under three lines

        *Step  = <time steps completed in the analysis step>
        *Time  = <time, 9 significant digits>
        *Data  = <the `name` attribute, or the data string>

    unless `comments="off"`. Without `file` the rows go to the log file
    itself, under "Data Record #n", a line of "=", and "Step =", "Time ="
    and "Data =". A record with a file leaves the same heading in the log
    file with "File = name".

    Numbers (DataRecord::printToString): the item and the values separated
    by `delim` (one space by default), values at 12 significant digits, as a
    C++ stream with precision 12 prints them. With `format="..."` the row is
    the format string with %i replaced by the item, %l by the row number
    from 1, %g by the next value at 6 significant digits (the stream's
    default precision), %t by a tab (DataRecord::printToFormatString).

    Items. `node_data`: the node set named by `node_set`, or the node IDs in
    the element's text, or every node. `element_data`: the element set named
    by `elem_set` (a part and a discrete set are element sets too), or the
    IDs in the text, or every element, the springs included, which FEBio
    numbers on from the largest element ID. `face_data`: the facets of
    `surface`, numbered from 1. `surface_data`: one row for `surface`.

    The names (the log data classes). They are not the plot variable names:
    for an element, `Ux`, `Uy`, `Uz` are components of the right stretch
    tensor U (FELogElemRightStretchX), not displacements; `s1` and `E1` are
    the mean over the integration points of the largest principal value at
    each point, not the principal value of the mean; `discrete element
    force` is the signed scalar force of a spring (the plot variable of the
    same name is the force vector). An element without the quantity (a
    spring asked for a stress) gets 0, as in FEBio.

When
    FEBioModel::WriteData, with the output level of the step that runs:
    OUTPUT_MAJOR_ITRS, a record at time zero (if it is the first step's
    level) and one per converged time step; OUTPUT_MUST_POINTS, one at each
    must point of the time stepper; OUTPUT_FINAL, one when the whole run
    ends (if it is the last step's level); OUTPUT_NEVER, none. The run
    selects the states (`Results.log_states`, analysis/steps.py).

Different, and why
    FEBio writes a record when a step converges; here the records are
    written after the run, from the states the run selected for the log.
    `output_level` OUTPUT_MINOR_ITRS and `output_stride` other than 1 are
    not followed; the coverage report says so.

    The log file holds the data records only, not FEBio's log of the
    solution.

    The item of a `surface_data` row is, in FEBio, the place of the surface
    among the surfaces its features made (FEMesh::FindSurfaceIndex). Here it
    is the place of the surface among the surfaces of the contact
    interfaces, which is the same number for the inputs compared so far (1).

Not written
    A record with a name that is not in the tables below, or whose items
    cannot be resolved, is left out whole and the coverage report lists it
    as "not written"; so is an element_data record that asks for `Fxx` ...
    `Fzz` or `x`, `y`, `z` of a beam or a spring, which FEBio has and
    which are built for solid, shell and linear-truss parts only (docs/design/output.md,
    section 3.9). `domain_data` and `model_data` are not written.

Uses only the standard library and NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..io.atomic import gathering, replace_file

# Order of the six components of a symmetric tensor in the results
# (FEBio's mat3ds order: xx, yy, zz, xy, yz, xz).
_SYMMETRIC = ("x", "y", "z", "xy", "yz", "xz")


# ---------------------------------------------------------------------------
# element values that only the log asks for, from the values at the points


def exact_eigen(tensors: np.ndarray) -> np.ndarray:
    """Eigenvalues of symmetric 3 x 3 tensors, (..., 3, 3) -> (..., 3), in
    descending order, by the closed form of FEBio's mat3ds::exact_eigen
    (FECore/mat3d.cpp), which its log variables s1, s2, s3 and E1, E2, E3
    use. The closed form loses digits through an arcsine, so a library
    eigenvalue routine would not give FEBio's last digits."""
    tensors = np.asarray(tensors, dtype=np.float64)
    trace = np.trace(tensors, axis1=-2, axis2=-1)
    S = tensors - (trace / 3.0)[..., None, None] * np.eye(3)
    S2 = S @ S
    T = S2 - (np.trace(S2, axis1=-2, axis2=-1) / 3.0)[..., None, None] * np.eye(3)
    nS = np.sqrt((S * S).sum(axis=(-2, -1)))
    nT = np.sqrt((T * T).sum(axis=(-2, -1)))
    D = nS * nT
    some = D > 0.0
    w = np.clip(np.divide((S * T).sum(axis=(-2, -1)), D, out=np.zeros_like(D), where=some), -1.0, 1.0)
    t = np.arcsin(w) / 3.0
    s3, s2 = np.sqrt(3.0), np.sqrt(2.0)
    z = trace / s3
    out = np.stack(
        [
            z / s3 + (nS / s2) * (np.sin(t) / s3 + np.cos(t)),
            z / s3 - (s2 / s3) * nS * np.sin(t),
            z / s3 + (nS / s2) * (np.sin(t) / s3 - np.cos(t)),
        ],
        axis=-1,
    )
    # A multiple of the identity: FEBio returns the diagonal.
    diagonal = np.stack([tensors[..., 0, 0], tensors[..., 1, 1], tensors[..., 2, 2]], axis=-1)
    return np.where(some[..., None], out, diagonal)


def right_stretch(strain: np.ndarray) -> np.ndarray:
    """The right stretch tensor U = sqrt(C), C = 1 + 2 E, from Lagrange
    strains (..., 3, 3) -> (..., 3, 3). FEBio:
    FEElasticMaterialPoint::RightStretch, by the eigenvalues and
    eigenvectors of C."""
    C = 2.0 * np.asarray(strain, dtype=np.float64) + np.eye(3)
    values, vectors = np.linalg.eigh(C)
    return np.einsum("...ik,...k,...jk->...ij", vectors, np.sqrt(values), vectors)


def symmetric_components(tensors: np.ndarray) -> np.ndarray:
    """(..., 3, 3) -> (..., 6) in FEBio's order xx, yy, zz, xy, yz, xz."""
    return np.stack([tensors[..., i, j] for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))], axis=-1)


# ---------------------------------------------------------------------------
# FEBio's log names -> where the value is in a StateResult


def _nodal(field_name: str, component: int):
    def values(model, state):
        kept = getattr(state, field_name)
        return None if kept is None else kept[:, component]

    return values


#: node_data: name -> values(model, state), one number per node, or None
#: where the state does not have the quantity (a velocity in a static step).
NODE_DATA = {}
for _k, _axis in enumerate("xyz"):
    # FELogNodeXPos, FELogNodeXDisp, FELogNodeXVel, FELogNodeXAcc,
    # FELogNodeForceX. The acceleration is FENode::m_at: zero in a static
    # step, and the predictor's value in a static step after a dynamic one.
    NODE_DATA[_axis] = lambda model, state, k=_k: model.mesh.nodes[:, k] + state.displacement[:, k]
    NODE_DATA[f"u{_axis}"] = _nodal("displacement", _k)
    NODE_DATA[f"v{_axis}"] = _nodal("velocity", _k)
    NODE_DATA[f"a{_axis}"] = _nodal("acceleration", _k)
    NODE_DATA[f"R{_axis}"] = _nodal("reaction_force", _k)


def _by_part(field_name: str, component: int | None):
    def values(state):
        kept = getattr(state, field_name)
        return {name: (v if component is None else v[:, component]) for name, v in kept.items()}

    return values


def _spring(variable: str):
    def values(state):
        return {name: kept[variable] for name, kept in state.discrete.items() if variable in kept}

    return values


#: element_data: name -> values(state), {part or discrete set name: one
#: number per element}. An element of a part that is not in the dictionary
#: gets 0.
def _effective_stress(state):
    # FELogElemStressEffective: the von Mises norm of the mean stress,
    # sqrt(3/2 dev : dev) (mat3ds::effective_norm), not the mean of the norm.
    out = {}
    for name, s in state.stress.items():
        dev = s[:, :3] - s[:, :3].mean(axis=1, keepdims=True)
        out[name] = np.sqrt(1.5 * ((dev**2).sum(axis=1) + 2.0 * (s[:, 3:] ** 2).sum(axis=1)))
    return out


def _jacobian(state):
    # FELogElemJacobian: the mean of m_J over the points. A linear truss
    # never sets it (FELinearTrussDomain::Update), so it keeps the 1 of
    # FEElasticMaterialPoint::Init; the plot's "relative volume" has no
    # truss domain (FEPlotRelativeVolume::Save), so the 1 is the log's only.
    out = dict(state.relative_volume)
    for name, F in state.deformation_gradient.items():
        out.setdefault(name, np.ones(len(F)))
    return out


ELEMENT_DATA = {
    "J": _jacobian,
    "effective stress": _effective_stress,
    # FELogElemStrainEnergyDensity and FELogElemDevStrainEnergyDensity: the
    # mean over the integration points of the strain energy density, and of
    # the deviatoric strain energy of an uncoupled material (0 for any other
    # material, and for a part without them, as for a rigid one in FEBio).
    "sed": _by_part("strain_energy_density", None),
    "devsed": _by_part("dev_strain_energy_density", None),
    # FELogDiscreteElementScalarForce: the log's force is the signed number,
    # the plot file's the vector.
    "discrete element force": _spring("discrete element signed force"),
    # FELogDiscreteElementElongation, FELogDiscreteElementStretch: the
    # current length less, and over, the reference length.
    "discrete element elongation": _spring("discrete element elongation"),
    "discrete element stretch": _spring("discrete element stretch"),
}
for _k, _c in enumerate(_SYMMETRIC):
    # FELogElemStressX ..., FELogElemStrainX ..., FELogElemRightStretchX ...:
    # the mean over the integration points of the component.
    ELEMENT_DATA[f"s{_c}"] = _by_part("stress", _k)
    ELEMENT_DATA[f"E{_c}"] = _by_part("lagrange_strain", _k)
    ELEMENT_DATA[f"U{_c}"] = _by_part("right_stretch", _k)
for _k in range(3):
    # FELogElemStress1 ..., FELogElemStrain1 ...: the mean over the
    # integration points of the principal value at each point.
    ELEMENT_DATA[f"s{_k + 1}"] = _by_part("principal_stress", _k)
    ELEMENT_DATA[f"E{_k + 1}"] = _by_part("principal_strain", _k)
    # FELogElemPosX ...: the mean over the integration points of their
    # current position m_rt (at alpha_f x + (1 - alpha_f) x_n in a dynamic
    # step with alpha_f below 1; the reference position on a rigid part).
    ELEMENT_DATA["xyz"[_k]] = _by_part("element_position", _k)
for _k, _c in enumerate(f"{i}{j}" for i in "xyz" for j in "xyz"):
    # FELogElemDeformationGradientXX ...: the mean over the integration
    # points of the component of m_F, which in a dynamic step with alpha_f
    # below 1 is alpha_f F_t + (1 - alpha_f) F_p; the identity on a rigid
    # part.
    ELEMENT_DATA[f"F{_c}"] = _by_part("deformation_gradient", _k)

#: element_data names produced for solid and shell parts (deformable or
#: rigid) and for linear-truss parts. On a linear truss FEBio's
#: FELinearTrussDomain::Update sets m_rt (the point between the ends at
#: alpha_f x + (1 - alpha_f) x_n) and never m_F, which keeps the identity of
#: FEElasticMaterialPoint::Init: followed. FEBio has a value for a beam or a
#: spring too, which is not built: a record that asks for one there is not
#: written.
SOLID_AND_SHELL_ONLY = frozenset(["x", "y", "z"] + [f"F{i}{j}" for i in "xyz" for j in "xyz"])
_LINE_ELEMENTS = ("line2", "line3")

#: face_data: names kept per facet in `state.surface[surface name]`
#: (FELogContactGap, FELogContactPressure).
FACE_DATA = ("contact gap", "contact pressure")
#: surface_data: names kept as one number in `state.surface[surface name]`
#: (FELogContactArea).
SURFACE_DATA = ("contact area",)

#: face_data `contact_traction` (FELogContactTraction), with a component
#: `.x`, `.y`, `.z` or `.norm`: FEContactSurface::GetSurfaceTraction, the
#: stress of the solid element under the facet projected to its nodes, times
#: the normal, at the facet's points, averaged. It is zero for a facet of a
#: shell part or of a rigid part (no solid element, or one without stress),
#: which is what is built. Without a component FEBio's FELogComponentData
#: has no component to give (Init fails) and the column is 0 (seen in FEBio
#: develop a2a2bdac). FEBio's plot variable `contact traction` is another
#: quantity (output/registry.py).
CONTACT_TRACTION = ("contact_traction", "contact_traction.x", "contact_traction.y", "contact_traction.z",
                    "contact_traction.norm")  # fmt: skip

KINDS = ("node_data", "element_data", "face_data", "surface_data", "rigid_body_data", "rigid_connector_data")


# ---------------------------------------------------------------------------
# records


@dataclass
class LogRecord:
    """One child of <logfile>, resolved against a model."""

    number: int  # place among the records of the file, from 1 (FEBio's "Data Record #")
    kind: str
    names: list
    title: str  # the `name` attribute, or the data string
    file: str | None = None
    delim: str = " "
    format: str | None = None
    comments: bool = True
    #: Item numbers, as written in the first column.
    items: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    #: Where each item's value is. node_data: node indices. element_data:
    #: (part or discrete set name, index in it) per item. face_data: facet
    #: indices. surface_data: unused.
    where: object = None
    surface: str | None = None
    #: Why the record cannot be written, or "".
    problem: str = ""


def _text_numbers(record) -> np.ndarray:
    value = record.value
    if value is None or isinstance(value, str):
        text = (value or record.text or "").strip()
        value = [int(x) for x in text.replace(",", " ").split()] if text else []
    return np.atleast_1d(np.asarray(value)).astype(np.int64).ravel()


def element_table(model) -> dict:
    """Element ID -> (part or discrete set name, index in it), for every
    element of the model as FEBio's mesh has them: the parts, then the
    springs of each <discrete> entry, numbered on from the largest ID."""
    table = {}
    largest = 0
    for block in model.mesh.blocks:
        for k, eid in enumerate(block.ids):
            table[int(eid)] = (block.name, k)
        largest = max(largest, int(block.ids.max()) if block.count else 0)
    for name, pairs, *_ in model.discrete_sets():
        for k in range(len(pairs)):
            largest += 1
            table[largest] = (name, k)
    return table


def log_records(model) -> list:
    """The records of the model's <logfile>, in file order, each resolved or
    with its `problem` set."""
    if model.output is None:
        return []
    out = []
    elements = None
    contact_surfaces = _contact_surfaces(model)
    for logfile in model.output.all("logfile"):
        for child in logfile.children:
            names = [n.strip() for n in str(child.attrs.get("data", "")).split(";") if n.strip()]
            rec = LogRecord(
                number=len(out) + 1,
                kind=child.tag,
                names=names,
                title=child.attrs.get("name") or str(child.attrs.get("data", "")),
                file=child.attrs.get("file"),
                delim=child.attrs.get("delim", " "),
                format=child.attrs.get("format"),
                comments=child.attrs.get("comments", "on") != "off",
            )
            out.append(rec)
            if child.tag not in KINDS:
                rec.problem = f"{child.tag} is not written"
                continue
            if child.tag in ("rigid_body_data", "rigid_connector_data"):
                rec.problem = _rigid_record(model, child, rec, names)
                continue
            if child.tag == "node_data":
                unknown = [n for n in names if n not in NODE_DATA]
                node_set = child.attrs.get("node_set")
                try:
                    if node_set:
                        rec.where = np.asarray(model.mesh.node_set_indices(node_set))
                    else:
                        ids = _text_numbers(child)
                        rec.where = model.mesh.node_index(ids) if len(ids) else np.arange(len(model.mesh.nodes))
                    rec.items = model.mesh.node_ids[rec.where].astype(np.int64)
                except KeyError:
                    rec.problem = "node set or node ID not found"
            elif child.tag == "element_data":
                unknown = [n for n in names if n not in ELEMENT_DATA]
                elements = elements if elements is not None else element_table(model)
                elem_set = child.attrs.get("elem_set")
                if elem_set:
                    ids = _element_set(model, elem_set, elements)
                    if ids is None:
                        rec.problem = f"element set {elem_set!r} not found"
                        continue
                else:
                    ids = _text_numbers(child)
                    if not len(ids):
                        ids = np.array(list(elements), dtype=np.int64)
                if any(int(i) not in elements for i in ids):
                    rec.problem = "element ID not found"
                    continue
                rec.items = np.asarray(ids, dtype=np.int64)
                rec.where = [elements[int(i)] for i in ids]
                lines = {
                    b.name for b in model.mesh.blocks if b.febio_type in _LINE_ELEMENTS and not _linear_truss(model, b)
                }
                blocks = {b.name for b in model.mesh.blocks}
                beyond = {owner for owner, _ in rec.where if owner in lines or owner not in blocks}
                if beyond and not unknown:
                    unknown = [
                        f"{n} on {', '.join(sorted(beyond))} (a beam or spring)"
                        for n in names
                        if n in SOLID_AND_SHELL_ONLY
                    ]
            else:
                table = FACE_DATA + CONTACT_TRACTION if child.tag == "face_data" else SURFACE_DATA
                unknown = [n for n in names if n not in table]
                rec.surface = child.attrs.get("surface")
                if rec.surface not in model.mesh.surfaces:
                    rec.problem = f"surface {rec.surface!r} not found"
                    continue
                if rec.surface not in contact_surfaces:
                    unknown = unknown or ["a surface of a contact interface"]
                if child.tag == "face_data":
                    count = len(model.mesh.surfaces[rec.surface].facets)
                    picked = _text_numbers(child)
                    rec.items = picked if len(picked) else np.arange(1, count + 1)
                    rec.where = rec.items - 1
                    if len(rec.items) and (rec.where.min() < 0 or rec.where.max() >= count):
                        rec.problem = "facet number out of range"
                    elif any(n in CONTACT_TRACTION for n in names):
                        solid = _solid_under(model, rec.surface)
                        if solid:
                            rec.problem = (
                                f"contact_traction on a facet of the solid part {solid!r}: the stress of the "
                                "element projected to the facet (FEContactSurface::GetSurfaceTraction) is not built"
                            )
                elif rec.surface in contact_surfaces:
                    rec.items = np.array([contact_surfaces.index(rec.surface) + 1])
            if not names:
                rec.problem = "no data names"
            elif unknown and not rec.problem:
                rec.problem = "no producer for " + ", ".join(unknown)
    return out


def _solid_under(model, surface: str) -> str | None:
    """The name of a part that is neither a shell nor rigid and has a facet
    of the surface on it, or None: FEBio's log `contact_traction` reads the
    stress of such a part."""
    from ..constraints.rigid_parts import _block_material, rigid_materials

    facets = model.mesh.surfaces[surface].facets
    nodes = set(np.unique(np.concatenate(facets)).tolist()) if len(facets) else set()
    rigid = set(rigid_materials(model))
    for block in model.mesh.blocks:
        try:
            kind = model.domain_of(block.name).kind
        except KeyError:
            continue
        if kind == "ShellDomain" or _block_material(model, block) in rigid:
            continue
        if (
            block.connectivity.ndim == 2
            and block.connectivity.shape[1] >= 4
            and nodes & set(block.connectivity.ravel().tolist())
        ):
            return block.name
    return None


def _rigid_record(model, child, rec: LogRecord, names: list) -> str:
    """Resolve a `rigid_body_data` or `rigid_connector_data` record; the
    problem, or "".

    rigid_body_data: the items are material IDs (ObjectDataRecord::Evaluate
    finds the rigid body of material item - 1); without items, every rigid
    material (SelectAllItems). rigid_connector_data: the items are places
    among FEBio's nonlinear constraints, from 1 (NLConstraintDataRecord);
    without items, all of them. Here the nonlinear constraints are the rigid
    connectors, those of the model then those of each step, which is FEBio's
    order where the model has no other: a model with a Constraints section
    is refused for this record, its numbers would not be FEBio's.
    """
    from ..constraints.rigid_parts import rigid_materials
    from . import rigid_data

    picked = _text_numbers(child)
    if child.tag == "rigid_body_data":
        unknown = [n for n in names if n not in rigid_data.RIGID_BODY_DATA]
        by_id = {int(m.id): m.name for m in model.materials}
        rigid = set(rigid_materials(model))
        ids = picked if len(picked) else np.array([int(m.id) for m in model.materials if m.name in rigid], np.int64)
        if not len(ids):
            # FEBio writes the record with no rows; here it is left out.
            return "the model has no rigid material"
        if any(int(i) not in by_id or by_id[int(i)] not in rigid for i in ids):
            return "an item is not the ID of a rigid material"
        rec.items = np.asarray(ids, dtype=np.int64)
        rec.where = [by_id[int(i)] for i in ids]
    else:
        unknown = [n for n in names if n not in rigid_data.RIGID_CONNECTOR_DATA]
        if any(s.tag == "Constraints" for s in model.other_sections) or any(
            r.tag == "Constraints" for s in model.steps for r in s.other
        ):
            return "a model with a Constraints section: FEBio numbers those among the connectors"
        count = len(rigid_data.connector_records(model))
        ids = picked if len(picked) else np.arange(1, count + 1)
        if len(ids) and (ids.min() < 1 or ids.max() > count):
            return "connector number out of range"
        rec.items = np.asarray(ids, dtype=np.int64)
        rec.where = rec.items - 1
    if not names:
        return "no data names"
    return "no producer for " + ", ".join(unknown) if unknown else ""


def _linear_truss(model, block) -> bool:
    from ..elements.line_builders import is_truss

    try:
        return is_truss(block, model.domain_of(block.name))
    except KeyError:
        return False


def _element_set(model, name, elements):
    """Element IDs of an element set: a named set, a part, or a discrete set.
    A part list named as "@part_list:Name" is a named set of the mesh
    (model.Mesh.add_part_list), as in FEBio."""
    if name in model.mesh.element_sets:
        return np.asarray(model.mesh.element_sets[name], dtype=np.int64)
    ids = [eid for eid, (owner, _) in elements.items() if owner == name]
    return np.array(ids, dtype=np.int64) if ids else None


def _contact_surfaces(model) -> list:
    """Names of the surfaces of the contact interfaces, in the order of the
    interfaces, primary before secondary."""
    names = []
    for record in list(model.contact) + [c for s in model.steps for c in s.contact]:
        pair = model.mesh.surface_pair(record.attrs.get("surface_pair"))
        if pair is None:
            continue
        for name in pair:
            if name not in names:
                names.append(name)
    return names


# ---------------------------------------------------------------------------
# values and text


def record_values(model, record: LogRecord, state) -> np.ndarray:
    """(items, names) values of one record at one state."""
    out = np.zeros((len(record.items), len(record.names)))
    for j, name in enumerate(record.names):
        if record.kind == "node_data":
            values = NODE_DATA[name](model, state)
            if values is not None:
                out[:, j] = values[record.where]
        elif record.kind == "element_data":
            by_owner = ELEMENT_DATA[name](state)
            for i, (owner, k) in enumerate(record.where):
                if owner in by_owner:
                    out[i, j] = by_owner[owner][k]
        elif record.kind == "face_data":
            if name in CONTACT_TRACTION:
                continue  # zero on shell and rigid facets (CONTACT_TRACTION)
            kept = state.surface.get(record.surface, {})
            if name in kept:
                out[:, j] = np.asarray(kept[name])[record.where]
        elif record.kind == "rigid_body_data":
            from .rigid_data import RIGID_BODY_DATA

            rigid = getattr(state, "rigid", {}) or {}
            for i, material in enumerate(record.where):
                if material in rigid:
                    out[i, j] = RIGID_BODY_DATA[name](rigid[material])
        elif record.kind == "rigid_connector_data":
            from .rigid_data import RIGID_CONNECTOR_DATA

            connectors = getattr(state, "connectors", []) or []
            for i, k in enumerate(record.where):
                if k < len(connectors):
                    out[i, j] = RIGID_CONNECTOR_DATA[name](connectors[k])
        else:
            out[:, j] = state.surface.get(record.surface, {}).get(name, 0.0)
    return out


def _number(value: float, digits: int) -> str:
    """A value as a C++ stream prints it at a precision (the %g form)."""
    return f"{value:.{digits}g}"


def _formatted_row(fmt: str, item: int, row: int, values) -> str:
    """One row by a `format` string, as DataRecord::printToFormatString:
    %i the item, %l the row number from 1, %g the next value, %t a tab; any
    other % is dropped."""
    out, pos, used = [], 0, 0
    while True:
        at = fmt.find("%", pos)
        if at < 0:
            out.append(fmt[pos:])
            break
        code = fmt[at + 1 : at + 2]
        if code == "n":
            # FEBio's source writes the two characters "%s" and a line
            # break here, in place of the text before the %n. Followed as
            # it is, and listed for the FEBio developers.
            out.append("%s\n")
            pos = at + 2
            continue
        out.append(fmt[pos:at])
        if code == "i":
            out.append(str(int(item)))
        elif code == "l":
            out.append(str(row + 1))
        elif code == "g":
            if used < len(values):
                out.append(_number(values[used], 6))
                used += 1
        elif code == "t":
            out.append("\t")
        else:
            pos = at + 1
            continue
        pos = at + 2
    return "".join(out) + "\n"


def record_text(record: LogRecord, values: np.ndarray) -> str:
    """The rows of one record at one state, as FEBio prints them."""
    if record.format:
        return "".join(_formatted_row(record.format, item, row, values[row]) for row, item in enumerate(record.items))
    rows = []
    for item, row in zip(record.items, values):
        rows.append(record.delim.join([str(int(item))] + [_number(v, 12) for v in row]) + "\n")
    return "".join(rows)


#: First line of a log file written here, after the software name. FEBio's
#: own log starts with its banner, so the line tells the two apart.
LOG_HEAD = ": log data of the run. Data records only."


def log_file_targets(model, path) -> dict:
    """Where `write_logfile(model, results, path)` writes: {"log": the log
    file, record number: the data file of a record with `file=`}.

    A data file goes in the folder of the log file. FEBio follows the name
    as given; here a name that would leave that folder (an absolute path,
    or one with `..`) is reduced to its last part, so a run writes nowhere
    but the output folder. A subfolder in the name is kept.
    """
    path = Path(path)
    folder = path.parent.resolve()
    out = {"log": path}
    for record in log_records(model):
        if record.problem or not record.file:
            continue
        target = (folder / record.file).resolve()
        if folder != target.parent and folder not in target.parent.parents:
            target = folder / Path(record.file).name
        out[record.number] = path.parent / target.relative_to(folder)
    return out


def is_foreign_log(path) -> bool:
    """True if `path` exists and was not written by `write_logfile`: FEBio's
    own log of the input, or that of the FEBio-style command
    (febio_command.py), when a run writes beside the input."""
    path = Path(path)
    if not path.is_file():
        return False
    with path.open(encoding="utf-8", errors="replace") as f:
        return LOG_HEAD not in f.readline()


def record_entry(model, record: LogRecord, state) -> tuple:
    """One record at one state, as DataRecord::Write writes it: the text for
    the log file, and the text for the record's own file ("" without one)."""
    step, time = int(getattr(state, "time_step", 0)), _number(float(state.time), 9)
    rows = record_text(record, record_values(model, record, state))
    log = f"\nData Record #{record.number}\n" + "=" * 75 + f"\nStep = {step}\nTime = {time}\nData = {record.title}\n"
    if not record.file:
        return log + rows, ""
    comments = f"*Step  = {step}\n*Time  = {time}\n*Data  = {record.title}\n" if record.comments else ""
    return log + f"File = {record.file}\n", comments + rows


def write_logfile(
    model, results, path, overwrite: bool = False, data_files: dict | None = None, failures: list | None = None
) -> list:
    """Write the log data of a run: the log file `path`, and in its folder
    the files the records name (`log_file_targets`). Returns the paths
    written, the log file first. Folders that are missing are made.

    A record that cannot be written (`problem` set) is left out; the
    coverage report lists it.

    data_files: {record number: path}, where a data file goes to another
    place than `log_file_targets` gives (a restart, which keeps the files of
    the run before).

    failures: a list that takes the error of each file that cannot be
    written, while the others are; without it the first one is raised.

    Raises:
        FileExistsError: `path` is a log this function did not write
            (FEBio's log of the same input) and `overwrite` is not set.
            Nothing is written.
    """
    path = Path(path)
    if not overwrite and is_foreign_log(path):
        raise FileExistsError(
            f"{path} was not written by FEBio-Warp (FEBio's log of this input?). "
            "Write to another folder, or pass overwrite=True."
        )
    targets = {**log_file_targets(model, path), **(data_files or {})}
    records = [r for r in log_records(model) if not r.problem]
    log = [f"{results.software}{LOG_HEAD}\n"]
    files = {r.number: [] for r in records if r.file}
    for state in getattr(results, "logged", results.states):
        for record in records:
            heading, rows = record_entry(model, record, state)
            log.append(heading)
            if record.file:
                files[record.number].append(rows)
    # Whole or not at all: a run with --dump rewrites them while it runs.
    written = []
    with gathering(failures):
        replace_file(path, "".join(log))
        written.append(path)
    for record in records:
        if record.file:
            target = targets[record.number]
            with gathering(failures):
                replace_file(target, "".join(files[record.number]))
                written.append(target)
    return written


# ---------------------------------------------------------------------------
# reading, for comparisons


def read_data_file(path) -> list:
    """A data file a record wrote with `file=` and comments on:
    [(step, time, title, items (n,), values (n, columns))], one per state."""
    out, rows, head = [], [], {}

    def close():
        if rows:
            table = np.array(rows, dtype=np.float64)
            out.append(
                (int(head["Step"]), float(head["Time"]), head["Data"], table[:, 0].astype(np.int64), table[:, 1:])
            )

    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("*"):
            key, _, value = line[1:].partition("=")
            if key.strip() == "Step":
                close()
                rows, head = [], {}
            head[key.strip()] = value.strip()
        elif line.strip():
            rows.append([float(x) for x in line.replace(",", " ").split()])
    close()
    return out


def read_log_records(path_or_text) -> list:
    """The data records of a log file, FEBio's or one written here, that
    have their rows in the log file itself: [{"number", "data", "items",
    "times", "steps", "values"}], with values[state][item][name]. Records
    whose rows are in a file of their own ("File = ...") are left out; read
    those with `read_data_file`."""
    import re

    text = str(path_or_text)
    if "\n" not in text:
        text = Path(text).read_text(encoding="utf-8", errors="replace")
    pattern = re.compile(r"Data Record #(\d+)\n=+\nStep = (\d+)\nTime = ([^\n]+)\nData = ([^\n]+)\n((?:[^\n]+\n)*)")
    records = {}
    for m in pattern.finditer(text):
        if m.group(5).startswith("File = "):
            continue
        rows = [
            [float(x) for x in re.split(r"[,\s]+", line.strip())] for line in m.group(5).splitlines() if line.strip()
        ]
        rec = records.setdefault(
            int(m.group(1)),
            {
                "number": int(m.group(1)),
                "data": m.group(4).split(";"),
                "items": None,
                "times": [],
                "steps": [],
                "values": [],
            },
        )
        rec["items"] = [int(r[0]) for r in rows]
        rec["steps"].append(int(m.group(2)))
        rec["times"].append(float(m.group(3)))
        rec["values"].append([r[1:] for r in rows])
    return [records[k] for k in sorted(records)]
