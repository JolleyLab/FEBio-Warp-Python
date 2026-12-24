"""Truss and discrete domains from a Model, and their coverage entries.

FEBio counterpart
    FESolidDomainFactory picks "linear-truss" for a truss material on two-node
    line elements, and "discrete" for a discrete elastic material; the
    Discrete section pairs each <discrete> entry with a discrete set of the
    mesh and a discrete material by its position in the file.
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FESolidDomainFactory.cpp
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioXML/FEBioDiscreteSection.cpp

Both builders are called by analysis/steps.py. The coverage functions return
rows for the coverage report as (category, FEBio name, status, where, note).
"""

from __future__ import annotations

import numpy as np

from ..coverage import IMPLEMENTED, NO_EFFECT, NOT_SUPPORTED
from ..materials.discrete import (
    CHECKED_EVERY_STEP,
    chord_curve_closed_form,
    parameter_curves,
    resolve_discrete_material,
    resolve_truss_material,
)
from ..materials.models.linear_spring import SMOOTH_TENSION_ONLY_LINEAR_SPRING, TENSION_ONLY_LINEAR_SPRING
from ..materials.models.linear_truss import (
    LINEAR_TRUSS,
    SMOOTH_TENSION_ONLY_LINEAR_TRUSS,
    TENSION_ONLY_LINEAR_TRUSS,
)
from ..materials.models.ogden import TERMS
from ..materials.models.ogden_truss import (
    OGDEN_TRUSS,
    SMOOTH_TENSION_ONLY_OGDEN_TRUSS,
    TENSION_ONLY_OGDEN_TRUSS,
    ogden_stress,
)
from .discrete_domain import DiscreteDomain
from .line2 import geometric_length
from .truss_domain import TrussDomain

TRUSS_ELEMENTS = ("line2", "truss2")
_TRUSS_SETTINGS = ("cross_sectional_area",)


def _curves(model, record, law):
    """The load curves on the parameters of a two-node material record, for
    the law it is run with: ({parameter index: function of time}, [(FEBio
    name, problem)]). A curve on a nonlinear spring's scale is a curve on E
    of its smooth form (springs="smooth"), which is scale times the slope."""
    out, problems = {}, []
    febio_type = record.attrs.get("type")
    for tag, lc_id in parameter_curves(record).items():
        try:
            controller = model.load_controller(lc_id)
        except KeyError:
            controller = None
        if controller is None or controller.type != "loadcurve":
            problems.append((f"{febio_type}.{tag}", f"load controller {lc_id} not found or not a load curve"))
            continue
        name = tag if tag in law.param_names else "E"
        out[law.param_names.index(name)] = controller.value
    return out, problems


def _curve_rows(model, record, where) -> list:
    """Coverage rows for the load curves on the parameters of a two-node
    material."""
    febio_type = record.attrs.get("type")
    rows = []
    for tag, lc_id in parameter_curves(record).items():
        try:
            controller = model.load_controller(lc_id)
        except KeyError:
            controller = None
        if controller is None or controller.type != "loadcurve":
            note = f"load controller {lc_id} not found or not a load curve"
            rows.append(("material parameter", f"{febio_type}.{tag}", NOT_SUPPORTED, where, note))
            continue
        note = f"load curve {lc_id}: the input's value times the curve's, set at the time of each time step"
        if tag in CHECKED_EVERY_STEP.get(febio_type, ()):
            note += "; FEBio stops the run at a time step where the curve brings it to zero or below, and so does this"
        elif tag == "E":
            note += "; FEBio checks E > 0 on the input's value only, so the curve may bring it to zero (a cut chord)"
        rows.append(("material parameter", f"{febio_type}.{tag}", IMPLEMENTED, where, note))
    return rows


def is_truss(block, dom) -> bool:
    """A part FEBio would run as a "linear-truss" domain."""
    return (
        dom.kind == "BeamDomain"
        and block.febio_type in TRUSS_ELEMENTS
        and dom.params.attrs.get("type") in (None, "linear-truss")
    )


def truss_coverage(model, block, dom, body_force: bool = False) -> list:
    """Coverage rows of one truss part: its domain settings, its material and
    load curves, and a density, which acts in a dynamic step or through a
    body force on the part (`body_force`)."""
    where = f"part {block.name}"
    rows = [("domain", f"linear-truss, {block.febio_type}", IMPLEMENTED, where, "")]
    for c in dom.params.children:
        ok = c.tag in _TRUSS_SETTINGS
        rows.append(("domain setting", c.tag, IMPLEMENTED if ok else NOT_SUPPORTED, where, ""))
    area = dom.params.get("cross_sectional_area", 0.0)
    if not float(area) > 0.0:
        # FELinearTrussDomain::Init refuses a domain without a positive area.
        rows.append(("domain setting", "cross_sectional_area", NOT_SUPPORTED, where, "must be positive"))
    try:
        material = model.material(dom.material)
    except KeyError:
        rows.append(("material", dom.material, NOT_SUPPORTED, where, "material not found"))
        return rows
    law, _, _, issues = resolve_truss_material(material)
    for i in issues:
        rows.append((i.category, i.febio_name, i.status, f"material {material.name}", i.note))
    if law is not None:
        rows += _curve_rows(model, material.params, f"material {material.name}")
    if material.params.child("density") is not None:
        dynamic = any(str(s.control.get("analysis", "STATIC")).upper() == "DYNAMIC" for s in model.steps)
        rows.append(
            (
                "material parameter",
                "density",
                IMPLEMENTED if dynamic or body_force else NO_EFFECT,
                f"material {material.name}",
                "" if dynamic else "through the body force" if body_force else "static analysis",
            )
        )
    return rows


#: How the trusses of an input are run (build_system, `trusses`).
#:
#:   "febio"         as the input says, the default: FEBio's "linear truss"
#:                   carries compression.
#:   "tension-only"  every "linear truss" part as the "tension-only linear
#:                   truss": the same law with nothing below a stretch of
#:                   1. For chordae, which carry no compression. Not FEBio's
#:                   model: the two agree while every truss is stretched.
#:   "smooth"        every "linear truss" part as the "smooth tension-only
#:                   linear truss", with the smoothing strain given. For
#:                   optimization over chord lengths. Not FEBio's model:
#:                   within the smoothing strain of a stretch of 1 the
#:                   stress differs from the tension-only law by at most
#:                   E w / 4.
#:
#: An "Ogden truss" part (FEBio-Warp only) is run as its tension-only form
#: in the same two modes. A part whose material is already a tension-only
#: law is left as the input has it.
TRUSS_MODES = ("febio", "tension-only", "smooth")

# The law that carries compression -> its (tension-only, smooth) forms.
_TENSION_FORMS = {
    LINEAR_TRUSS: (TENSION_ONLY_LINEAR_TRUSS, SMOOTH_TENSION_ONLY_LINEAR_TRUSS),
    OGDEN_TRUSS: (TENSION_ONLY_OGDEN_TRUSS, SMOOTH_TENSION_ONLY_OGDEN_TRUSS),
}


def truss_form(law, values, trusses: str = "febio", smoothing_strain: float = 0.0):
    """The law and parameter values a truss material is run with under
    `trusses` (one of TRUSS_MODES)."""
    if law in _TENSION_FORMS and trusses == "tension-only":
        return _TENSION_FORMS[law][0], list(values)
    if law in _TENSION_FORMS and trusses == "smooth":
        return _TENSION_FORMS[law][1], [*values, smoothing_strain]
    return law, list(values)


def truss_mode_report(model, trusses: str, smoothing_strain: float = 0.0) -> list:
    """Coverage rows for a `trusses` other than "febio": which truss parts
    are run with another law than the input's, and what that changes."""
    rows = []
    if trusses == "febio":
        return rows
    for block in model.mesh.blocks:
        dom = model.domain_of(block.name)
        if not is_truss(block, dom):
            continue
        law, values, _, _ = resolve_truss_material(model.material(dom.material))
        if law is None:
            continue
        where = f"part {block.name}"
        if law not in _TENSION_FORMS:
            note = f'trusses="{trusses}": already a tension-only law, run as the input has it'
        elif trusses == "tension-only":
            carries = "FEBio's linear truss carries" if law is LINEAR_TRUSS else "the input's law carries"
            note = (
                f'trusses="tension-only": run as "{_TENSION_FORMS[law][0].febio_type}" (not a FEBio material: '
                f"FEBio-Warp only), which carries nothing below a stretch of 1, where {carries} "
                "compression. The same as the input's law while the truss is stretched. A free node that only "
                "slack trusses hold has no stiffness: a static step is singular there"
            )
        else:
            area = float(dom.params.get("cross_sectional_area"))
            # The largest difference from the tension-only law: the law at
            # a quarter of the smoothing strain, reached at a stretch of 1.
            if law is LINEAR_TRUSS:
                bound = values[0] * smoothing_strain / 4.0
            else:
                bound = float(ogden_stress(smoothing_strain / 4.0, values[:TERMS], values[TERMS:]))
            note = (
                f'trusses="smooth": run as "{_TENSION_FORMS[law][1].febio_type}" (not a FEBio material: FEBio-Warp '
                f"only) with smoothing_strain {smoothing_strain:g}; nothing is carried below a stretch of "
                f"{np.exp(-smoothing_strain):.6g}, and within the smoothing strain of a stretch of 1 the stress "
                f"differs from the tension-only law by at most {bound:g} "
                f"(a force of about {bound * area:g}). A free node that only trusses below that stretch hold has no "
                "stiffness: a static step is singular there"
            )
        rows.append(("material", law.febio_type, IMPLEMENTED, where, note))
    return rows


def build_truss_domain(model, block, fields, device, trusses: str = "febio", smoothing_strain: float = 0.0):
    """The TrussDomain of one part. `trusses` is one of TRUSS_MODES."""
    dom = model.domain_of(block.name)
    material = model.material(dom.material)
    law, values, density, _ = resolve_truss_material(material)
    law, values = truss_form(law, values, trusses, smoothing_strain)
    curves, problems = _curves(model, getattr(material, "params", material), law)
    if problems:
        raise ValueError(f"part {block.name}: " + "; ".join(f"{name}: {why}" for name, why in problems))
    conn = block.connectivity
    return TrussDomain(
        block.name,
        model.mesh.nodes[conn],
        fields.entries_of("displacement", conn),
        float(dom.params.get("cross_sectional_area")),
        [values],
        fields.count,
        device,
        model=law,
        # The Ogden laws are incompressible and have no v: the volume ratio
        # is 1 and the reported Cauchy stress is the Kirchhoff stress.
        poisson_ratio=values[1] if "v" in law.param_names else 0.5,
        density=density,
        curves=[curves],
    )


def _discrete_entries(model):
    """(set name, node pairs, material record) for every <discrete> entry, in
    file order, or an issue string where an entry cannot be resolved."""
    section = next((s for s in model.other_sections if s.tag == "Discrete"), None)
    if section is None:
        return []
    materials = section.all("discrete_material")
    sets = {r.attrs.get("name"): r for r in model.mesh.other if r.tag == "DiscreteSet"}
    out = []
    for link in section.all("discrete"):
        name = link.attrs.get("discrete_set")
        # FEBio indexes discrete materials by their position in the file.
        index = int(link.attrs.get("dmat", 0))
        # FEBioDiscreteSection: type "spring" (or none) is a discrete domain;
        # type "wire" is a deformable spring domain, which is not built here.
        # Settings inside <discrete> are not read either.
        unsupported = link.attrs.get("type") not in (None, "spring") or bool(link.children)
        if name not in sets or not 1 <= index <= len(materials) or unsupported:
            out.append((name, None, None))
            continue
        ids = np.array([np.atleast_1d(c.value) for c in sets[name].all("delem")], dtype=np.int64).reshape(-1, 2)
        out.append((name, model.mesh.node_index(ids), materials[index - 1]))
    return out


def discrete_coverage(model) -> list:
    """Coverage rows of the Discrete section: each <discrete> entry with its
    set and material; what is not read, and a set without springs, is refused."""
    rows = []
    section = next((s for s in model.other_sections if s.tag == "Discrete"), None)
    if section is None:
        return rows
    for c in section.children:
        if c.tag not in ("discrete_material", "discrete"):
            rows.append(("Discrete", c.type or c.tag, NOT_SUPPORTED, c.name or "", ""))
    for name, pairs, material in _discrete_entries(model):
        if pairs is None:
            rows.append(
                (
                    "Discrete",
                    "discrete",
                    NOT_SUPPORTED,
                    name or "",
                    'discrete set or material not found, type other than "spring", or settings inside <discrete>',
                )
            )
            continue
        if len(pairs) == 0:
            # FEBio 4.13.0 does not read such an input either: its reader
            # stops at the tag after an empty DiscreteSet ("unrecognized
            # tag"). A set without springs would have no slice of a domain,
            # so its parameters and outputs could not be named.
            note = "the discrete set has no springs (no delem); FEBio does not read an empty DiscreteSet either"
            rows.append(("domain", "discrete", NOT_SUPPORTED, f"discrete set {name}", note))
            continue
        rows.append(("domain", "discrete", IMPLEMENTED, f"discrete set {name}", f"{len(pairs)} spring(s)"))
        law, _, issues = resolve_discrete_material(material)
        for i in issues:
            rows.append((i.category, i.febio_name, i.status, f"discrete material {material.name}", i.note))
        if law is not None:
            rows += _curve_rows(model, material, f"discrete material {material.name}")
    return rows


#: How the springs of an input are run (build_system, `springs`).
#:
#:   "febio"   as the input says, the default.
#:   "smooth"  every tension-only spring with its corner rounded: FEBio's
#:             "tension-only linear spring", and a "nonlinear spring" whose
#:             point curve is that law (zero up to a knot, then a straight
#:             line, extrapolated; the chord curve of the valve inputs), are
#:             run as the "smooth tension-only linear spring" with the same
#:             stiffness and slack length and the smoothing length given.
#:             For optimization: FEBio's law has a corner at the slack
#:             length, where a gradient is one-sided and a finite difference
#:             misleads. Not FEBio's model: within the smoothing length of
#:             the slack length the force differs by at most E w / 4. Other
#:             springs are left as they are.
SPRING_MODES = ("febio", "smooth")


def smooth_spring_form(law, values, smoothing_length: float):
    """The smooth tension-only form of one spring material, or None if the
    material is not a tension-only spring: (law, [E, slack_length,
    smoothing_length])."""
    if law is TENSION_ONLY_LINEAR_SPRING:
        return SMOOTH_TENSION_ONLY_LINEAR_SPRING, [values[0], values[1], smoothing_length]
    options = dict(law.options)
    if law.febio_type == "nonlinear spring" and options.get("measure") == "elongation":
        if options.get("extend") == "extrapolate":
            closed = chord_curve_closed_form(values)
            if closed is not None:
                return SMOOTH_TENSION_ONLY_LINEAR_SPRING, [closed[0], closed[1], smoothing_length]
    return None


def smooth_spring_report(model, smoothing_length: float) -> list:
    """Coverage rows for springs="smooth": which discrete sets are run with
    the rounded law, and which are left as the input has them."""
    rows = []
    for name, pairs, material in _discrete_entries(model):
        if pairs is None:
            continue
        law, values, _ = resolve_discrete_material(material)
        smooth = smooth_spring_form(law, values, smoothing_length)
        if smooth is None:
            note = 'springs="smooth": not a tension-only spring, run as the input has it'
            rows.append(("discrete material", law.febio_type, IMPLEMENTED, f"discrete set {name}", note))
            continue
        E, slack, w = smooth[1]
        note = (
            f'springs="smooth": run as "smooth tension-only linear spring" (not a FEBio material: FEBio-Warp only) '
            f"with E {E:g}, slack_length {slack:g}, smoothing_length {w:g}; "
            f"the force differs from the input's law by at most {E * w / 4.0:g}, within {w:g} of the slack length"
        )
        rows.append(("discrete material", law.febio_type, IMPLEMENTED, f"discrete set {name}", note))
    return rows


def build_discrete_domains(model, fields, device, springs: str = "febio", smoothing_length: float = 0.0) -> list:
    """One DiscreteDomain per spring law in use, each holding every discrete
    set with that law. Sets keep their file order within a domain. `springs`
    is one of SPRING_MODES."""
    batches = {}
    for name, pairs, material in _discrete_entries(model):
        law, values, _ = resolve_discrete_material(material)
        if springs == "smooth":
            law, values = smooth_spring_form(law, values, smoothing_length) or (law, values)
        curves, problems = _curves(model, material, law)
        if problems:
            raise ValueError(f"discrete set {name}: " + "; ".join(f"{n}: {why}" for n, why in problems))
        batch = batches.setdefault(law, dict(pairs=[], region=[], params=[], names=[], curves=[]))
        batch["curves"].append(curves)
        batch["region"].append(np.full(len(pairs), len(batch["names"]), np.int32))
        batch["pairs"].append(pairs)
        batch["params"].append(values)
        batch["names"].append(name)
    terms = []
    for law, b in batches.items():
        pairs = np.concatenate(b["pairs"])
        terms.append(
            DiscreteDomain(
                f"discrete ({law.febio_type})" if len(batches) == 1 else f"discrete ({law.name})",
                law,
                model.mesh.nodes[pairs],
                fields.entries_of("displacement", pairs),
                b["params"],
                fields.count,
                device,
                region=np.concatenate(b["region"]),
                set_names=b["names"],
                curves=b["curves"],
                # FEBio's range checks on the scaled values, at each time step.
                positive=[law.param_names.index(n) for n in CHECKED_EVERY_STEP.get(law.febio_type, ())],
            )
        )
    return terms


# ---------------------------------------------------------------------------
# rest lengths that are not the node distance


def _line_groups(terms):
    """(name, where, term, first, end) for every truss part and every
    discrete set among `terms`: the elements [first, end) of the term."""
    for term in terms:
        if isinstance(term, TrussDomain):
            yield term.name, f"part {term.name}", term, 0, term.count
        elif isinstance(term, DiscreteDomain):
            for name, (_, first, end) in term.set_slices.items():
                yield name, f"discrete set {name}", term, first, end


def set_rest_lengths(terms, rest_length: dict) -> None:
    """Give trusses and springs rest lengths other than their node distances.

    Not a FEBio feature: FEBio takes the length of a truss or a spring from
    its reference node positions (FETrussElement::m_L0,
    FEDiscreteElasticDomain). Here the rest length is a parameter array that
    defaults to that distance (decision C3 of
    docs/design/trusses_and_springs.md), so a chord can be made longer or
    shorter without moving a node.

    Args:
        terms: The terms of a system.
        rest_length: {truss part name or discrete set name: lengths}, one
            positive length per element of the part or set, or one number
            for all of them.
    """
    groups = {name: (term, first, end) for name, _, term, first, end in _line_groups(terms)}
    for name, values in rest_length.items():
        if name not in groups:
            known = ", ".join(sorted(groups)) or "none"
            raise ValueError(f"rest_length: {name!r} is not a truss part or a discrete set of the model ({known})")
        term, first, end = groups[name]
        lengths = np.broadcast_to(np.asarray(values, dtype=np.float64), (end - first,))
        if not (np.isfinite(lengths).all() and (lengths > 0.0).all()):
            raise ValueError(f"rest_length of {name!r}: every length must be positive")
        full = term.rest_length.numpy().copy()
        full[first:end] = lengths
        term.rest_length.assign(full)


def rest_length_rows(terms) -> list:
    """Coverage rows for the parts and sets whose rest lengths are not the
    node distances, and for the truss parts with an end anchored away from
    its node (`move_anchor`), from the arrays as they are now. Empty for a
    model run as its input states it."""
    rows = []
    for _, where, term, first, end in _line_groups(terms):
        rest = term.rest_length.numpy()[first:end]
        geometric = term.geometric_length[first:end]
        changed = rest != geometric
        if not changed.any():
            continue
        largest = float(np.abs(rest / geometric - 1.0).max())
        mass = " The mass keeps the node distance." if isinstance(term, TrussDomain) else ""
        rows.append(
            (
                "domain setting",
                "rest length",
                IMPLEMENTED,
                where,
                f"{int(changed.sum())} of {end - first} rest lengths differ from the node distance, by up to "
                f"{100.0 * largest:.3g} percent. Not a FEBio input: FEBio takes the length from the reference "
                "node positions. Stretch, elongation and stress are measured from the rest length, so they are "
                f"not what FEBio computes from the nodes of this mesh.{mass}",
            )
        )
    for term in terms:
        if not isinstance(term, TrussDomain):
            continue
        moved = np.linalg.norm(term.X.numpy() - term.built_X, axis=2)
        if not moved.any():
            continue
        rows.append(
            (
                "domain setting",
                "reference position",
                IMPLEMENTED,
                f"part {term.name}",
                f"{int((moved > 0).sum())} of {2 * term.count} truss ends are anchored away from the node positions "
                f"of the input, by up to {moved.max():.3g}. Not a FEBio input: FEBio takes the ends from the "
                "reference nodes. The displacement of such a node is measured from the moved position, and the "
                "mass keeps the node distance of the input.",
            )
        )
    return rows


# ---------------------------------------------------------------------------
# where a chord is anchored


def slack_junctions(system, state) -> list:
    """Ids of the free nodes that only slack tension-only trusses hold at
    `state`: nodes with no stiffness.

    Not a FEBio feature: FEBio's `linear truss` carries compression, so a
    node of a FEBio truss always has stiffness along the truss. A truss of a
    tension-only law (the material type, or `trusses="tension-only"` and
    `"smooth"`) has none while it is slack. A node that no other element
    uses, with every truss at it slack, then leaves the matrix of a static
    step singular. Nothing is added to hold such a node (no regularization);
    `run` names the nodes when a step fails, with this function.
    """
    model = system.model
    count = len(model.mesh.nodes)
    entries = np.asarray(system.fields.entries_of("displacement", np.arange(count)))
    held = np.zeros(int(entries.max()) + 1, dtype=bool)  # by a truss that carries load
    slack = np.zeros_like(held)  # at an end of a slack tension-only truss
    names = set()
    for term in system.all_terms:
        if not isinstance(term, TrussDomain):
            continue
        names.add(term.name)
        emap = term.emap.numpy()
        if term.law in _TENSION_FORMS:  # carries compression: always stiff
            held[emap] = True
            continue
        carries = term.axial_force(state).numpy() != 0.0
        held[emap[carries]] = True
        slack[emap[~carries]] = True
    if not slack.any():
        return []
    other = np.zeros(count, dtype=bool)
    for block in model.mesh.blocks:
        if block.name not in names:
            other[np.unique(block.connectivity)] = True
    for _, pairs, _ in _discrete_entries(model):
        if pairs is not None:
            other[np.unique(pairs)] = True
    free = np.asarray(system.fields.free).reshape(len(held), -1).any(axis=1)
    loose = slack[entries] & ~held[entries] & ~other & free[entries]
    return [int(i) for i in model.mesh.node_ids[loose]]


def slack_junction_note(system, state) -> str:
    """What to add to the message of a failed step when `slack_junctions`
    finds nodes, or ""."""
    nodes = slack_junctions(system, state)
    if not nodes:
        return ""
    shown = ", ".join(str(n) for n in nodes[:8]) + (", ..." if len(nodes) > 8 else "")
    return (
        f"At the last converged state {len(nodes)} free node(s) are held only by slack tension-only trusses "
        f"(node {shown}): such a node has no stiffness, and a static step is singular there. "
        "Give those chords a rest length that keeps one of them taut, hold the node, or run the step as dynamic"
    )


def truss_ends_at(system, node: int) -> list:
    """(term, element, end) for every truss end at a node of the input.

    Args:
        system: A system from `build_system`.
        node: The id of the node in the input.

    Raises:
        ValueError: If no truss uses the node, or an element that is not a
            truss does. The reference position of a truss end is a parameter
            of the truss alone (TrussDomain, `reference_position`); for a
            node that a shell, a solid or a spring also uses, moving the
            truss end would open a gap between the two.
    """
    model = system.model
    index = int(model.mesh.node_index([node])[0])
    trusses = {t.name for t in system.all_terms if isinstance(t, TrussDomain)}
    others = [b.name for b in model.mesh.blocks if b.name not in trusses and index in b.connectivity]
    others += [name for name, pairs, _ in _discrete_entries(model) if pairs is not None and index in pairs]
    if others:
        raise ValueError(f"node {node} is also used by {', '.join(others)}: only a node that trusses alone use")
    entry = int(system.fields.entries_of("displacement", [index])[0])
    ends = []
    for term in system.all_terms:
        if isinstance(term, TrussDomain):
            ends += [(term, int(e), int(k)) for e, k in np.argwhere(term.emap.numpy() == entry)]
    if not ends:
        raise ValueError(f"node {node} is not a node of a truss")
    return ends


def move_anchor(system, node: int, position, rest_length_follows: bool = False) -> None:
    """Anchor the trusses at a node somewhere else, without moving the node.

    Not a FEBio feature. For the place of a chord's anchor (a papillary tip,
    a neochord's insertion) as a design variable. The reference position of
    every truss end at the node is set to `position`; the node's
    displacement, fixed or prescribed or solved for, is then measured from
    there.

    Args:
        system: A system from `build_system`.
        node: The id of a node of the input that only trusses use.
        position: The new reference position.
        rest_length_follows: False (the default): the rest lengths stay, so
            the same chords are attached at another place. True: the rest
            length of each truss at the node becomes its new node distance,
            which is FEBio's model of the input with the node moved (in a
            dynamic step up to the mass, which keeps the node distance of
            the input).
    """
    position = np.asarray(position, dtype=np.float64).reshape(3)
    for term in {t for t, _, _ in truss_ends_at(system, node)}:
        mine = [(e, k) for t, e, k in truss_ends_at(system, node) if t is term]
        X = term.X.numpy().copy()
        for e, k in mine:
            X[e, k] = position
        term.X.assign(X)
        if rest_length_follows:
            # With the arithmetic of the kernels, so that an undeformed
            # truss has a stretch of exactly 1 (line2.geometric_length).
            distance = geometric_length(term.X)
            rest = term.rest_length.numpy().copy()
            for e, _ in mine:
                rest[e] = distance[e]
            term.rest_length.assign(rest)


def anchor_gradient(system, gradients: dict, node: int, rest_length_follows: bool = False) -> np.ndarray:
    """dJ/d(position of the anchor at a node), from the gradients of J with
    respect to the parameter arrays of the system.

    Args:
        system: The system the gradients were taken on.
        gradients: {parameter name: gradient}, keyed like
            `system.parameters()` (sensitivity/: `parameter_gradient`,
            `run_gradient`).
        node: The id of a node of the input that only trusses use.
        rest_length_follows: As for `move_anchor`: False for the anchor
            moved with the chords as they are, True for FEBio's model of the
            node moved, where each rest length is the node distance L and
            dL/dX is the unit vector along the truss, towards the end moved.

    Returns:
        The gradient, a 3-vector.
    """
    total = np.zeros(3)
    for term, e, k in truss_ends_at(system, node):
        total += gradients[f"{term.name}.reference_position"][e, k]
        if rest_length_follows:
            X = term.X.numpy()[e]
            along = X[k] - X[1 - k]
            total += gradients[f"{term.name}.rest_length"][e] * along / np.linalg.norm(along)
    return total
