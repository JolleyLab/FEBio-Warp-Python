"""FEBio's `mass damping` body load.

FEBio counterpart: FEMassDamping, a body force C v per unit mass on an element
set; its stiffness is C / dt per unit mass in 4.13.0 and C gamma / (beta dt)
since FEBio's commit 95263fa (docs/design/dynamics.md, decision D4).
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FEMassDamping.cpp

The domains integrate density times shape function times C v, with v
interpolated from the nodes (BodyForce of the elastic domains), which is
C M v with the consistent mass M of the element set. So this load is not a
term with element code of its own: `build_system` gives its C to the system,
which applies it through the mass blocks (System.set_dynamics). The force,
FEBio's Newton stiffness and the exact derivative are in assembly/system.py.

A load curve on C: FEBio scales the value of the input by the curve at the
time being solved, in the force and in the stiffness alike (FEMassDamping
reads its current m_C in both). Here C stays a device array of one number
per load, a parameter of the system that carries a gradient, and the curve
value is a factor passed beside it at each time (assembly/system.py,
DampingLoad).

An element set: the load acts on the whole of every part the set touches,
as in FEBio (loads/body_load.py has the source and the check). A part list,
named as "@part_list:Name", is an element set of whole parts.
"""

from __future__ import annotations

from ..coverage import IMPLEMENTED, NOT_SUPPORTED
from ..model.activity import records_and_steps
from .body_load import element_set_note, element_set_problem, parts_of

TYPE = "mass damping"


def inspect_load(record, model):
    """Coverage of one mass damping record: (status, note)."""
    unknown = [c.tag for c in record.children if c.tag != "C"]
    if unknown:
        return NOT_SUPPORTED, f"setting(s) not read: {', '.join(unknown)}"
    c = record.child("C")
    curve = c is not None and "lc" in c.attrs
    if curve and not any(lc.id == int(c.attrs["lc"]) for lc in model.load_controllers):
        return NOT_SUPPORTED, f"load controller {c.attrs['lc']} of C is not in the model"
    part = record.attrs.get("elem_set")
    problem = element_set_problem(record, model)
    if problem:
        return NOT_SUPPORTED, problem
    note = "through the mass blocks of the part" + ("" if part else "s (all parts)")
    note += "; C on a load curve" if curve else ""
    beams = [name for name in parts_of(record, model) if _is_beam_part(model, name)]
    if beams:
        # FEElasticBeamDomain::ElementBodyForce gives FEMassDamping::force a
        # beam's point, which has no FEElasticMaterialPoint: FEBio 4.13.0
        # stops with a segmentation fault (docs/design/open_questions.md,
        # question 38). Here C M v on the translations, which is what its
        # body force integrates.
        note += f"; on beam part(s) {', '.join(beams)}: FEBio 4.13.0 stops with a segmentation fault (open question 38)"
    partial = element_set_note(record, model)
    return IMPLEMENTED, note + ("; " + partial if partial else "")


def _is_beam_part(model, name: str) -> bool:
    dom = model.domain_of(name)
    return dom is not None and dom.kind == "BeamDomain"


def _records_and_steps(model) -> list:
    """The mass damping loads with the analysis steps in which each acts,
    from the one listing of activity by step (model/activity.py):
    (record, None) for a load of the model, which acts in every step, and
    (record, (index,)) for a load declared in a step."""
    return [(r, steps) for r, steps in records_and_steps(model, "load") if r.type == TYPE]


def _records(model) -> list:
    """The mass damping loads of the model and of its steps."""
    return [r for r, _ in _records_and_steps(model)]


def damping_loads(model) -> list:
    """The mass damping loads as `System.set_dynamics` takes them: one
    (name, C, load curve of C or None, part names, steps) per load, where
    `steps` is None for a load that acts in every analysis step. A load without
    an element set acts on every part, and one with an element set on every
    part the set touches, as in FEBio (loads/body_load.py). Loads without a
    name are numbered, so that each has a parameter name of its own."""
    out = []
    records = _records_and_steps(model)
    for i, (record, steps) in enumerate(records):
        name = record.name or (TYPE if len(records) == 1 else f"{TYPE} {i + 1}")
        c = record.child("C")
        lc = c.attrs.get("lc") if c is not None else None
        # FEMassDamping: m_C = 0 unless the input gives it.
        controller = model.load_controller(int(lc)) if lc else None
        out.append((name, float(record.get("C", 0.0)), controller, parts_of(record, model), steps))
    return out


def damping_by_part(model) -> dict:
    """{part name: C} summed over the model's mass damping loads, with the
    values of the input (a load curve on C is not applied). A summary: the
    system is built from `damping_loads`."""
    out = {}
    for record in _records(model):
        for name in parts_of(record, model):
            out[name] = out.get(name, 0.0) + float(record.get("C", 0.0))
    return out
