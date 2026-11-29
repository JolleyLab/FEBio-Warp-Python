"""FEBio's `mass damping` body load.

TEMPLATE (dynamics draft, November 2026). Structure for discussion, not final.

FEBio counterpart: FEMassDamping, a body force C v per unit mass on an element
set, with stiffness C / dt per unit mass.
    https://github.com/febiosoftware/FEBio/blob/develop/FEBioMech/FEMassDamping.cpp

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

Reserved: an element set that is not a whole part.
"""

from __future__ import annotations

from ..coverage import IMPLEMENTED, NOT_SUPPORTED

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
    names = [b.name for b in model.mesh.blocks]
    if part is not None and part not in names:
        return NOT_SUPPORTED, f"element set {part!r} is not a whole part"
    note = "through the mass blocks of the part" + ("" if part else "s (all parts)")
    return IMPLEMENTED, note + ("; C on a load curve" if curve else "")


def _records(model) -> list:
    """The mass damping loads of the model and, with one step, those of the
    step (analysis/steps.py, build_system)."""
    loads = model.loads + (model.steps[0].loads if len(model.steps) == 1 else [])
    return [r for r in loads if r.type == TYPE]


def damping_loads(model) -> list:
    """The mass damping loads as `System.set_dynamics` takes them: one
    (name, C, load curve of C or None, part names) per load. A load without
    an element set acts on every part, as in FEBio. Loads without a name are
    numbered, so that each has a parameter name of its own."""
    out = []
    records = _records(model)
    for i, record in enumerate(records):
        name = record.name or (TYPE if len(records) == 1 else f"{TYPE} {i + 1}")
        c = record.child("C")
        lc = c.attrs.get("lc") if c is not None else None
        part = record.attrs.get("elem_set")
        parts = [part] if part else [b.name for b in model.mesh.blocks]
        # FEMassDamping: m_C = 0 unless the input gives it.
        out.append((name, float(record.get("C", 0.0)), model.load_controller(int(lc)) if lc else None, parts))
    return out


def damping_by_part(model) -> dict:
    """{part name: C} summed over the model's mass damping loads, with the
    values of the input (a load curve on C is not applied). A load without
    an element set acts on every part, as in FEBio. A summary: the system
    is built from `damping_loads`."""
    out = {}
    for record in _records(model):
        part = record.attrs.get("elem_set")
        for name in [part] if part else [b.name for b in model.mesh.blocks]:
            out[name] = out.get(name, 0.0) + float(record.get("C", 0.0))
    return out
