"""Fixed rigid bodies, kept as geometry: what the model says about them.

No Warp here, so the field table can use it; the term is in rigid.py.

TEMPLATE (shape enforcement draft, November 2026). Structure for discussion, not final.

FEBio counterpart
    A part whose material is "rigid body" (FERigidMaterial) is one rigid
    body: its nodes have no unknowns of their own and follow the six
    unknowns of the body (FERigidSystem, FERigidSolver). A "rigid_fixed"
    entry of the Rigid section (FERigidFixedBCNew) fixes the chosen ones of
    those six.
    https://github.com/febiosoftware/FEBio/blob/develop/FEBioMech/FERigidMaterial.cpp
    https://github.com/febiosoftware/FEBio/blob/develop/FEBioMech/FERigidBC.cpp

What is read here
    Only the case in which a rigid body is fixed in all six components. It
    then never moves, so it needs no unknowns, no mass and no rigid solver:
    its part is geometry that other terms may query (a contact target). The
    nodes stay in the field table, with every component fixed, so the
    matrix pattern is untouched. This is how the image-derived target
    surfaces of the FEBio FINESSE inputs are written (FEBio model
    repository, project 137).

Reserved, not implemented
    A rigid body with any free or prescribed component, rigid loads,
    joints and connectors (decision B1 of docs/design/constraints.md), and
    dropping the nodes of a fixed body from the field table.
"""

from __future__ import annotations

import numpy as np

MATERIAL = "rigid body"
FIXED = "rigid_fixed"
_COMPONENTS = ("Rx_dof", "Ry_dof", "Rz_dof", "Ru_dof", "Rv_dof", "Rw_dof")


def rigid_materials(model) -> list:
    """Names of the materials of type "rigid body"."""
    return [m.name for m in model.materials if m.type == MATERIAL]


def rigid_records(model) -> list:
    """The entries of the Rigid section, in file order."""
    return [c for s in model.other_sections if s.tag == "Rigid" for c in s.children]


def fixed_rigid_materials(model) -> set:
    """Names of the rigid materials whose body is fixed in all six components.

    A "rigid_fixed" entry names its body by the material name in `rb`
    (FEBio also accepts the material ID). Several entries for one body add up.
    """
    by_id = {str(m.id): m.name for m in model.materials}
    fixed = {name: set() for name in rigid_materials(model)}
    for r in rigid_records(model):
        if r.tag != "rigid_bc" or r.type != FIXED:
            continue
        rb = str(r.get("rb"))
        name = rb if rb in fixed else by_id.get(rb.split(".", maxsplit=1)[0])
        if name in fixed:
            fixed[name] |= {c for c in _COMPONENTS if r.get(c, 0)}
    return {name for name, components in fixed.items() if len(components) == len(_COMPONENTS)}


def is_fixed_rigid_part(model, block_name: str) -> bool:
    """True if the part's material is a rigid body fixed in all six components."""
    try:
        material = model.domain_of(block_name).material
    except KeyError:
        return False
    return material in fixed_rigid_materials(model)


def fixed_rigid_nodes(model) -> np.ndarray:
    """Indices of the nodes that belong to fixed rigid parts."""
    fixed = fixed_rigid_materials(model)
    nodes = [
        np.unique(b.connectivity) for b in model.mesh.blocks if fixed and model.domain_of(b.name).material in fixed
    ]
    return np.unique(np.concatenate(nodes)).astype(np.int32) if nodes else np.zeros(0, np.int32)
