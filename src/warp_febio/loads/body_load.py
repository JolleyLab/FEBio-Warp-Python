# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Which parts a body load acts on: the element set of a `body_load`.

DRAFT (loads, November 2026).

FEBio counterpart
    FEBodyLoad, the base of FEBodyForce (so of `const`, `body force` and
    `mass damping`). Init: without an element set the load acts on every
    domain. SetDomainList: with one, the load keeps the DOMAIN LIST of the
    set, m_dom = elset->GetDomainList(), and FEBodyForce::LoadVector and
    StiffnessMatrix then call BodyForce and BodyForceStiffness of each of
    those domains, which loop over all their elements.
    https://github.com/febiosoftware/FEBio/blob/develop/FECore/FEBodyLoad.cpp
    https://github.com/febiosoftware/FEBio/blob/develop/FEBioMech/FEBodyForce.cpp

Same as FEBio
    So a body load acts on the WHOLE of every part its element set touches,
    also where the set holds only some elements of a part. (The set itself
    is passed on only to parameters given as a map over elements, which the
    loads built here do not have.) Checked with FEBio 4.13.0 at e4df3f8: on
    a part of two hex8, mass damping on a set holding the lower element, on
    one holding the upper, and on the whole part give the same displacement
    and velocity to the 12 digits of the log, and the same 280 iterations;
    references/small_problems, case bk_element_set_loads, is the stored
    form of that check.

    The coverage report says so wherever a set is a proper part of a part,
    since a reader of the input may expect the load on the named elements
    only.

Not built, and how it would be (decided November 28, 2026)
    The meaning of `elem_set` stays FEBio's: an input gives the same model
    in both codes. A load on some elements only is not to be had by reading
    the set name differently. The form for it is one value per element in a
    device array (C per element; a force vector per element), filled
    uniformly over the whole parts by default, which is FEBio's result, so
    a mask is the special case of zeros and ones and the array carries a
    gradient element by element. For `body force` the values would come
    from FEBio's own input for it, `force` given as a map over elements,
    which SetDomainList does pass the set to (read from the source; not yet
    checked with a FEBio run). FEBio's C of mass damping is one number, so
    an array for C would be set from this code's side and recorded as a row
    in docs/design/deviations.md. The place for either is `lumped_mass` of
    loads/body_force.py and the coefficients of `System.set_dynamics`, whose
    blocks are already ordered by element. To be built when an input needs
    it, after the work on several steps has landed in `build_system`.
"""

from __future__ import annotations

import numpy as np


def parts_of(record, model) -> list | None:
    """Names of the parts a body load acts on, in mesh order.

    Every part without an element set (FEBodyLoad::Init). With one: the
    part of that name, or every part that holds an element of the set
    (FEBodyLoad::SetDomainList). None if the name is neither.
    """
    names = [b.name for b in model.mesh.blocks]
    name = record.attrs.get("elem_set")
    if name is None:
        return names
    if name in names:
        return [name]
    if name not in model.mesh.element_sets:
        return None
    ids = np.asarray(model.mesh.element_sets[name])
    return [b.name for b in model.mesh.blocks if np.isin(b.ids, ids).any()]


def element_set_note(record, model) -> str:
    """Words for the coverage report where the element set holds only some
    elements of a part it touches: the load acts on the whole part. Empty
    otherwise."""
    name = record.attrs.get("elem_set")
    if name is None or name not in model.mesh.element_sets or name in [b.name for b in model.mesh.blocks]:
        return ""
    ids = np.asarray(model.mesh.element_sets[name])
    partial = []
    for block in model.mesh.blocks:
        inside = int(np.isin(block.ids, ids).sum())
        if 0 < inside < block.count:
            partial.append(f"{inside} of the {block.count} elements of part {block.name}")
    if not partial:
        return ""
    return (
        f"element set {name!r} holds {', '.join(partial)}: the load acts on the whole part, as in FEBio "
        "(FEBodyLoad::SetDomainList keeps the domains of the set)"
    )
