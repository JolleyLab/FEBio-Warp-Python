# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Tied contact, node on facet, in its penalty form, as a term of a run.

FEBio's `tied-node-on-facet` interface with `laugon` PENALTY, compared with
FEBio 4.13.0 on co26 of FEBio's test suite and on stored cases
(tests/test_tied.py). Design note: docs/design/contact.md, "Tied contact,
node on facet".

The interface is one setting of the anchored-point term
(contact/anchored.py, which holds the kernels and the state): points at the
nodes of the primary surface, the anchor chosen when the interface is
activated and never released.

FEBio counterpart
    FETiedInterface (type "tied-node-on-facet") with FETiedContactSurface.
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FETiedInterface.cpp
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FETiedContactSurface.cpp
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FECore/FEClosestPointProjection.cpp

    Read at `e4df3f8`, for primary node i with current position x_i:

      activation   FETiedInterface::Activate calls ProjectSurface once, when
                   the step in which the interface starts to act begins.
                   The node is projected on the secondary surface by the
                   closest point projection that `sticky` uses
                   (FEClosestPointProjection::Project: the nearest secondary
                   node over the whole surface, the facets at it, tolerance
                   `search_tolerance` in facet coordinates). `special` (1
                   by default) switches the special cases of that
                   projection (ProjectSpecial: the facets one ring out, an
                   interior edge, the nearest node itself); with 0 a node
                   that projects inside no facet at its nearest node is not
                   tied. A node with a projection q is tied to it if
                   `max_distance` is 0 or |x_i - q| <= `max_distance`.
                   There is no test of the side and none of the penalty.
                   The facet and its coordinates (r, s) are kept for good.
      node_reloc   with 1, a tied node whose gap is not zero is moved onto
                   its projection at activation: both its reference and its
                   current position become q + nu off (below), and its
                   displacement stays zero. Seen in a run of FEBio 4.13.0
                   (the blocks of `ti_blocks` with `node_reloc` 1, December
                   2, 2026): the positions that result are those of the run
                   without `node_reloc` to 1e-5, not those of a mesh with
                   the moved nodes at rest. Our reading of why: the solid
                   elements take the deformation gradient from the inverse
                   reference Jacobian they stored when the domain was
                   initialized (FESolidElement::m_J0i, FESolidDomain::
                   defgrad), before the interface is activated, while the
                   integration weights (FESolidDomain::detJ0) and the
                   displacement that is written out read the moved
                   reference position. So the tied nodes start strained
                   against the mesh as written. Not built; see below.
      gap          g = x_i - q(r, s) - nu off_i (FETiedInterface::Update),
                   with nu the unit normal of the kept facet at the kept
                   coordinates in the current configuration and off_i the
                   shell offset: with `offset_shells` 1, half the thickness
                   of the shell element the primary node belongs to
                   (FETiedContactSurface::Init: the last shell element in
                   the order of the mesh that has the node), else 0. The
                   whole vector is held to zero.
      force        t = penalty g. On the node -A_i t, on node l of the facet
                   +A_i H_l(r, s) t, with A_i the reference area of the
                   primary surface at the node, the facets integrated at
                   their nodes (LoadVector; UseNodalIntegration is true).
      stiffness    A_i penalty N N^T (x) I, N = (1, -H_0, ..., -H_3)
                   (StiffnessMatrix). Exact without a shell offset. With
                   one, the turning of nu is left out, in FEBio as here.
      release      none. The penalty is not a switch either: at penalty zero
                   the nodes are tied and carry no force.
      outputs      FETiedContactSurface gives the traction t per node
                   (`contact traction`); it does not override the gap, the
                   pressure of a facet or the contact area.

Same as FEBio
    All of the above for `laugon` PENALTY with `node_reloc` 0.

Not built (refused by the coverage report)
    Augmented Lagrangian and Lagrange multipliers (`laugon` AUGLAG,
    LAGMULT); `node_reloc` 1 (above: to follow FEBio the elements would
    need the reference gradients of one mesh and the weights of another,
    and a mesh that is simply moved would not be FEBio's result; a decision
    for MJ and the FEBio team); a tri3 secondary surface; facets other than
    tri3 and quad4; a load curve on a setting other than the penalty.

Gradients
    Through the adjoint with the anchors held, as for every setting of the
    anchored-point term (contact/anchored.py, "Gradients"); refused with
    `offset_shells`. After activation nothing of this
    interface is an event: without a shell offset it is a fixed set of
    linear springs with an exact, constant tangent.
"""

from __future__ import annotations

import numpy as np

from ..compiled import shell_thickness
from ..coverage import IMPLEMENTED, NOT_SUPPORTED
from .anchored import AT_ACTIVATION, AnchoredPoints

TYPE = "tied-node-on-facet"

_READ = ("penalty", "search_tolerance", "offset_shells", "max_distance", "special", "node_reloc")
# Augmentation settings, which do nothing with PENALTY.
_NO_EFFECT = ("tolerance", "minaug", "maxaug")


def _surface_pair(record, model):
    """Names of the primary and secondary surfaces of the interface, or None
    (model.Mesh.surface_pair, which also reads a pair of part lists)."""
    return model.mesh.surface_pair(record.attrs.get("surface_pair"))


def _flag(record, tag, default):
    return bool(int(float(record.get(tag, default))))


def inspect_contact(record, model):
    """Coverage of one contact record: (status, note), or None if it is not tied-node-on-facet."""
    if record.type != TYPE:
        return None
    names = _surface_pair(record, model)
    if names is None or any(n not in model.mesh.surfaces for n in names):
        return NOT_SUPPORTED, model.mesh.surface_pair_problem(record.attrs.get("surface_pair"))
    primary, secondary = (model.mesh.surfaces[n] for n in names)
    if any(t not in ("tri3", "quad4") for t in primary.facet_types):
        return NOT_SUPPORTED, "primary facets other than tri3 and quad4"
    if any(t != "quad4" for t in secondary.facet_types):
        return NOT_SUPPORTED, "secondary facets other than quad4"
    laugon = str(record.get("laugon", "PENALTY")).upper()
    if laugon not in ("PENALTY", "0"):
        return NOT_SUPPORTED, "Lagrange multipliers" if laugon in ("LAGMULT", "2") else "augmented Lagrangian"
    for c in record.children:
        if c.tag not in _READ and c.tag not in _NO_EFFECT and c.tag != "laugon":
            return NOT_SUPPORTED, f"setting {c.tag!r}"
        # FEBio scales any of these by its load curve; only the penalty's is read here.
        if c.tag in _READ and c.tag != "penalty" and c.attrs.get("lc"):
            return NOT_SUPPORTED, f"a load curve on {c.tag!r} (only the penalty's is read)"
    if _flag(record, "node_reloc", 0):
        return NOT_SUPPORTED, (
            "node_reloc 1: FEBio moves the reference position of each tied node onto the secondary surface, while "
            "its solid elements keep the reference gradients of the mesh as written (docs/design/contact.md)"
        )
    return IMPLEMENTED, (
        "penalty form: every primary node with a projection on the secondary surface (within max_distance) is "
        "tied to it when the interface is activated, and never released; FEBio's stiffness, which is exact "
        "without offset_shells; tangent in a matrix of its own"
    )


def shell_offsets(model, nodes: np.ndarray) -> np.ndarray:
    """Half the shell thickness at each of the mesh nodes `nodes`, zero for
    a node of no shell element (FETiedContactSurface::Init with
    `offset_shells`: over the shell domains in the order of the mesh and
    their elements in order, tag[node] = 0.5 h0, so the last element that
    has the node decides)."""
    half = np.zeros(len(model.mesh.nodes))
    for block in model.mesh.blocks:
        if model.domain_of(block.name).kind != "ShellDomain":
            continue
        h = np.broadcast_to(shell_thickness(model, block), block.connectivity.shape)
        for element, thickness in zip(block.connectivity, h):
            half[element] = 0.5 * thickness
    return half[nodes]


class TiedNodeOnFacet(AnchoredPoints):
    """One "tied-node-on-facet" interface in its penalty form.

    Args:
        record: The <contact type="tied-node-on-facet"> Record.
        model: The Model, for the surface pair and the load curve.
        fields: The field table; surface nodes move with their `displacement` entries (for a shell, its front face).
        device: The Warp device.
    """

    def __init__(self, record, model, fields, device):
        names = _surface_pair(record, model)
        # Without a penalty in the input FEBio's is 1 (the constructor of FETiedInterface).
        penalty = record.child("penalty")
        lc = penalty.attrs.get("lc") if penalty is not None else None
        offsets = None
        if _flag(record, "offset_shells", 0):
            primary = model.mesh.surfaces[names[0]]
            offsets = shell_offsets(model, np.unique(np.concatenate([np.asarray(f) for f in primary.facets])))
        super().__init__(
            record.name or record.attrs.get("surface_pair", TYPE),
            names,
            model,
            fields,
            device,
            chosen=AT_ACTIVATION,
            penalty=float(penalty.value) if penalty is not None else 1.0,
            load_controller=int(lc) if lc else None,
            search_tolerance=float(record.get("search_tolerance", 0.0001)),
            special=_flag(record, "special", 1),
            max_distance=float(record.get("max_distance", 0.0)),
            shell_offset=offsets,
        )
