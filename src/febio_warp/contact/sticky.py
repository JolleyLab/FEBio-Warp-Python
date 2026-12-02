# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Sticky contact in its penalty form, as a term of a run.

FEBio's `sticky` interface with `laugon` PENALTY, compared with FEBio 4.13.0
on stored cases and on one input of FEBio's test suite (tests/test_sticky.py).
Design note: docs/design/contact.md, "Sticky contact".

The interface is one setting of the anchored-point term
(contact/anchored.py, which holds the kernels and the state): points at the
nodes of the primary surface, the anchor chosen when a node crosses the
secondary surface, released above `max_traction`.

FEBio counterpart
    FEStickyInterface (type "sticky"): node on facet. A node of the primary
    surface that passes through the secondary surface is attached to the
    point of the facet it meets and held there by a penalty on the whole gap
    vector. In the published mitral clip repairs it is the grasp: the
    primary is the surface of a clip arm, the secondary a leaflet (Aslan et
    al., arXiv:2509.22865; FEBio model repository, project 134).
    https://github.com/febiosoftware/FEBio/blob/develop/FEBioMech/FEStickyInterface.cpp
    https://github.com/febiosoftware/FEBio/blob/develop/FECore/FEClosestPointProjection.cpp
    https://github.com/febiosoftware/FEBio/blob/develop/FECore/FESurface.cpp

    For primary node i with current position x_i (FEStickyInterface::Update,
    which FEBio calls in every update of the model, so also inside the
    iterations and the line search of a time step):

      point        x = x_i + gap_offset n_i, with n_i the nodal normal of the
                   primary surface in the reference configuration: the sum
                   over the facets at the node of (y_next - y) x (y_prev - y),
                   normalized (FESurface::UpdateNodeNormals, called once from
                   FESurface::Init). The interface never computes it again,
                   so the offset does not turn with a primary that rotates.
      projection   only for a node that is not attached, and only while the
                   penalty is not zero (FEClosestPointProjection::Project
                   with HandleSpecialCases). The secondary node nearest to x
                   is found, over the whole surface: there is no search
                   radius. x is projected on each facet at that node (for a
                   quad4, Newton iterations for the closest point of the
                   bilinear patch, project2quad); of the facets whose
                   projection lies inside within `search_tolerance` (in
                   facet coordinates) the one with the nearest projection is
                   taken. If there is none: the same over the facets at the
                   nodes of those facets, accepting only a projection nearer
                   than the nearest node; then the projection on an interior
                   edge at the nearest node; then the nearest node itself,
                   unless it lies on the boundary of the surface.
      attachment   with q the projection, (r, s) its facet coordinates and
                   nu the unit normal of the facet there (reversed by
                   `flip_secondary`): the node attaches if nu . (q - x) >
                   -snap_tol. From then on the facet and (r, s) are kept.
                   At activation (FEStickyInterface::Activate, which calls
                   ProjectSurface once) the test is nu . (q - x) > 0,
                   without snap_tol. FESolidSolver2::PrepStep then updates
                   the model before the first residual of a time step, so
                   the test with snap_tol follows at the same positions,
                   with the penalty of the new time.
      gap          of an attached node: g = x - q(r, s), a vector, with q
                   the point of the kept facet at the kept coordinates.
      force        t = penalty g. On the primary node -A_i t and on node l
                   of the facet +A_i H_l(r, s) t (LoadVector), with A_i the
                   reference area of the primary surface that belongs to the
                   node: the sum over the facets at the node of w J0, the
                   facets being integrated at their nodes (FE_TRI3NI, w =
                   1/6 and J0 twice the area; FE_QUAD4NI, w = 1 and J0 the
                   Jacobian at the corner).
      stiffness    A_i penalty [[I, -H_l I], [-H_k I, H_k H_l I]]
                   (StiffnessMatrix). With the attachment held the force is
                   linear in the positions and this is its exact derivative,
                   symmetric.
      release      with `max_traction` above zero, an attached node is
                   released in an update when nu . t exceeds it, nu being the
                   normal of its facet at its kept coordinates now. A node
                   released in an update is not tested for attachment in
                   that same update; from the next one it can attach again.
                   At penalty zero t is zero and nothing is released.
      cap          LoadVector also sets t to zero where nu . t exceeds
                   `max_traction`. An attached node above the limit has
                   been released by the update before the residual, so the
                   cap acts only on a node that attached in that update by
                   `snap_tol`, farther from the surface than max_traction /
                   penalty: no force in that residual, though its stiffness
                   is there (StiffnessMatrix has no cap), and the next
                   update releases it. With snap_tol above max_traction /
                   penalty a node in that band attaches and is released in
                   turn from one update to the next.

    Our reading of the source, not confirmed by a run: a time step that
    fails is tried again with the attachments it started with
    (FEAnalysis::Solve serializes the model before a time step and reads it
    back after a failure; FEStickySurface::Data is part of what is written).

Same as FEBio
    All of the above for `laugon` PENALTY: the point with its offset along
    the reference normal, the projection and its special cases, the
    attachment test with `snap_tol` and the release by `max_traction` in
    every update, the cap of the force, the kept facet coordinates, the force with the reference
    area per node, the stiffness, a penalty on a load curve (which is also the switch: at
    penalty zero nothing attaches and nothing acts), and the attachments of
    the last converged state when a time step is tried again. The outputs:
    FEBio's `contact gap`, `contact pressure` and `contact area` are zero on
    the surfaces of a sticky interface, whatever it does (it does not fill
    the data those read).

Different, and why
    The tangent is not in the system's block buffer: its pattern follows the
    attachments. It is a matrix of its own (`contact_matrix`), as for the
    contact potential, and `apply_own_tangent` gives its product with a
    vector so that a prescribed increment of an attached node (a node of a
    rigid arm that the input moves) reaches the right-hand side of the first
    iteration as it does through the block buffer for other terms.

    The nearest secondary node is found by a loop over all of them on the
    device, not by FEBio's sorted list (FENNQuery): the same node, except
    where two are equally near (which of the two FEBio returns then is not
    something we have established).

    The nearest node as the projection (the last special case): FEBio keeps
    the facet with the facet coordinates left at (0, 0) and uses the node's
    position for the gap of that one update only; here the gap is that of
    the kept coordinates from the start. The converged state is the same.

Not built (refused by the coverage report)
    Augmented Lagrangian; a tri3 secondary surface; facets other than tri3
    and quad4.

Compared with FEBio, and not
    Compared (tests/test_sticky.py): a rigid primary that the input moves,
    with tri3 and quad4 facets, against a shell; a deformable primary
    (quad4 face of hex8) against a face of solid elements, without release,
    with `max_traction` and `snap_tol`, and with nodes that are released
    and attach again; an interface declared in a step, without and with
    `snap_tol`; co42 of FEBio's test suite (a strip peeled off a rigid
    surface) with the free components of its rigid body held. Not compared
    with FEBio: a time step that fails and is tried again while nodes are
    attached (the restoring of the attachments is tested on the term
    alone); release under BFGS other than in co42, which needs the suite
    checkout; the special cases of the projection (a point that projects on
    no facet at its nearest node, on an edge or on the node itself, as on a
    curved secondary), which the cases do not reach; a tri3 primary on a
    deformable body.

Gradients
    Not planned, and refused (`adjoint_ready`; sensitivity/adjoint.py), so
    that a gradient through a model with this term fails with a reason.
    Between attachment events the term is a set of linear springs and its
    tangent is exact, so the adjoint of a state would be right with the
    attachments of that state. But the attachments are kept for the state
    being solved only, not per stored state, and the reverse sweep brings
    the terms to each stored state with `update`, which here would test
    attachment again with the history of the last state. The State must
    carry the attachments first, should this be wanted.
"""

from __future__ import annotations

from ..coverage import IMPLEMENTED, NOT_SUPPORTED
from .anchored import ON_CROSSING, AnchoredPoints, nodal_areas_and_normals

__all__ = ["TYPE", "Sticky", "inspect_contact", "nodal_areas_and_normals"]

TYPE = "sticky"

_READ = ("penalty", "search_tolerance", "flip_secondary", "gap_offset", "max_traction", "snap_tol")
# Augmentation settings, which do nothing with PENALTY.
_NO_EFFECT = ("tolerance", "minaug", "maxaug")


def _surface_pair(record, model):
    """Names of the primary and secondary surfaces of the interface, or None
    (model.Mesh.surface_pair, which also reads a pair of part lists)."""
    return model.mesh.surface_pair(record.attrs.get("surface_pair"))


def inspect_contact(record, model):
    """Coverage of one contact record: (status, note), or None if it is not sticky."""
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
    if str(record.get("laugon", "PENALTY")).upper() not in ("PENALTY", "0"):
        return NOT_SUPPORTED, "augmented Lagrangian"
    for c in record.children:
        if c.tag not in _READ and c.tag not in _NO_EFFECT and c.tag != "laugon":
            return NOT_SUPPORTED, f"setting {c.tag!r}"
        # FEBio scales any of these by its load curve; only the penalty's is read here.
        if c.tag in _READ and c.tag != "penalty" and c.attrs.get("lc"):
            return NOT_SUPPORTED, f"a load curve on {c.tag!r} (only the penalty's is read)"
    return IMPLEMENTED, (
        "penalty form: a node attaches when it crosses the secondary surface (within snap_tol) and is "
        "released above max_traction; "
        "FEBio's stiffness, which is exact; tangent in a matrix of its own"
    )


class Sticky(AnchoredPoints):
    """One "sticky" interface in its penalty form.

    Args:
        record: The <contact type="sticky"> Record.
        model: The Model, for the surface pair and the load curve.
        fields: The field table; surface nodes move with their `displacement` entries (for a shell, its front face).
        device: The Warp device.
    """

    def __init__(self, record, model, fields, device):
        # Without a penalty in the input FEBio's is 1 (the constructor of FEStickyInterface).
        penalty = record.child("penalty")
        lc = penalty.attrs.get("lc") if penalty is not None else None
        super().__init__(
            record.name or record.attrs.get("surface_pair", TYPE),
            _surface_pair(record, model),
            model,
            fields,
            device,
            chosen=ON_CROSSING,
            penalty=float(penalty.value) if penalty is not None else 1.0,
            load_controller=int(lc) if lc else None,
            search_tolerance=float(record.get("search_tolerance", 0.0001)),
            gap_offset=float(record.get("gap_offset", 0.0)),
            flip=bool(int(float(record.get("flip_secondary", 0)))),
            snap_tol=float(record.get("snap_tol", 0.0)),
            max_traction=float(record.get("max_traction", 0.0)),
        )
