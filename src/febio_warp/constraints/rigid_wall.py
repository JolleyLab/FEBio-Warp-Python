# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The rigid wall: the nodes of a surface held on one side of a plane.

TEMPLATE (Handoff K, thread K1, December 2026). Structure for discussion, not
final. docs/design/rigid_bodies.md, sections 4.6 and 5.5.

FEBio counterpart
    FERigidWallInterface ("rigid_wall"), a surface constraint of the
    Constraints section, with FERigidWallSurface. No rigid body is involved:
    the wall is a plane.
    https://github.com/febiosoftware/FEBio/blob/develop/FEBioMech/FERigidWallInterface.cpp

Same as FEBio (source at e4df3f8)
    plane       `plane` holds (a, b, c, d): the plane a . x = d, with the
                normal n = a / |a| (PlaneNormal). The wall is the side the
                normal points away from.
    gap         per node of the surface, at every update (ProjectSurface):
                the node x is projected on the plane with the vector a as
                given, q = x - (a . x - d) a, the projection is moved by
                `offset` along n, and gap = -n . (x - q). With l = a . x - d
                that is gap = offset - l |a|, positive when the node is
                behind the wall. FEBio normalizes the normal and not the
                vector of the projection; the two agree for a unit vector,
                and for another one this is followed as it is.
    force       LoadVector: per facet and per node m of it,
                detJ w max(L_m + eps gap_m, 0) n, with eps the `penalty`, L
                the multiplier of the node (zero in the penalty form) and
                detJ w the reference area the facet gives the node. The
                force on a node is therefore its area times the bracket,
                along n, and it is added to FEBio's residual: it pushes the
                node out of the wall.
    area        the facets are integrated at their nodes: the base class
                FESurfaceConstraint asks for nodal integration
                (UseNodalIntegration returns true; the override in
                FERigidWallInterface.h is commented out, which changes
                nothing), so FEBioConstraintsSection builds the surface with
                FE_QUAD4NI, w = 1 and detJ at the node, or FE_TRI3NI, w = 1/6
                and detJ twice the area. On a curved surface of quad4 this
                differs from a Gauss rule: `dy03` of the suite, a ball on a
                wall, holds it.
    stiffness   StiffnessMatrix: area eps n n^T on the node, where
                L + eps gap >= 0. FEBio's comment says terms may be missing
                for a wall that is not a plane; for a plane the normal is
                constant and the only difference from the derivative is a
                factor |a|^2, from the projection with the vector as given
                (1 for a unit vector). Newton uses FEBio's block; with
                exact=True the block has the factor.
    load curves `penalty` and `offset` may follow a load curve, as any FEBio
                parameter may; `co08` of the suite moves the wall by its
                `offset`.
    shells      FEBio adds half the shell thickness to the gap for the nodes
                of FEElasticShellDomainOld only (FERigidWallSurface::Init).
                The shells built here are the new domain, for which that
                offset is zero.

Different, and why
    Nothing in the penalty form.

Reserved, not implemented
    Augmented Lagrangian (`laugon` AUGLAG): not built. The multipliers are
    history of the augmentations; the Newton loop has had augmentations
    since December 2, 2026 (`System.augmentations`, added with the prestrain
    constraints), which this term does not use yet. Refused. Facets other than
    quad4 and tri3. A wall declared inside a step. The wall force at a
    prescribed component of a surface node is not added to the nodal
    reaction force, as for the contact terms; not compared with FEBio.

Gradients
    The force is piecewise linear in the displacements along a constant
    normal, and the exact tangent is its derivative, so the term is
    differentiable between the events of a node entering or leaving the
    wall. `penalty` is a parameter (tests/test_rigid_wall.py has the check).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp

from ..assembly.system import BlockTangent, State, Term
from ..coverage import IMPLEMENTED, NOT_SUPPORTED
from ..materials.status import OK

vec3d = wp.vec3d
mat33d = wp.mat33d

TYPE = "rigid_wall"
_SETTINGS = ("laugon", "tolerance", "penalty", "offset", "plane")
_FACETS = ("quad4", "tri3")


def _plane(record) -> np.ndarray | None:
    value = record.get("plane")
    try:
        plane = np.asarray(value, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return None
    return plane if plane.shape == (4,) and np.linalg.norm(plane[:3]) > 0.0 else None


def inspect_constraint(record, model):
    """Coverage of one constraint record: (status, note), or None if it is not a rigid wall."""
    if record.type != TYPE:
        return None
    unknown = [c.tag for c in record.children if c.tag not in _SETTINGS]
    if unknown:
        return NOT_SUPPORTED, f"setting(s) not read: {', '.join(unknown)}"
    surface = model.mesh.surfaces.get(record.attrs.get("surface", ""))
    if surface is None or not surface.facets:
        return NOT_SUPPORTED, f"surface {record.attrs.get('surface')!r} not found or empty"
    other = sorted(set(surface.facet_types) - set(_FACETS))
    if other:
        return NOT_SUPPORTED, f"facets of type {', '.join(other)} (quad4 and tri3 are read)"
    if str(record.get("laugon", "PENALTY")).upper() not in ("PENALTY", "0"):
        return NOT_SUPPORTED, "augmented Lagrangian (not built for the rigid wall; the penalty form is)"
    if record.child("penalty") is None:
        return NOT_SUPPORTED, "no penalty"
    if _plane(record) is None:
        return NOT_SUPPORTED, "the plane is not four numbers with a normal"
    moves = record.child("offset") is not None and record.child("offset").attrs.get("lc")
    return IMPLEMENTED, "a plane, penalty form" + ("; the wall moves by its offset" if moves else "")


def nodal_areas(X: np.ndarray, surface) -> tuple:
    """The reference area FEBio's rigid wall gives each node of a surface.

    FERigidWallInterface::LoadVector integrates a facet at its nodes
    (FE_QUAD4NI or FE_TRI3NI): node m gets |dX/dr x dX/ds| at the node times
    its weight, 1 for a quad4 and 1/6 for a tri3.

    Args:
        X: (N, 3) reference positions of the nodes of the mesh.
        surface: The Surface (model/model.py), with quad4 and tri3 facets.

    Returns:
        (nodes, area): the node indices of the surface in the order of first
        appearance, and the area of each.
    """
    area = np.zeros(len(X))
    order = []
    points = ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))  # FEQuad4NI: the nodes
    for kind, facet in zip(surface.facet_types, surface.facets):
        x = X[facet]
        order.extend(int(i) for i in facet)
        if kind == "tri3":
            # Constant derivatives: twice the area, with the weight 1/6.
            area[facet] += np.linalg.norm(np.cross(x[1] - x[0], x[2] - x[0])) / 6.0
        elif kind == "quad4":
            for m, (r, s) in enumerate(points):
                Gr = 0.25 * np.array([-(1 - s), (1 - s), (1 + s), -(1 + s)])
                Gs = 0.25 * np.array([-(1 - r), -(1 + r), (1 + r), (1 - r)])
                area[facet[m]] += np.linalg.norm(np.cross(Gr @ x, Gs @ x))
        else:
            raise ValueError(f"rigid wall: a facet of type {kind} is not read")
    nodes = np.array(list(dict.fromkeys(order)), dtype=np.int32)
    return nodes, area[nodes]


@wp.func
def _bracket(
    X: vec3d,
    u: vec3d,
    a: vec3d,
    d: wp.float64,
    offset: wp.float64,
    eps: wp.float64,
):
    """(gap, eps gap) of one node: FERigidWallInterface::ProjectSurface, in
    the penalty form (the multiplier is zero)."""
    l = wp.dot(a, X + u) - d
    gap = offset - l * wp.length(a)
    return gap, eps * gap


@wp.kernel
def _add_forces(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    entries: wp.array(dtype=wp.int32),
    area: wp.array(dtype=wp.float64),
    a: vec3d,
    d: wp.float64,
    offset: wp.float64,
    penalty: wp.array(dtype=wp.float64),
    factor: wp.float64,
    residual: wp.array(dtype=vec3d),
    gap: wp.array(dtype=wp.float64),
):
    """R += area max(eps gap, 0) n at every node of the surface."""
    k = wp.tid()
    e = entries[k]
    g, t = _bracket(X[k], u[e], a, d, offset, penalty[0] * factor)
    gap[k] = g
    if t > wp.float64(0.0):
        wp.atomic_add(residual, e, (area[k] * t) * wp.normalize(a))


@wp.kernel
def _stiffness_blocks(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    entries: wp.array(dtype=wp.int32),
    area: wp.array(dtype=wp.float64),
    a: vec3d,
    d: wp.float64,
    offset: wp.float64,
    penalty: wp.array(dtype=wp.float64),
    factor: wp.float64,
    exact: int,
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    vals: wp.array(dtype=mat33d),
):
    """K = area eps n n^T on the node where eps gap >= 0 (FEBio's HEAVYSIDE);
    with `exact` times |a|^2: the gap is offset - (a . x - d) |a|, so its
    derivative is -|a| a = -|a|^2 n."""
    k = wp.tid()
    e = entries[k]
    rows[k] = e
    cols[k] = e
    eps = penalty[0] * factor
    g, t = _bracket(X[k], u[e], a, d, offset, eps)
    n = wp.normalize(a)
    scale = area[k] * eps
    if exact == 1:
        scale = scale * wp.length_sq(a)
    if t >= wp.float64(0.0):
        vals[k] = scale * wp.outer(n, n)
    else:
        vals[k] = mat33d()


class RigidWall(Term):
    """One "rigid_wall" constraint of a model, as a Term.

    Args:
        record: The <constraint type="rigid_wall"> Record.
        model: The Model, for the surface and the load curves.
        fields: The field table; the wall acts on the `displacement` entries
            of the nodes of the surface.
        device: The Warp device.
    """

    internal = False
    element_type = "constraint"

    def __init__(self, record, model, fields, device):
        self.name = record.name or TYPE
        self.model = model
        self.device = device
        self.n = fields.count
        mesh = model.mesh
        nodes, area = nodal_areas(mesh.nodes, mesh.surfaces[record.attrs["surface"]])
        self.nodes = nodes  # node indices of the surface, for results
        self.count = self.block_count = len(nodes)
        self.X = wp.array(mesh.nodes[nodes], dtype=vec3d, device=device)
        self.entries = wp.array(
            fields.entries_of("displacement", nodes).astype(np.int32), dtype=wp.int32, device=device
        )
        self.area = wp.array(area, dtype=wp.float64, device=device)
        plane = _plane(record)
        self.a = wp.vec3d(*plane[:3])
        self.d = float(plane[3])
        # `penalty` and `offset`: a value times its load curve, evaluated at
        # the time being solved. The penalty is the differentiable parameter.
        penalty, offset = record.child("penalty"), record.child("offset")
        self.penalty = wp.array([float(penalty.value)], dtype=wp.float64, device=device, requires_grad=True)
        self._penalty_lc = int(penalty.attrs["lc"]) if penalty.attrs.get("lc") else None
        self._offset = float(offset.value) if offset is not None else 0.0
        self._offset_lc = int(offset.attrs["lc"]) if offset is not None and offset.attrs.get("lc") else None
        self.factor = 1.0
        self.offset = self._offset
        self.gap = wp.zeros(self.count, dtype=wp.float64, device=device)

    def _curve(self, lc, time: float) -> float:
        return 1.0 if lc is None else float(self.model.load_controller(lc).value(time))

    # -- Term ----------------------------------------------------------------

    def update(self, state: State) -> int:
        """The penalty and the offset at this time. The gap itself is taken
        from the displacements where the force and the stiffness are formed,
        as FEBio's Update projects the surface at every update of the model."""
        self.factor = self._curve(self._penalty_lc, state.time)
        self.offset = self._offset * self._curve(self._offset_lc, state.time)
        return OK

    def residual(self, state: State, history: Any, out: wp.array) -> None:
        wp.launch(
            _add_forces,
            dim=self.count,
            inputs=[self.X, state.u, self.entries, self.area, self.a, self.d, self.offset, self.penalty, self.factor],
            outputs=[out, self.gap],
            device=self.device,
        )

    def linearize(self, state: State, history: Any, exact: bool = False) -> BlockTangent:
        wp.launch(
            _stiffness_blocks,
            dim=self.count,
            inputs=[
                self.X,
                state.u,
                self.entries,
                self.area,
                self.a,
                self.d,
                self.offset,
                self.penalty,
                self.factor,
                1 if exact else 0,
            ],
            outputs=[self.rows, self.cols, self.vals],
            device=self.device,
        )
        return BlockTangent(self.n, self.rows, self.cols, self.vals)

    def parameters(self) -> dict:
        return {"penalty": self.penalty}
