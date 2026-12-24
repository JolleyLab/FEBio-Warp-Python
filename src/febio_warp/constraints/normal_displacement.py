# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FEBio's `normal displacement`: the nodes of a surface moved along their normals.

Host side, no device code. Design note: docs/design/constraints.md.

FEBio counterpart
    FEPrescribedNormalDisplacement, a prescribed surface condition
    (FEPrescribedSurface) on the `displacement` variable, with the
    parameters `scale`, `surface_hint` and `relative`.
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEPrescribedNormalDisplacement.cpp
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FECore/FEPrescribedBC.cpp
    Read at commit e4df3f8.

    Activate, with `surface_hint` 0: for every facet of the surface and every
    corner n of it, with p the next corner and m the one before, the vector

        (X_p - X_n) x (X_m - X_n)

    of the reference positions is added to the node of that corner. It is
    the facet normal at that corner times the area of the parallelogram the
    two edges span, so a node's sum weights each facet by that area. The
    sums are then normalized. The normals are those of the reference
    configuration and do not change during the run.

    GetNodalValues: the value of a node is its normal times `scale`, for the
    three displacement components. `scale` may be on a load curve.

    `relative` (FEPrescribedSurface::Activate): the displacement a node has
    when the condition is activated is added to its value.

    With another `surface_hint` the normal of a node is the unit vector from
    the node towards the origin (the source names it a sphere centered at
    the origin).

Same as FEBio
    The normals, for surfaces of tri3 and quad4 facets with `surface_hint`
    0, and the values. The three displacement components of every node of
    the surface become prescribed; a shell node's `shell displacement` is
    not touched, since the condition names the `displacement` variable only.

How it is built
    The normals are computed once, here, when the field table is built. The
    condition then is three prescribed displacements, one per component,
    whose value at a node is the component of its normal, with `scale` as a
    factor held in a device array of one number
    (discretization/fields.py, `Prescribed.factor`): a parameter of the
    system, "<name of the condition>.scale", that gradients reach. For
    `relative`, the field table takes the displacement at activation as an
    offset (`FieldTable.activate`).

Not implemented
    `surface_hint` other than 0, and surfaces with tri6 or tri7 facets
    (FEBio averages corner vectors onto the edge and center nodes): both
    refused by the coverage report.
"""

from __future__ import annotations

import numpy as np

TYPE = "normal displacement"

_SETTINGS = ("scale", "surface_hint", "relative")


def surface_of(model, record):
    """The Surface a `normal displacement` record names, or None."""
    return model.mesh.surfaces.get(record.attrs.get("surface", ""))


def surface_nodes(surface) -> np.ndarray:
    """Node indices of a surface, each once, in the order the facets first
    name them (the order of FEBio's FESurface node list; any order would do
    here, since the normals are stored per node)."""
    seen, order = set(), []
    for facet in surface.facets:
        for node in np.asarray(facet).tolist():
            if node not in seen:
                seen.add(node)
                order.append(node)
    return np.array(order, dtype=np.int32)


def nodal_normals(X: np.ndarray, facets: list) -> tuple:
    """FEBio's nodal normals of a surface of three- and four-node facets.

    FEPrescribedNormalDisplacement::Activate with `surface_hint` 0: at every
    corner of every facet the cross product of the edge to the next corner
    with the edge to the corner before, in the reference configuration, is
    added to the node; the sums are normalized.

    Args:
        X: (N, 3) reference positions of the nodes of the mesh.
        facets: One array of node indices per facet, of length 3 or 4, in
            FEBio's order (counterclockwise seen from the side the normal
            points to).

    Returns:
        (nodes, normals): the (n,) node indices of the surface in the order
        the facets first name them, and their (n, 3) unit normals. A node
        whose sum is zero (FEBio's vec3d::unit leaves a zero vector as it is)
        has a zero normal and does not move.
    """
    X = np.asarray(X, dtype=np.float64)
    total = np.zeros_like(X)
    for listed in facets:
        facet = np.asarray(listed, dtype=np.int64)
        count = len(facet)
        if count not in (3, 4):
            raise ValueError(f"a facet of {count} nodes: only tri3 and quad4 facets are read")
        here = X[facet]
        ahead = X[np.roll(facet, -1)]
        behind = X[np.roll(facet, 1)]
        np.add.at(total, facet, np.cross(ahead - here, behind - here))
    seen, order = set(), []
    for facet in facets:
        for node in np.asarray(facet).tolist():
            if node not in seen:
                seen.add(node)
                order.append(node)
    nodes = np.array(order, dtype=np.int32)
    normals = total[nodes]
    length = np.linalg.norm(normals, axis=1)
    nonzero = length > 0.0
    normals[nonzero] /= length[nonzero, None]
    return nodes, normals


def condition_normals(model, record) -> tuple:
    """(nodes, normals) of one `normal displacement` record of a Model."""
    return nodal_normals(model.mesh.nodes, surface_of(model, record).facets)


def inspect_condition(record, model) -> tuple:
    """Coverage of one `normal displacement` record: (supported, note)."""
    surface = surface_of(model, record)
    if surface is None:
        return False, f"surface {record.attrs.get('surface')!r} not resolved"
    other = sorted({t for t in surface.facet_types if t not in ("tri3", "quad4")})
    if other:
        return False, f"facets of type {', '.join(other)}: only tri3 and quad4"
    for child in record.children:
        if child.tag not in _SETTINGS:
            return False, f"setting {child.tag!r}"
    if int(record.get("surface_hint", 0)) != 0:
        return False, "surface_hint other than 0 (normals towards the origin)"
    scale = record.child("scale")
    if scale is None or not isinstance(scale.value, (int, float)) or isinstance(scale.value, bool):
        return False, "scale is not a number (with or without a load curve)"
    if scale.attrs.get("type") not in (None, "const"):
        return False, f"scale of type {scale.attrs.get('type')!r}"
    count = len(surface_nodes(surface))
    relative = ", relative to the displacement at activation" if int(record.get("relative", 0)) else ""
    return True, f"{count} nodes moved along their reference normals, three components each{relative}"
