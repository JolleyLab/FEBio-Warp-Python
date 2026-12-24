# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FEBio's `prescribed deformation`: the nodes of a set moved by a deformation gradient.

Host side, no device code. Design note: docs/design/constraints.md.

FEBio counterpart
    FEBCPrescribedDeformation, a prescribed condition on a node set
    (FEPrescribedNodeSet) on the `displacement` variable, with the parameters
    `scale` (1 unless given; may be on a load curve) and `F`, a 3 x 3 matrix
    (the identity unless given), read row by row.
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FEBioMech/FEBCPrescribedDeformation.cpp
    Read at commit e4df3f8.

    GetNodalValues: with X the reference position of a node,

        u = scale * (F X - X)

    on the three displacement components. So the node set follows the
    homogeneous deformation I + scale (F - I): at scale 1 it is F, and in
    between it is not a power of F but the straight line from the identity.

Same as FEBio
    The values, and that all three displacement components of every node of
    the set become prescribed.

How it is built
    Three prescribed displacements, one per component, whose value at a node
    is that component of F X - X times `scale`, with the load curve of
    `scale` (discretization/fields.py, `Prescribed`). Nothing else is new.

Not implemented
    `relative` (which FEBio's base class reads for this condition too) and a
    `scale` that is not a number: refused by the coverage report.
"""

from __future__ import annotations

import numpy as np

TYPE = "prescribed deformation"

_SETTINGS = ("scale", "F", "relative")


def deformation_gradient(record) -> np.ndarray:
    """The 3 x 3 matrix `F` of a record, FEBio's default (the identity) if
    the record has none. FEBio reads the nine numbers row by row."""
    F = record.child("F")
    if F is None:
        return np.eye(3)
    return np.asarray(F.value, dtype=np.float64).reshape(3, 3)


def nodal_displacements(X: np.ndarray, F: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """u = scale (F X - X) for every row of X
    (FEBCPrescribedDeformation::GetNodalValues).

    Args:
        X: (n, 3) reference positions.
        F: (3, 3) deformation gradient.
        scale: FEBio's `scale`, before its load curve.

    Returns:
        (n, 3) displacements.
    """
    X = np.asarray(X, dtype=np.float64)
    return float(scale) * (X @ np.asarray(F, dtype=np.float64).T - X)


def condition_values(model, record) -> tuple:
    """(nodes, values) of one `prescribed deformation` record of a Model: the
    node indices of its node set, in the order of the set, and the (n, 3)
    displacements at `scale`, before the load curve."""
    nodes = model.mesh.node_set_indices(record.attrs["node_set"])
    scale = record.child("scale")
    value = 1.0 if scale is None else float(scale.value)
    return nodes, nodal_displacements(model.mesh.nodes[nodes], deformation_gradient(record), value)


def inspect_condition(record, model) -> tuple:
    """Coverage of one `prescribed deformation` record: (supported, note)."""
    try:
        nodes = model.mesh.node_set_indices(record.attrs.get("node_set", ""))
    except KeyError:
        return False, f"node set {record.attrs.get('node_set')!r} not resolved"
    for child in record.children:
        if child.tag not in _SETTINGS:
            return False, f"setting {child.tag!r}"
    if int(record.get("relative", 0)) != 0:
        return False, "relative = 1"
    scale = record.child("scale")
    if scale is not None:
        if not isinstance(scale.value, (int, float)) or isinstance(scale.value, bool):
            return False, "scale is not a number (with or without a load curve)"
        if scale.attrs.get("type") not in (None, "const"):
            return False, f"scale of type {scale.attrs.get('type')!r}"
    F = record.child("F")
    if F is not None:
        if np.size(F.value) != 9 or not np.issubdtype(np.asarray(F.value).dtype, np.number):
            return False, "F is not nine numbers"
        if F.attrs.get("lc") is not None:
            return False, "F on a load curve"
    return True, f"{len(nodes)} nodes follow u = scale (F X - X), three components each"
