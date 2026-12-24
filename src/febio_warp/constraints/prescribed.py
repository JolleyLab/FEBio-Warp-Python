# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Values of a prescribed boundary condition, one per node.

FEBio counterpart
    FEPrescribedDOF holds its `value` as an FEParamDouble named "scale". The
    value of node i is

        scale(i) * load_curve(t)

    where scale(i) comes from a valuator: a constant, a data map
    (`<value type="map">name</value>`, FEMappedValue) or a math expression
    (`<value type="math">...</value>`, FEMathValue). In a math expression a
    name that is not a parameter is looked up among the mesh data maps
    (FEMathExpression::Init), and a nodal map is evaluated at the local index
    of the node in the node set of the boundary condition
    (FEPrescribedDOF::GetNodalValues sets FEMaterialPoint::m_index).
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FECore/FEPrescribedDOF.cpp
    https://github.com/febiosoftware/FEBio/blob/32f11dd163990583f63a352aaf9be32c09ce9f13/FECore/FEScalarValuator.cpp

Same as FEBio
    A constant, and a scalar NodeData map named by `type="map"` or by a math
    expression that is the name of the map and nothing else. This is how the
    annulus motion of the FEBio FINESSE inputs is written (FEBio model
    repository, project 137).

Different, and why
    FEBio reads row i of the map for node i of the boundary condition and
    does not check that the two refer to the same node set. Here the two node
    sets must list the same nodes in the same order, and anything else is
    refused, because a silent mismatch would move the wrong nodes.

Reserved, not implemented
    General math expressions (functions of X, Y, Z and t, products of maps
    and numbers). They are refused, not approximated.
"""

from __future__ import annotations

import re

import numpy as np

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


class PrescribedValueError(ValueError):
    """A `value` this code cannot evaluate. The message says what it was."""


def nodal_scale(model, record, tag: str = "value") -> np.ndarray:
    """Scale of a prescribed condition at each node of its node set.

    Args:
        model: The Model that holds the condition and the mesh data.
        record: The <bc> Record. Its `value` child is a number, or names a
            scalar NodeData map (`type="map"`, or `type="math"` with the map
            name as the whole expression).
        tag: The child that holds the value, where it is not `value`.

    Returns:
        (n,) float64, one value per node of `record.attrs["node_set"]`, in
        the order of that set. The load curve is not applied.

    Raises:
        PrescribedValueError: If the value is neither a number nor the name
            of a scalar nodal map on the same nodes.
    """
    nodes = model.mesh.node_set_indices(record.attrs["node_set"])
    value = record.child(tag)
    if value is None:
        raise PrescribedValueError(f"no <{tag}>")
    kind = value.attrs.get("type")
    v = value.value
    if isinstance(v, (int, float)) and not isinstance(v, bool) and kind in (None, "const", "math"):
        return np.full(len(nodes), float(v))
    if kind not in ("map", "math") or not isinstance(v, str):
        raise PrescribedValueError(f"value of type {kind!r} is not read: {v!r}")
    name = v.strip()
    if not _NAME.match(name):
        raise PrescribedValueError(f"math expression {name!r}: only a number or the name of a nodal map is read")
    data = model.node_data(name)
    if data is None:
        raise PrescribedValueError(f"no NodeData named {name!r}")
    if data.attrs.get("data_type", "scalar") != "scalar":
        raise PrescribedValueError(f"NodeData {name!r} is not scalar")
    if not isinstance(data.value, np.ndarray) or data.value.shape != (len(nodes), 1):
        raise PrescribedValueError(f"NodeData {name!r} does not have one value per node of the condition")
    map_set = data.attrs.get("node_set")
    try:
        map_nodes = model.mesh.node_set_indices(map_set)
    except KeyError:
        raise PrescribedValueError(f"NodeData {name!r}: node set {map_set!r} not resolved") from None
    if not np.array_equal(map_nodes, nodes):
        raise PrescribedValueError(
            f"NodeData {name!r} is on node set {map_set!r}, which does not list the nodes of "
            f"{record.attrs['node_set']!r} in the same order"
        )
    return data.value[:, 0].astype(np.float64)
