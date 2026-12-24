# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A traction on a surface, as a term: FEBio's surface_load "traction".

FEBio counterpart
    FETractionLoad (FEBioMech), integrated by FESurface::LoadVector.
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FEBioMech/FETractionLoad.cpp
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FECore/FESurface.cpp

Same as FEBio
    The four parameters and their defaults: `scale` 1 (the one that takes
    the load curve), `traction` (0, 0, 0), `shell_bottom` 0, `linear` 0.
    The load vector on node a,
        f_a = sum_n w_n H_a (scale lc) t |dx/dr x dx/ds|,
    a fixed direction t times the area of the facet at the point: the
    current facet when linear = 0, the reference facet when linear = 1.
    With shell_bottom the facet is the back face of the shell and t changes
    sign. quad4 and tri3 facets with the rules of loads/pressure.py, on one
    surface or mixed.
    No stiffness. FEBio's StiffnessMatrix is empty, also when linear = 0,
    where the load does depend on the solution through the area (its source
    says so in a TODO). Newton here uses none either, so the iterations are
    FEBio's.

Different, and why
    `linearize(exact=True)` returns the true derivative of the load (the
    change of the area), which the adjoint needs; FEBio has no such pass.
    `traction` and `scale` are device arrays, so they carry a gradient.

Gradient
    With respect to the three components of `traction` and to `scale`,
    through the tape of the residual; with respect to the displacement
    through the exact tangent above.

Not implemented
    A traction given as a map or a math expression (FEParamVec3 with another
    valuator), a load curve on `traction` itself, higher-order facets.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp

from ..assembly.system import BlockTangent, State, Term
from ..coverage import IMPLEMENTED, NOT_SUPPORTED
from .pressure import FACET_TYPES, _shape_tables, _tangents

vec3d = wp.vec3d
mat33d = wp.mat33d

TYPE = "traction"
_SETTINGS = ("scale", "traction", "shell_bottom", "linear")


@wp.kernel
def _load_vector(
    emap: wp.array2d(dtype=wp.int32),  # (F, 4) entry of each facet node
    X: wp.array2d(dtype=vec3d),  # (F, 4) reference positions
    ftype: wp.array(dtype=wp.int32),
    u: wp.array(dtype=vec3d),
    follow: wp.float64,  # 1: current geometry; 0: reference (linear = 1)
    H: wp.array3d(dtype=wp.float64),
    Gr: wp.array3d(dtype=wp.float64),
    Gs: wp.array3d(dtype=wp.float64),
    gw: wp.array2d(dtype=wp.float64),
    traction: wp.array(dtype=vec3d),  # (1,) the parameter
    scale: wp.array(dtype=wp.float64),  # (1,) the parameter
    factor: wp.float64,  # load curve value and the shell_bottom sign
    residual: wp.array(dtype=vec3d),
):
    """residual += f_a (an external force). Written for reverse mode."""
    f, a = wp.tid()
    t = ftype[f]
    area = wp.float64(0.0)
    for n in range(4):
        # The fourth point of a tri3 has no weight, and its tangents are
        # zero: skipped, so that the length is not differentiated at zero.
        if gw[t, n] != wp.float64(0.0):
            dxr, dxs = _tangents(f, n, emap, X, u, follow, t, Gr, Gs)
            area = area + gw[t, n] * H[t, n, a] * wp.length(wp.cross(dxr, dxs))
    wp.atomic_add(residual, emap[f, a], (scale[0] * factor * area) * traction[0])


@wp.kernel
def _load_derivative(
    emap: wp.array2d(dtype=wp.int32),
    X: wp.array2d(dtype=vec3d),
    ftype: wp.array(dtype=wp.int32),
    u: wp.array(dtype=vec3d),
    H: wp.array3d(dtype=wp.float64),
    Gr: wp.array3d(dtype=wp.float64),
    Gs: wp.array3d(dtype=wp.float64),
    gw: wp.array2d(dtype=wp.float64),
    traction: wp.array(dtype=vec3d),
    scale: wp.array(dtype=wp.float64),
    factor: wp.float64,
    exact: int,
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    vals: wp.array(dtype=mat33d),
):
    """K = -dR/du, one 3x3 block per facet node pair: zero unless `exact`
    (FEBio has no stiffness for this load). With J = |dx/dr x dx/ds| and n
    the unit normal, dJ/du_j = Gr_j (dx/ds x n) + Gs_j (n x dx/dr)."""
    f, i, j = wp.tid()
    t = ftype[f]
    one = wp.float64(1.0)
    k = mat33d()
    if exact != 0:
        for n in range(4):
            if gw[t, n] != wp.float64(0.0):
                dxr, dxs = _tangents(f, n, emap, X, u, one, t, Gr, Gs)
                normal = wp.normalize(wp.cross(dxr, dxs))
                dJ = Gr[t, n, j] * wp.cross(dxs, normal) + Gs[t, n, j] * wp.cross(normal, dxr)
                k = k - (scale[0] * factor * gw[t, n] * H[t, n, i]) * wp.outer(traction[0], dJ)
    b = (f * 4 + i) * 4 + j
    rows[b] = emap[f, i]
    cols[b] = emap[f, j]
    vals[b] = k


def inspect_load(record, model):
    """Coverage of one <surface_load type="traction">: (status, note), or
    None if it is not one. Used by the coverage report."""
    if record.tag != "surface_load" or record.type != TYPE:
        return None
    surface = model.mesh.surfaces.get(record.attrs.get("surface", ""))
    if surface is None:
        return NOT_SUPPORTED, f"surface {record.attrs.get('surface')!r} not resolved"
    other = sorted({t for t in surface.facet_types if t not in FACET_TYPES})
    if other:
        return NOT_SUPPORTED, f"facets of type {', '.join(other)}: quad4 and tri3 only"
    for c in record.children:
        if c.tag not in _SETTINGS:
            return NOT_SUPPORTED, f"setting {c.tag!r}"
    t = record.child("traction")
    if t is not None and (t.attrs.get("type") not in (None, "vector") or np.size(t.value) != 3):
        return NOT_SUPPORTED, "a traction that is not a vector of three numbers (a map or a math expression)"
    if t is not None and t.attrs.get("lc"):
        return NOT_SUPPORTED, "a load curve on `traction`: FEBio takes it on `scale`"
    s = record.child("scale")
    if s is not None and (not np.isscalar(s.value) or s.attrs.get("type")):
        return NOT_SUPPORTED, "a scale that is not one number with a load curve"
    return IMPLEMENTED, "no stiffness, as in FEBio"


class TractionLoad(Term):
    """FEBio surface_load "traction" on quad4 and tri3 facets."""

    febio_type = TYPE

    def __init__(self, record, model, fields, directors, device):
        self.name = record.name or record.attrs["surface"]
        self.model = model
        self.device = device
        self.n = fields.count
        surface = model.mesh.surfaces[record.attrs["surface"]]
        facets = np.array([list(f) + [f[0]] * (4 - len(f)) for f in surface.facets], dtype=np.int64)
        ftype = np.array([FACET_TYPES.index(t) for t in surface.facet_types], dtype=np.int32)
        self.count = F = len(facets)

        s = record.child("scale")
        lc = s.attrs.get("lc") if s is not None else None
        self.load_controller = int(lc) if lc else None
        self.linear = int(record.get("linear", 0))
        self.shell_bottom = int(record.get("shell_bottom", 0))

        X = model.mesh.nodes[facets]
        if self.shell_bottom:
            emap = fields.entries_of("shell displacement", facets)
            X = X - directors[facets]
        else:
            emap = fields.entries_of("displacement", facets)
        if (emap < 0).any():
            raise ValueError(f"traction load {self.name!r}: facet nodes without the variable")

        H, Gr, Gs, gw = _shape_tables()
        dev = dict(device=device)
        self.emap = wp.array(emap.astype(np.int32), dtype=wp.int32, **dev)
        self.X = wp.array(X, dtype=vec3d, **dev)
        self.ftype = wp.array(ftype, dtype=wp.int32, **dev)
        self.H = wp.array(H, dtype=wp.float64, **dev)
        self.Gr = wp.array(Gr, dtype=wp.float64, **dev)
        self.Gs = wp.array(Gs, dtype=wp.float64, **dev)
        self.gw = wp.array(gw, dtype=wp.float64, **dev)
        traction = np.asarray(record.get("traction", np.zeros(3)), dtype=np.float64).reshape(1, 3)
        self.traction = wp.array(traction, dtype=vec3d, requires_grad=True, **dev)
        self.scale = wp.array([float(record.get("scale", 1.0))], dtype=wp.float64, requires_grad=True, **dev)
        self.block_count = F * 16

    def factor(self, time: float) -> float:
        f = 1.0
        if self.load_controller is not None:
            f = self.model.load_controller(self.load_controller).value(time)
        return -f if self.shell_bottom else f

    # -- Term ----------------------------------------------------------------

    def residual(self, state: State, history: Any, out: wp.array) -> None:
        wp.launch(
            _load_vector,
            dim=(self.count, 4),
            inputs=[
                self.emap,
                self.X,
                self.ftype,
                state.u,
                0.0 if self.linear else 1.0,
                self.H,
                self.Gr,
                self.Gs,
                self.gw,
                self.traction,
                self.scale,
                self.factor(state.time),
            ],
            outputs=[out],
            device=self.device,
        )

    def linearize(self, state: State, history: Any, exact: bool = False) -> BlockTangent | None:
        """Zero blocks for Newton, as FEBio has no stiffness (written, so
        that the blocks keep their place in the pattern); the derivative of
        the load (the change of the area of the current facets) with
        exact=True. None with linear = 1, where the load is constant."""
        if self.linear:
            return None
        wp.launch(
            _load_derivative,
            dim=(self.count, 4, 4),
            inputs=[
                self.emap,
                self.X,
                self.ftype,
                state.u,
                self.H,
                self.Gr,
                self.Gs,
                self.gw,
                self.traction,
                self.scale,
                self.factor(state.time),
                1 if exact else 0,
            ],
            outputs=[self.rows, self.cols, self.vals],
            device=self.device,
        )
        return BlockTangent(self.n, self.rows, self.cols, self.vals)

    def parameters(self) -> dict:
        return {"traction": self.traction, "scale": self.scale}
