# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The rigid cylinder: nodes held inside (or outside) a cylinder given by
its axis and a radius that may follow a load curve.

DRAFT (crimping a frame, December 2026). FEBio-Warp only and unverified
against FEBio: docs/design/beams.md, sections 13.4 and 13.6;
docs/design/deviations.md, row 14k; tests/test_rigid_cylinder.py.

FEBio counterpart
    None. The nearest is FERigidWallInterface ("rigid_wall",
    constraints/rigid_wall.py): nodes held on one side of a plane by a
    penalty on the gap, with the plane moved by a load curve. This is the
    same for a cylinder. In FEBio a frame is crimped by a meshed tool (a
    rigid or a prescribed surface) and a contact interface; here the tool
    is the formula of its surface, so there is no mesh of it, no contact
    search, and its radius is moved as a displacement is prescribed.

What it is
    cylinder    the axis through `point` along `axis` (made a unit vector
                a), and the radius R = `radius` times its load curve
    node        for a node at x: p = x - point, z = a . p, rho = p - z a,
                r = |rho|, n = rho / r
    gap         g = s (r - R) + `offset`, with s = 1 for `side` "inside"
                (the nodes are kept inside: a crimping tool, a sheath) and
                s = -1 for "outside" (kept outside: a mandrel). `offset` is
                the distance kept between the node and the surface, the
                radius of a wire whose centerline the nodes are. The gap is
                positive where the node is through the surface, as for the
                rigid wall
    energy      W = w(z) eps <g>^2 / 2 per node, with eps the `penalty`
                times its load curve and <.> the positive part: compression
                only. A force per node, not per area: the nodes of a wire
                have no area
    extent      w is 1 without `z_min` and `z_max`. With them (each may
                follow a load curve) the cylinder acts between those
                positions along its axis, and w falls from 1 to 0 over the
                length `ramp` inside each end, as the cubic 3 t^2 - 2 t^3.
                A sheath that is drawn back is a cylinder whose `z_max`
                follows a load curve. With `ramp` 0 the end is a step, and a
                node that crosses it loses its force at once
    force       -dW/dx = -w eps <g> s n - w' eps <g>^2 / 2 a, added to the
                residual. The second part is the push along the axis of a
                node inside a ramp: the end of a sheath squeezes a frame out
    stiffness   d2W/dx2, with dn/dx = (I - a a^T - n n^T) / r:
                w eps [H(g) n n^T + <g> s (I - a a^T - n n^T) / r]
                + w' eps <g> s (n a^T + a n^T) + w'' eps <g>^2 / 2 a a^T.
                It is the derivative of the force and is symmetric; there is
                no other form of it

Results
    Per state, under the name of the constraint: the radius of the cylinder,
    the number of nodes that press, the sum of their radial forces
    (w eps <g>, positive), the energy and the largest gap. The radial force
    against the radius over a run in which the radius is moved is the
    radial force curve of a frame, as a crimping test measures it.

Limits
    Penalty only. No friction. Nodes, not the segments between them: for a
    cylinder that holds nodes inside, a straight segment between two nodes
    inside is inside. Outside a cylinder a segment may cut through it
    between its nodes. A node on the axis has no radial direction and is
    left alone.

Gradients
    `penalty`, `radius` and `offset` are parameters. The force is smooth in
    the displacements but for the event of a node touching or leaving (and
    of crossing an end with `ramp` 0).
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
f64 = wp.float64

TYPE = "rigid cylinder"
_SETTINGS = ("penalty", "radius", "offset", "axis", "point", "side", "z_min", "z_max", "ramp")
_SIDES = {"inside": 1.0, "outside": -1.0}
#: Stands for "no end" of the extent on that side.
_FAR = 1.0e300


def _vector(record, tag, default) -> np.ndarray | None:
    try:
        value = np.asarray(record.get(tag, default), dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return None
    return value if value.shape == (3,) else None


def inspect_constraint(record, model):
    """Coverage of one constraint record: (status, note), or None if it is not a rigid cylinder."""
    if record.type != TYPE:
        return None
    unknown = [c.tag for c in record.children if c.tag not in _SETTINGS]
    if unknown:
        return NOT_SUPPORTED, f"setting(s) not read: {', '.join(unknown)}"
    try:
        nodes = model.mesh.node_set_indices(str(record.attrs.get("node_set", "")))
    except KeyError:
        nodes = ()
    if len(nodes) == 0:
        return NOT_SUPPORTED, f"node set {record.attrs.get('node_set')!r} not found or empty"
    if record.child("penalty") is None:
        return NOT_SUPPORTED, "no penalty"
    if record.child("radius") is None or float(record.get("radius")) <= 0.0:
        return NOT_SUPPORTED, "no radius, or one that is not positive"
    axis = _vector(record, "axis", (0.0, 0.0, 1.0))
    if axis is None or np.linalg.norm(axis) == 0.0 or _vector(record, "point", (0.0, 0.0, 0.0)) is None:
        return NOT_SUPPORTED, "the axis or the point is not three numbers, or the axis is zero"
    if str(record.get("side", "inside")).strip().lower() not in _SIDES:
        return NOT_SUPPORTED, f"side {record.get('side')!r} (inside or outside)"
    if float(record.get("ramp", 0.0)) < 0.0 or float(record.get("offset", 0.0)) < 0.0:
        return NOT_SUPPORTED, "a negative ramp or offset"
    moves = record.child("radius").attrs.get("lc")
    ends = record.child("z_min") is not None or record.child("z_max") is not None
    return IMPLEMENTED, (
        "FEBio-Warp only: a cylinder as a formula, penalty form"
        + ("; its radius follows a load curve" if moves else "")
        + ("; over a part of its axis" if ends else "")
    )


@wp.func
def _fade(t: f64):
    """(w, dw/dt, d2w/dt2) of the cubic 3 t^2 - 2 t^3 on [0, 1], 0 below and 1 above."""
    if t <= f64(0.0):
        return f64(0.0), f64(0.0), f64(0.0)
    if t >= f64(1.0):
        return f64(1.0), f64(0.0), f64(0.0)
    return t * t * (f64(3.0) - f64(2.0) * t), f64(6.0) * t * (f64(1.0) - t), f64(6.0) - f64(12.0) * t


@wp.func
def _window(z: f64, z_min: f64, z_max: f64, ramp: f64):
    """(w, dw/dz, d2w/dz2): 1 between the ends, falling to 0 over `ramp`
    inside each; a step with ramp 0."""
    if ramp <= f64(0.0):
        if z < z_min or z > z_max:
            return f64(0.0), f64(0.0), f64(0.0)
        return f64(1.0), f64(0.0), f64(0.0)
    lo, dlo, ddlo = _fade((z - z_min) / ramp)
    hi, dhi, ddhi = _fade((z_max - z) / ramp)
    dlo = dlo / ramp
    ddlo = ddlo / (ramp * ramp)
    dhi = -dhi / ramp
    ddhi = ddhi / (ramp * ramp)
    return lo * hi, dlo * hi + lo * dhi, ddlo * hi + f64(2.0) * dlo * dhi + lo * ddhi


@wp.func
def _geometry(x: vec3d, point: vec3d, a: vec3d):
    """(z, r, n) of a node: along the axis, from it, and the radial unit
    vector (zero on the axis)."""
    p = x - point
    z = wp.dot(a, p)
    rho = p - z * a
    r = wp.length(rho)
    n = vec3d()
    if r > f64(1.0e-14):
        n = rho / r
    return z, r, n


@wp.kernel
def _add_forces(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    entries: wp.array(dtype=wp.int32),
    point: vec3d,
    a: vec3d,
    side: f64,
    penalty: wp.array(dtype=f64),
    radius: wp.array(dtype=f64),
    offset: wp.array(dtype=f64),
    penalty_factor: f64,
    radius_factor: f64,
    z_min: f64,
    z_max: f64,
    ramp: f64,
    residual: wp.array(dtype=vec3d),
):
    """R -= dW/dx at every node."""
    k = wp.tid()
    e = entries[k]
    z, r, n = _geometry(X[k] + u[e], point, a)
    g = side * (r - radius[0] * radius_factor) + offset[0]
    if g > f64(0.0) and r > f64(1.0e-14):
        w, dw, ddw = _window(z, z_min, z_max, ramp)
        eps = penalty[0] * penalty_factor
        wp.atomic_add(residual, e, -(w * eps * g * side) * n - (dw * eps * g * g * f64(0.5)) * a)


@wp.kernel
def _stiffness_blocks(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    entries: wp.array(dtype=wp.int32),
    point: vec3d,
    a: vec3d,
    side: f64,
    penalty: wp.array(dtype=f64),
    radius: wp.array(dtype=f64),
    offset: wp.array(dtype=f64),
    penalty_factor: f64,
    radius_factor: f64,
    z_min: f64,
    z_max: f64,
    ramp: f64,
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    vals: wp.array(dtype=mat33d),
):
    """K = d2W/dx2 on the node (module docstring, "stiffness")."""
    k = wp.tid()
    e = entries[k]
    rows[k] = e
    cols[k] = e
    z, r, n = _geometry(X[k] + u[e], point, a)
    g = side * (r - radius[0] * radius_factor) + offset[0]
    K = mat33d()
    if g > f64(0.0) and r > f64(1.0e-14):
        w, dw, ddw = _window(z, z_min, z_max, ramp)
        eps = penalty[0] * penalty_factor
        nn = wp.outer(n, n)
        aa = wp.outer(a, a)
        around = wp.identity(3, dtype=f64) - aa - nn
        K = (w * eps) * (nn + (g * side / r) * around)
        K = K + (dw * eps * g * side) * (wp.outer(n, a) + wp.outer(a, n))
        K = K + (ddw * eps * g * g * f64(0.5)) * aa
    vals[k] = K


@wp.kernel
def _measure(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    entries: wp.array(dtype=wp.int32),
    point: vec3d,
    a: vec3d,
    side: f64,
    eps: f64,
    R: f64,
    offset: f64,
    z_min: f64,
    z_max: f64,
    ramp: f64,
    gap: wp.array(dtype=f64),
    push: wp.array(dtype=f64),
    energy: wp.array(dtype=f64),
):
    """Per node: the gap, the radial force w eps <g> and the energy."""
    k = wp.tid()
    z, r, n = _geometry(X[k] + u[entries[k]], point, a)
    g = side * (r - R) + offset
    gap[k] = g
    push[k] = f64(0.0)
    energy[k] = f64(0.0)
    if g > f64(0.0) and r > f64(1.0e-14):
        w, dw, ddw = _window(z, z_min, z_max, ramp)
        push[k] = w * eps * g
        energy[k] = w * eps * g * g * f64(0.5)


class RigidCylinder(Term):
    """One "rigid cylinder" constraint of a model, as a Term.

    Args:
        record: The <constraint type="rigid cylinder" node_set="..."> Record.
        model: The Model, for the node set and the load curves.
        fields: The field table; the cylinder acts on the `displacement`
            entries of the nodes of the set.
        device: The Warp device.
    """

    internal = False
    # Results are kept per state with those of the contact terms.
    element_type = "contact"

    def __init__(self, record, model, fields, device):
        self.name = record.name or TYPE
        self.model = model
        self.device = device
        self.n = fields.count
        mesh = model.mesh
        nodes = np.asarray(mesh.node_set_indices(str(record.attrs["node_set"])), dtype=np.int32)
        self.nodes = nodes  # node indices, for results
        self.count = self.block_count = len(nodes)
        dev = {"device": device}
        self.X = wp.array(mesh.nodes[nodes], dtype=vec3d, **dev)
        self.entries = wp.array(fields.entries_of("displacement", nodes).astype(np.int32), dtype=wp.int32, **dev)
        axis = _vector(record, "axis", (0.0, 0.0, 1.0))
        self.a = wp.vec3d(*(axis / np.linalg.norm(axis)))
        self.point = wp.vec3d(*_vector(record, "point", (0.0, 0.0, 0.0)))
        self.side = _SIDES[str(record.get("side", "inside")).strip().lower()]
        self.ramp = float(record.get("ramp", 0.0))

        # A value times its load curve, evaluated at the time being solved.
        # The values are the differentiable parameters.
        def setting(tag, default=None):
            child = record.child(tag)
            if child is None:
                return default, None
            return float(child.value), (int(child.attrs["lc"]) if child.attrs.get("lc") else None)

        penalty, self._penalty_lc = setting("penalty")
        radius, self._radius_lc = setting("radius")
        self._z_min, self._z_min_lc = setting("z_min", -_FAR)
        self._z_max, self._z_max_lc = setting("z_max", _FAR)
        self.penalty = wp.array([penalty], dtype=f64, requires_grad=True, **dev)
        self.radius = wp.array([radius], dtype=f64, requires_grad=True, **dev)
        self.offset = wp.array([float(record.get("offset", 0.0))], dtype=f64, requires_grad=True, **dev)
        self.penalty_factor = self.radius_factor = 1.0
        self.z_min, self.z_max = self._z_min, self._z_max
        self._u = None
        self.gap = wp.zeros(self.count, dtype=f64, **dev)
        self.push = wp.zeros(self.count, dtype=f64, **dev)
        self.energy = wp.zeros(self.count, dtype=f64, **dev)

    def _curve(self, lc, time: float) -> float:
        return 1.0 if lc is None else float(self.model.load_controller(lc).value(time))

    # -- Term ----------------------------------------------------------------

    def update(self, state: State) -> int:
        """The penalty, the radius and the ends at this time. The gap is
        taken from the displacements where the force and the stiffness are
        formed."""
        self.penalty_factor = self._curve(self._penalty_lc, state.time)
        self.radius_factor = self._curve(self._radius_lc, state.time)
        self.z_min = self._z_min * self._curve(self._z_min_lc, state.time)
        self.z_max = self._z_max * self._curve(self._z_max_lc, state.time)
        self._u = state.u
        return OK

    def _inputs(self, state: State) -> list:
        return [
            self.X,
            state.u,
            self.entries,
            self.point,
            self.a,
            self.side,
            self.penalty,
            self.radius,
            self.offset,
            self.penalty_factor,
            self.radius_factor,
            self.z_min,
            self.z_max,
            self.ramp,
        ]

    def residual(self, state: State, history: Any, out: wp.array) -> None:
        wp.launch(_add_forces, dim=self.count, inputs=self._inputs(state), outputs=[out], device=self.device)

    def linearize(self, state: State, history: Any, exact: bool = False) -> BlockTangent:
        wp.launch(
            _stiffness_blocks,
            dim=self.count,
            inputs=self._inputs(state),
            outputs=[self.rows, self.cols, self.vals],
            device=self.device,
        )
        return BlockTangent(self.n, self.rows, self.cols, self.vals)

    def parameters(self) -> dict:
        return {"penalty": self.penalty, "radius": self.radius, "offset": self.offset}

    # -- results ---------------------------------------------------------------

    def current_radius(self) -> float:
        """The radius of the cylinder at the last update."""
        return float(self.radius.numpy()[0]) * self.radius_factor

    def results(self) -> dict:
        """Outputs at the last update, kept per state under the name of the
        constraint: the radius of the cylinder, the nodes that press, the
        sum of their radial forces (positive), the energy and the largest
        gap (positive: through the surface)."""
        out = {"radius": self.current_radius(), "nodes": 0, "force": 0.0, "energy": 0.0, "gap": -float("inf")}
        if self._u is None:
            return out
        wp.launch(
            _measure,
            dim=self.count,
            inputs=[
                self.X,
                self._u,
                self.entries,
                self.point,
                self.a,
                self.side,
                float(self.penalty.numpy()[0]) * self.penalty_factor,
                self.current_radius(),
                float(self.offset.numpy()[0]),
                self.z_min,
                self.z_max,
                self.ramp,
            ],
            outputs=[self.gap, self.push, self.energy],
            device=self.device,
        )
        push = self.push.numpy()
        out.update(
            nodes=int((push > 0.0).sum()),
            force=float(push.sum()),
            energy=float(self.energy.numpy().sum()),
            gap=float(self.gap.numpy().max()),
        )
        return out
