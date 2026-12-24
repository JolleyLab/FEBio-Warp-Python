# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The nodal tether: each node of a set tied to a displacement of its own by
a spring whose stiffness may fade. A crimp by prescribed motion that can be
let go gradually.

FEBio-Warp only and unverified against FEBio: docs/design/beams.md, section
13.6; docs/design/beyond_febio.md, A40; tests/test_nodal_tether.py.

FEBio counterpart
    None as one feature. With a constant target it is a set of linear
    springs to ground. The target is read as the `value` of a
    `prescribed displacement` is (constraints/prescribed.py).

Why
    A `prescribed displacement` holds a node exactly, and its reaction ends
    in one jump when it stops acting. A crimped frame does not survive that
    jump except by luck. Fading the reaction as a dead load is less sure: on
    the ring of the tests a linear fade fails, and one by a constant ratio
    goes through or fails with how the load takes over from the crimp. A dead
    load has no stiffness; a spring has some until its force is gone.

What it is
    target      `x`, `y`, `z`: the displacement asked of the node, a number
                or a scalar NodeData map on the node set, each times its load
                curve. A component that is not given is free
    energy      W = eps/2 sum_c (u_c - t_c)^2 per node, over the components
                given, eps = `penalty` times the factor below. A force per
                node, not per area
    factor      without `decades` the load curve c of `penalty`. With
                `decades` d > 0 it is 10^(-d (1 - c)) for c > 1e-9 and 0
                below (the round-off of an end time is not a stiffness): a
                curve that falls linearly from 1 to 0 divides the
                stiffness by the same number in every time step, down to
                about penalty 10^-d, and the last step drops the rest. A
                linear fade ends in a jump of its own, from 1/n of the
                penalty to nothing (on the ring of the tests, a retry or two
                at the end).
                A curve below zero counts as zero in both
    force       -dW/du = eps (t - u); stiffness eps on the diagonal. Linear
                in u, so there is no other form of the tangent

How to use it
    penalty     the node misses its target by the force over the penalty. On
                the ring 1e3 to 3e4 end in the same state (1e-4 mm) and 1e5
                fails in the hold, where the model is nearly at rest
    fade        the release is not even. Where the force of the model stays
                nearly the same as it opens (the plateau of a superelastic
                wire), the distance from the target grows as 1 / eps, and a
                time step moves a node by about 0.8 ln(ratio of eps over the
                step) times that distance before the step: 3 mm in one step
                for the ring with 10 decades over 20 steps, 1.3 mm over 80.
                Read `distance` in the results; use fewer decades or more
                steps where such a move could carry a node past a wall or a
                contact's reach
    end         what is left at the end must be small: the ring is still
                pulled in by about 16 to 35 mm per unit of eps (35 near
                eps 0.1, 16 to 17 below 0.03). Once eps is 0 nothing here
                holds a rigid motion; contact or a boundary condition has to
    two stages  the targets may first be moved back out by their load curves,
                to short of the wall, and the stiffness faded there: the
                largest move is then smaller
    direction   the pull is straight to the target, so a target in z resists
                the change of length of a frame until it has faded

Results
    Per state, under the name of the constraint: eps, the largest distance
    of a node from its target, the sum of the sizes of the forces, the
    energy.

Limits
    Displacements only: rotations are free. The target is a displacement and
    not a path: a load curve on it moves the node on a straight line.

Gradients
    `penalty` and `target` (a vector per node, before its load curves; a
    component that is not given has the gradient zero). The term keeps
    nothing from one state to the next. They are exact, but after a release
    the state hardly depends on the penalty, and what is left is jagged: a
    difference with a relative step of 1e-3 or more has another size or sign.
    Use it to check code, not as a sensitivity.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import warp as wp

from ..assembly.system import BlockTangent, State, Term
from ..coverage import IMPLEMENTED, NOT_SUPPORTED
from ..materials.status import OK
from .prescribed import PrescribedValueError, nodal_scale

vec3d = wp.vec3d
mat33d = wp.mat33d
f64 = wp.float64

TYPE = "nodal tether"
_COMPONENTS = ("x", "y", "z")
_SETTINGS = ("penalty", "decades", *_COMPONENTS)
#: A curve value at or below this is the end of a fade by decades.
_END = 1.0e-9


def _number(record, tag, default) -> float | None:
    """The setting as a finite number, or None if it is not one."""
    try:
        value = float(record.get(tag, default))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def inspect_constraint(record, model):
    """Coverage of one constraint record: (status, note), or None if it is not a nodal tether."""
    if record.type != TYPE:
        return None
    tags = [c.tag for c in record.children]
    unknown = [t for t in tags if t not in _SETTINGS]
    if unknown:
        return NOT_SUPPORTED, f"setting(s) not read: {', '.join(unknown)}"
    twice = sorted({t for t in tags if tags.count(t) > 1})
    if twice:
        return NOT_SUPPORTED, f"setting(s) given twice: {', '.join(twice)}"
    known = {str(c.id) for c in model.load_controllers}
    for child in record.children:
        lc = child.attrs.get("lc")
        if lc and child.tag == "decades":
            return NOT_SUPPORTED, "a load curve on decades"
        if lc and str(lc).strip() not in known:
            return NOT_SUPPORTED, f"{child.tag}: no load controller with id {lc}"
    try:
        nodes = model.mesh.node_set_indices(str(record.attrs.get("node_set", "")))
    except KeyError:
        nodes = ()
    if len(nodes) == 0:
        return NOT_SUPPORTED, f"node set {record.attrs.get('node_set')!r} not found or empty"
    if len(np.unique(nodes)) < len(nodes):
        return NOT_SUPPORTED, "a node listed twice in the node set, which would get two springs"
    penalty = _number(record, "penalty", None)
    if penalty is None or penalty <= 0.0:
        return NOT_SUPPORTED, "no penalty, or one that is not positive"
    decades = _number(record, "decades", 0.0)
    if decades is None or decades < 0.0:
        return NOT_SUPPORTED, "decades is not a number of zero or more"
    if decades > 0.0 and not record.child("penalty").attrs.get("lc"):
        return NOT_SUPPORTED, "decades without a load curve on the penalty"
    given = [c for c in _COMPONENTS if c in tags]
    if not given:
        return NOT_SUPPORTED, "no target: none of x, y, z"
    for c in given:
        try:
            values = nodal_scale(model, record, c)
        except PrescribedValueError as err:
            return NOT_SUPPORTED, f"{c}: {err}"
        if not np.isfinite(values).all():
            return NOT_SUPPORTED, f"{c}: a value that is not finite"
    return IMPLEMENTED, (
        f"FEBio-Warp only: a spring from each node to its target in {', '.join(given)}"
        + (f"; it fades over {decades:g} decades" if decades > 0.0 else "")
    )


@wp.kernel
def _add_forces(
    u: wp.array(dtype=vec3d),
    entries: wp.array(dtype=wp.int32),
    target: wp.array(dtype=vec3d),
    penalty: wp.array(dtype=f64),
    acts: vec3d,
    target_factor: vec3d,
    penalty_factor: f64,
    residual: wp.array(dtype=vec3d),
):
    """R -= dW/du at every node."""
    k = wp.tid()
    e = entries[k]
    away = wp.cw_mul(target[k], target_factor) - u[e]
    wp.atomic_add(residual, e, (penalty[0] * penalty_factor) * wp.cw_mul(acts, away))


@wp.kernel
def _stiffness_blocks(
    entries: wp.array(dtype=wp.int32),
    penalty: wp.array(dtype=f64),
    acts: vec3d,
    penalty_factor: f64,
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    vals: wp.array(dtype=mat33d),
):
    """K = d2W/du2 on the node: eps on the diagonal of the components given."""
    k = wp.tid()
    rows[k] = entries[k]
    cols[k] = entries[k]
    vals[k] = (penalty[0] * penalty_factor) * wp.diag(acts)


class NodalTether(Term):
    """One "nodal tether" constraint of a model, as a Term.

    Args:
        record: The <constraint type="nodal tether" node_set="..."> Record.
        model: The Model, for the node set, the maps and the load curves.
        fields: The field table; the tether acts on the `displacement`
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
        self.nodes = np.asarray(model.mesh.node_set_indices(str(record.attrs["node_set"])), dtype=np.int32)
        self.count = self.block_count = len(self.nodes)
        entries = fields.entries_of("displacement", self.nodes).astype(np.int32)
        self.entries = wp.array(entries, dtype=wp.int32, device=device)
        target, self._acts, self._target_lc = np.zeros((self.count, 3)), np.zeros(3), [None] * 3
        for c, tag in enumerate(_COMPONENTS):
            child = record.child(tag)
            if child is None:
                continue
            target[:, c] = nodal_scale(model, record, tag)
            self._acts[c] = 1.0
            self._target_lc[c] = int(child.attrs["lc"]) if child.attrs.get("lc") else None
        lc = record.child("penalty").attrs.get("lc")
        self._penalty_lc = int(lc) if lc else None
        self.decades = float(record.get("decades", 0.0))
        self.target = wp.array(target, dtype=vec3d, device=device, requires_grad=True)
        self.penalty = wp.array([float(record.get("penalty"))], dtype=f64, device=device, requires_grad=True)
        self.penalty_factor = 1.0
        self.target_factor = np.ones(3)
        self._u = None

    def _curve(self, lc, time: float) -> float:
        return 1.0 if lc is None else float(self.model.load_controller(lc).value(time))

    # -- Term ----------------------------------------------------------------

    def update(self, state: State) -> int:
        """The stiffness and the targets at this time."""
        c = max(self._curve(self._penalty_lc, state.time), 0.0)
        if self.decades > 0.0:
            c = 10.0 ** (-self.decades * (1.0 - c)) if c > _END else 0.0
        self.penalty_factor = c
        self.target_factor = np.array([self._curve(lc, state.time) for lc in self._target_lc])
        self._u = state.u
        return OK

    def residual(self, state: State, history: Any, out: wp.array) -> None:
        wp.launch(
            _add_forces,
            dim=self.count,
            inputs=[
                state.u,
                self.entries,
                self.target,
                self.penalty,
                vec3d(*self._acts),
                vec3d(*self.target_factor),
                self.penalty_factor,
            ],
            outputs=[out],
            device=self.device,
        )

    def linearize(self, state: State, history: Any, exact: bool = False) -> BlockTangent:
        wp.launch(
            _stiffness_blocks,
            dim=self.count,
            inputs=[self.entries, self.penalty, vec3d(*self._acts), self.penalty_factor],
            outputs=[self.rows, self.cols, self.vals],
            device=self.device,
        )
        return BlockTangent(self.n, self.rows, self.cols, self.vals)

    def parameters(self) -> dict:
        return {"penalty": self.penalty, "target": self.target}

    # -- results ---------------------------------------------------------------

    def results(self) -> dict:
        """Outputs at the last update, kept per state under the name of the
        constraint (module docstring, "Results")."""
        eps = float(self.penalty.numpy()[0]) * self.penalty_factor
        out = {"penalty": eps, "distance": 0.0, "force": 0.0, "energy": 0.0}
        if self._u is None:
            return out
        away = self._acts * (self.target.numpy() * self.target_factor - self._u.numpy()[self.entries.numpy()])
        distance = np.linalg.norm(away, axis=1)
        out.update(
            distance=float(distance.max()),
            force=float(eps * distance.sum()),
            energy=float(0.5 * eps * (distance**2).sum()),
        )
        return out
