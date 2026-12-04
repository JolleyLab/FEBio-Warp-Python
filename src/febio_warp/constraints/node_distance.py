# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The node distance constraint as a term: two nodes held at a distance.

TEMPLATE (Handoff K, December 2026). Structure for discussion, not final.
Design note: docs/design/constraints.md, section 8.

FEBio counterpart
    FEDistanceConstraint (type "node distance", in the Constraints section):
    a force along the line between two nodes a and b that draws their
    distance l to a target l0, by a penalty or by augmented Lagrangian.
    https://github.com/febiosoftware/FEBio/blob/develop/FEBioMech/FEDistanceConstraint.cpp
    Read at commit e4df3f8.

        l0 = l_act + target   with `relative` 1 (the default), l_act being the
                              distance when the constraint is activated
           = target           with `relative` 0;  never below zero
        Lm = lambda + eps (l - l0)        lambda the multiplier, eps `penalty`
        Fc = Lm (x_a - x_b) / l
        residual:  -Fc on node a, +Fc on node b              (LoadVector)
        stiffness: k = (eps l0 / l^3) r (x) r + (Lm / l) I,  r = x_a - x_b,
                   in the blocks (a, a), (b, b) and, negated, (a, b), (b, a)
                                                             (StiffnessMatrix)

    With `laugon` 1, after the Newton iteration has converged (Augment):

        err = |(Lm - lambda) / Lm|;   converged if err < augtol,
        not before `minaug` augmentations and always after `maxaug`;
        if not converged, lambda = Lm and the iteration goes on.

Same as FEBio
    All of the above: the parameter names and defaults, the distance taken
    at activation (in a step that declares the constraint: at the state the
    step starts from), the penalty and the target on a load curve, and the
    stiffness Newton gets.

The tangent, and where it differs
    The derivative of Fc with respect to x_a is

        ((eps l0 - lambda) / l^3) r (x) r + (Lm / l) I,

    which is FEBio's stiffness when lambda is zero: always in the penalty
    form, and with augmentation until the first augmentation. After that
    FEBio's leaves the multiplier out of the first part. Newton gets
    FEBio's; `linearize(exact=True)` gives the derivative.

Built for the device
    One term per constraint record: two entries, four blocks at fixed
    positions in the block buffer, one launch each for the update, the
    force and the blocks. An input with many such constraints has as many
    small terms; a batch per step would be the next form if one is needed.

Differentiation
    In the penalty form the force is a function of the displacement and of
    `penalty` and `target`, which are device arrays: `update` and `residual`
    are written for a tape, and the adjoint covers the term. With `laugon`
    1 the multiplier is history that the iteration leaves, and with a
    constraint that a later step declares the distance l_act is that of an
    earlier state; neither is kept per State, so `adjoint_ready` is False
    and the adjoint refuses.

Not implemented
    Nothing of FEDistanceConstraint is left out.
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

TYPE = "node distance"
_SETTINGS = ("laugon", "augtol", "penalty", "node", "minaug", "maxaug", "target", "relative")


def _flag(value) -> bool:
    """A FEBio boolean or enumeration as the input may write it."""
    return str(value).strip().upper() not in ("0", "FALSE", "PENALTY")


def inspect_constraint(record, model):
    """Coverage of one constraint record: (status, note), or None if it is not a node distance."""
    if record.type != TYPE:
        return None
    unknown = [c.tag for c in record.children if c.tag not in _SETTINGS]
    if unknown:
        return NOT_SUPPORTED, f"setting(s) not read: {', '.join(unknown)}"
    nodes = record.get("node")
    if nodes is None or np.size(nodes) != 2:
        return NOT_SUPPORTED, "needs two node IDs in `node`"
    try:
        a, b = model.mesh.node_index(np.asarray(nodes, dtype=np.int64))
    except KeyError as err:
        return NOT_SUPPORTED, f"node: {err}"
    if a == b:
        return NOT_SUPPORTED, "the two nodes are the same"
    augmented = _flag(record.get("laugon", 0))
    return IMPLEMENTED, (
        "augmented Lagrangian; no gradients (the multiplier is history)" if augmented else "penalty"
    ) + ("" if _flag(record.get("relative", 1)) else "; the target is the distance itself (relative 0)")


@wp.kernel
def _update(
    X: wp.array(dtype=vec3d),  # (2,) reference positions of the two nodes
    u: wp.array(dtype=vec3d),
    nodes: wp.array(dtype=wp.int32),  # (2,) entries of the two nodes
    penalty: wp.array(dtype=wp.float64),  # (1,)
    factor: wp.float64,  # load curve value of the penalty
    target: wp.array(dtype=wp.float64),  # (1,)
    target_factor: wp.float64,  # load curve value of the target
    relative: int,
    activation_length: wp.array(dtype=wp.float64),  # (1,) the distance at activation
    multiplier: wp.array(dtype=wp.float64),  # (1,) lambda
    force: wp.array(dtype=vec3d),  # (1,) Fc
    data: wp.array(dtype=wp.float64),  # (5,) l, l0, Lm, eps, lambda
    r_out: wp.array(dtype=vec3d),  # (1,) x_a - x_b
):
    """FEDistanceConstraint::LoadVector up to the assembly: the distance,
    the target, Lm = lambda + eps (l - l0) and Fc = Lm r / l."""
    r = (X[0] + u[nodes[0]]) - (X[1] + u[nodes[1]])
    l = wp.length(r)
    l0 = target[0] * target_factor
    if relative == 1:
        l0 = activation_length[0] + target[0] * target_factor
    if l0 < wp.float64(0.0):
        l0 = wp.float64(0.0)
    eps = penalty[0] * factor
    Lm = multiplier[0] + eps * (l - l0)
    # At l = 0 the direction is not defined (FEBio divides by l there). With
    # l0 = 0 and no multiplier the force eps r is zero and smooth at that
    # point; that limit is taken, and the multiplier's part is left out.
    f = eps * r
    if l > wp.float64(0.0):
        f = (Lm / l) * r
    force[0] = f
    data[0] = l
    data[1] = l0
    data[2] = Lm
    data[3] = eps
    data[4] = multiplier[0]
    r_out[0] = r


@wp.kernel
def _add_force(nodes: wp.array(dtype=wp.int32), force: wp.array(dtype=vec3d), residual: wp.array(dtype=vec3d)):
    """residual: -Fc on node a, +Fc on node b."""
    wp.atomic_sub(residual, nodes[0], force[0])
    wp.atomic_add(residual, nodes[1], force[0])


@wp.kernel
def _blocks(
    nodes: wp.array(dtype=wp.int32),
    data: wp.array(dtype=wp.float64),
    r_in: wp.array(dtype=vec3d),
    exact: int,
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    vals: wp.array(dtype=mat33d),
):
    """FEDistanceConstraint::StiffnessMatrix: k in (a, a) and (b, b), -k in
    (a, b) and (b, a). With `exact`, the derivative of the force (see the
    module docstring). Not taped."""
    l = data[0]
    l0 = data[1]
    Lm = data[2]
    eps = data[3]
    lam = data[4]
    r = r_in[0]
    k = eps * wp.identity(n=3, dtype=wp.float64)  # the limit at l = 0 (`_update`)
    if l > wp.float64(0.0):
        first = eps * l0
        if exact == 1:
            first = first - lam
        k = (first / (l * l * l)) * wp.outer(r, r) + (Lm / l) * wp.identity(n=3, dtype=wp.float64)
    a = nodes[0]
    b = nodes[1]
    rows[0] = a
    cols[0] = a
    vals[0] = k
    rows[1] = a
    cols[1] = b
    vals[1] = -k
    rows[2] = b
    cols[2] = a
    vals[2] = -k
    rows[3] = b
    cols[3] = b
    vals[3] = k


class NodeDistance(Term):
    """One "node distance" constraint of a model, as a Term.

    Args:
        record: The <constraint type="node distance"> Record.
        model: The Model, for the nodes and the load curve of the penalty.
        fields: The field table; the constraint acts on the `displacement`
            entries of its two nodes.
        device: The Warp device.
    """

    internal = False
    element_type = "constraint"
    block_count = 4

    def __init__(self, record, model, fields, device):
        self.name = record.name or TYPE
        self.model = model
        self.device = device
        self.n = fields.count
        node_index = model.mesh.node_index(np.asarray(record.get("node"), dtype=np.int64))
        entry = fields.entries_of("displacement")[node_index]
        self.node_index = node_index
        dev = dict(device=device)
        self.nodes = wp.array(entry.astype(np.int32), dtype=wp.int32, **dev)
        self.X = wp.array(model.mesh.nodes[node_index], dtype=vec3d, **dev)
        penalty = record.child("penalty")
        lc = penalty.attrs.get("lc") if penalty is not None else None
        self.load_controller = int(lc) if lc else None
        self.factor = 1.0
        # FEBio's defaults (the constructor of FEDistanceConstraint).
        value = 0.0 if penalty is None else float(penalty.value)
        self.penalty = wp.array([value], dtype=wp.float64, requires_grad=True, **dev)
        self.target = wp.array([float(record.get("target", 0.0))], dtype=wp.float64, requires_grad=True, **dev)
        # FEBio reads `target` in every LoadVector, so a load curve on it is
        # followed: the draw of a suture to a distance, for example.
        target = record.child("target")
        lc = target.attrs.get("lc") if target is not None else None
        self.target_controller = int(lc) if lc else None
        self.target_factor = 1.0
        self.relative = _flag(record.get("relative", 1))
        self.augmented = _flag(record.get("laugon", 0))
        self.augtol = float(record.get("augtol", 0.01))
        self.minaug = int(record.get("minaug", 0))
        self.maxaug = int(record.get("maxaug", 10))
        # The distance at activation: that of the reference positions for a
        # constraint of the whole model; `activate` takes it from the state
        # a step starts from for a constraint the step declares.
        X = model.mesh.nodes[node_index]
        self._reference_length = float(np.linalg.norm(X[0] - X[1]))
        self.activation_length = wp.array([self._reference_length], dtype=wp.float64, **dev)
        # The multiplier: the value in use, and that of the last converged
        # time step, which a time step attempt starts from.
        self.multiplier = wp.zeros(1, dtype=wp.float64, **dev)
        self._converged_multiplier = 0.0
        grad_on = dict(requires_grad=True, **dev)
        self.force = wp.zeros(1, dtype=vec3d, **grad_on)
        self.data = wp.zeros(5, dtype=wp.float64, **grad_on)
        self.r = wp.zeros(1, dtype=vec3d, **grad_on)

    @property
    def adjoint_ready(self) -> bool:
        """False where the term has history a State does not carry: the
        multiplier of the augmented form, and the activation distance of a
        constraint that a later step declares."""
        return not self.augmented and (self.steps is None or 0 in self.steps or not self.relative)

    # -- Term ----------------------------------------------------------------

    def activate(self, state: State) -> None:
        """FEDistanceConstraint::Activate: the distance of the two nodes now
        is the one `relative` counts the target from."""
        entries = self.nodes.numpy()
        x = self.X.numpy() + state.u.numpy()[entries]
        self.activation_length.assign([float(np.linalg.norm(x[0] - x[1]))])

    def begin_time_step(self) -> None:
        # A time step attempt starts from the multiplier of the last
        # converged time step (FEBio restores its state after a failed one).
        self.multiplier.assign([self._converged_multiplier])

    def update(self, state: State) -> int:
        if self.load_controller is not None:
            self.factor = float(self.model.load_controller(self.load_controller).value(state.time))
        if self.target_controller is not None:
            self.target_factor = float(self.model.load_controller(self.target_controller).value(state.time))
        wp.launch(
            _update,
            dim=1,
            inputs=[
                self.X,
                state.u,
                self.nodes,
                self.penalty,
                self.factor,
                self.target,
                self.target_factor,
                int(self.relative),
                self.activation_length,
                self.multiplier,
            ],
            outputs=[self.force, self.data, self.r],
            device=self.device,
        )
        return OK

    def residual(self, state: State, history: Any, out: wp.array) -> None:
        wp.launch(_add_force, dim=1, inputs=[self.nodes, self.force], outputs=[out], device=self.device)

    def linearize(self, state: State, history: Any, exact: bool = False) -> BlockTangent:
        wp.launch(
            _blocks,
            dim=1,
            inputs=[self.nodes, self.data, self.r, int(exact)],
            outputs=[self.rows, self.cols, self.vals],
            device=self.device,
        )
        return BlockTangent(self.n, self.rows, self.cols, self.vals)

    def augment(self, state: State, naug: int) -> bool:
        """FEDistanceConstraint::Augment, at the converged iterate of the
        last `update`. Returns whether the multiplier has converged; if not,
        it is replaced by Lm and the caller iterates again."""
        if not self.augmented or self.augtol <= 0.0:
            return True
        Lm, lam = float(self.data.numpy()[2]), float(self.multiplier.numpy()[0])
        with np.errstate(divide="ignore", invalid="ignore"):
            err = abs(np.float64(Lm - lam) / np.float64(Lm))
        converged = bool(err < self.augtol)
        if self.minaug > naug:
            converged = False
        if self.maxaug <= naug:
            converged = True
        if not converged:
            self.multiplier.assign([Lm])
        return converged

    def commit(self, trial_history: Any) -> None:
        self._converged_multiplier = float(self.multiplier.numpy()[0]) if self.augmented else 0.0

    def rollback(self) -> None:
        self.multiplier.assign([self._converged_multiplier])

    def restart_data(self) -> dict | None:
        return {
            "multiplier": np.array([self._converged_multiplier]),
            "activation_length": self.activation_length.numpy().copy(),
        }

    def set_restart_data(self, data: dict | None, state: State) -> None:
        if data is None:
            # As built: no multiplier, and the distance of the reference positions.
            self._converged_multiplier = 0.0
            self.activation_length.assign([self._reference_length])
        else:
            self._converged_multiplier = float(np.asarray(data["multiplier"])[0])
            self.activation_length.assign(np.asarray(data["activation_length"], dtype=np.float64))
        self.multiplier.assign([self._converged_multiplier])

    def parameters(self) -> dict:
        return {"penalty": self.penalty, "target": self.target}

    # -- beyond Term ---------------------------------------------------------

    def results(self) -> dict:
        """The distance, its target, the multiplier estimate Lm and the
        force on node b at the last update (FEBio prints them at an
        augmentation)."""
        l, l0, Lm, _, lam = self.data.numpy()
        return {
            "nodes": self.node_index,
            "distance": float(l),
            "target": float(l0),
            "Lm": float(Lm),
            "multiplier": float(lam),
            "force": self.force.numpy()[0].copy(),
        }
