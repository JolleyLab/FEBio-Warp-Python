# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The slide-line constraint as a term: the nodes of one line are drawn onto another.

FEBio counterpart
    FESlideLineConstraint (type "slide-line", in the Constraints section),
    added in FEBio 4.10. Each node x of the primary edge is projected to its
    closest point q on the secondary edge (FESlideLine::ClosestProjection:
    every two-node segment is tried, with the projection clamped to the
    segment). With the gap g = |q - x| and the unit vector nu = (q - x) / g,
    the node receives the force

        f = w (Lm + eps g) nu,        w = sum of L0 / 2 over its segments,

    L0 being the reference length of each primary segment that holds the
    node, eps the penalty and Lm the Lagrange multiplier estimate (zero with
    PENALTY). The two nodes of the secondary segment receive -H1 f and -H2 f
    with the shape functions H1 = 1 - l, H2 = l at the projection
    (ContactNodalForce, LoadVector). Sliding along the line is free.
    https://github.com/febiosoftware/FEBio/blob/develop/FEBioMech/FESlideLineConstraint.cpp

Same as FEBio
    The projection, the gap, the force on the primary node and on the
    secondary segment, the weights, the parameter names, and a penalty on a
    load curve. The force enters the residual as FEBio adds it (residual =
    external - internal; the force is added).

The tangent, and where it differs
    The force is the gradient of the energy w (Lm g + eps g^2 / 2) with g
    the distance from the node to the segment, so it has an exact, symmetric
    tangent. For the node (I = 0) and the two segment nodes (I = 1, 2), with
    n = -nu, t the unit vector along the segment of length L, tn = Lm + eps g,
    c = (1, -H1, -H2) and d = (0, -1, 1):

      projection inside the segment
        K_IJ = w [ c_I c_J (eps n n^T + (tn / g) s s^T)
                   - (tn / L) (d_I c_J n t^T + c_I d_J t n^T)
                   - (tn g / L^2) d_I d_J n n^T ],      s s^T = I - n n^T - t t^T
      projection at an end of the segment
        K_IJ = w c_I c_J (eps n n^T + (tn / g) (I - n n^T))

    Through FEBio 4.13.0, ContactNodalStiffness is
    K_IJ = w eps c_I c_J (I - t t^T) for a two-node segment (its curvature
    term vanishes). That equals the exact tangent when the projection is
    inside a segment, Lm is zero and the secondary line does not move. It
    differs at an end of the secondary line (it keeps the projector across
    the segment where the true stiffness is isotropic), when the secondary
    line moves (the d terms), and with a multiplier. FEBio's commit e71ed38
    (develop, December 1, 2026) replaced it with the linearization of the
    force, and FEBio at that commit takes the iterations of the exact
    tangent here on the three stored cases (47 where 4.13.0 takes 105 or
    111; docs/design/shape_enforcement.md). `SlideLine.tangent` selects
    "exact" (the default, FEBio's since that commit, and what the adjoint
    always gets) or "febio-4.13" (the stiffness of 4.13.0, for the
    iteration counts of the stored references).

Different, and why
    The blocks couple a primary node with whichever segment it projects to,
    so their pattern follows the solution. As for the contact potential,
    they form a matrix of their own (`contact_matrix`) which the system adds
    to the structural matrix; the structural pattern stays fixed.

Augmented Lagrangian (`laugon` AUGLAG or 1; `SlideLineAugmented`, handoff AM, part AM3)
    FESlideLineConstraint::Augment, read at e4df3f8 and the same at e71ed38
    and develop 101d2b0 (docs/design/shape_enforcement.md, section 3). The
    multiplier Lm of each primary node, zero at the start, is in the force
    and the exact tangent above. After a converged iteration, with g the
    gaps of that iterate and eps the penalty at this time:

      norms        normL0 = |Lm|, normL1 = |Lm + eps g| (with square roots);
                   lnorm = |normL1 - normL0| / normL1 (the absolute
                   difference for normL1 = 0). normg1 the root mean square
                   of g over the nodes with g > 0; gnorm = |normg1 -
                   normg0|, the change since the last pass (normg0 is 0 at
                   the first pass of a time step)
      convergence  not converged if tolerance > 0 and lnorm > tolerance, or
                   if gaptol > 0 and gnorm > gaptol, or while naug < minaug;
                   converged once naug >= maxaug
      update       Lm <- Lm + eps g, only on a pass that has not converged
      release      a node without a projection loses its multiplier (FEBio
                   asserts that a projection exists; here it does whenever
                   the secondary line has a segment of non-zero length)
      history      the multipliers of the last converged time step are kept,
                   restored when a time step is tried again, and in the
                   restart record (FEBio restores none: its
                   FESlideLine::Serialize leaves the point data out;
                   docs/design/deviations.md, row 8aa)

    FEBio's constructor leaves `tolerance` unset (m_atol is not
    initialized), so an augmented slide-line without it is refused.

Not implemented
    seg_up other than 0; three-node segments.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp
import warp.sparse

from ..assembly.system import State, Term
from ..coverage import IMPLEMENTED, NOT_SUPPORTED
from ..materials.status import OK

vec3d = wp.vec3d
mat33d = wp.mat33d

TYPE = "slide-line"
TANGENTS = ("exact", "febio-4.13")
_SETTINGS = ("laugon", "tolerance", "penalty", "gaptol", "minaug", "maxaug", "seg_up", "primary", "secondary")
# Below this distance the direction of the gap is not defined. FEBio's
# vec3d::unit leaves a zero vector as it is, so the force is zero there too.
_TINY = wp.constant(wp.float64(1.0e-300))
#: `laugon` as FEBio reads it for this constraint (an enum, PENALTY and AUGLAG: the word or its number).
_LAUGON = {"PENALTY": False, "0": False, "AUGLAG": True, "1": True}


def inspect_constraint(record, model):
    """Coverage of one constraint record: (status, note), or None if it is not a slide-line."""
    if record.type != TYPE:
        return None
    unknown = [c.tag for c in record.children if c.tag not in _SETTINGS]
    if unknown:
        return NOT_SUPPORTED, f"setting(s) not read: {', '.join(unknown)}"
    for side in ("primary", "secondary"):
        try:
            if len(model.mesh.edge(str(record.get(side)))) == 0:
                return NOT_SUPPORTED, f"{side} edge {record.get(side)!r} has no segments"
        except (KeyError, ValueError) as err:
            return NOT_SUPPORTED, f"{side} edge: {err}"
    laugon = str(record.get("laugon", "PENALTY")).strip().upper()
    if laugon not in _LAUGON:
        return NOT_SUPPORTED, f"laugon {laugon!r} (PENALTY or AUGLAG)"
    if _LAUGON[laugon] and record.child("tolerance") is None:
        # FESlideLineConstraint's constructor does not initialize m_atol.
        return NOT_SUPPORTED, "augmented Lagrangian without `tolerance` (FEBio has no default for it)"
    if int(float(record.get("seg_up", 0))) != 0:
        return NOT_SUPPORTED, "seg_up other than 0"
    if record.child("penalty") is None:
        return NOT_SUPPORTED, "no penalty"
    if _LAUGON[laugon]:
        return IMPLEMENTED, (
            "augmented Lagrangian: a multiplier per primary node, augmented after each converged iteration "
            "(FESlideLineConstraint::Augment); tangent in a matrix of its own"
        )
    return IMPLEMENTED, "penalty; tangent in a matrix of its own"


def augmented(record) -> bool:
    """Whether the constraint is enforced by augmented Lagrangian (`laugon` AUGLAG or 1)."""
    return _LAUGON.get(str(record.get("laugon", "PENALTY")).strip().upper(), False)


@wp.func
def _project(x: vec3d, a: vec3d, b: vec3d):
    """Closest point of the segment a-b to x: (l in [0, 1], 1 if inside the
    segment and 0 at an end). FESlideLine::ClosestProjection."""
    e = b - a
    l = wp.dot(x - a, e) / wp.dot(e, e)
    inside = int(1)
    if l <= wp.float64(0.0):
        l = wp.float64(0.0)
        inside = int(0)
    elif l >= wp.float64(1.0):
        l = wp.float64(1.0)
        inside = int(0)
    return l, inside


@wp.kernel
def _positions(X: wp.array(dtype=vec3d), u: wp.array(dtype=vec3d), x: wp.array(dtype=vec3d)):
    i = wp.tid()
    x[i] = X[i] + u[i]


@wp.kernel
def _closest_segment(
    x: wp.array(dtype=vec3d),
    primary: wp.array(dtype=wp.int32),
    segments: wp.array(dtype=wp.vec2i),
    segment: wp.array(dtype=wp.int32),
):
    """The secondary segment closest to each primary node. Selection only:
    this kernel is never differentiated, as for the pairs of a contact."""
    i = wp.tid()
    xi = x[primary[i]]
    best = int(-1)
    best_d2 = wp.float64(0.0)
    for k in range(segments.shape[0]):
        a = x[segments[k][0]]
        b = x[segments[k][1]]
        if wp.length_sq(b - a) > wp.float64(0.0):
            l, _inside = _project(xi, a, b)
            d2 = wp.length_sq(xi - (a + l * (b - a)))
            if best < 0 or d2 < best_d2:
                best = k
                best_d2 = d2
    segment[i] = best


@wp.kernel
def _add_forces(
    X: wp.array(dtype=vec3d),
    u: wp.array(dtype=vec3d),
    primary: wp.array(dtype=wp.int32),
    segments: wp.array(dtype=wp.vec2i),
    segment: wp.array(dtype=wp.int32),
    weight: wp.array(dtype=wp.float64),
    penalty: wp.array(dtype=wp.float64),
    factor: wp.array(dtype=wp.float64),
    multiplier: wp.array(dtype=wp.float64),
    residual: wp.array(dtype=vec3d),
    gap: wp.array(dtype=wp.float64),
):
    """residual += f at the node and -H f at the segment nodes. The
    projection is taken again here from the positions, with the segment held,
    so a tape through this kernel sees how the force follows the solution."""
    i = wp.tid()
    k = segment[i]
    if k < 0:
        return
    p = primary[i]
    ia = segments[k][0]
    ib = segments[k][1]
    x = X[p] + u[p]
    a = X[ia] + u[ia]
    b = X[ib] + u[ib]
    l, _inside = _project(x, a, b)
    r = a + l * (b - a) - x
    g = wp.length(r)
    gap[i] = g
    if g > _TINY:
        tn = multiplier[i] + penalty[0] * factor[0] * g
        f = (weight[i] * tn / g) * r
        wp.atomic_add(residual, p, f)
        wp.atomic_add(residual, ia, -(wp.float64(1.0) - l) * f)
        wp.atomic_add(residual, ib, -l * f)


@wp.kernel
def _stiffness_blocks(
    x: wp.array(dtype=vec3d),
    primary: wp.array(dtype=wp.int32),
    segments: wp.array(dtype=wp.vec2i),
    segment: wp.array(dtype=wp.int32),
    weight: wp.array(dtype=wp.float64),
    penalty: wp.array(dtype=wp.float64),
    factor: wp.array(dtype=wp.float64),
    multiplier: wp.array(dtype=wp.float64),
    exact: int,
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    vals: wp.array(dtype=mat33d),
):
    """Nine blocks per primary node: the node and the two segment nodes.
    See the module docstring for the two forms."""
    i = wp.tid()
    k = segment[i]
    p = primary[i]
    ia = p
    ib = p
    if k >= 0:
        ia = segments[k][0]
        ib = segments[k][1]
    node = wp.vec3i(p, ia, ib)
    zero = mat33d(wp.float64(0.0))
    for I in range(3):
        for J in range(3):
            rows[9 * i + 3 * I + J] = node[I]
            cols[9 * i + 3 * I + J] = node[J]
            vals[9 * i + 3 * I + J] = zero
    if k < 0:
        return
    a = x[ia]
    b = x[ib]
    e = b - a
    length = wp.length(e)
    t = e / length
    l, inside = _project(x[p], a, b)
    r = x[p] - (a + l * e)  # from the line to the node
    g = wp.length(r)
    eps = penalty[0] * factor[0]
    w = weight[i]
    one = wp.float64(1.0)
    c = vec3d(one, -(one - l), -l)
    d = vec3d(wp.float64(0.0), -one, one)
    identity = wp.identity(n=3, dtype=wp.float64)
    tt = wp.outer(t, t)
    if exact == 0:
        # FEBio through 4.13.0: eps (I - t t^T), whatever the projection.
        A = eps * (identity - tt)
        for I in range(3):
            for J in range(3):
                vals[9 * i + 3 * I + J] = (w * c[I] * c[J]) * A
        return
    n = vec3d(wp.float64(0.0))
    ratio = eps  # tn / g; without a multiplier it is the penalty, at any gap
    tn = eps * g
    if g > _TINY:
        n = r / g
        tn = multiplier[i] + eps * g
        ratio = tn / g
    nn = wp.outer(n, n)
    if inside == 1:
        A = eps * nn + ratio * (identity - nn - tt)
        nt = wp.outer(n, t)
        tn_over_l = tn / length
        tng_over_l2 = tn * g / (length * length)
        for I in range(3):
            for J in range(3):
                block = (
                    (c[I] * c[J]) * A
                    - tn_over_l * ((d[I] * c[J]) * nt + (c[I] * d[J]) * wp.transpose(nt))
                    - (tng_over_l2 * d[I] * d[J]) * nn
                )
                vals[9 * i + 3 * I + J] = w * block
    else:
        A = eps * nn + ratio * (identity - nn)
        for I in range(3):
            for J in range(3):
                vals[9 * i + 3 * I + J] = (w * c[I] * c[J]) * A


@wp.kernel
def _mask_blocks(
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    free: wp.array(dtype=vec3d),
    vals: wp.array(dtype=mat33d),
):
    k = wp.tid()
    vals[k] = wp.diag(free[rows[k]]) * vals[k] * wp.diag(free[cols[k]])


class SlideLine(Term):
    """One "slide-line" constraint of a model, as a Term.

    Args:
        record: The <constraint type="slide-line"> Record.
        model: The Model, for the two edges and the load curve.
        fields: The field table; the lines move with the `displacement` entries of their nodes.
        device: The Warp device.
    """

    internal = False
    block_count = 0  # its blocks are in `contact_matrix`, not in the block buffer
    element_type = "constraint"

    def __init__(self, record, model, fields, device):
        self.name = record.name or TYPE
        self.model = model
        self.device = device
        self.n = fields.count
        #: The tangent Newton uses: "exact" or "febio-4.13" (see the module docstring).
        self.tangent = "exact"
        entry = fields.entries_of("displacement")
        mesh = model.mesh
        primary_segments = mesh.edge(str(record.get("primary")))
        secondary_segments = mesh.edge(str(record.get("secondary")))
        # Primary nodes in the order of first appearance, as FEEdge lists them.
        _, first = np.unique(primary_segments.ravel(), return_index=True)
        nodes = primary_segments.ravel()[np.sort(first)]
        # LoadVector: each segment gives half its reference length to each of its nodes.
        length = np.linalg.norm(mesh.nodes[primary_segments[:, 1]] - mesh.nodes[primary_segments[:, 0]], axis=1)
        weight = np.zeros(len(mesh.nodes))
        np.add.at(weight, primary_segments[:, 0], 0.5 * length)
        np.add.at(weight, primary_segments[:, 1], 0.5 * length)
        X = np.zeros((self.n, 3))
        X[entry] = mesh.nodes
        self.count = len(nodes)
        self.nodes = nodes  # node indices of the primary line, for results
        self.X = wp.array(X, dtype=vec3d, device=device)
        self.x = wp.zeros(self.n, dtype=vec3d, device=device)
        self.primary = wp.array(entry[nodes].astype(np.int32), dtype=wp.int32, device=device)
        self.segments = wp.array(entry[secondary_segments].astype(np.int32), dtype=wp.vec2i, device=device)
        self.segment = wp.full(self.count, -1, dtype=wp.int32, device=device)
        self.weight = wp.array(weight[nodes], dtype=wp.float64, device=device)
        self.gap = wp.zeros(self.count, dtype=wp.float64, device=device)
        # The penalty is a value times its load curve, as FEBio evaluates a
        # parameter on a load controller. The value is the differentiable
        # parameter; the curve value is refreshed at every update.
        penalty = record.child("penalty")
        lc = penalty.attrs.get("lc")
        self.load_controller = int(lc) if lc else None
        self.penalty = wp.array([float(penalty.value)], dtype=wp.float64, device=device, requires_grad=True)
        self.factor = wp.array([1.0], dtype=wp.float64, device=device)
        self.multiplier = wp.zeros(self.count, dtype=wp.float64, device=device)
        self._exact = False
        self._rows = wp.zeros(9 * self.count, dtype=wp.int32, device=device)
        self._cols = wp.zeros(9 * self.count, dtype=wp.int32, device=device)
        self._vals = wp.zeros(9 * self.count, dtype=mat33d, device=device)

    # -- Term ----------------------------------------------------------------

    def update(self, state: State) -> int:
        """Current positions, the penalty at this time, and the projection
        (FESlideLineConstraint::Update with seg_up = 0)."""
        if self.load_controller is not None:
            self.factor.assign([float(self.model.load_controller(self.load_controller).value(state.time))])
        wp.launch(_positions, dim=self.n, inputs=[self.X, state.u], outputs=[self.x], device=self.device)
        wp.launch(
            _closest_segment,
            dim=self.count,
            inputs=[self.x, self.primary, self.segments],
            outputs=[self.segment],
            device=self.device,
        )
        return OK

    def residual(self, state: State, history: Any, out: wp.array) -> None:
        wp.launch(
            _add_forces,
            dim=self.count,
            inputs=[
                self.X,
                state.u,
                self.primary,
                self.segments,
                self.segment,
                self.weight,
                self.penalty,
                self.factor,
                self.multiplier,
            ],
            outputs=[out, self.gap],
            device=self.device,
        )

    def linearize(self, state: State, history: Any, exact: bool = False):
        # The blocks are built in `contact_matrix`, which the system calls
        # next; this records which tangent was asked for.
        self._exact = exact or self.tangent == "exact"
        return None

    def parameters(self) -> dict:
        return {"penalty": self.penalty}

    # -- beyond Term ---------------------------------------------------------

    def blocks(self, exact: bool):
        """(rows, cols, vals) of the 9 blocks per primary node at the last
        `update`, unmasked. K = -dR/du of this term."""
        wp.launch(
            _stiffness_blocks,
            dim=self.count,
            inputs=[
                self.x,
                self.primary,
                self.segments,
                self.segment,
                self.weight,
                self.penalty,
                self.factor,
                self.multiplier,
                1 if exact else 0,
            ],
            outputs=[self._rows, self._cols, self._vals],
            device=self.device,
        )
        return self._rows, self._cols, self._vals

    def contact_matrix(self, free: wp.array):
        """The constraint stiffness as a block matrix with the constrained
        rows and columns zeroed. Call after `update` and `linearize`."""
        rows, cols, vals = self.blocks(self._exact)
        wp.launch(_mask_blocks, dim=len(vals), inputs=[rows, cols, free], outputs=[vals], device=self.device)
        return warp.sparse.bsr_from_triplets(self.n, self.n, rows, cols, vals, prune_numerical_zeros=False)

    def results(self) -> dict:
        """Gap of every primary node (the distance to the secondary line) and
        the force magnitude per unit weight, Lm + eps g, at the last residual."""
        gap = self.gap.numpy()
        eps = float(self.penalty.numpy()[0] * self.factor.numpy()[0])
        return {"nodes": self.nodes, "gap": gap, "force": self.multiplier.numpy() + eps * gap}


@wp.kernel
def _release(segment: wp.array(dtype=wp.int32), multiplier: wp.array(dtype=wp.float64)):
    """ProjectPoints: a node that has left contact (no projection) loses its multiplier."""
    i = wp.tid()
    if segment[i] < 0:
        multiplier[i] = wp.float64(0.0)


class SlideLineAugmented(SlideLine):
    """One "slide-line" constraint with `laugon` AUGLAG (or 1).

    The force and the tangent are those of `SlideLine`, which carry the
    multiplier. `augment` is FESlideLineConstraint::Augment; see the module
    docstring ("Augmented Lagrangian").

    Args:
        record: The <constraint type="slide-line"> Record.
        model: The Model.
        fields: The field table.
        device: The Warp device.
    """

    #: Gradients with multipliers are not built (handoff AM, part AM6).
    adjoint_ready = False
    adjoint_refusal = (
        "augmented Lagrangian enforcement: gradients with multipliers are not designed yet "
        "(docs/design/shape_enforcement.md, section 8)"
    )

    def __init__(self, record, model, fields, device):
        super().__init__(record, model, fields, device)
        self.tolerance = float(record.get("tolerance"))
        self.gaptol = float(record.get("gaptol", 0.0))
        self.minaug = int(float(record.get("minaug", 0)))
        self.maxaug = int(float(record.get("maxaug", 10)))
        self._kept_multiplier = wp.clone(self.multiplier)
        self._normg0 = 0.0
        #: What each augmentation found: (naug, lnorm, gnorm, converged),
        #: FEBio's `normal force` and `gap function`.
        self.augment_log = []

    def update(self, state: State) -> int:
        status = super().update(state)
        wp.launch(_release, dim=self.count, inputs=[self.segment], outputs=[self.multiplier], device=self.device)
        return status

    def augment(self, state: State, naug: int) -> bool:
        """FESlideLineConstraint::Augment at the converged iterate `state`,
        with the gaps of the last residual."""
        eps = float(self.penalty.numpy()[0]) * float(self.factor.numpy()[0])
        Lm = self.multiplier.numpy()
        g = self.gap.numpy() * (self.segment.numpy() >= 0)
        Ln = Lm + eps * g
        normL0 = float(np.sqrt(np.sum(Lm * Lm)))
        normL1 = float(np.sqrt(np.sum(Ln * Ln)))
        positive = g > 0
        normg1 = float(np.sqrt(np.sum(g[positive] ** 2) / max(int(positive.sum()), 1)))
        if naug == 0:
            self._normg0 = 0.0
        lnorm = abs(normL1 - normL0) / normL1 if normL1 != 0.0 else abs(normL1 - normL0)
        gnorm = abs(normg1 - self._normg0)
        converged = True
        if self.tolerance > 0.0 and lnorm > self.tolerance:
            converged = False
        if self.gaptol > 0.0 and gnorm > self.gaptol:
            converged = False
        if self.minaug > naug:
            converged = False
        if self.maxaug <= naug:
            converged = True
        if not converged:
            self.multiplier.assign(Ln)
        self._normg0 = normg1
        self.augment_log.append((naug, lnorm, gnorm, converged))
        return converged

    def report(self, entry, constraint: int = 1) -> str:
        """FEBio's log lines of one entry of `augment_log`."""
        _naug, lnorm, gnorm, _converged = entry
        tol = f"{self.tolerance:15e}" if self.tolerance > 0 else "       ***"
        gtol = f"{self.gaptol:15e}" if self.gaptol > 0 else "       ***"
        return (
            f" slide line # {constraint}\n"
            "                        CURRENT        REQUIRED\n"
            f"    normal force : {lnorm:15e}{tol}\n"
            f"    gap function : {gnorm:15e}{gtol}\n"
        )

    def begin_time_step(self) -> None:
        wp.copy(self.multiplier, self._kept_multiplier)

    def commit(self, trial_history: Any) -> None:
        wp.copy(self._kept_multiplier, self.multiplier)

    def rollback(self) -> None:
        wp.copy(self.multiplier, self._kept_multiplier)

    def restart_data(self) -> dict | None:
        """The multipliers of the last converged state, one per primary node."""
        return {"multiplier": self._kept_multiplier.numpy().copy()}

    def set_restart_data(self, data: dict | None, state: State) -> None:
        if data is None or "multiplier" not in data:
            self._kept_multiplier.zero_()
        else:
            self._kept_multiplier.assign(data["multiplier"])
        wp.copy(self.multiplier, self._kept_multiplier)
