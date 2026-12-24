# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The linear constraint set as a term: linear equations between degrees of freedom.

Design note: docs/design/constraints.md, section 8.

FEBio counterpart
    FELinearConstraintSet (type "linear constraint", in the Constraints
    section), which holds a list of FEAugLagLinearConstraint: each a sum of
    coefficients times degrees of freedom,

        c_m(u) = sum_i a_mi u_(node_i, component_i),

    enforced by a penalty or by augmented Lagrangian, with one multiplier
    lambda_m per equation.
    https://github.com/febiosoftware/FEBio/blob/a2a2bdacd26ff76144e0c8b692fb7d492b20ddc4/FECore/FEAugLagLinearConstraint.cpp
    Read at commit e4df3f8.

        residual:  R_(node_i, component_i) -= (lambda_m + eps c_m) a_mi    (LoadVector)
        stiffness: K_ij = eps a_mi a_mj between the degrees of freedom of
                   one equation                                            (StiffnessMatrix)

    With `laugon` 1 (AUGLAG, the default), after the Newton iteration has
    converged (Augment), over the equations of the set:

        L0 = |lambda|,   L1 = |lambda + eps (c - rhs)|     (Euclidean norms)
        p  = |L1 - L0| / L1   (|L1 - L0| if L1 is zero)
        converged if p <= tol, always once `maxaug` augmentations were made
        (if maxaug is not negative), and not before `minaug`;
        if not converged, lambda_m += eps (c_m - rhs) and the iteration goes on.

    This is not the boundary condition of the same name
    (<bc type="linear constraint">, FELinearConstraint), which removes the
    parent degree of freedom from the equations
    (constraints/linear_constraints.py; docs/design/constraints.md).

Same as FEBio
    The parameter names and defaults (laugon AUGLAG, tol 0.1, penalty 1,
    rhs 0, minaug 0, maxaug 50), the residual, the stiffness and the
    augmentation. `rhs` enters the augmentation and not the residual, as in
    FEBio: LoadVector uses c_m where Augment uses c_m - rhs, so with a
    nonzero rhs the penalty form (laugon 0) enforces c = 0 and the
    augmented form converges to c = rhs. A load curve on `rhs` is followed:
    the value at the time of the step enters each augmentation. A curve on
    any other setting is refused. The displacement of a constraint
    is that of the end of the time step, also when alpha_f is below 1
    (`constraint` reads m_rt - m_r0).

Built for the device
    One term per set. The degrees of freedom of all its equations are one
    flat list (equation, entry, component, coefficient), so the residual is
    two launches over that list (the sums c_m, then the forces) and the
    stiffness one launch over the pairs of degrees of freedom of each
    equation, whose (row, column) blocks are fixed: the blocks are in the
    system's buffer. Two degrees of freedom of one equation at the same two
    nodes give two blocks with the same (row, column), which the matrix
    sums.

Differentiation
    The term is linear in the displacement: the stiffness is the derivative
    for every laugon, and `penalty` is a device array with a gradient. With
    `laugon` 1 the multipliers are history that the iteration leaves, not
    kept per State: `adjoint_ready` is then False and the adjoint refuses.

Not implemented, and refused
    LAGMULT (`laugon` 2: one more unknown per equation), and degrees of
    freedom other than the displacement and the shell displacement.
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

TYPE = "linear constraint"
_SETTINGS = ("laugon", "tol", "penalty", "rhs", "minaug", "maxaug", "linear_constraint")
#: FEBio's names of the degrees of freedom this term reads (`bc` of a node),
#: with the variable of the field table and the component.
DOFS = {
    "x": ("displacement", 0),
    "y": ("displacement", 1),
    "z": ("displacement", 2),
    "sx": ("shell displacement", 0),
    "sy": ("shell displacement", 1),
    "sz": ("shell displacement", 2),
}
PENALTY, AUGLAG, LAGMULT = 0, 1, 2


def enforcement(record) -> int:
    """`laugon` of a record as FEBio's number: PENALTY 0, AUGLAG 1 (the default), LAGMULT 2."""
    value = str(record.get("laugon", AUGLAG)).strip().upper()
    names = {"PENALTY": PENALTY, "AUGLAG": AUGLAG, "LAGMULT": LAGMULT}
    return names[value] if value in names else int(float(value))


def equations(record, model) -> list:
    """The equations of a set as lists of (node index, FEBio dof name, coefficient)."""
    out = []
    for lc in record.children:
        if lc.tag != "linear_constraint":
            continue
        rows = []
        for node in lc.children:
            if node.tag != "node":
                raise ValueError(f"a linear_constraint holds `node` records, not {node.tag!r}")
            index = int(model.mesh.node_index(np.array([int(node.attrs["id"])]))[0])
            rows.append((index, str(node.attrs["bc"]), float(node.value)))
        out.append(rows)
    return out


def _rhs_curve(record, model):
    """The load controller of `rhs`, or None. Raises KeyError if it is not in the model."""
    rhs = record.child("rhs")
    lc = rhs.attrs.get("lc") if rhs is not None else None
    return model.load_controller(int(lc)) if lc else None


def inspect_constraint(record, model):
    """Coverage of one constraint record: (status, note), or None if it is not a linear constraint set."""
    if record.type != TYPE:
        return None
    unknown = [c.tag for c in record.children if c.tag not in _SETTINGS]
    if unknown:
        return NOT_SUPPORTED, f"setting(s) not read: {', '.join(unknown)}"
    curved = [c.tag for c in record.children if c.attrs.get("lc") and c.tag != "rhs"]
    curved += ["node" for c in record.all("linear_constraint") for node in c.children if node.attrs.get("lc")]
    if curved:
        names = ", ".join(sorted(set(curved)))
        return NOT_SUPPORTED, f"a load curve on {names} is not followed (that of rhs is): give a constant"
    try:
        _rhs_curve(record, model)
    except (KeyError, ValueError):
        return NOT_SUPPORTED, "the load curve of rhs is not in the input"
    try:
        how = enforcement(record)
        rows = equations(record, model)
    except (KeyError, ValueError) as err:
        return NOT_SUPPORTED, str(err)
    if how == LAGMULT:
        return NOT_SUPPORTED, "LAGMULT (multipliers as unknowns) is not built; PENALTY and AUGLAG are"
    if how not in (PENALTY, AUGLAG):
        return NOT_SUPPORTED, f"laugon {record.get('laugon')}"
    other = sorted({bc for row in rows for _, bc, _ in row if bc not in DOFS})
    if other:
        return NOT_SUPPORTED, f"degree(s) of freedom {', '.join(other)}: only {', '.join(DOFS)} are read"
    if not rows:
        return NOT_SUPPORTED, "no linear_constraint"
    note = f"{len(rows)} equation(s), " + (
        "augmented Lagrangian; no gradients (the multipliers are history)" if how == AUGLAG else "penalty"
    )
    if float(record.get("rhs", 0.0)) != 0.0 and how == PENALTY:
        note += "; rhs is not read by the penalty form, as in FEBio (the residual enforces c = 0)"
    return IMPLEMENTED, note


@wp.kernel
def _sums(
    equation: wp.array(dtype=wp.int32),
    entry: wp.array(dtype=wp.int32),
    component: wp.array(dtype=wp.int32),
    coefficient: wp.array(dtype=wp.float64),
    u: wp.array(dtype=vec3d),
    c: wp.array(dtype=wp.float64),  # (M,) zeroed before
):
    """c_m += a u, over the degrees of freedom (FELinearConstraintSet::constraint)."""
    k = wp.tid()
    wp.atomic_add(c, equation[k], coefficient[k] * u[entry[k]][component[k]])


@wp.kernel
def _forces(
    equation: wp.array(dtype=wp.int32),
    entry: wp.array(dtype=wp.int32),
    component: wp.array(dtype=wp.int32),
    coefficient: wp.array(dtype=wp.float64),
    c: wp.array(dtype=wp.float64),
    multiplier: wp.array(dtype=wp.float64),
    penalty: wp.array(dtype=wp.float64),  # (1,)
    residual: wp.array(dtype=vec3d),
):
    """residual -= (lambda_m + eps c_m) a, at the degree of freedom (LoadVector)."""
    k = wp.tid()
    m = equation[k]
    f = (multiplier[m] + penalty[0] * c[m]) * coefficient[k]
    e = vec3d()
    e[component[k]] = f
    wp.atomic_sub(residual, entry[k], e)


@wp.kernel
def _blocks(
    first: wp.array(dtype=wp.int32),  # (P,) the two degrees of freedom of each pair
    second: wp.array(dtype=wp.int32),
    entry: wp.array(dtype=wp.int32),
    component: wp.array(dtype=wp.int32),
    coefficient: wp.array(dtype=wp.float64),
    penalty: wp.array(dtype=wp.float64),
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    vals: wp.array(dtype=mat33d),
):
    """One block per pair of degrees of freedom of one equation, with
    eps a_i a_j at (component_i, component_j) (StiffnessMatrix). Not taped."""
    p = wp.tid()
    i = first[p]
    j = second[p]
    k = mat33d()
    k[component[i], component[j]] = penalty[0] * coefficient[i] * coefficient[j]
    rows[p] = entry[i]
    cols[p] = entry[j]
    vals[p] = k


@wp.kernel
def _augment(
    c: wp.array(dtype=wp.float64),
    penalty: wp.array(dtype=wp.float64),
    rhs: wp.float64,
    multiplier: wp.array(dtype=wp.float64),
):
    """lambda_m += eps (c_m - rhs)."""
    m = wp.tid()
    multiplier[m] = multiplier[m] + penalty[0] * (c[m] - rhs)


class LinearConstraintSet(Term):
    """One "linear constraint" record of a Constraints section, as a Term.

    Args:
        record: The <constraint type="linear constraint"> Record.
        model: The Model, for the node IDs.
        fields: The field table.
        device: The Warp device.
    """

    internal = False
    element_type = "constraint"

    def __init__(self, record, model, fields, device):
        self.name = record.name or TYPE
        self.model = model
        self.device = device
        self.n = fields.count
        self.laugon = enforcement(record)
        if self.laugon not in (PENALTY, AUGLAG):
            raise NotImplementedError(f"{self.name!r}: laugon {record.get('laugon')} is not built")
        self.tol = float(record.get("tol", 0.1))
        # The input's value; `augment` takes it times the load curve.
        self.rhs = float(record.get("rhs", 0.0))
        self._rhs_curve = _rhs_curve(record, model)
        self.minaug = int(record.get("minaug", 0))
        self.maxaug = int(record.get("maxaug", 50))
        rows = equations(record, model)
        equation, entry, component, coefficient, first, second = [], [], [], [], [], []
        for m, row in enumerate(rows):
            start = len(equation)
            for node, bc, value in row:
                variable, comp = DOFS[bc]
                index = int(fields.entries_of(variable)[node])
                if index < 0:
                    raise ValueError(f"{self.name!r}: node {model.mesh.node_ids[node]} has no {variable}")
                equation.append(m)
                entry.append(index)
                component.append(comp)
                coefficient.append(value)
            members = range(start, len(equation))
            for i in members:
                for j in members:
                    first.append(i)
                    second.append(j)
        self.count = len(rows)
        self.block_count = len(first)
        dev = dict(device=device)
        ints = lambda values: wp.array(np.asarray(values, dtype=np.int32), dtype=wp.int32, **dev)
        self.equation, self.entry, self.component = ints(equation), ints(entry), ints(component)
        self.first, self.second = ints(first), ints(second)
        self.coefficient = wp.array(np.asarray(coefficient, dtype=np.float64), dtype=wp.float64, **dev)
        self.dofs = len(equation)
        # FEBio's default penalty is 1 (the constructor of FELinearConstraintSet).
        self.penalty = wp.array([float(record.get("penalty", 1.0))], dtype=wp.float64, requires_grad=True, **dev)
        self.c = wp.zeros(self.count, dtype=wp.float64, requires_grad=True, **dev)
        # The multipliers: in use, and those of the last converged time step.
        self.multiplier = wp.zeros(self.count, dtype=wp.float64, **dev)
        self._converged = np.zeros(self.count)

    @property
    def adjoint_ready(self) -> bool:
        """False with augmentation: the multipliers are history a State does not carry."""
        return self.laugon == PENALTY

    # -- Term ----------------------------------------------------------------

    def begin_time_step(self) -> None:
        # A time step attempt starts from the multipliers of the last
        # converged time step (FEBio restores its state after a failed one).
        self.multiplier.assign(self._converged)

    def update(self, state: State) -> int:
        self.c.zero_()
        wp.launch(
            _sums,
            dim=self.dofs,
            inputs=[self.equation, self.entry, self.component, self.coefficient, state.u],
            outputs=[self.c],
            device=self.device,
        )
        return OK

    def residual(self, state: State, history: Any, out: wp.array) -> None:
        wp.launch(
            _forces,
            dim=self.dofs,
            inputs=[
                self.equation,
                self.entry,
                self.component,
                self.coefficient,
                self.c,
                self.multiplier,
                self.penalty,
            ],
            outputs=[out],
            device=self.device,
        )

    def linearize(self, state: State, history: Any, exact: bool = False) -> BlockTangent:
        # FEBio's stiffness is the derivative: the term is linear.
        wp.launch(
            _blocks,
            dim=self.block_count,
            inputs=[self.first, self.second, self.entry, self.component, self.coefficient, self.penalty],
            outputs=[self.rows, self.cols, self.vals],
            device=self.device,
        )
        return BlockTangent(self.n, self.rows, self.cols, self.vals)

    def augment(self, state: State, naug: int) -> bool:
        """FELinearConstraintSet::Augment, at the converged iterate of the
        last `update`. Returns whether the multipliers have converged; if
        not, they are updated and the caller iterates again."""
        if self.laugon != AUGLAG:
            return True
        eps = float(self.penalty.numpy()[0])
        lam = self.multiplier.numpy()
        rhs = self.rhs
        if self._rhs_curve is not None:
            rhs *= float(self._rhs_curve.value(state.time))
        c = self.c.numpy() - rhs
        L0 = float(np.sqrt(np.sum(lam * lam)))
        L1 = float(np.sqrt(np.sum((lam + eps * c) ** 2)))
        p = abs((L1 - L0) / L1) if L1 != 0.0 else abs(L1 - L0)
        converged = p <= self.tol
        if self.maxaug >= 0 and naug >= self.maxaug:
            converged = True
        if naug < self.minaug:
            converged = False
        if not converged:
            wp.launch(
                _augment,
                dim=self.count,
                inputs=[self.c, self.penalty, rhs],
                outputs=[self.multiplier],
                device=self.device,
            )
        return converged

    def commit(self, trial_history: Any) -> None:
        self._converged = self.multiplier.numpy().copy()

    def rollback(self) -> None:
        self.multiplier.assign(self._converged)

    def restart_data(self) -> dict | None:
        return {"multiplier": self._converged.copy()} if self.laugon == AUGLAG else None

    def set_restart_data(self, data: dict | None, state: State) -> None:
        self._converged = np.zeros(self.count) if data is None else np.asarray(data["multiplier"], dtype=np.float64)
        self.multiplier.assign(self._converged)

    def parameters(self) -> dict:
        return {"penalty": self.penalty}

    # -- beyond Term ---------------------------------------------------------

    def results(self) -> dict:
        """The value c_m of every equation and its multiplier at the last update."""
        return {"constraint": self.c.numpy().copy(), "multiplier": self.multiplier.numpy().copy()}
