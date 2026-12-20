# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Dependent entries: unknowns that follow other unknowns, eliminated after assembly.

TEMPLATE (Handoff K, thread K1, December 2026). Structure for discussion, not
final. docs/design/rigid_bodies.md, section 5.2 (rigid_bodies.md R1).

FEBio counterpart
    Two places where FEBio gives a degree of freedom no equation of its own
    and carries what is assembled on it to other equations:

    a node of a rigid body   FERigidSolver::RigidStiffnessSolid and
                             FEResidualVector::Assemble carry the stiffness
                             and the residual to the six equations of the body
    a linear constraint      FELinearConstraintManager::AssembleStiffness and
                             AssembleResidual carry them to the child
                             degrees of freedom

    https://github.com/febiosoftware/FEBio/blob/develop/FEBioMech/FERigidSolver.cpp
    https://github.com/febiosoftware/FEBio/blob/develop/FECore/FELinearConstraintManager.cpp

Same as FEBio
    The reduced matrix and residual. With u_i = sum over masters m of
    T_im u_m for a dependent entry i (to first order, for a rigid node),
    and A_im the matrix that carries a residual, FEBio's reduced system is

        R_m += A_im R_i                       residual
        K_mj += A_im K_ij                     a dependent row
        K_in += K_ij T_jn                     a dependent column
        K_mn += A_im K_ij T_jn                both

    For a node of a rigid body at the arm z from the center of mass, with Z
    the skew matrix of z (Z f = z x f), the masters are the two entries of
    the body and T = [I, -Z], A = [I; Z]. FEBio takes the arm of A
    interpolated with alpha_f and that of T current, so the two are kept
    apart. For a linear constraint both hold the coefficient on the
    components concerned and are constant.

Different, and why
    FEBio does this while it assembles each element matrix. Here the terms
    assemble on the node entries as they always do, and the system carries
    the blocks and the residual afterwards, in three operations. The terms do
    not change, the work is only on the blocks that touch a dependent entry,
    and the matrix pattern stays fixed: the carried blocks have (row,
    column) pairs that are known once the terms have placed theirs.

What this module is, and is not
    The table and the three operations. It does not know what a rigid body
    or a constraint is: an owner (the rigid system; a linear constraint
    term) fills the table, keeps its matrices current, and writes the values
    of the dependent entries after every update of the solution. The
    components of a dependent entry that stay unknowns of their own (`own`,
    for a linear constraint on one component) are left to the mask of the
    system as free components.

Rules
    A master is not a dependent entry (FEBio: a parent may not be a child).
    The dependent components of an entry are marked DEPENDENT in the field
    table, so the mask of the system takes their rows and columns out.
    An entry may follow its masters in some analysis steps and be free in
    others (a node that a "rigid" boundary condition of a step ties to a
    body): it is in the table throughout, and where it is free its owner
    gives it own = 1 (`set_own`) and zero matrices, and leaves it out of
    the DEPENDENT marks of that step. The carried blocks are laid out once,
    for every step (`own_in_some_step`), and hold zeros where it is free.

Gradients
    The three operations are kernels with inputs and outputs. The adjoint
    does not yet spread its solution to the dependent entries, so
    sensitivity/adjoint.py and forward.py refuse a system with a reduction
    (docs/design/rigid_bodies.md, section 8).
"""

from __future__ import annotations

import numpy as np
import warp as wp

vec3d = wp.vec3d
mat33d = wp.mat33d


# `carry_residual` and `spread` each sum one term per link into entries that
# several links share (a master takes the terms of all its dependent entries,
# a dependent entry those of all its masters), so each term is added by one
# atomic sum. The terms are formed by one kernel and added by another: a
# kernel that read the vector directly and summed into it atomically would be
# refused by Warp's deterministic mode, which moves the atomic sums to the end
# of the kernel (docs/design/linear_solve.md, "Repeatability from run to
# run"). A master is never dependent, so the entries read are not those
# summed into, and the terms are the same as when they were formed and added
# in one kernel.


@wp.kernel
def _link_terms(
    link_source: wp.array(dtype=wp.int32),
    M: wp.array(dtype=mat33d),
    v: wp.array(dtype=vec3d),
    terms: wp.array(dtype=vec3d),
):
    """terms_k = M_k v_s, with s the source entry of link k."""
    k = wp.tid()
    terms[k] = M[k] * v[link_source[k]]


@wp.kernel
def _add_link_terms(link_target: wp.array(dtype=wp.int32), terms: wp.array(dtype=vec3d), v: wp.array(dtype=vec3d)):
    """v_t += terms_k, with t the target entry of link k: one atomic sum per link."""
    k = wp.tid()
    wp.atomic_add(v, link_target[k], terms[k])


@wp.kernel
def _keep_own(dependent: wp.array(dtype=wp.int32), own: wp.array(dtype=vec3d), x: wp.array(dtype=vec3d)):
    """x_i = own_i x_i: the components of a dependent entry that follow masters start from zero."""
    k = wp.tid()
    x[dependent[k]] = wp.cw_mul(own[k], x[dependent[k]])


@wp.kernel
def _add_at(dependent: wp.array(dtype=wp.int32), lift: wp.array(dtype=vec3d), x: wp.array(dtype=vec3d)):
    """x_i += lift_i at every dependent entry."""
    k = wp.tid()
    x[dependent[k]] = x[dependent[k]] + lift[k]


@wp.kernel
def _carry_blocks(
    source: wp.array(dtype=wp.int32),
    left: wp.array(dtype=wp.int32),
    right: wp.array(dtype=wp.int32),
    A: wp.array(dtype=mat33d),
    T: wp.array(dtype=mat33d),
    vals: wp.array(dtype=mat33d),
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    free: wp.array(dtype=vec3d),
    out: wp.array(dtype=mat33d),
):
    """One carried block: A K T of its source block, with A or T the
    identity where that side is not carried, and the constrained rows and
    columns of the target zeroed (as `_constrain_blocks` of the system)."""
    k = wp.tid()
    block = vals[source[k]]
    if left[k] >= 0:
        block = A[left[k]] * block
    if right[k] >= 0:
        block = block * T[right[k]]
    out[k] = wp.diag(free[rows[k]]) * block * wp.diag(free[cols[k]])


@wp.kernel
def _transformation_values(
    n: int,
    diagonal: wp.array(dtype=vec3d),
    link_master: wp.array(dtype=wp.int32),
    T: wp.array(dtype=mat33d),
    A: wp.array(dtype=mat33d),
    free: wp.array(dtype=vec3d),
    column_values: wp.array(dtype=mat33d),
    row_values: wp.array(dtype=mat33d),
):
    """The blocks of the two matrices of `Reduction.transform`: one diagonal
    block per entry, then one block per link, with the constrained
    components of the master zeroed."""
    k = wp.tid()
    if k < n:
        column_values[k] = wp.diag(diagonal[k])
        row_values[k] = wp.diag(diagonal[k])
    else:
        link = k - n
        on = wp.diag(free[link_master[link]])
        column_values[k] = T[link] * on
        row_values[k] = on * A[link]


class Reduction:
    """The dependent entries of a system and the three operations on them.

    Args:
        n: Number of entries of the field table.
        dependent: (d,) entry index of each dependent entry, each once.
        own: (d, 3) 1 for the components of each that stay unknowns of
            their own, 0 for those that follow masters.
        link_dependent: (l,) for each link, the position of its dependent
            entry in `dependent`.
        link_master: (l,) the master entry of each link.
        device: The Warp device.
        own_in_some_step: (d, 3) or None. For a table whose `own` changes
            from one analysis step to the next (`set_own`): 1 for the
            components that are unknowns of their own in any step, so that
            the carried blocks are laid out for every step. None: `own`.

    `T` and `A` are device arrays of one 3x3 matrix per link, zero when the
    Reduction is made; the owner writes them (`set_matrices`, or a kernel of
    its own on the arrays) before the operations are used and whenever they
    change.
    """

    def __init__(self, n: int, dependent, own, link_dependent, link_master, device, own_in_some_step=None):
        dependent = np.asarray(dependent, dtype=np.int32)
        link_position = np.asarray(link_dependent, dtype=np.int32)
        link_master = np.asarray(link_master, dtype=np.int32)
        own = np.asarray(own, dtype=np.float64).reshape(len(dependent), 3)
        if len(np.unique(dependent)) != len(dependent):
            raise ValueError("a dependent entry is listed twice")
        if np.isin(link_master, dependent).any():
            raise ValueError("a master entry is itself dependent (FEBio: a parent may not be a child)")
        self.n = n
        self.device = device
        self.count = len(dependent)
        self.links = len(link_master)
        self._dependent = dependent
        self._own = own
        # What `lay_out` leaves out: targets on an entry that follows its
        # masters in all three components, in every step.
        ever = own if own_in_some_step is None else np.asarray(own_in_some_step, dtype=np.float64)
        self._follows_fully = ~ever.reshape(len(dependent), 3).any(axis=1)
        self._link_position = link_position
        self._link_master = link_master
        self.dependent = wp.array(dependent, dtype=wp.int32, device=device)
        self.own = wp.array(own, dtype=vec3d, device=device)
        self.link_dependent = wp.array(dependent[link_position], dtype=wp.int32, device=device)
        self.link_master = wp.array(link_master, dtype=wp.int32, device=device)
        self.T = wp.zeros(self.links, dtype=mat33d, device=device)
        self.A = wp.zeros(self.links, dtype=mat33d, device=device)
        # The carried blocks, laid out when the terms have placed theirs.
        self.carried = 0
        self.rows = self.cols = None
        self._source = self._left = self._right = None
        self._transform = None  # the two matrices of `transform`, built at its first call

    def set_matrices(self, T: np.ndarray, A: np.ndarray | None = None) -> None:
        """Write the matrices of every link from host arrays (l, 3, 3). With
        A None the residual is carried by the transpose of T, which is the
        case of a constant table and of a rigid node at alpha_f = 1."""
        T = np.asarray(T, dtype=np.float64).reshape(self.links, 3, 3)
        A = np.transpose(T, (0, 2, 1)) if A is None else np.asarray(A, dtype=np.float64).reshape(self.links, 3, 3)
        self.T.assign(T)
        self.A.assign(A)

    def set_own(self, own: np.ndarray) -> None:
        """Change which components of the dependent entries are unknowns of
        their own: an entry that follows its masters in one analysis step
        and is free in another (a node that a "rigid" boundary condition of
        a step ties to a body). The owner gives such an entry own = 1 and
        zero matrices on its links while it is free, and marks it DEPENDENT
        in the field table only in the steps in which it follows. Every
        `own` must lie within the `own_in_some_step` the table was made
        with, for which the carried blocks are laid out."""
        own = np.asarray(own, dtype=np.float64).reshape(self.count, 3)
        if (own.any(axis=1) & self._follows_fully).any():
            raise ValueError("set_own: a component the table was not laid out for (own_in_some_step)")
        self._own = own
        self.own.assign(own)
        self._transform = None  # its diagonal holds `own`

    # -- the three operations ------------------------------------------------

    def _add_through_links(self, source: wp.array, M: wp.array, v: wp.array, target: wp.array) -> None:
        """v_t += M_k v_s for every link k from its source entry s to its
        target entry t: the terms formed by one kernel, then added by one
        atomic sum each (the comment above `_link_terms`).

        The terms are a new array at each call, with a gradient when `v` has
        one: on a tape (a residual taped for a gradient or a tangent) the
        adjoint flows from v_t through the terms to v_s, and an array kept
        from call to call would either lose it, without a gradient, or mix
        the adjoints of two calls, with one."""
        terms = wp.empty(self.links, dtype=vec3d, device=self.device, requires_grad=v.requires_grad)
        wp.launch(_link_terms, dim=self.links, inputs=[source, M, v], outputs=[terms], device=self.device)
        wp.launch(_add_link_terms, dim=self.links, inputs=[target, terms], outputs=[v], device=self.device)

    def carry_residual(self, R: wp.array) -> None:
        """R_m += A_im R_i. The values at the dependent entries are left in
        place; the mask of the system takes them out."""
        self._add_through_links(self.link_dependent, self.A, R, self.link_master)

    def keep_own(self, x: wp.array) -> None:
        """x_i = own_i x_i at every dependent entry: zero on the components
        that follow masters, the others kept."""
        wp.launch(_keep_own, dim=self.count, inputs=[self.dependent, self.own], outputs=[x], device=self.device)

    def spread(self, x: wp.array, lift: wp.array | None = None) -> None:
        """x_i = own_i x_i + sum of T_im x_m at every dependent entry: an
        increment of the unknowns, as the nodes see it. With `lift` (one
        vec3d per dependent entry, zero on the components it keeps) also
        + lift_i: the offset of a linear constraint, or the increment its
        parent has to make (FELinearConstraintManager::Update, PrepStep)."""
        self.keep_own(x)
        self._add_through_links(self.link_master, self.T, x, self.link_dependent)
        if lift is not None:
            wp.launch(_add_at, dim=self.count, inputs=[self.dependent, lift], outputs=[x], device=self.device)

    def lay_out(self, rows: np.ndarray, cols: np.ndarray) -> None:
        """Find the carried blocks of a block list: for each block (i, j)
        with a dependent row or column, the blocks (m, j), (i, n) and (m, n)
        of the masters. Called once, by the system, when the terms have
        written their (row, column) pairs.

        A target whose row or column entry is dependent in all three
        components would be zeroed by the mask, and is left out.
        """
        rows = np.asarray(rows, dtype=np.int32)
        cols = np.asarray(cols, dtype=np.int32)
        # Links per entry, as a start and a count (the links sorted by entry).
        order = np.argsort(self._link_position, kind="stable")
        per_dependent = np.bincount(self._link_position, minlength=self.count)
        first = np.concatenate([[0], np.cumsum(per_dependent)[:-1]])
        count = np.zeros(self.n, dtype=np.int64)
        start = np.zeros(self.n, dtype=np.int64)
        count[self._dependent] = per_dependent
        start[self._dependent] = first
        follows_fully = np.zeros(self.n, dtype=bool)
        follows_fully[self._dependent] = self._follows_fully

        def expand(blocks, entries):
            """Each block once per link of its entry: (block, link)."""
            c = count[entries]
            repeated = np.repeat(np.arange(len(blocks)), c)
            within = np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)
            return repeated, order[start[entries][repeated] + within]

        none = np.zeros(0, dtype=np.int64)
        row_side = np.flatnonzero((count[rows] > 0) & ~follows_fully[cols])
        k, link = expand(row_side, rows[row_side])
        source, left, right = [row_side[k]], [link], [np.full(len(k), -1)]
        col_side = np.flatnonzero((count[cols] > 0) & ~follows_fully[rows])
        k, link = expand(col_side, cols[col_side])
        source.append(col_side[k])
        left.append(np.full(len(k), -1))
        right.append(link)
        both = np.flatnonzero((count[rows] > 0) & (count[cols] > 0))
        k, link_left = expand(both, rows[both])
        k2, link_right = expand(both[k], cols[both[k]]) if len(k) else (none, none)
        source.append(both[k][k2])
        left.append(link_left[k2])
        right.append(link_right)
        source, left, right = (np.concatenate(x).astype(np.int32) for x in (source, left, right))
        self.carried = len(source)
        target_rows = np.where(left >= 0, self._link_master[np.maximum(left, 0)], rows[source])
        target_cols = np.where(right >= 0, self._link_master[np.maximum(right, 0)], cols[source])
        as_array = lambda x: wp.array(x.astype(np.int32), dtype=wp.int32, device=self.device)
        self.rows, self.cols = as_array(target_rows), as_array(target_cols)
        self._source, self._left, self._right = as_array(source), as_array(left), as_array(right)

    def keep_mask(self, free: np.ndarray) -> np.ndarray:
        """(n, 3) the mask `free` with 1 at the components of the dependent
        entries that follow masters: what a term that masks a matrix of its
        own is given, so that the blocks on those components are still
        there to be carried (`transform`)."""
        keep = np.array(free, dtype=np.float64, copy=True)
        keep[self._dependent] = np.where(self._own == 0.0, 1.0, keep[self._dependent])
        return keep

    def transform(self, K, free: wp.array):
        """The reduced form A K T of a block matrix that is not in the block
        buffer of the system: the stiffness of a contact term, whose pattern
        follows the solution. The same matrix `carry_blocks` gives for the
        buffer, here by two matrix products, since the pattern is not fixed.

        Args:
            K: The matrix (warp.sparse, 3x3 blocks, n x n), with the rows and
                columns of constrained components zeroed, but not those of
                the dependent entries (`keep_mask`).
            free: The mask of the system.

        Returns:
            A new matrix: rows and columns of a dependent component are
            zero, and what was there is on the masters, with the constrained
            components of the masters zeroed.
        """
        import warp.sparse

        if self._transform is None:
            n = self.n
            diagonal = np.ones((n, 3))
            diagonal[self._dependent] = self._own
            entries = np.arange(n, dtype=np.int32)
            dependent = self._dependent[self._link_position]
            as_int = lambda x: wp.array(np.asarray(x, dtype=np.int32), dtype=wp.int32, device=self.device)
            self._transform = dict(
                diagonal=wp.array(diagonal, dtype=vec3d, device=self.device),
                # T: u_i = sum T_im u_m, the block (i, m). A: R_m += A_im R_i, the block (m, i).
                column_rows=as_int(np.concatenate([entries, dependent])),
                column_cols=as_int(np.concatenate([entries, self._link_master])),
                row_rows=as_int(np.concatenate([entries, self._link_master])),
                row_cols=as_int(np.concatenate([entries, dependent])),
                column_values=wp.zeros(n + self.links, dtype=mat33d, device=self.device),
                row_values=wp.zeros(n + self.links, dtype=mat33d, device=self.device),
            )
        t = self._transform
        wp.launch(
            _transformation_values,
            dim=self.n + self.links,
            inputs=[self.n, t["diagonal"], self.link_master, self.T, self.A, free],
            outputs=[t["column_values"], t["row_values"]],
            device=self.device,
        )
        triplets = lambda rows, cols, vals: warp.sparse.bsr_from_triplets(
            self.n, self.n, rows, cols, vals, prune_numerical_zeros=False
        )
        columns = triplets(t["column_rows"], t["column_cols"], t["column_values"])
        rows = triplets(t["row_rows"], t["row_cols"], t["row_values"])
        return warp.sparse.bsr_mm(rows, warp.sparse.bsr_mm(K, columns))

    def carry_blocks(self, vals: wp.array, free: wp.array, out: wp.array) -> None:
        """The values of the carried blocks, from the blocks the terms have
        written (`vals`), with the constrained rows and columns of each
        zeroed (`free`), into `out` (one block per carried block)."""
        if self.carried == 0:
            return
        wp.launch(
            _carry_blocks,
            dim=self.carried,
            inputs=[self._source, self._left, self._right, self.A, self.T, vals, self.rows, self.cols, free],
            outputs=[out],
            device=self.device,
        )
