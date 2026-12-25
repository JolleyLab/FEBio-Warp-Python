"""The block pattern of an edge-to-surface contact matrix: the run choice
contact_pattern (analysis/choices.py).

    "pairs"       (the default) the blocks of the pairs in hand: for every
                  point with a facet, its own nodes by the facet's nodes,
                  zero while the point does not press. The values are those
                  of FEBio's interface.
    "neighbours"  the same values on another pattern, for a solver that keeps
                  its analysis while the blocks outside it are zero
                  (linear solver "cudss-lazy", solvers/linear/cudss_reuse.py):

                  - zero blocks over U x U are added for every point that
                    presses, U its own nodes and the nodes of every facet
                    that shares a node with its facet, so a point that slides
                    onto a neighbouring facet stays inside the pattern;
                  - the blocks of a point further than `distance` clear of
                    the surface are left out (they are zero: such a point
                    puts no force on anything). Should one not be zero, the
                    point keeps its blocks, the count goes to STATS and a
                    warning says so once: never a block of the matrix lost.
    "near"        as "neighbours", with two differences:

                  - U x U is taken for every point with a facet that is not
                    further than `distance` clear, pressing or not, so a
                    point that comes into contact stays inside the pattern
                    (the closest-point form builds no matrix, and so gives
                    no blocks, until one of its points presses);
                  - these blocks are not put into the matrix. The matrix
                    carries a function that gives them (`zero_blocks`), which
                    "cudss-lazy" calls only when it makes a new analysis.

                  Under a reduction (rigid bodies, eliminated constraints)
                  the blocks would have to follow their nodes to the masters,
                  which is not built: the interface then uses "neighbours"
                  (`effective`).

The matrix the solver sees has the same values under all three: only zeros are
added or left out, so the solves, the run and the adjoint are the same. With
any other solver the zeros of "neighbours" only add fill, and those of "near"
are not used.

Measured on the project 152 baseline of the FEBio model repository
(findings/2026-12-07_cudss-lazy-neighbours.md): with "cudss-lazy", 0.60 of the wall
time of "cudss" with "pairs" and 0.37 with "neighbours" on 30 time steps of
step 2, the same steps, iterations and end state.

The neighbour table depends on the mesh only and is made once, on the host;
the pattern of a call is made on the device.
"""

from __future__ import annotations

import warnings

import numpy as np
import warp as wp

f64 = wp.float64
mat33d = wp.mat33d

#: Values of the run choice.
VALUES = ("pairs", "neighbours", "near")

#: Counters, for measurements and tests.
STATS = {"calls": 0, "added_blocks_last": 0, "dropped_points_last": 0, "kept_nonzero_far": 0}


def effective(value: str, reduced: bool) -> str:
    """The pattern an interface uses for the run choice `value`: "neighbours"
    for "near" in a system with a reduction (module docstring)."""
    return "neighbours" if value == "near" and reduced else value


def zero_blocks(K) -> tuple:
    """The functions a matrix carries for the zero blocks of "near", each
    without arguments and returning (rows, cols); () for any other matrix."""
    return getattr(K, "zero_blocks", ())


def with_zero_blocks(K, functions: tuple):
    """K carrying `functions` (`zero_blocks`). A Warp matrix is a struct whose
    own attribute setter takes its fields only; a copy of K carries none."""
    if functions:
        object.__setattr__(K, "zero_blocks", tuple(functions))
    return K


def carry_zero_blocks(sources, K):
    """K with the zero blocks of every matrix in `sources`. The set of a point
    is U x U, so a transpose carries that of its matrix."""
    return with_zero_blocks(K, tuple(f for source in sources for f in zero_blocks(source)))


def neighbour_table(facet_nodes: np.ndarray) -> tuple:
    """(offsets, nodes): for facet f, nodes[offsets[f]:offsets[f + 1]] are the
    nodes of every facet that shares a node with f (f's own included),
    sorted and unique. `facet_nodes` is (facets, k), -1 where a facet has
    fewer than k nodes."""
    facet_nodes = np.asarray(facet_nodes)
    count = facet_nodes.shape[0]
    by_node: dict = {}
    for f, row in enumerate(facet_nodes):
        for a in row:
            if a >= 0:
                by_node.setdefault(int(a), []).append(f)
    offsets = np.zeros(count + 1, dtype=np.int32)
    parts = []
    for f, row in enumerate(facet_nodes):
        near = {g for a in row if a >= 0 for g in by_node[int(a)]}
        nodes = np.unique(facet_nodes[sorted(near)])
        nodes = nodes[nodes >= 0].astype(np.int32)
        parts.append(nodes)
        offsets[f + 1] = offsets[f] + len(nodes)
    return offsets, (np.concatenate(parts) if parts else np.zeros(0, dtype=np.int32))


def mean_edge(facet_nodes: np.ndarray, X: np.ndarray) -> float:
    """Mean length of the facet edges in the reference: the distance beyond
    which "neighbours" and "near" leave a point's blocks out."""
    lengths = []
    for row in np.asarray(facet_nodes):
        ring = X[row[row >= 0]]
        lengths.append(np.linalg.norm(ring - np.roll(ring, 1, axis=0), axis=1))
    return float(np.mean(np.concatenate(lengths))) if lengths else 0.0


@wp.kernel(enable_backward=False)
def _near(
    facet: wp.array(dtype=wp.int32),
    far: wp.array(dtype=wp.int32),
    near: wp.array(dtype=wp.int32),
):
    """near[p] = 1 for a point with a facet that is not far."""
    p = wp.tid()
    near[p] = wp.where(facet[p] >= 0 and far[p] == 0, 1, 0)


@wp.kernel
def _count(
    press: wp.array(dtype=wp.int32),
    facet: wp.array(dtype=wp.int32),
    own_count: wp.array(dtype=wp.int32),
    nb_off: wp.array(dtype=wp.int32),
    count: wp.array(dtype=wp.int32),
):
    p = wp.tid()
    c = 0
    if press[p] == 1:
        f = facet[p]
        m = own_count[p] + nb_off[f + 1] - nb_off[f]
        c = m * m
    count[p] = c


@wp.func
def _node(
    p: int,
    j: int,
    own: wp.array2d(dtype=wp.int32),
    own_count: wp.array(dtype=wp.int32),
    nb_nodes: wp.array(dtype=wp.int32),
    start: int,
):
    if j < own_count[p]:
        return own[p, j]
    return nb_nodes[start + j - own_count[p]]


@wp.kernel
def _fill(
    press: wp.array(dtype=wp.int32),
    facet: wp.array(dtype=wp.int32),
    own: wp.array2d(dtype=wp.int32),
    own_count: wp.array(dtype=wp.int32),
    nb_off: wp.array(dtype=wp.int32),
    nb_nodes: wp.array(dtype=wp.int32),
    first: wp.array(dtype=wp.int32),  # exclusive scan of the counts
    base: int,  # where the added entries start in rows / cols
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
):
    """The rows and columns of the zero blocks over U x U for each point that
    presses, U its own nodes, then those of the facets around its facet
    (module docstring, "neighbours"). A node in both is listed twice; the
    values of these entries stay zero."""
    p = wp.tid()
    if press[p] == 0:
        return
    f = facet[p]
    start = nb_off[f]
    m = own_count[p] + nb_off[f + 1] - start
    out = base + first[p]
    for a in range(m):
        r = _node(p, a, own, own_count, nb_nodes, start)
        for b in range(m):
            rows[out + a * m + b] = r
            cols[out + a * m + b] = _node(p, b, own, own_count, nb_nodes, start)


@wp.kernel
def _guard(
    far: wp.array(dtype=wp.int32),
    per: int,
    vals: wp.array(dtype=mat33d),
    nonzero: wp.array(dtype=wp.int32),
):
    """nonzero[p] = 1 where a far point has a block that is not zero."""
    i = wp.tid()
    p = i // per
    if far[p] == 0:
        return
    v = vals[i]
    zero = f64(0.0)
    for a in range(3):
        for b in range(3):
            if v[a, b] != zero:
                nonzero[p] = 1


@wp.kernel
def _drop(
    far: wp.array(dtype=wp.int32),
    nonzero: wp.array(dtype=wp.int32),
    per: int,
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
):
    """The entries of a far point with only zero blocks to (-1, -1), which
    warp.sparse leaves out of the matrix, as it does those of a point without
    a facet. At a block of the matrix, (0, 0) say, they would be duplicates,
    which it adds one after another."""
    i = wp.tid()
    p = i // per
    if far[p] == 1 and nonzero[p] == 0:
        rows[i] = -1
        cols[i] = -1


class NeighbourPattern:
    """The "neighbours" pattern of one interface.

    Args:
        facet_nodes: (facets, k) entries of each facet's nodes, -1 for none.
        distance: Clearance beyond which a point's blocks are left out.
        device: Warp device.
    """

    def __init__(self, facet_nodes: np.ndarray, distance: float, device):
        offsets, nodes = neighbour_table(facet_nodes)
        self.device = device
        self.distance = float(distance)
        self.nb_off = wp.array(offsets, dtype=wp.int32, device=device)
        self.nb_nodes = wp.array(nodes, dtype=wp.int32, device=device)
        self.warned = False  # the warning of a far point with a nonzero block, once per interface

    def leave_out_far(self, rows, cols, vals, per: int, far) -> None:
        """The far points' entries out of the pairs' triplets, in place, but
        for a point with a block that is not zero: `per` entries a point, in
        point order; far: an int32 flag per point."""
        dev = self.device
        count = int(far.numpy().sum())
        STATS["dropped_points_last"] = count
        if count == 0:
            return
        nonzero = wp.zeros(far.shape[0], dtype=wp.int32, device=dev)
        if rows.shape[0]:
            wp.launch(_guard, dim=rows.shape[0], inputs=[far, per, vals], outputs=[nonzero], device=dev)
            wp.launch(_drop, dim=rows.shape[0], inputs=[far, nonzero, per], outputs=[rows, cols], device=dev)
        kept = int(nonzero.numpy().sum())
        if kept:
            STATS["kept_nonzero_far"] += kept
            if not self.warned:
                self.warned = True
                warnings.warn(
                    f"contact_pattern: {kept} point(s) more than {self.distance:.4g} clear of the "
                    "surface have a nonzero block; their blocks are kept (exact, with less benefit)",
                    stacklevel=3,
                )
        STATS["dropped_points_last"] = count - kept

    def _around(self, flag, facet, own, own_count, start: int = 0) -> tuple:
        """(rows, cols) of the blocks over U x U for the points with flag 1,
        after `start` entries left for the caller."""
        dev = self.device
        points = flag.shape[0]
        count = wp.zeros(points, dtype=wp.int32, device=dev)
        wp.launch(_count, dim=points, inputs=[flag, facet, own_count, self.nb_off], outputs=[count], device=dev)
        first = wp.zeros(points, dtype=wp.int32, device=dev)
        wp.utils.array_scan(count, first, inclusive=False)
        added = int(first.numpy()[-1] + count.numpy()[-1]) if points else 0
        STATS["added_blocks_last"] = added
        rows = wp.empty(start + added, dtype=wp.int32, device=dev)
        cols = wp.empty(start + added, dtype=wp.int32, device=dev)
        if added:
            wp.launch(
                _fill,
                dim=points,
                inputs=[flag, facet, own, own_count, self.nb_off, self.nb_nodes, first, start],
                outputs=[rows, cols],
                device=dev,
            )
        return rows, cols

    def apply(self, rows, cols, vals, per: int, press, far, facet, own, own_count) -> tuple:
        """(rows, cols, vals) of "neighbours" from those of the pairs: `per`
        entries a point, in point order; press, far: int32 flags per point;
        facet: the facet of each point (any value where press is 0); own
        (points, k) and own_count: each point's own nodes. Returns new
        arrays; `rows` and `cols` are changed in place for the far points."""
        STATS["calls"] += 1
        self.leave_out_far(rows, cols, vals, per, far)
        n = rows.shape[0]
        out_rows, out_cols = self._around(press, facet, own, own_count, start=n)
        out_vals = wp.zeros(out_rows.shape[0], dtype=mat33d, device=self.device)
        if n:
            wp.copy(out_rows, rows, count=n)
            wp.copy(out_cols, cols, count=n)
            wp.copy(out_vals, vals, count=n)
        return out_rows, out_cols, out_vals

    def apply_near(self, rows, cols, vals, per: int, far, facet, own, own_count) -> tuple:
        """((rows, cols, vals), zero blocks) of "near", arguments as `apply`
        (facet: -1 for a point without one): the pairs' triplets with the far
        points left out, in place, and a function that gives (rows, cols) of
        U x U for every point with a facet that is not far."""
        STATS["calls"] += 1
        self.leave_out_far(rows, cols, vals, per, far)
        near = wp.zeros(far.shape[0], dtype=wp.int32, device=self.device)
        wp.launch(_near, dim=near.shape[0], inputs=[facet, far], outputs=[near], device=self.device)
        # The interface refills its arrays at the next update, and the
        # function may be called after it.
        facet, own, own_count = wp.clone(facet), wp.clone(own), wp.clone(own_count)
        return (rows, cols, vals), lambda: self._around(near, facet, own, own_count)
