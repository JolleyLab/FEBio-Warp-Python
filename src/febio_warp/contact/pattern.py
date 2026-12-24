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

The matrix the solver sees has the same values under both: only zeros are
added or left out, so the solves, the run and the adjoint are the same. With
any other solver the added zeros only add fill.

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
VALUES = ("pairs", "neighbours")

#: Counters, for measurements and tests.
STATS = {"calls": 0, "added_blocks_last": 0, "dropped_points_last": 0, "kept_nonzero_far": 0}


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
    which "neighbours" leaves a point's blocks out."""
    lengths = []
    for row in np.asarray(facet_nodes):
        ring = X[row[row >= 0]]
        lengths.append(np.linalg.norm(ring - np.roll(ring, 1, axis=0), axis=1))
    return float(np.mean(np.concatenate(lengths))) if lengths else 0.0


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
    """The entries of a far point with only zero blocks to (0, 0), where a
    point without a facet already puts its zero blocks: structural, and
    zero."""
    i = wp.tid()
    p = i // per
    if far[p] == 1 and nonzero[p] == 0:
        rows[i] = 0
        cols[i] = 0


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

    def apply(self, rows, cols, vals, per: int, press, far, facet, own, own_count) -> tuple:
        """(rows, cols, vals) of the pattern from those of the pairs: `per`
        entries a point, in point order; press, far: int32 flags per point;
        facet: the facet of each point (any value where press is 0); own
        (points, k) and own_count: each point's own nodes. Returns new
        arrays; `rows` and `cols` are changed in place for the far points."""
        dev = self.device
        points = press.shape[0]
        STATS["calls"] += 1
        nonzero = wp.zeros(points, dtype=wp.int32, device=dev)
        if rows.shape[0]:
            wp.launch(_guard, dim=rows.shape[0], inputs=[far, per, vals], outputs=[nonzero], device=dev)
            wp.launch(_drop, dim=rows.shape[0], inputs=[far, nonzero, per], outputs=[rows, cols], device=dev)
        kept = int(nonzero.numpy().sum())
        if kept:
            STATS["kept_nonzero_far"] += kept
            if not self.warned:
                self.warned = True
                warnings.warn(
                    f'contact_pattern="neighbours": {kept} point(s) more than {self.distance:.4g} clear of the '
                    "surface have a nonzero block; their blocks are kept (exact, with less benefit)",
                    stacklevel=2,
                )
        STATS["dropped_points_last"] = int(far.numpy().sum()) - kept
        count = wp.zeros(points, dtype=wp.int32, device=dev)
        wp.launch(_count, dim=points, inputs=[press, facet, own_count, self.nb_off], outputs=[count], device=dev)
        first = wp.zeros(points, dtype=wp.int32, device=dev)
        wp.utils.array_scan(count, first, inclusive=False)
        added = int(first.numpy()[-1] + count.numpy()[-1]) if points else 0
        STATS["added_blocks_last"] = added
        n = rows.shape[0]
        out_rows = wp.empty(n + added, dtype=wp.int32, device=dev)
        out_cols = wp.empty(n + added, dtype=wp.int32, device=dev)
        out_vals = wp.zeros(n + added, dtype=mat33d, device=dev)
        if n:
            wp.copy(out_rows, rows, count=n)
            wp.copy(out_cols, cols, count=n)
            wp.copy(out_vals, vals, count=n)
        if added:
            wp.launch(
                _fill,
                dim=points,
                inputs=[press, facet, own, own_count, self.nb_off, self.nb_nodes, first, n],
                outputs=[out_rows, out_cols],
                device=dev,
            )
        return out_rows, out_cols, out_vals
