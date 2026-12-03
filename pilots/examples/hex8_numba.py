"""Multicore CPU assembly of the hex8 elasticity matrix with Numba, in FP64 or FP32,
plus the FP64 internal-force (residual) evaluation and the block matrix-vector product
used by the mixed-precision solve.

Same element formulation as hex8_elasticity_triplets in fem_solid_benchmark.py
(trilinear hexahedron, 2x2x2 Gauss, isotropic small-strain elasticity), but run
in parallel on CPU cores and assembled without a global sort:

1. Element pass, parallel over elements: each element writes its 8x8 grid of
   3x3 blocks to its own slot, so no two threads write the same memory.
2. Row pass, parallel over nodes: each node gathers the blocks of its incident
   elements, sorts its own (at most a few dozen) column indices and sums them
   into its own row of the global block matrix. Rows are disjoint, so again no
   write conflicts. A first pass counts each row's columns to size the storage.

The node-to-element map is rebuilt on every call, so nothing about the sparsity
pattern is reused between assemblies. Requires the optional package numba.

Precision: the arithmetic precision follows the work arrays, which take the dtype
of the `c` constants (see constants()). Python float literals are avoided in the
element loops because they would promote FP32 arithmetic to FP64.
"""

import numpy as np
import numba as nb

_CORNERS = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ],
    dtype=np.float64,
)


def constants(dtype):
    """[1/8, 1, 1/sqrt(3)] in the arithmetic precision `dtype`."""
    return np.array([0.125, 1.0, 1.0 / np.sqrt(3.0)], dtype=dtype)


@nb.njit(cache=True)
def _gradients(X, conn, e, corners, q, c, Xe, dN, G):
    """Spatial shape-function gradients G (8x3) of element e at Gauss point q; returns det J.

    Coordinates are taken relative to the element's first node in FP64 before any
    rounding to the work precision.
    """
    n0 = conn[e, 0]
    for a in range(8):
        for i in range(3):
            Xe[a, i] = X[conn[e, a], i] - X[n0, i]
    p0, p1, p2 = corners[q, 0] * c[2], corners[q, 1] * c[2], corners[q, 2] * c[2]
    J = np.zeros((3, 3), c.dtype)
    for a in range(8):
        c0, c1, c2 = corners[a, 0], corners[a, 1], corners[a, 2]
        dN[a, 0] = c[0] * c0 * (c[1] + c1 * p1) * (c[1] + c2 * p2)
        dN[a, 1] = c[0] * c1 * (c[1] + c0 * p0) * (c[1] + c2 * p2)
        dN[a, 2] = c[0] * c2 * (c[1] + c0 * p0) * (c[1] + c1 * p1)
        for i in range(3):
            for j in range(3):
                J[i, j] += Xe[a, i] * dN[a, j]
    # det(J) and J^-1 by cofactors
    c00 = J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1]
    c01 = J[1, 2] * J[2, 0] - J[1, 0] * J[2, 2]
    c02 = J[1, 0] * J[2, 1] - J[1, 1] * J[2, 0]
    det = J[0, 0] * c00 + J[0, 1] * c01 + J[0, 2] * c02
    inv = np.empty((3, 3), c.dtype)
    inv[0, 0] = c00 / det
    inv[1, 0] = c01 / det
    inv[2, 0] = c02 / det
    inv[0, 1] = (J[0, 2] * J[2, 1] - J[0, 1] * J[2, 2]) / det
    inv[1, 1] = (J[0, 0] * J[2, 2] - J[0, 2] * J[2, 0]) / det
    inv[2, 1] = (J[0, 1] * J[2, 0] - J[0, 0] * J[2, 1]) / det
    inv[0, 2] = (J[0, 1] * J[1, 2] - J[0, 2] * J[1, 1]) / det
    inv[1, 2] = (J[0, 2] * J[1, 0] - J[0, 0] * J[1, 2]) / det
    inv[2, 2] = (J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]) / det
    # Spatial gradients: g_a = J^-T dN_a, i.e. G = dN J^-1
    for a in range(8):
        for j in range(3):
            G[a, j] = dN[a, 0] * inv[0, j] + dN[a, 1] * inv[1, j] + dN[a, 2] * inv[2, j]
    return det


@nb.njit(parallel=True, cache=True)
def element_blocks(X, conn, material, corners, c, Ke):
    """Ke[e, a, b] = 3x3 block coupling test node a with trial node b of element e.

    material = [lame, shear], corners and c must have Ke's dtype; X is FP64.
    """
    lame, shear = material[0], material[1]
    for e in nb.prange(conn.shape[0]):
        Xe = np.empty((8, 3), c.dtype)
        dN = np.empty((8, 3), c.dtype)
        G = np.empty((8, 3), c.dtype)
        Ke[e] = 0
        for q in range(8):
            det = _gradients(X, conn, e, corners, q, c, Xe, dN, G)
            for a in range(8):
                for b in range(a, 8):
                    dot = G[a, 0] * G[b, 0] + G[a, 1] * G[b, 1] + G[a, 2] * G[b, 2]
                    for i in range(3):
                        for j in range(3):
                            k = det * (
                                lame * G[a, i] * G[b, j] + shear * G[a, j] * G[b, i]
                            )
                            if i == j:
                                k += det * shear * dot
                            Ke[e, a, b, i, j] += k
                            if b != a:
                                Ke[e, b, a, j, i] += k


@nb.njit(parallel=True, cache=True)
def element_forces(X, conn, U, material, corners, c, Fe):
    """Fe[e, a] = internal force of element e at its node a for displacements U.

    Element by element, without a matrix: displacement gradient H, strain
    eps = (H + H^T)/2, stress sigma = lame tr(eps) I + 2 shear eps, and nodal force
    f_a = sum_q det J sigma g_a. This is the residual evaluation a nonlinear (Newton)
    code performs every iteration.
    """
    lame, shear = material[0], material[1]
    for e in nb.prange(conn.shape[0]):
        Xe = np.empty((8, 3), c.dtype)
        dN = np.empty((8, 3), c.dtype)
        G = np.empty((8, 3), c.dtype)
        H = np.empty((3, 3), c.dtype)
        Fe[e] = 0
        for q in range(8):
            det = _gradients(X, conn, e, corners, q, c, Xe, dN, G)
            for i in range(3):
                for j in range(3):
                    H[i, j] = 0
                    for a in range(8):
                        H[i, j] += U[conn[e, a], i] * G[a, j]
            trace = H[0, 0] + H[1, 1] + H[2, 2]
            for a in range(8):
                for i in range(3):
                    f = H[0, 0] * 0
                    for j in range(3):
                        sigma = shear * (H[i, j] + H[j, i])
                        if i == j:
                            sigma += lame * trace
                        f += sigma * G[a, j]
                    Fe[e, a, i] += det * f


@nb.njit(parallel=True, cache=True)
def gather_nodes(ne_offsets, ne_entries, Fe, f):
    """f[node] = sum of Fe over the node's elements (race-free, parallel over nodes)."""
    for node in nb.prange(f.shape[0]):
        f0 = f1 = f2 = 0.0
        for k in range(ne_offsets[node], ne_offsets[node + 1]):
            e = ne_entries[k] // 8
            a = ne_entries[k] % 8
            f0 += Fe[e, a, 0]
            f1 += Fe[e, a, 1]
            f2 += Fe[e, a, 2]
        f[node, 0] = f0
        f[node, 1] = f1
        f[node, 2] = f2


@nb.njit(parallel=True, cache=True)
def bsr_mv(offsets, columns, values, x, y):
    """y = A x for a 3x3-block CSR matrix, parallel over block rows.

    values may be FP32 or FP64; x, y and the accumulation are FP64.
    """
    for row in nb.prange(offsets.shape[0] - 1):
        y0 = y1 = y2 = 0.0
        for k in range(offsets[row], offsets[row + 1]):
            col = columns[k]
            x0, x1, x2 = x[col, 0], x[col, 1], x[col, 2]
            y0 += values[k, 0, 0] * x0 + values[k, 0, 1] * x1 + values[k, 0, 2] * x2
            y1 += values[k, 1, 0] * x0 + values[k, 1, 1] * x1 + values[k, 1, 2] * x2
            y2 += values[k, 2, 0] * x0 + values[k, 2, 1] * x1 + values[k, 2, 2] * x2
        y[row, 0] = y0
        y[row, 1] = y1
        y[row, 2] = y2


@nb.njit(cache=True)
def node_to_elements(conn, node_count):
    """CSR map node -> (element * 8 + local index), by a linear-time counting sort."""
    counts = np.zeros(node_count + 1, dtype=np.int64)
    for e in range(conn.shape[0]):
        for a in range(8):
            counts[conn[e, a] + 1] += 1
    offsets = np.cumsum(counts)
    fill = offsets[:-1].copy()
    entries = np.empty(conn.shape[0] * 8, dtype=np.int64)
    for e in range(conn.shape[0]):
        for a in range(8):
            n = conn[e, a]
            entries[fill[n]] = e * 8 + a
            fill[n] += 1
    return offsets, entries


@nb.njit(parallel=True, cache=True)
def row_sizes(conn, ne_offsets, ne_entries, sizes):
    for row in nb.prange(sizes.shape[0]):
        start, end = ne_offsets[row], ne_offsets[row + 1]
        cols = np.empty((end - start) * 8, dtype=np.int64)
        m = 0
        for k in range(start, end):
            e = ne_entries[k] // 8
            for b in range(8):
                cols[m] = conn[e, b]
                m += 1
        cols.sort()
        unique = 0
        for k in range(m):
            if k == 0 or cols[k] != cols[k - 1]:
                unique += 1
        sizes[row] = unique


@nb.njit(parallel=True, cache=True)
def fill_rows(conn, ne_offsets, ne_entries, Ke, offsets, columns, values):
    for row in nb.prange(offsets.shape[0] - 1):
        start, end = ne_offsets[row], ne_offsets[row + 1]
        cols = np.empty((end - start) * 8, dtype=np.int64)
        src = np.empty((end - start) * 8, dtype=np.int64)  # e * 64 + a * 8 + b
        m = 0
        for k in range(start, end):
            e = ne_entries[k] // 8
            a = ne_entries[k] % 8
            for b in range(8):
                cols[m] = conn[e, b]
                src[m] = e * 64 + a * 8 + b
                m += 1
        order = np.argsort(cols[:m], kind="mergesort")
        out = offsets[row] - 1
        previous = -1
        for t in range(m):
            k = order[t]
            if cols[k] != previous:
                out += 1
                previous = cols[k]
                columns[out] = cols[k]
                values[out] = 0
            e = src[k] // 64
            a = (src[k] // 8) % 8
            b = src[k] % 8
            for i in range(3):
                for j in range(3):
                    values[out, i, j] += Ke[e, a, b, i, j]


def assemble(X, conn, node_count, lame, shear, dtype=np.float64):
    """Return (offsets, columns, values) of the global matrix in 3x3-block CSR (BSR) form,
    with element arithmetic and stored values in `dtype` (np.float64 or np.float32)."""
    Ke = np.empty((conn.shape[0], 8, 8, 3, 3), dtype=dtype)
    element_blocks(
        X,
        conn,
        np.array([lame, shear], dtype=dtype),
        _CORNERS.astype(dtype),
        constants(dtype),
        Ke,
    )
    ne_offsets, ne_entries = node_to_elements(conn, node_count)
    sizes = np.empty(node_count, dtype=np.int32)
    row_sizes(conn, ne_offsets, ne_entries, sizes)
    offsets = np.zeros(node_count + 1, dtype=np.int32)
    np.cumsum(sizes, out=offsets[1:])
    columns = np.empty(offsets[-1], dtype=np.int32)
    values = np.empty((offsets[-1], 3, 3), dtype=dtype)
    fill_rows(conn, ne_offsets, ne_entries, Ke, offsets, columns, values)
    return offsets, columns, values


def internal_forces(X, conn, ne_offsets, ne_entries, U, lame, shear, Fe, f):
    """FP64 internal force vector f(U) (node_count x 3), element by element.
    Fe is scratch storage of shape (n_elements, 8, 3)."""
    element_forces(
        X, conn, U, np.array([lame, shear]), _CORNERS, constants(np.float64), Fe
    )
    gather_nodes(ne_offsets, ne_entries, Fe, f)


# ----------------------------------------------------------------------------
# FEBio-style reduced assembly: prescribed nodes get no equations, and their
# known displacements are moved to the right-hand side while assembling.


@nb.njit(parallel=True, cache=True)
def row_sizes_reduced(conn, ne_offsets, ne_entries, eq, free_nodes, sizes):
    for r in nb.prange(free_nodes.shape[0]):
        node = free_nodes[r]
        start, end = ne_offsets[node], ne_offsets[node + 1]
        cols = np.empty((end - start) * 8, dtype=np.int64)
        m = 0
        for k in range(start, end):
            e = ne_entries[k] // 8
            for b in range(8):
                c = eq[conn[e, b]]
                if c >= 0:
                    cols[m] = c
                    m += 1
        cols[:m].sort()
        unique = 0
        for k in range(m):
            if k == 0 or cols[k] != cols[k - 1]:
                unique += 1
        sizes[r] = unique


@nb.njit(parallel=True, cache=True)
def fill_rows_reduced(
    conn, ne_offsets, ne_entries, eq, free_nodes, Ke, u_d, offsets, columns, values, rhs
):
    """Rows of free nodes only; blocks coupling to prescribed nodes go to rhs (FP64)."""
    for r in nb.prange(free_nodes.shape[0]):
        node = free_nodes[r]
        start, end = ne_offsets[node], ne_offsets[node + 1]
        cols = np.empty((end - start) * 8, dtype=np.int64)
        src = np.empty((end - start) * 8, dtype=np.int64)
        m = 0
        f0 = f1 = f2 = 0.0
        for k in range(start, end):
            e = ne_entries[k] // 8
            a = ne_entries[k] % 8
            for b in range(8):
                nb_ = conn[e, b]
                c = eq[nb_]
                if c >= 0:
                    cols[m] = c
                    src[m] = e * 64 + a * 8 + b
                    m += 1
                else:
                    u0, u1, u2 = u_d[nb_, 0], u_d[nb_, 1], u_d[nb_, 2]
                    f0 -= (
                        Ke[e, a, b, 0, 0] * u0
                        + Ke[e, a, b, 0, 1] * u1
                        + Ke[e, a, b, 0, 2] * u2
                    )
                    f1 -= (
                        Ke[e, a, b, 1, 0] * u0
                        + Ke[e, a, b, 1, 1] * u1
                        + Ke[e, a, b, 1, 2] * u2
                    )
                    f2 -= (
                        Ke[e, a, b, 2, 0] * u0
                        + Ke[e, a, b, 2, 1] * u1
                        + Ke[e, a, b, 2, 2] * u2
                    )
        rhs[r, 0] = f0
        rhs[r, 1] = f1
        rhs[r, 2] = f2
        order = np.argsort(cols[:m], kind="mergesort")
        out = offsets[r] - 1
        previous = -1
        for t in range(m):
            k = order[t]
            if cols[k] != previous:
                out += 1
                previous = cols[k]
                columns[out] = cols[k]
                values[out] = 0
            e = src[k] // 64
            a = (src[k] // 8) % 8
            b = src[k] % 8
            for i in range(3):
                for j in range(3):
                    values[out, i, j] += Ke[e, a, b, i, j]


def assemble_reduced(X, conn, eq, u_d, lame, shear, dtype=np.float64):
    """FEBio-style assembly of the free-node system.

    eq[node] = free-node equation index or -1 for prescribed nodes; u_d (nodes x 3)
    holds the prescribed displacements. Returns (offsets, columns, values) of the
    free-node 3x3-block matrix in `dtype` and the FP64 right-hand side -K_fd u_d.
    """
    Ke = np.empty((conn.shape[0], 8, 8, 3, 3), dtype=dtype)
    element_blocks(
        X,
        conn,
        np.array([lame, shear], dtype=dtype),
        _CORNERS.astype(dtype),
        constants(dtype),
        Ke,
    )
    ne_offsets, ne_entries = node_to_elements(conn, len(X))
    free_nodes = np.nonzero(eq >= 0)[0]
    sizes = np.empty(len(free_nodes), dtype=np.int32)
    row_sizes_reduced(conn, ne_offsets, ne_entries, eq, free_nodes, sizes)
    offsets = np.zeros(len(free_nodes) + 1, dtype=np.int32)
    np.cumsum(sizes, out=offsets[1:])
    columns = np.empty(offsets[-1], dtype=np.int32)
    values = np.empty((offsets[-1], 3, 3), dtype=dtype)
    rhs = np.empty((len(free_nodes), 3))
    fill_rows_reduced(
        conn,
        ne_offsets,
        ne_entries,
        eq,
        free_nodes,
        Ke,
        u_d,
        offsets,
        columns,
        values,
        rhs,
    )
    return offsets, columns, values, rhs
