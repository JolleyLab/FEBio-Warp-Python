# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Refill a block matrix whose pattern has not changed, to the last bit.

Two matrices of the run are built anew at every call although their pattern
moves only when the contact pairs do: a contact term's matrix, from its COO
triplets (`warp.sparse.bsr_set_from_triplets`, a sort of every triplet), and
the sum of the structural matrix and the contact matrices
(`System.constrained_matrix`: `bsr_copy`, then `bsr_axpy` per term, a sort of
both patterns each time). Here the pattern is taken once, with a map from
the inputs to the blocks of the result, and kept while it holds; a call that
finds it in hand only sums the values, block by block, in the order the
unmapped path sums them, so the result is the same to the last bit
(tests/test_matrix_refill.py).

`TripletRefill` is the triplets' part. The map is Warp's own
(`bsr_set_from_triplets(..., build_mapping=...)`, `BsrTripletMap`), which
stores, for every block, the triplets in the order Warp's accumulation sums
them; the refill is a kernel of this module over whole 3x3 blocks in that
order, as `warp.sparse` sums its triplets (`_bsr_accumulate_triplet_value`:
the first, then each next one added). Whether the pattern holds is told by
a generation the caller keeps (a pair list's builds and capacity), or else found on the
device by comparing the triplets' rows and columns with those the map was
built from, at the cost of one host read, the one `nnz_sync` of the
unmapped path.

`SumRefill` is the sum's part: for every block of the sum, the block of the
structural matrix and of each contact matrix it takes, or none. A contact
matrix a `TripletRefill` built carries the tag of that build
(`pattern_tag`), new at every build and kept while the values are refilled,
so its pattern is known to hold without a host read; any other contact
matrix is compared on the device (offsets and columns against those the map
was built from), with one host read in place of the `nnz_sync` of the
unmapped sum, so any contact term is served. Its refill
repeats what `bsr_copy` and `bsr_axpy(K, total)` do to a block: `bsr_axpy`
zeroes the sum and adds beta * y, then alpha * x, with alpha = beta = 1, so a
block is (0 + y) + x, and 0 + y is y but for the sign of a zero, which the
refill keeps the same way. The result is a new matrix at every call, with
its own copy of the pattern (a structure-only `bsr_copy`, no sort): a
matrix a caller holds (the factors of a reformation, an adjoint solve) is
never written again.
"""

import itertools
import weakref

import warp as wp
import warp.sparse as wps

mat33d = wp.mat33d


#: Tags of the patterns TripletRefill builds: a matrix it builds gets a new one,
#: kept while it refills the values, so that SumRefill can tell a pattern that
#: holds without reading the device. By id, with a weak reference to the matrix
#: (a Warp struct takes no attribute of ours), dropped with it.
_TAGS = itertools.count(1)
_tag_of = {}


def _set_tag(M, tag) -> None:
    key = id(M)
    held = _tag_of.get(key)
    if held is None or held[0]() is not M:
        weakref.finalize(M, _tag_of.pop, key, None)
    _tag_of[key] = (weakref.ref(M), tag)


def pattern_tag(M):
    """The tag of the last pattern a TripletRefill built into M, or None."""
    held = _tag_of.get(id(M))
    return held[1] if held is not None and held[0]() is M else None


def forget_pattern(M) -> None:
    """For a pattern written into M by other means than a TripletRefill."""
    _tag_of.pop(id(M), None)


@wp.kernel
def _refill_blocks(
    block_ends: wp.array(dtype=wp.int32),
    triplet_indices: wp.array(dtype=wp.int32),
    values: wp.array(dtype=mat33d),
    out: wp.array(dtype=mat33d),
):
    """Each block the sum of its triplets, in the stored order: the first,
    then each next one added, as warp.sparse accumulates them."""
    block = wp.tid()
    beg = 0
    if block > 0:
        beg = block_ends[block - 1]
    end = block_ends[block]
    v = values[triplet_indices[beg]]
    for k in range(beg + 1, end):
        v = v + values[triplet_indices[k]]
    out[block] = v


@wp.kernel
def _pattern_differs(
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    held_rows: wp.array(dtype=wp.int32),
    held_cols: wp.array(dtype=wp.int32),
    differs: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    if rows[i] != held_rows[i] or cols[i] != held_cols[i]:
        differs[0] = 1


class TripletRefill:
    """A matrix from COO triplets of 3x3 blocks, refilled through a map while
    the triplets' pattern holds. One per matrix kept (`dest`)."""

    def __init__(self, device):
        self.device = device
        self._map = None
        self._key = None
        # The matrix the map was built into, by a weak reference: a new matrix
        # that takes the id of one freed is not taken for it.
        self._dest = None
        self._rows = None
        self._cols = None
        self._differs = None
        #: Builds and refills, for a probe or a test.
        self.builds = 0
        self.refills = 0

    def invalidate(self) -> None:
        self._dest = None

    def _same_pattern(self, rows, cols) -> bool:
        if self._rows is None or self._rows.shape[0] != rows.shape[0]:
            return False
        self._differs.zero_()
        wp.launch(
            _pattern_differs,
            dim=rows.shape[0],
            inputs=[rows, cols, self._rows, self._cols],
            outputs=[self._differs],
            device=self.device,
        )
        return int(self._differs.numpy()[0]) == 0

    def fill(self, dest, rows, cols, values, count=None, generation=None) -> int:
        """Set `dest` from the triplets, as `bsr_set_from_triplets(dest, rows,
        cols, values, count=count, prune_numerical_zeros=False)` does, and
        return its block count. `generation`: a key that changes whenever
        the triplets' rows, columns or count may have (a pair list's
        builds and capacity); without it the rows and columns are compared on the device."""
        same = self._dest is not None and self._dest() is dest
        if generation is not None:
            key = (generation, rows.shape[0])
            hold = same and self._key == key
        else:
            key = None
            hold = same and self._same_pattern(rows, cols)
        if hold:
            nnz = dest.nnz
            if nnz:
                wp.launch(
                    _refill_blocks,
                    dim=nnz,
                    inputs=[self._map._block_ends, self._map._triplet_indices, values],
                    outputs=[dest.values],
                    device=self.device,
                )
            self.refills += 1
            return nnz
        self._map = wps.bsr_set_from_triplets(
            dest,
            rows,
            cols,
            values,
            count=count,
            prune_numerical_zeros=False,
            build_mapping=self._map if self._map is not None else True,
        )
        nnz = dest.nnz_sync()
        if generation is None:
            self._rows = wp.clone(rows)
            self._cols = wp.clone(cols)
            if self._differs is None:
                self._differs = wp.zeros(1, dtype=wp.int32, device=self.device)
        self._key = key
        self._dest = weakref.ref(dest)
        _set_tag(dest, next(_TAGS))
        self.builds += 1
        return nnz


@wp.kernel
def _sum_first(
    A_index: wp.array(dtype=wp.int32),
    A_values: wp.array(dtype=mat33d),
    out: wp.array(dtype=mat33d),
    present: wp.array(dtype=wp.int32),
):
    """The structural block, as bsr_copy leaves it, or nothing yet."""
    b = wp.tid()
    i = A_index[b]
    if i >= 0:
        out[b] = A_values[i]
        present[b] = 1
    else:
        out[b] = mat33d()
        present[b] = 0


@wp.kernel
def _sum_add(
    K_index: wp.array(dtype=wp.int32),
    K_values: wp.array(dtype=mat33d),
    out: wp.array(dtype=mat33d),
    present: wp.array(dtype=wp.int32),
):
    """One `bsr_axpy(K, total)` on a block: zero, plus the block of total if
    it had one, plus that of K if it has one."""
    b = wp.tid()
    i = K_index[b]
    had = present[b]
    if had == 0 and i < 0:
        return
    v = mat33d()
    if had != 0:
        v = v + out[b]
    if i >= 0:
        v = v + K_values[i]
        present[b] = 1
    out[b] = v


@wp.kernel
def _block_positions(
    nrow: int,
    offsets: wp.array(dtype=wp.int32),
    columns: wp.array(dtype=wp.int32),
    src_offsets: wp.array(dtype=wp.int32),
    src_columns: wp.array(dtype=wp.int32),
    index: wp.array(dtype=wp.int32),
):
    """For every block of the sum, the block of a source at the same row and
    column, or -1."""
    b = wp.tid()
    # the row of block b
    lo = int(0)
    hi = nrow
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if offsets[mid] <= b:
            lo = mid
        else:
            hi = mid
    col = columns[b]
    found = int(-1)
    for k in range(src_offsets[lo], src_offsets[lo + 1]):
        if src_columns[k] == col:
            found = k
    index[b] = found


@wp.kernel
def _array_differs(a: wp.array(dtype=wp.int32), b: wp.array(dtype=wp.int32), differs: wp.array(dtype=wp.int32)):
    i = wp.tid()
    if a[i] != b[i]:
        differs[0] = 1


class SumRefill:
    """The structural matrix plus the contact matrices, as `bsr_copy(A)`
    and one `bsr_axpy(K, total)` per K, through a map kept while the
    patterns hold. A's pattern is fixed once analysed (System keeps its own
    map); the contact matrices' patterns are compared on the device."""

    def __init__(self, device):
        self.device = device
        self._pattern = None
        self._A = None
        self._A_index = None
        self._K_patterns = []
        self._K_index = []
        self._present = None
        self._differs = wp.zeros(1, dtype=wp.int32, device=device)
        self.builds = 0
        self.refills = 0
        #: Calls that compared a pattern on the device (an untagged K).
        self.compares = 0

    def invalidate(self) -> None:
        self._pattern = None

    def _holds(self, A, Ks) -> bool:
        if self._pattern is None or A is not self._A or len(Ks) != len(self._K_patterns):
            return False
        for K, (tag, nnz, nrow, _offsets, _columns) in zip(Ks, self._K_patterns):
            if K.nrow != nrow or K.nnz != nnz or K.row_counts is not None:
                return False
            if tag is not None and pattern_tag(K) != tag:
                return False
        # A K built by a TripletRefill holds while its tag does; any other
        # is compared with the pattern kept, on the device (one host read).
        untagged = [(K, p) for K, p in zip(Ks, self._K_patterns) if p[0] is None]
        if not untagged:
            return True
        self.compares += 1
        self._differs.zero_()
        for K, (_tag, nnz, _nrow, offsets, columns) in untagged:
            wp.launch(
                _array_differs,
                dim=offsets.shape[0],
                inputs=[K.offsets, offsets],
                outputs=[self._differs],
                device=self.device,
            )
            if nnz:
                wp.launch(
                    _array_differs, dim=nnz, inputs=[K.columns, columns], outputs=[self._differs], device=self.device
                )
        return int(self._differs.numpy()[0]) == 0

    def total(self, A, Ks):
        """A + the Ks: a new matrix, equal to the last bit to
        `bsr_copy(A)` followed by `bsr_axpy(K, total)` for each K."""
        if not self._holds(A, Ks):
            total = wps.bsr_copy(A)
            for K in Ks:
                wps.bsr_axpy(K, total)
            nnz = total.nnz_sync()
            self._pattern = None
            # bsr_axpy takes other ways where an operand is empty: those are not mapped.
            if A.nnz == 0 or A.row_counts is not None or any(K.nnz == 0 or K.row_counts is not None for K in Ks):
                return total
            self._pattern = wps.bsr_copy(total, structure_only=True)
            self._pattern.nnz = nnz
            self._A = A
            self._present = wp.zeros(max(nnz, 1), dtype=wp.int32, device=self.device)
            self._A_index = self._positions(A)
            self._K_index = [self._positions(K) for K in Ks]
            self._K_patterns = [self._kept_pattern(K) for K in Ks]
            self.builds += 1
            return total
        nnz = self._pattern.nnz
        out = wps.bsr_copy(self._pattern, structure_only=True)
        out.nnz = nnz
        wp.launch(
            _sum_first,
            dim=nnz,
            inputs=[self._A_index, A.values],
            outputs=[out.values, self._present],
            device=self.device,
        )
        for K, index in zip(Ks, self._K_index):
            wp.launch(
                _sum_add, dim=nnz, inputs=[index, K.values], outputs=[out.values, self._present], device=self.device
            )
        self.refills += 1
        return out

    @staticmethod
    def _kept_pattern(K):
        """(tag, nnz, nrow, offsets, columns): a tagged K is known by its tag,
        any other by a copy of its pattern."""
        tag = pattern_tag(K)
        if tag is not None:
            return tag, K.nnz, K.nrow, None, None
        columns = wp.clone(K.columns[: K.nnz]) if K.nnz else None
        return None, K.nnz, K.nrow, wp.clone(K.offsets[: K.nrow + 1]), columns

    def _positions(self, src):
        P = self._pattern
        index = wp.empty(P.nnz, dtype=wp.int32, device=self.device)
        wp.launch(
            _block_positions,
            dim=P.nnz,
            inputs=[P.nrow, P.offsets, P.columns, src.offsets, src.columns],
            outputs=[index],
            device=self.device,
        )
        return index
