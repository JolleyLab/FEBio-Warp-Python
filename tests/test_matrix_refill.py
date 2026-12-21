# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The mapped refill of a block matrix (assembly/refill.py) against the
unmapped path, to the last bit: triplets with duplicates through
`bsr_set_from_triplets`, and the sum `bsr_copy` + `bsr_axpy`, over values
that change while the pattern holds and patterns that change between."""

import unittest

import numpy as np
import warp as wp
import warp.sparse as wps

from febio_warp.assembly.refill import SumRefill, TripletRefill, mat33d

wp.init()

DEVICES = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else [])


def _bits(M) -> np.ndarray:
    """The blocks of a compact matrix as (rows, columns, the 64-bit patterns
    of the values): equal arrays mean equal to the last bit, signs of zero
    included."""
    nnz = M.nnz_sync()
    rows = M.uncompress_rows().numpy()[:nnz]
    cols = M.columns.numpy()[:nnz]
    vals = M.values.numpy()[:nnz].view(np.uint64)
    return rows, cols, vals


def _assert_same(test, A, B):
    for a, b in zip(_bits(A), _bits(B)):
        test.assertEqual(a.shape, b.shape)
        test.assertTrue(np.array_equal(a, b))


def _values(rng, count, zeros=0.1):
    """Values whose sums depend on their order (wide magnitudes), with some
    zeros of both signs."""
    v = rng.standard_normal((count, 3, 3)) * 10.0 ** rng.integers(-8, 9, size=(count, 1, 1))
    z = rng.random(count) < zeros
    v[z] = np.where(rng.random((int(z.sum()), 3, 3)) < 0.5, 0.0, -0.0)
    return v


def _triplets(rng, n, count):
    """Rows and columns with many duplicates (a small n)."""
    return rng.integers(0, n, size=count).astype(np.int32), rng.integers(0, n, size=count).astype(np.int32)


class TripletRefillTests(unittest.TestCase):
    def check(self, device, generation_kept):
        rng = np.random.default_rng(7)
        n = 12
        refill = TripletRefill(device)
        dest = wps.bsr_zeros(n, n, block_type=mat33d, device=device)
        generation = 0
        for pattern in range(3):
            rows, cols = _triplets(rng, n, 400 + 50 * pattern)
            generation += 1
            r = wp.array(rows, dtype=wp.int32, device=device)
            c = wp.array(cols, dtype=wp.int32, device=device)
            for _ in range(4):
                v = wp.array(_values(rng, rows.shape[0]), dtype=mat33d, device=device)
                refill.fill(dest, r, c, v, generation=generation if generation_kept else None)
                ref = wps.bsr_zeros(n, n, block_type=mat33d, device=device)
                wps.bsr_set_from_triplets(ref, r, c, v, prune_numerical_zeros=False)
                _assert_same(self, dest, ref)
        self.assertEqual(refill.builds, 3)
        self.assertEqual(refill.refills, 9)

    def test_generation(self):
        for device in DEVICES:
            with self.subTest(device=device):
                self.check(device, True)

    def test_compared_on_the_device(self):
        for device in DEVICES:
            with self.subTest(device=device):
                self.check(device, False)

    def test_count(self):
        """Triplets past `count` are left out, as by bsr_set_from_triplets."""
        rng = np.random.default_rng(3)
        for device in DEVICES:
            with self.subTest(device=device):
                n = 10
                rows, cols = _triplets(rng, n, 300)
                r = wp.array(rows, dtype=wp.int32, device=device)
                c = wp.array(cols, dtype=wp.int32, device=device)
                count = wp.array([250], dtype=wp.int32, device=device)
                refill = TripletRefill(device)
                dest = wps.bsr_zeros(n, n, block_type=mat33d, device=device)
                for _ in range(3):
                    v = wp.array(_values(rng, 300), dtype=mat33d, device=device)
                    refill.fill(dest, r, c, v, count=count, generation=1)
                    ref = wps.bsr_zeros(n, n, block_type=mat33d, device=device)
                    wps.bsr_set_from_triplets(ref, r, c, v, count=count, prune_numerical_zeros=False)
                    _assert_same(self, dest, ref)

    def test_moved_pattern_found(self):
        """Without a generation, one moved column is found and rebuilt."""
        rng = np.random.default_rng(5)
        for device in DEVICES:
            with self.subTest(device=device):
                n = 8
                rows, cols = _triplets(rng, n, 100)
                refill = TripletRefill(device)
                dest = wps.bsr_zeros(n, n, block_type=mat33d, device=device)
                v = wp.array(_values(rng, 100), dtype=mat33d, device=device)
                refill.fill(dest, wp.array(rows, device=device), wp.array(cols, device=device), v)
                cols[17] = (cols[17] + 1) % n
                c = wp.array(cols, dtype=wp.int32, device=device)
                r = wp.array(rows, dtype=wp.int32, device=device)
                refill.fill(dest, r, c, v)
                self.assertEqual(refill.builds, 2)
                ref = wps.bsr_zeros(n, n, block_type=mat33d, device=device)
                wps.bsr_set_from_triplets(ref, r, c, v, prune_numerical_zeros=False)
                _assert_same(self, dest, ref)


def _moved(rng, n, rows, cols):
    """The triplets with one moved to a column its row has none in: a new
    pattern with the same block count."""
    cols = cols.copy()
    for k in rng.permutation(rows.shape[0]):
        free = sorted(set(range(n)) - set(cols[rows == rows[k]].tolist()))
        if free and np.count_nonzero((rows == rows[k]) & (cols == cols[k])) == 1:
            cols[k] = free[0]
            return cols
    raise AssertionError("no triplet to move")


class SumRefillTests(unittest.TestCase):
    def check(self, device, tagged):
        """A + K1 + K2 through the map equals bsr_copy and bsr_axpy, with
        blocks in A only, K only and both, and signed zeros, as the Ks'
        values change and their patterns move: to other block counts, and
        to the same count with one block moved, which only the tag (a K a
        TripletRefill built) or the comparison on the device (any other K)
        tells."""
        rng = np.random.default_rng(11)
        n = 15
        rows, cols = _triplets(rng, n, 120)
        A = wps.bsr_zeros(n, n, block_type=mat33d, device=device)
        a_map = wps.bsr_set_from_triplets(
            A,
            wp.array(rows, device=device),
            wp.array(cols, device=device),
            wp.array(_values(rng, 120), dtype=mat33d, device=device),
            prune_numerical_zeros=False,
            build_mapping=True,
        )
        A.nnz_sync()
        sums = SumRefill(device)
        Ks = [TripletRefill(device), TripletRefill(device)]
        K_dest = [wps.bsr_zeros(n, n, block_type=mat33d, device=device) for _ in Ks]
        patterns = [[_triplets(rng, n, 60) for _ in Ks]]
        patterns.append([(r, _moved(rng, n, r, c)) for r, c in patterns[0]])
        patterns.append([_triplets(rng, n, 80) for _ in Ks])
        held = []
        for host in patterns:
            trip = [(wp.array(r, device=device), wp.array(c, device=device)) for r, c in host]
            for _ in range(3):
                wps.bsr_set_from_mapped_values(A, a_map, wp.array(_values(rng, 120), dtype=mat33d, device=device))
                for refill, dest, (r, c) in zip(Ks, K_dest, trip):
                    v = wp.array(_values(rng, r.shape[0]), dtype=mat33d, device=device)
                    if tagged:
                        refill.fill(dest, r, c, v)
                    else:
                        wps.bsr_set_from_triplets(dest, r, c, v, prune_numerical_zeros=False)
                        dest.nnz_sync()
                total = sums.total(A, K_dest)
                ref = wps.bsr_copy(A)
                for K in K_dest:
                    wps.bsr_axpy(K, ref)
                _assert_same(self, total, ref)
                held.append((total, _bits(total)))
        self.assertEqual(sums.builds, 3)
        self.assertEqual(sums.refills, 6)
        # Tagged, no pattern is read back; untagged, each call that passes the
        # host's checks compares on the device (the moved block's included).
        self.assertEqual(sums.compares, 0 if tagged else 7)
        # A matrix returned earlier is not written by a later refill.
        for total, bits in held:
            for a, b in zip(_bits(total), bits):
                self.assertTrue(np.array_equal(a, b))

    def test_sum_of_refilled_matrices(self):
        for device in DEVICES:
            with self.subTest(device=device):
                self.check(device, True)

    def test_sum_of_other_matrices(self):
        for device in DEVICES:
            with self.subTest(device=device):
                self.check(device, False)


if __name__ == "__main__":
    unittest.main()
