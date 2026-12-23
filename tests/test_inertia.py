# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The count of negative directions of a stiffness (solvers/linear/inertia.py):
matrices whose count is known by how they are made, and when it is not known."""

import unittest
from unittest import mock

import numpy as np
import warp as wp
import warp.sparse
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device)

from febio_warp.solvers.linear import inertia


def blocks(K):
    """The dense matrix `K` as a BSR matrix with 3x3 blocks."""
    n = len(K) // 3
    B = K.reshape(n, 3, n, 3).transpose(0, 2, 1, 3)
    r, c = np.nonzero(np.abs(B).sum((2, 3)))
    array = lambda x, dtype: wp.array(x, dtype=dtype, device=DEVICE)
    return warp.sparse.bsr_from_triplets(
        n, n, array(r.astype(np.int32), wp.int32), array(c.astype(np.int32), wp.int32), array(B[r, c], wp.mat33d)
    )


class NegativeDirections(unittest.TestCase):
    def test_matrices_of_a_known_count(self):
        # Q diag(e) Q^T with k negative e; scaling rows and columns by d > 0
        # does not change the count (Sylvester), nor does an antisymmetric part.
        rng = np.random.default_rng(3)
        for k in (0, 0, 1, 2, 5):
            n = 3 * int(rng.integers(3, 20))
            Q = np.linalg.qr(rng.normal(size=(n, n)))[0]
            e = 10.0 ** rng.uniform(-4, 2, n)
            e[:k] *= -1.0
            d = 10.0 ** rng.uniform(-4, 4, n)
            W = rng.normal(size=(n, n))
            K = (Q * e) @ Q.T
            for name, M in (("scaled", d[:, None] * K * d), ("not symmetric", K + 0.3 * (W - W.T))):
                with self.subTest(k=k, n=n, name=name):
                    self.assertEqual(inertia.negative_directions(blocks(M)), (k, ""))

    def test_zero_is_not_negative(self):
        # A free body: six directions of no stiffness, beside round-off.
        e = np.concatenate([np.zeros(6), np.linspace(1.0, 2.0, 12)])
        Q = np.linalg.qr(np.random.default_rng(4).normal(size=(18, 18)))[0]
        count, _ = inertia.negative_directions(blocks((Q * e) @ Q.T))
        self.assertIn(count, (0, None))

    def test_a_count_that_is_not_known(self):
        K = np.diag(np.arange(1.0, 10.0))
        K[4, 4] = np.nan
        self.assertIsNone(inertia.negative_directions(blocks(K))[0])
        K = np.zeros((9, 9))
        K[:6, :6] = np.eye(6)
        K[6, 6] = 1.0  # rows 7 and 8 are empty
        self.assertEqual(inertia.negative_directions(blocks(K)), (None, "the matrix has an empty row"))
        # Zero diagonals: a pivot of the size of the shift. Either the count
        # (two pairs, +1 and -1, and one 1) or none, not a wrong one.
        K = np.eye(9)
        K[:4, :4] = np.kron(np.eye(2), [[0.0, 1.0], [1.0, 0.0]])
        self.assertIn(inertia.negative_directions(blocks(K))[0], (2, None))

    def test_factors_that_are_not_of_the_matrix(self):
        way = "_on_device" if DEVICE.startswith("cuda") else "_on_host"
        real = getattr(inertia, way)

        def off(M, b, device):
            count, why, x = real(M, b, device)
            return count, why, x * (1.0 + 1e-6 * np.arange(len(x)))

        with mock.patch.object(inertia, way, side_effect=off):
            count, why = inertia.negative_directions(blocks(np.diag(np.arange(1.0, 10.0))))
        self.assertIsNone(count)
        self.assertIn("backward error", why)


if __name__ == "__main__":
    unittest.main()
