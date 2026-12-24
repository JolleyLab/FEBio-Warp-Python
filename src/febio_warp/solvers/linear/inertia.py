# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""How many directions a stiffness matrix gives way in.

Design note: docs/design/stop_at_rest.md, section 3.

FEBio counterpart
    None: PardisoSolver does not read the numbers of positive and negative
    eigenvalues Pardiso reports for a symmetric indefinite matrix.

The count is that of the eigenvalues below -`beyond` of S M S, with M the
symmetric part of the matrix and S the diagonal scaling that brings every
row's largest entry to 1. By Sylvester's law of inertia it is the number of
negative pivots of an L D L^T factorization of S M S + `beyond` I, one
factorization and no eigenvalue solve.

    CUDA device   cuDSS's symmetric indefinite type; CUDSS_DATA_INERTIA, which
                  its documentation gives for that type, and CUDSS_DATA_NPIVOTS,
                  the pivots it perturbed.
    CPU           SciPy's SuperLU, with the pivots kept on the diagonal: then
                  U = D L^T, and the signs of D are those of U's diagonal.

The count is not known (None) where the factors are not those of the matrix
or do not give it: a perturbed pivot, a pivot off the diagonal, a solve
with a backward error that `beyond` does not cover.
"""

from __future__ import annotations

import warnings

import numpy as np
import warp as wp

#: Eigenvalues of the scaled matrix nearer to zero than this are not counted
#: as negative. Above the backward error the factors are allowed (a tenth).
BEYOND = 1.0e-10


def negative_directions(A, beyond: float = BEYOND) -> tuple[int | None, str]:
    """(count, why): the eigenvalues of the scaled symmetric part of the BSR
    matrix `A` (3x3 blocks) below -`beyond`; None with the reason in `why`
    where the count is not known."""
    try:
        import scipy.sparse as sp
    except ImportError:
        return None, "SciPy is not installed"
    n, nnz = A.nrow, A.nnz_sync()
    M = sp.bsr_matrix(
        (A.values.numpy()[:nnz], A.columns.numpy()[:nnz], A.offsets.numpy()[: n + 1]), shape=(3 * n, 3 * n)
    ).tocsr()
    if not np.isfinite(M.data).all():
        return None, "the matrix is not finite"
    M = 0.5 * (M + M.T)
    for _ in range(4):  # as cudss.scale_held
        largest = abs(M).max(axis=1).toarray().ravel()
        if (largest == 0.0).any():
            return None, "the matrix has an empty row"
        S = sp.diags_array(1.0 / np.sqrt(largest))
        M = S @ M @ S
    M = (M + beyond * sp.identity(3 * n)).tocsr()
    M = 0.5 * (M + M.T)  # the scaling's round-off
    b = M @ np.ones(3 * n)
    count, why, x = (_on_device if A.values.device.is_cuda else _on_host)(M, b, A.values.device)
    if count is None:
        return None, why
    norm = abs(M).sum(axis=1).max()
    error = np.abs(M @ x - b).max() / (norm * np.abs(x).max() + np.abs(b).max())
    if not error <= 0.1 * beyond:
        return None, f"the factors have a backward error of {error:.2g}"
    return count, ""


def _on_host(M, b, _device):
    import scipy.sparse.linalg

    try:
        factors = scipy.sparse.linalg.splu(
            M.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True}
        )
    except RuntimeError as err:  # exactly singular
        return None, str(err), None
    if not np.array_equal(factors.perm_r, factors.perm_c):
        return None, "a pivot was taken off the diagonal", None
    return int((factors.U.diagonal() < 0.0).sum()), "", factors.solve(b)


def _on_device(M, b, device):
    """(negative pivots, why not known, x) of the symmetric matrix `M` with
    cuDSS, x the solution of M x = b by the same factors; `_on_host` where
    cuDSS is not installed."""
    from . import cudss

    try:
        cudss.check_installed()
    except cudss.CudssUnavailable:
        return _on_host(M, b, device)
    import warp.sparse

    blocks = M.tobsr((3, 3))
    blocks.sort_indices()
    n = blocks.shape[0] // 3
    rows = np.repeat(np.arange(n, dtype=np.int32), np.diff(blocks.indptr))
    A = warp.sparse.bsr_from_triplets(
        n,
        n,
        wp.array(rows, dtype=wp.int32, device=device),
        wp.array(blocks.indices.astype(np.int32), dtype=wp.int32, device=device),
        wp.array(blocks.data, dtype=wp.mat33d, device=device),
        prune_numerical_zeros=False,
    )
    solver = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", cudss.CudssPivotWarning)  # reported as not known
            solver = cudss.CudssSolver(A, symmetric=True, factor_dtype="float64", refine=0)
            solver.factor(A)
        info = solver.solver.factorization_info
        perturbed = int(info.npivots)
        positive, negative = (int(k) for k in info.inertia)
        if perturbed > 0:
            return None, f"cuDSS perturbed {perturbed} pivot(s)", None
        if positive + negative != 3 * n:
            return None, f"cuDSS gives {positive} positive and {negative} negative of {3 * n} pivots", None
        x = solver.back_solve(wp.array(b.reshape(-1, 3), dtype=wp.vec3d, device=device))
        return negative, "", x.numpy().reshape(-1)
    except cudss.CudssNumericalError as err:
        return None, str(err), None
    finally:
        if solver is not None and solver.matrix is not None:
            solver.close()
