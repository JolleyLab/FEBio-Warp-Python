"""A sparse direct solve on the device with NVIDIA cuDSS. Optional.

TEMPLATE (linear solve draft, November 2026). Structure for discussion, not final.
Design note: docs/design/linear_solve.md.

FEBio counterpart: a direct LinearSolver (Pardiso, skyline), with its
three calls PreProcess (analysis of the pattern), Factor and BackSolve.

Why it is here. Warp 1.19 has no sparse direct solver, and its Krylov solvers
with the diagonal preconditioner need hundreds of iterations per solve on
shells (about 565 on an 1863-shell patch). cuDSS factors such a system in a
fraction of a second. It is reached through nvmath-python and CuPy, which
the "gpu" extra of this package installs, at the versions this module was
written against:

    pip install "febio_warp[gpu]"        (or: uv sync --extra gpu)

"gpu" has the CUDA 13 libraries and "gpu-cu12" the CUDA 12 ones, for an
older driver or card (docs/compatibility.md); nothing in this module depends
on which (tests/test_cudss_reuse.py and the valve closure pass with either,
December 2026).

Where they are installed, "auto", the default linear solver of a run, is
this method on a CUDA device (warp_linear.resolve).

How it fits the run path. The tangent is a warp.sparse BSR matrix with 3x3
blocks and a fixed pattern. cuDSS takes scalar CSR. The pattern is converted
once per matrix, on the device, into CSR index arrays and a gather map; each
later solve gathers the new values through the map, factors and solves. The
analysis (reordering and symbolic factorization) is done once and reused for
as long as the pattern stays, which is the life of the System. Nothing
leaves the device: the Warp arrays are viewed by CuPy without a copy.

The matrix type is GENERAL: the tangent can be non-symmetric (follower
pressure) and indefinite (slack or compressed chords), and with the SPD type
cuDSS returns NaN on an indefinite matrix without raising. A symmetric type
would halve the work where it applies; that choice is left to decision L4.

Not here yet: the transpose solve for the adjoint from the same factors
(cuDSS 1.0 has it; nvmath-python 1.1.0 does not expose it), and any use of
the hybrid-memory or multi-GPU modes.
"""

from __future__ import annotations

import contextlib
import time
import warnings

import warp as wp

from . import _cudss_backend

#: cuDSS's deterministic mode (CUDSS_CONFIG_DETERMINISTIC_MODE, cuDSS 0.7.0
#: and later) for solvers made from here on, in this module and in
#: cudss_reuse.py. Off, cuDSS's default: a factorization and solve of the
#: same matrix can then differ in the last digits from one call to the next.
#: nvmath-python (1.1.0) has no option for it; it is set through its bindings
#: (_cudss_backend.py). The cuDSS documentation says the mode is set before
#: the analysis and supports one right-hand side only
#: (https://docs.nvidia.com/cuda/cudss/), so with it on `back_solve_many`
#: solves one column at a time, and says so once (until `reset`).
DETERMINISTIC = False

#: cuDSS's matching for solvers made from here on, in this module and in
#: cudss_reuse.py: a name of nvmath.bindings.cudss.MatchingAlg. "NONE", the
#: default here: the scaling of `scale_held` does what the matching's
#: scaling did for pivots, and the matching's permutation is computed from
#: the values at each analysis, so with it on a solve depended on the values
#: the analysis saw (docs/design/cudss_settings.md). "AUTO" is cuDSS 1.0's
#: own default. With it, a failed time step attempt keeps its solvers all
#: the same (`solve_step`): an analysis made on a singular matrix then makes
#: the next regular solve fail its backward error test, which drops the
#: solver, at the cost of one more failed attempt
#: (tests/test_cudss_failure.py, OneAnalysis).
MATCHING = "NONE"

#: Every cuDSS setting of a solver of this package, set before its analysis
#: (`pin_settings`), so that a solve does not depend on the defaults of the
#: cuDSS or nvmath-python release installed. The values are cuDSS 1.0.0's
#: defaults as read back from a factored solver on December 19, 2026
#: (nvmath-python 1.1.0), but for the matching (MATCHING). The pivot
#: epsilon reads -1 (cuDSS's default) until the factorization resolves it
#: to 1e-13; 1e-13 set here gave the same perturbed pivots at every scale
#: tried (with the matching and the scaling off, a tangent times 1 to
#: 1e-14: 0, 1, 2, 6, 131 and 573 either way). Names of
#: nvmath.bindings.cudss.ConfigParam; the table of docs/design/linear_solve.md
#: says what each is.
SETTINGS = {
    "REORDERING_ALG": 0,  # ReorderingAlg.DEFAULT
    "PIVOT_TYPE": 0,  # PivotType.PIVOT_AUTO
    "PIVOT_THRESHOLD": 1.0,
    "PIVOT_EPSILON": 1.0e-13,
    "PIVOT_EPSILON_ALG": 0,  # PivotEpsilonAlg.DEFAULT
    "IR_N_STEPS": 0,  # no refinement inside cuDSS: `check` refines
    "USE_SUPERPANELS": 1,
    "HYBRID_MEMORY_MODE": 0,
    "HYBRID_EXECUTE_MODE": 0,
    "DOWNCAST_FACTORS": 0,  # DowncastFactorsMode.DISABLED
    "EMULATION_MANTISSA_BIT_COUNT": 0,
    "MEMORY_OPTIMIZATION_SETTING": 0,  # MemoryOptimizationFlags.DEFAULT
    "FORCE_NONSYMMETRIC_MATCHING": 0,
    "FACTORIZATION_ALG": 0,  # FactorizationAlg.DEFAULT
    "SOLVE_ALG": 0,  # SolveAlg.DEFAULT
}

#: Set once the one-column path of the deterministic mode has been reported.
_said_one_column = False

#: The backward error test of every direct back-solve, in this module and in
#: cudss_reuse.py (`check`). A solution x of M x = b, with M the matrix whose
#: factors the solver holds, passes when every row i has
#:
#:     |M x - b|_i <= ROWWISE_TOL * (|M| |x| + |b|)_i
#:
#: the componentwise backward error of Oettli and Prager (Numer. Math. 6,
#: 1964; Higham, "Accuracy and Stability of Numerical Algorithms", 2nd ed.,
#: theorem 7.3), taken row by row, with 0/0 passing. A row with a
#: non-finite residual or bound fails, so NaN and infinity fail. Why row by
#: row and not normwise: with the matching off, cuDSS perturbs a zero pivot
#: and returns a finite x; on a matrix with an exactly zero row its normwise
#: backward error ||M x - b|| / (||M|| ||x|| + ||b||) was measured at 1e-13,
#: like a healthy solve, and its row-wise one at 1.0 (measured
#: December 19, 2026, cuDSS 1.0.0, Quadro RTX 8000). With the matching on
#: (cuDSS 1.0's default), such a matrix gave a non-finite x in 22 of 46
#: singular solves of the same tests, and a finite x with row-wise error 1.0
#: in the other 24, which a test of finiteness alone lets through. Healthy
#: solves measured there: at most 5.4e-11 row-wise over 478 small inputs and
#: 1.2e-13 over four valve and device runs. FEBio has no counterpart: its
#: direct solvers return what Pardiso returns.
#:
#: A finite solution that fails is refined once on the same factors,
#: x += M^-1 (b - M x), and tested again; it raises only if it fails again.
#: LU is backward stable normwise, not row by row: on badly scaled rows a
#: correct solution can fail (the beam tests: rows with b_i = 0 and a bound
#: (|M| |x| + |b|)_i 1e-32 to 1e-29 of the largest, row-wise errors up to
#: 3.6e-4 from cuDSS and up to 7.2e-4 from SciPy's SuperLU on the same
#: systems, every solution within 1e-12 of SciPy's), and one step of
#: refinement in working precision makes the solve row-wise stable (Skeel,
#: Math. Comp. 35, 1980; Higham, chapter 12): there it gave 2e-16. A zero
#: row with b_i not zero stays at 1.0, which refinement cannot change.
#: FEBio's Pardiso allows one step of refinement too (m_iparm[7] = 1,
#: NumCore/PardisoSolver.cpp, FEBio 4.13). A non-finite solution is not
#: refined. A solution that still fails after the refinement is refused.
ROWWISE_TOL = 1.0e-6
#: A row above this, and within ROWWISE_TOL, is a near miss: the solution is
#: refined once as a failing one is (healthy solves measured 7e-11 at most,
#: so this is rare; in the beam tests, after the scaling, solves landed at
#: 4.6e-7 to 9.8e-7 and were left there without it), and a row still above
#: it after that is counted (STATS["near_misses"]) and accepted.
NEAR_TOL = 1.0e-9

#: Counters, for measurements: analyses (reordering and symbolic
#: factorization) by CudssSolver, and the seconds in them; the backward
#: error test (`check`): the columns tested, the back-solves that failed it,
#: the rows that passed above NEAR_TOL, the largest finite row-wise error
#: and the largest normwise error (recorded only), and the seconds in the
#: test; the factorizations in which cuDSS perturbed pivots and the most it
#: perturbed in one (`count_pivots`); the tests that refined once and
#: their columns, and the largest row-wise error before the refinement.
#: check_failures counts the raises; near_misses and rowwise_max are of the
#: solution accepted; the factorizations scaled (`scale_held`) and the
#: seconds in the scaling. Shared by both cuDSS modules.
STATS = {
    "analyses": 0,
    "seconds_analysis": 0.0,
    "checked_columns": 0,
    "check_failures": 0,
    "near_misses": 0,
    "rowwise_max": 0.0,
    "normwise_max": 0.0,
    "seconds_check": 0.0,
    "perturbed_factorizations": 0,
    "npivots_max": 0,
    "refined_solves": 0,
    "refined_columns": 0,
    "refined_rowwise_max": 0.0,
    "scalings": 0,
    "seconds_scale": 0.0,
}


def reset_stats() -> None:
    for k, value in STATS.items():
        STATS[k] = 0 if isinstance(value, int) else 0.0


class CudssPivotWarning(RuntimeWarning):
    """cuDSS perturbed one or more pivots of a factorization (its npivots,
    CUDSS_DATA_NPIVOTS). The backward error test decides whether a solution
    on those factors is used; this only says that it happened."""


@wp.kernel(enable_backward=False)
def _backward_error_rows(
    n: int,
    indptr: wp.array(dtype=wp.int32),
    indices: wp.array(dtype=wp.int32),
    values: wp.array(dtype=wp.float64),
    x: wp.array(dtype=wp.float64),
    b: wp.array(dtype=wp.float64),
    tol: wp.float64,
    near: wp.float64,
    rowwise: int,
    counts: wp.array(dtype=wp.float64),
    maxima: wp.array(dtype=wp.float64),
):
    """One thread per row i and column j of X (CSR M, n rows; X and B of
    shape (n, k), column-major, flattened). With r = |M x - b|_i and
    s = (|M| |x| + |b|)_i: counts[0] counts the failing rows (a non-finite r
    or s, and with `rowwise` r > tol s), counts[1] the rows above near s that
    pass, counts[2] the rows with a non-finite r or s; maxima[0] is the
    largest finite r / s, and per column j, maxima[1 + 4j : 5 + 4j] are the
    largest r, row sum of |M|, |x| and |b|, for the normwise error.
    A count, not a maximum, decides: an atomic maximum does not carry NaN.
    Counts and maxima are two arrays (two parts of one buffer) so that the
    kernel compiles in Warp's deterministic mode, which refuses an array
    that takes both atomic additions and atomic maxima."""
    i, j = wp.tid()
    o = j * n
    r = -b[o + i]
    s = wp.abs(b[o + i])
    m = wp.float64(0.0)
    for k in range(indptr[i], indptr[i + 1]):
        v = values[k]
        xv = x[o + indices[k]]
        r += v * xv
        s += wp.abs(v) * wp.abs(xv)
        m += wp.abs(v)
    r = wp.abs(r)
    finite = wp.isfinite(r) and wp.isfinite(s)
    if not finite:
        wp.atomic_add(counts, 0, wp.float64(1.0))
        wp.atomic_add(counts, 2, wp.float64(1.0))
    elif rowwise != 0 and not (r <= tol * s):
        wp.atomic_add(counts, 0, wp.float64(1.0))
    elif rowwise != 0 and not (r <= near * s):
        wp.atomic_add(counts, 1, wp.float64(1.0))
    if finite and s > wp.float64(0.0):
        wp.atomic_max(maxima, 0, r / s)
    wp.atomic_max(maxima, 1 + 4 * j, r)
    wp.atomic_max(maxima, 2 + 4 * j, m)
    wp.atomic_max(maxima, 3 + 4 * j, wp.abs(x[o + i]))
    wp.atomic_max(maxima, 4 + 4 * j, wp.abs(b[o + i]))


def _view(a, dtype, device):
    """A Warp array on the memory of a contiguous CuPy array, without a copy."""
    return wp.array(ptr=a.data.ptr, dtype=dtype, shape=(a.size,), device=device)


def _views(owner, matrix):
    """(matrix, indptr, indices, data): Warp views of a CuPy CSR matrix of
    the solver object `owner`, kept in `owner._check_views`. The views live
    as long as the solver's arrays: the values are rewritten in place at
    every factorization, the pattern at a new plan."""
    views = owner._check_views.get(id(matrix))
    if views is None or views[0] is not matrix:
        views = (
            matrix,
            _view(matrix.indptr, wp.int32, owner.device),
            _view(matrix.indices, wp.int32, owner.device),
            _view(matrix.data, wp.float64, owner.device),
        )
        owner._check_views[id(matrix)] = views
    return views


#: Sweeps of the equilibration in `scale_held`.
SCALE_SWEEPS = 4


@wp.kernel(enable_backward=False)
def _row_scale(
    indptr: wp.array(dtype=wp.int32),
    values: wp.array(dtype=wp.float64),
    step: wp.array(dtype=wp.float64),
    scale: wp.array(dtype=wp.float64),
):
    """One sweep, row i: step_i = 1 / sqrt(max_j |m_ij|), or 1 where that
    maximum is zero or not finite (a row of NaN stays NaN, for the backward
    error test to refuse); the scaling so far is multiplied by it."""
    i = wp.tid()
    m = wp.float64(0.0)
    for k in range(indptr[i], indptr[i + 1]):
        m = wp.max(m, wp.abs(values[k]))
    t = wp.float64(1.0)
    if wp.isfinite(m) and m > wp.float64(0.0):
        t = wp.float64(1.0) / wp.sqrt(m)
    step[i] = t
    scale[i] = scale[i] * t


@wp.kernel(enable_backward=False)
def _apply_scale(
    rows: wp.array(dtype=wp.int32),
    indices: wp.array(dtype=wp.int32),
    scale: wp.array(dtype=wp.float64),
    values: wp.array(dtype=wp.float64),
):
    """m_ij = s_i m_ij s_j, in place, for the stored entry k (row i =
    rows[k]): one thread per entry, so that neighbouring threads write
    neighbouring values (one thread per row took 1.1 ms against 0.09 ms for
    `_row_scale` on a valve of 2.4 million entries)."""
    k = wp.tid()
    values[k] = values[k] * scale[rows[k]] * scale[indices[k]]


def scale_held(owner, matrix) -> None:
    """Scale the matrix about to be factored, in place, to S M S with
    S = diag(s), and keep s in `owner.scale` (a CuPy array) for the solves:
    x of M x = b is s y, with y of (S M S) y = s b.

    s is built in SCALE_SWEEPS sweeps of a symmetric equilibration in the
    max norm (Ruiz, "A scaling algorithm to equilibrate both rows and
    columns norms in matrices", RAL-TR-2001-034, 2001, here with one scaling
    for rows and columns): each sweep scales row and column i of the
    current matrix by 1 / sqrt of its row's largest entry, and s is the
    product of the sweeps. One sweep makes every row's largest entry 1 only
    where it sits on the diagonal; an unknown scaled by d and coupled to
    others keeps a diagonal near d after one sweep, and the sweeps bring it
    toward 1. Measured (thin-shell tangent, 630 unknowns, matching off): one
    sweep left a coupled unknown scaled by 1e-14 or less, or by 1e12 or
    more, solved wrong; four
    sweeps solved every case from 1e-30 to 1e20, and random scalings of
    each unknown between 1e-10 and 1e10, with the smallest scaled diagonal
    2.9e-4.

    Why: with cuDSS's matching off, a pivot below an absolute threshold
    (near 1e-13, measured) is perturbed, so a regular matrix whose rows are
    small, by its units or by one badly scaled unknown, is solved wrong (a
    tangent times 1e-10 already gave a row-wise error of 1.7e-5, times 1e-14
    573 perturbed pivots of 630). Scaled, the same matrices solve to
    round-off at any scale from 1e-24 to 1e12 (December 19, 2026, cuDSS
    1.0.0, Quadro RTX 8000). The row-wise backward error is the same for
    (S M S, s b, y) as for (M, b, s y), so `check` tests the scaled system
    the solver holds. With the matching on, cuDSS scales too, and this
    scaling comes first. FEBio leaves Pardiso's own scaling and matching at
    their defaults (NumCore/PardisoSolver.cpp)."""
    import cupy as cp

    t = time.perf_counter()
    n = matrix.shape[0]
    scale = getattr(owner, "scale", None)
    if scale is None or scale.shape[0] != n:
        scale = owner.scale = cp.empty(n, dtype=cp.float64)
        owner._scale_step = cp.empty(n, dtype=cp.float64)
        owner._scale_view = _view(scale, wp.float64, owner.device)
        owner._scale_step_view = _view(owner._scale_step, wp.float64, owner.device)
    scale.fill(1.0)
    views = _views(owner, matrix)
    rows = owner._check_views.get(("rows", id(matrix)))
    if rows is None or rows[0] is not matrix:
        # The row of every stored entry, once per pattern.
        r = cp.repeat(cp.arange(n, dtype=cp.int32), cp.diff(matrix.indptr).astype(cp.int64))
        rows = owner._check_views[("rows", id(matrix))] = (matrix, r, _view(r, wp.int32, owner.device))
    # The values and s were written by CuPy; the launches run on Warp's stream.
    cp.cuda.get_current_stream().synchronize()
    for _ in range(SCALE_SWEEPS):
        wp.launch(
            _row_scale,
            dim=n,
            inputs=[views[1], views[3]],
            outputs=[owner._scale_step_view, owner._scale_view],
            device=owner.device,
            record_tape=False,
        )
        wp.launch(
            _apply_scale,
            dim=matrix.nnz,
            inputs=[rows[2], views[2], owner._scale_step_view],
            outputs=[views[3]],
            device=owner.device,
            record_tape=False,
        )
    # cuDSS factors on CuPy's stream next.
    wp.synchronize_device(owner.device)
    STATS["scalings"] += 1
    STATS["seconds_scale"] += time.perf_counter() - t


def _measure(owner, matrix, X, B, rowwise: bool):
    """One launch of `_backward_error_rows` and one read to the host.
    Returns the host buffer (counts[0:3], then maxima; see the kernel) and
    the largest normwise error over the columns."""
    n = matrix.shape[0]
    k = 1 if X.ndim == 1 else X.shape[1]
    device = owner.device
    views = _views(owner, matrix)
    out = owner._check_out.get(k)
    if out is None:
        out = owner._check_out[k] = wp.zeros(4 + 4 * k, dtype=wp.float64, device=device)
    else:
        out.zero_()
    x, b = X.ravel(order="F"), B.ravel(order="F")
    # X and B were written by CuPy (cuDSS's solve, the refinement or the
    # Krylov iteration), and the launch below runs on Warp's stream: wait for
    # CuPy's first.
    import cupy as cp

    cp.cuda.get_current_stream().synchronize()
    wp.launch(
        _backward_error_rows,
        dim=(n, k),
        inputs=[n, views[1], views[2], views[3], _view(x, wp.float64, device), _view(b, wp.float64, device)]
        + [wp.float64(ROWWISE_TOL), wp.float64(NEAR_TOL), int(rowwise)],
        outputs=[out[:3], out[3:]],
        device=device,
    )
    host = out.numpy()  # the one read to the host: counts[0:3], then maxima
    normwise = 0.0
    for j in range(k):
        rmax, mmax, xmax, bmax = host[4 + 4 * j : 8 + 4 * j]
        bound = mmax * xmax + bmax
        normwise = max(normwise, rmax / bound if bound > 0.0 else (0.0 if rmax == 0.0 else float("inf")))
    return host, normwise


def check(owner, matrix, X, B, rowwise: bool = True, refine: bool = True) -> float:
    """The backward error test of a solution X of `matrix` X = B (`ROWWISE_TOL`).

    A finite X with a row above NEAR_TOL (failing, or a near miss) is
    refined once in place on the factors `owner.solver` holds,
    X += M^-1 (B - M X), all columns at once, and tested again (the
    substitution of the refinement is not itself tested). A non-finite X is
    not refined.

    Args:
        owner: The solver object (CudssSolver or cudss_reuse.PaddedCudssSolver);
            it keeps the Warp views of the matrix and the output buffers.
        matrix: The CuPy CSR matrix (int32 indices) that X is tested against:
            for a direct back-solve the one whose factors the solver holds.
        X, B: CuPy arrays of shape (n,) or (n, k), column-major. X may be
            changed in place by the refinement.
        rowwise: False tests only that every residual and bound is finite
            (the caller then tests the returned normwise error itself), and
            does not refine.
        refine: False tests X as it is, without the refinement (for tests
            of the threshold itself).

    Returns:
        The largest normwise error ||M x - b|| / (||M|| ||x|| + ||b||) over
        the columns of the X accepted (infinity norms; 0 where both are 0).

    Raises CudssNumericalError when a row fails (after the refinement, for a
    finite X). One launch over (row, column) and one read to the host, and
    two of each and a substitution where X is refined: the read a back-solve
    already made to test the solution for finiteness, which this replaces.
    """
    t = time.perf_counter()
    n = matrix.shape[0]
    k = 1 if X.ndim == 1 else X.shape[1]
    host, normwise = _measure(owner, matrix, X, B, rowwise)
    refined = False
    if (host[0] > 0 or host[1] > 0) and rowwise and refine and host[2] == 0:
        # Finite, and failing or a near miss: one step of iterative
        # refinement, as Pardiso's in FEBio (ROWWISE_TOL, NEAR_TOL).
        import cupy as cp

        before = float(host[3])
        R = cp.asfortranarray((B - matrix @ X).reshape(n, k, order="F"))
        DX = _cudss_backend.solve_columns(owner.solver, R)
        X += DX.reshape(X.shape, order="F")
        STATS["refined_solves"] += 1
        STATS["refined_columns"] += k
        STATS["refined_rowwise_max"] = max(STATS["refined_rowwise_max"], before)
        refined = True
        host, normwise = _measure(owner, matrix, X, B, rowwise)
    STATS["checked_columns"] += k
    if host[0] == 0:
        if rowwise:  # of the direct solves only; a Krylov solution is held normwise
            STATS["near_misses"] += int(host[1])
            STATS["rowwise_max"] = max(STATS["rowwise_max"], float(host[3]))
        if normwise == normwise:  # not NaN
            STATS["normwise_max"] = max(STATS["normwise_max"], normwise)
    STATS["seconds_check"] += time.perf_counter() - t
    if host[0] > 0:
        STATS["check_failures"] += 1
        raise CudssNumericalError(
            f"cuDSS's solution fails the backward error test in {int(host[0])} of {n * k} rows"
            + (" after one step of refinement" if refined else "")
            + f", {int(host[2])} of them not finite (largest finite row-wise error {host[3]:.3g}, "
            f"limit {ROWWISE_TOL:g})"
            if rowwise
            else f"the solution is not finite in {int(host[2])} of {n * k} rows"
        )
    return normwise


def count_pivots(solver) -> None:
    """After a factorization: cuDSS's count of perturbed pivots (npivots).
    Above zero it is counted and warned of, and does not raise: whether the
    solution is used is the backward error test's to say (`check`). Measured
    (December 19, 2026, cuDSS 1.0.0): factorizations with one perturbed pivot gave
    solutions with row-wise errors of 2e-16; those with three, on matrices
    with zero rows, failed the test."""
    npivots = int(solver.factorization_info.npivots)
    if npivots > 0:
        STATS["perturbed_factorizations"] += 1
        STATS["npivots_max"] = max(STATS["npivots_max"], npivots)
        warnings.warn(
            f"cuDSS perturbed {npivots} pivot(s) in a factorization; its solutions are kept only if they pass "
            "the backward error test",
            CudssPivotWarning,
            stacklevel=3,
        )


def pin_settings(solver, reordering: str | None = None, host_threads: int | None = None) -> None:
    """Set every cuDSS setting of an nvmath DirectSolver (SETTINGS, the
    matching MATCHING, the deterministic mode with DETERMINISTIC), before
    its analysis. `reordering` (a name of ReorderingAlg) and `host_threads`
    replace the reordering and cuDSS's host threads where given
    (cudss_reuse.REORDERING, HOST_THREADS)."""
    bindings = _cudss_backend._bindings()
    names = [m.name for m in bindings.MatchingAlg]
    if MATCHING not in names:
        raise ValueError(f"cudss.MATCHING is {MATCHING!r}; it is one of {', '.join(names)}")
    values = dict(SETTINGS, MATCHING_ALG=int(bindings.MatchingAlg[MATCHING]))
    if reordering is not None:
        values["REORDERING_ALG"] = int(bindings.ReorderingAlg[reordering])
    if host_threads is not None:
        values["HOST_NTHREADS"] = host_threads
    if DETERMINISTIC:
        values["DETERMINISTIC_MODE"] = 1
    for name, value in values.items():
        _cudss_backend.set_config(solver, name, value)


def solve_columns(owner, rows_in, rows_out, chunk: int = 0) -> None:
    """rows_out[j] = A^-1 rows_in[j] for every row j, on the factors the
    solver object `owner` holds (its nvmath DirectSolver `owner.solver`, and
    `owner.held()`, the matrix those factors are of): CuPy arrays (k, m), one
    right-hand side per row. At most `chunk` columns per call of cuDSS (0:
    all k in one), and one at a time in the deterministic mode, which takes
    one right-hand side only. Every call's columns pass the backward error
    test (`check`), on the scaled system the solver holds (`scale_held`).
    Shared by CudssSolver and cudss_reuse.PaddedCudssSolver."""
    import cupy as cp

    global _said_one_column  # noqa: PLW0603
    k = rows_in.shape[0]
    if DETERMINISTIC:
        chunk = 1
        if not _said_one_column and k > 1:
            _said_one_column = True
            warnings.warn(
                "cuDSS's deterministic mode takes one right-hand side at a time: back_solve_many solves "
                f"its {k} right-hand sides one after the other",
                stacklevel=3,
            )
    chunk = chunk or k
    for start in range(0, k, chunk):
        stop = min(start + chunk, k)
        # The solver holds S M S (`scale_held`): Y of (S M S) Y = S B, X = S Y.
        B = cp.asfortranarray(rows_in[start:stop].T * owner.scale[:, None])
        Y = _cudss_backend.solve_columns(owner.solver, B)
        check(owner, owner.held(), Y, B)
        rows_out[start:stop] = (Y * owner.scale[:, None]).T


def discard(solver, solvers: dict) -> None:
    """Drop `solver` from the cache `solvers` (this module's or
    cudss_reuse.py's) and free it: what is done with a solver whose
    factorization or solve has failed, so that the next call makes a new one
    with an analysis of its own.

    With the matching on (AUTO; MATCHING) cuDSS's analysis reads the values
    of the matrix it is made with, not only its pattern. A solver analysed on a singular matrix was measured to
    return a non-finite solution for every later regular matrix of the same
    pattern, while a new solver solved that matrix to round-off (Handoff
    BH1, December 2026: `ch_truss_rest_length` with every chord slack, then
    with its chords taut; tests/test_cudss_failure.py). So a failure is not
    left in the cache to be met again by the next model or by the retry of
    the time step. Factors handed out from the solver are refused after
    this (generation -1)."""
    for key, kept in list(solvers.items()):
        if kept is solver:
            del solvers[key]
    solver.generation = -1
    solver.close()


@contextlib.contextmanager
def discarded_on_failure(solver, solvers: dict):
    """Run the block; if it raises, `discard` the solver and pass the error on."""
    try:
        yield
    except Exception:
        discard(solver, solvers)
        raise


class CudssUnavailable(RuntimeError):
    """cuDSS cannot be used here: not installed, or not a CUDA device."""


class CudssNumericalError(RuntimeError):
    """cuDSS ran and did not produce a usable solution."""


def _modules():
    try:
        import cupy as cp
        import cupyx.scipy.sparse as csp
        import nvmath.sparse.advanced as nsa
    except ImportError as err:
        from .warp_linear import INSTALL_CUDSS

        raise CudssUnavailable(
            'the "cudss" linear solver needs nvmath-python and CuPy, which are not installed: ' + INSTALL_CUDSS
        ) from err
    return cp, csp, nsa


def check_installed() -> None:
    """Raise CudssUnavailable if nvmath-python or CuPy is not installed.
    Looks for the packages without importing them, so it costs nothing
    before a model is built (warp_linear.check_available)."""
    import importlib.util

    if importlib.util.find_spec("nvmath") is None or importlib.util.find_spec("cupy") is None:
        _modules()


def _threading_layer():
    """Path of cuDSS's OpenMP threading layer, which its wheel ships, or None.
    cuDSS uses it for the host part of the analysis (reordering); without it
    that part runs on one thread and nvmath warns at every analysis."""
    import glob
    import os
    import sys

    found = glob.glob(
        os.path.join(
            sys.prefix, "lib", "python3*", "site-packages", "nvidia", "cu1*", "lib", "libcudss_mtlayer_gomp.so*"
        )
    )
    return found[0] if found else None


def _csr_pattern(cp, A):
    """Scalar CSR index arrays of a BSR matrix with 3x3 blocks, and the map
    that gathers its value buffer into CSR order. All on the device."""
    n = A.nrow
    nnz = A.nnz_sync()
    off = cp.asarray(A.offsets)[: n + 1].astype(cp.int64)
    col = cp.asarray(A.columns)[:nnz]
    per_row = off[1:] - off[:-1]
    block_row = cp.repeat(cp.arange(n, dtype=cp.int64), per_row.get().tolist())
    local = cp.arange(nnz, dtype=cp.int64) - off[block_row]
    i = cp.arange(3, dtype=cp.int64)
    # Entry (block k, row i, column j) goes to
    # 9 off[r] + i * 3 * blocks_in_row[r] + 3 * local + j.
    dest = (
        (9 * off[block_row])[:, None, None]
        + i[None, :, None] * 3 * per_row[block_row][:, None, None]
        + 3 * local[:, None, None]
        + i[None, None, :]
    ).reshape(-1)
    gather = cp.empty(9 * nnz, dtype=cp.int64)
    gather[dest] = cp.arange(9 * nnz, dtype=cp.int64)
    indices = cp.empty(9 * nnz, dtype=cp.int32)
    columns = 3 * col[:, None, None] + cp.arange(3, dtype=cp.int32)[None, None, :] + cp.zeros((1, 3, 1), cp.int32)
    indices[dest] = columns.reshape(-1).astype(cp.int32)
    indptr = cp.zeros(3 * n + 1, dtype=cp.int32)
    indptr[1:] = cp.cumsum(cp.repeat(3 * per_row, 3)).astype(cp.int32)
    return indptr, indices, gather, nnz


class CudssSolver:
    """Analysis once for one BSR matrix whose pattern does not change, then
    `factor(A)` for new values and `back_solve(b)` for each right-hand side
    (FEBio: LinearSolver::Factor and BackSolve); `solve` is the two in one.

    The solver is made for one vector, and `back_solve_many` solves any
    number of right-hand sides on the same factors, in one call of cuDSS's
    solve phase (_cudss_backend.solve_columns). So Newton's solves and a
    matrix right-hand side, as the forward sensitivities have, share one
    analysis and one set of factors.

    Args:
        A: The BSR matrix whose pattern is analysed.
    """

    def __init__(self, A):
        cp, csp, nsa = _modules()
        if not A.values.device.is_cuda:
            raise CudssUnavailable('the "cudss" linear solver runs on a CUDA device')
        self.cp = cp
        self.n = A.nrow
        self.device = A.values.device
        # The backward error test's Warp views and output buffers (`check`).
        self._check_views, self._check_out = {}, {}
        # The scaling of the matrix factored (`scale_held`), set before the
        # analysis and again by each `factor`.
        self.scale = None
        with cp.cuda.Device(self.device.ordinal):
            indptr, indices, self.gather, self.nnz = _csr_pattern(cp, A)
            # The block pattern, kept to recognise the same pattern in a
            # matrix that lives in other buffers.
            self.offsets = cp.asarray(A.offsets)[: self.n + 1].copy()
            self.columns = cp.asarray(A.columns)[: self.nnz].copy()
            data = cp.asarray(A.values).reshape(-1)[self.gather]
            self.matrix = csp.csr_matrix((data, indices, indptr), shape=(3 * self.n, 3 * self.n))
            self.rhs = cp.zeros(3 * self.n, dtype=cp.float64)
            # The analysis reads the values (the matching's permutation and
            # scaling are computed there and kept for every factorization),
            # so it sees the matrix as it will be factored: S M S.
            scale_held(self, self.matrix)
            options = nsa.DirectSolverOptions(
                sparse_system_type=nsa.DirectSolverMatrixType.GENERAL,
                blocking=True,
                multithreading_lib=_threading_layer(),
            )
            self.solver = nsa.DirectSolver(self.matrix, self.rhs, options=options, execution=nsa.ExecutionCUDA())
            pin_settings(self.solver)
            t = time.perf_counter()
            self.solver.plan()
            cp.cuda.Stream.null.synchronize()
            STATS["analyses"] += 1
            STATS["seconds_analysis"] += time.perf_counter() - t
        #: Counts the factorizations: what tells one set of factors from the next.
        self.generation = 0

    def held(self):
        """The CSR matrix whose factors the solver holds, S M S (rewritten in
        place and scaled by each `factor`; `scale_held`)."""
        return self.matrix

    def same_pattern(self, A) -> bool:
        cp = self.cp
        if A.nrow != self.n or A.nnz_sync() != self.nnz:
            return False
        with cp.cuda.Device(self.device.ordinal):
            return bool(
                cp.array_equal(cp.asarray(A.offsets)[: self.n + 1], self.offsets)
                and cp.array_equal(cp.asarray(A.columns)[: self.nnz], self.columns)
            )

    def factor(self, A) -> int:
        """Factor A, which has the pattern of the analysis. The factors stay
        until the next call. Returns their generation number."""
        cp = self.cp
        wp.synchronize_device(self.device)
        with cp.cuda.Device(self.device.ordinal), discarded_on_failure(self, _SOLVERS):
            # New values into the buffer the solver was planned with.
            self.matrix.data[...] = cp.asarray(A.values).reshape(-1)[self.gather]
            scale_held(self, self.matrix)
            self.solver.factorize()
            cp.cuda.Stream.null.synchronize()
            count_pivots(self.solver)
        self.generation += 1
        return self.generation

    def back_solve(self, b: wp.array) -> wp.array:
        """x with A x = b for the A last factored. A solution that fails the
        backward error test (`check`), NaN and infinity included, raises
        CudssNumericalError, and the solver is dropped (`discard`)."""
        cp = self.cp
        wp.synchronize_device(self.device)
        with cp.cuda.Device(self.device.ordinal), discarded_on_failure(self, _SOLVERS):
            # The solver holds S M S (`scale_held`): y of (S M S) y = s b, x = s y.
            self.rhs[...] = cp.asarray(b).reshape(-1) * self.scale
            y = self.solver.solve()
            check(self, self.matrix, y, self.rhs)
            out = wp.empty(self.n, dtype=wp.vec3d, device=self.device)
            cp.asarray(out).reshape(-1)[...] = y * self.scale
            cp.cuda.Stream.null.synchronize()
        return out

    def back_solve_many(self, B: wp.array, chunk: int = 0) -> wp.array:
        """X with A X = B for the A last factored; B and X of shape
        (k, n) vec3d, one right-hand side per row. All k in one call of
        cuDSS's solve phase, or at most `chunk` per call where that is
        above zero (a bound on the memory of the solve)."""
        cp = self.cp
        k = B.shape[0]
        wp.synchronize_device(self.device)
        out = wp.empty((k, self.n), dtype=wp.vec3d, device=self.device)
        with cp.cuda.Device(self.device.ordinal), discarded_on_failure(self, _SOLVERS):
            solve_columns(self, cp.asarray(B).reshape(k, 3 * self.n), cp.asarray(out).reshape(k, 3 * self.n), chunk)
        return out

    def solve(self, A, b: wp.array) -> wp.array:
        self.factor(A)
        return self.back_solve(b)

    def close(self) -> None:
        self.solver.free()
        # The pattern arrays go with the analysis; a holder of old factors
        # only reads `generation`, so it need not keep them.
        self.matrix = self.rhs = self.gather = self.offsets = self.columns = self.scale = None
        # The views of the scaling point at memory freed with it.
        self._scale_view = self._scale_step = self._scale_step_view = None
        self._check_views, self._check_out = {}, {}
        # CuPy's pool keeps the blocks freed here, and the arrays of a new
        # pattern of another size cannot reuse them: with an analysis at
        # nearly every reformation the pool otherwise takes the card while
        # Warp's own allocations fail (docs/design/linear_solve.md, "CuPy's
        # pool and a pattern that changes size"). The pool is per device.
        with self.cp.cuda.Device(self.device.ordinal):
            self.cp.get_default_memory_pool().free_all_blocks()


# One solver, with its analysis, per size of system. A structural matrix
# keeps its pattern for the life of a System, so the analysis is done once.
# With contact the pattern follows the pairs: the analysis is then repeated
# whenever the pattern differs from the last one, and only then. A solver
# whose factorization or solve fails leaves the cache (`discard`).
_SOLVERS: dict = {}


def solver_for(A) -> CudssSolver:
    """The solver for the device and size of A, with an analysis of A's
    pattern: the one at hand while the pattern stays, a new one otherwise.
    It serves one vector and any number of columns alike. A solver is kept
    per setting it was made with as well (MATCHING, DETERMINISTIC), so that
    one made with other settings is not handed out (appended to the key:
    warp_linear.drop_cudss_solvers reads its first two entries)."""
    key = (A.values.device.alias, A.nrow, MATCHING, DETERMINISTIC)
    solver = _SOLVERS.get(key)
    if solver is None or not solver.same_pattern(A):
        if solver is not None:
            del _SOLVERS[key]  # first, so a failed analysis leaves no closed solver behind
            # Factors handed out from the old solver are no longer valid.
            solver.generation = -1
            solver.close()
        solver = _SOLVERS[key] = CudssSolver(A)
    return solver


def reset() -> None:
    """Forget every solver and zero the counters (for tests and measurements)."""
    for solver in _SOLVERS.values():
        solver.generation = -1  # factors handed out are no longer valid
        solver.close()
    _SOLVERS.clear()
    reset_stats()
    global _said_one_column  # noqa: PLW0603
    _said_one_column = False


def solve(A, b: wp.array) -> wp.array:
    """Solve A x = b with cuDSS, reusing the analysis while the pattern stays."""
    return solver_for(A).solve(A, b)
