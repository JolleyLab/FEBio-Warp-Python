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

#: Set once the one-column path of the deterministic mode has been reported.
_said_one_column = False

#: Counters, for measurements: analyses (reordering and symbolic
#: factorization) by CudssSolver, and the seconds in them.
STATS = {"analyses": 0, "seconds_analysis": 0.0}


def reset_stats() -> None:
    STATS["analyses"], STATS["seconds_analysis"] = 0, 0.0


def set_deterministic(solver) -> None:
    """Switch an nvmath DirectSolver to cuDSS's deterministic mode, before
    its analysis (_cudss_backend.set_config)."""
    _cudss_backend.set_config(solver, "DETERMINISTIC_MODE", 1)


def solve_columns(solver, rows_in, rows_out, chunk: int = 0) -> None:
    """rows_out[j] = A^-1 rows_in[j] for every row j, on the factors an
    nvmath DirectSolver holds: CuPy arrays (k, m), one right-hand side per
    row. At most `chunk` columns per call of cuDSS (0: all k in one), and one
    at a time in the deterministic mode, which takes one right-hand side
    only. Shared by CudssSolver and cudss_reuse.PaddedCudssSolver."""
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
        X = _cudss_backend.solve_columns(solver, cp.asfortranarray(rows_in[start:stop].T))
        if not bool(cp.isfinite(X).all()):
            raise CudssNumericalError("cuDSS returned a non-finite solution")
        rows_out[start:stop] = X.T


def discard(solver, solvers: dict) -> None:
    """Drop `solver` from the cache `solvers` (this module's or
    cudss_reuse.py's) and free it: what is done with a solver whose
    factorization or solve has failed, so that the next call makes a new one
    with an analysis of its own.

    cuDSS's analysis reads the values of the matrix it is made with, not
    only its pattern. A solver analysed on a singular matrix was measured to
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
        with cp.cuda.Device(self.device.ordinal):
            indptr, indices, self.gather, self.nnz = _csr_pattern(cp, A)
            # The block pattern, kept to recognise the same pattern in a
            # matrix that lives in other buffers.
            self.offsets = cp.asarray(A.offsets)[: self.n + 1].copy()
            self.columns = cp.asarray(A.columns)[: self.nnz].copy()
            data = cp.asarray(A.values).reshape(-1)[self.gather]
            self.matrix = csp.csr_matrix((data, indices, indptr), shape=(3 * self.n, 3 * self.n))
            self.rhs = cp.zeros(3 * self.n, dtype=cp.float64)
            options = nsa.DirectSolverOptions(
                sparse_system_type=nsa.DirectSolverMatrixType.GENERAL,
                blocking=True,
                multithreading_lib=_threading_layer(),
            )
            self.solver = nsa.DirectSolver(self.matrix, self.rhs, options=options, execution=nsa.ExecutionCUDA())
            if DETERMINISTIC:
                set_deterministic(self.solver)
            t = time.perf_counter()
            self.solver.plan()
            cp.cuda.Stream.null.synchronize()
            STATS["analyses"] += 1
            STATS["seconds_analysis"] += time.perf_counter() - t
        #: Counts the factorizations: what tells one set of factors from the next.
        self.generation = 0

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
            self.solver.factorize()
            cp.cuda.Stream.null.synchronize()
        self.generation += 1
        return self.generation

    def back_solve(self, b: wp.array) -> wp.array:
        """x with A x = b for the A last factored. A solution that is not
        finite raises CudssNumericalError, and the solver is dropped
        (`discard`)."""
        cp = self.cp
        wp.synchronize_device(self.device)
        with cp.cuda.Device(self.device.ordinal), discarded_on_failure(self, _SOLVERS):
            self.rhs[...] = cp.asarray(b).reshape(-1)
            x = self.solver.solve()
            if not bool(cp.isfinite(x).all()):
                raise CudssNumericalError("cuDSS returned a non-finite solution")
            out = wp.empty(self.n, dtype=wp.vec3d, device=self.device)
            cp.asarray(out).reshape(-1)[...] = x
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
            solve_columns(
                self.solver, cp.asarray(B).reshape(k, 3 * self.n), cp.asarray(out).reshape(k, 3 * self.n), chunk
            )
        return out

    def solve(self, A, b: wp.array) -> wp.array:
        self.factor(A)
        return self.back_solve(b)

    def close(self) -> None:
        self.solver.free()
        # The pattern arrays go with the analysis; a holder of old factors
        # only reads `generation`, so it need not keep them.
        self.matrix = self.rhs = self.gather = self.offsets = self.columns = None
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
    It serves one vector and any number of columns alike."""
    key = (A.values.device.alias, A.nrow)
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
