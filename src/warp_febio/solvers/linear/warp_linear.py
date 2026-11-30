"""Linear solve of the constrained block system.

TEMPLATE (run path draft, November 2026). Structure for discussion, not final.

FEBio counterpart: LinearSolver (Pardiso, skyline, FGMRES, ...) in NumCore.

Two forms of one call, so the choice of solver stays out of the Newton loop:
`solve(A, b, method)`, and the same in FEBio's two parts, `factor(A, method)`
followed by any number of `back_solve(b)` on what it returns (FEBio:
LinearSolver::Factor and LinearSolver::BackSolve). The second form is what a
quasi-Newton strategy needs, which solves many right-hand sides with the
factors of one tangent (solvers/nonlinear/newton.py). What is here
is what Warp 1.19 provides (warp.optim.linear: CG, BiCGSTAB, GMRES with a
diagonal preconditioner, all on the device), a direct solve on the host
("direct": the sparse LU where SciPy is installed, a dense solve without
it), the sparse LU by name ("sparse", SciPy)
and, where nvmath-python is installed, a sparse direct solve on the device
with NVIDIA cuDSS ("cudss", cudss.py). The interface does not assume
symmetry: the verification note records that the open device and dilation
models give a non-symmetric stiffness.
"""

from __future__ import annotations

import importlib.util
import time

import numpy as np
import warp as wp
import warp.optim.linear

from ...assembly.system import SolveError

METHODS = ("cg", "bicgstab", "gmres", "direct", "sparse", "cudss", "cudss-padded", "cudss-reuse")
# Unknowns above which "direct" uses the sparse LU instead of a dense matrix,
# where SciPy is installed. Zero: always. The dense solve goes through the
# threaded BLAS of NumPy, which on a machine with many cores and no thread
# limit set can take a minute for a matrix of a few hundred unknowns that the
# sparse LU solves in milliseconds (measured on 28 cores, November 28, 2026:
# a run of 2 s took more than 120 s). The dense solve remains for machines
# without SciPy, and for the checks that ask for it by size.
DENSE_LIMIT = 0

#: Counters of `factor` and `back_solve`, for measurements: how many of each,
#: and the seconds spent in them. On a CUDA device the seconds include a wait
#: for the device, so that they are those of the work and not of its launch.
STATS = {"factorizations": 0, "back_solves": 0, "seconds_factor": 0.0, "seconds_back_solve": 0.0}


def reset_stats() -> None:
    for k, value in STATS.items():
        STATS[k] = 0 if isinstance(value, int) else 0.0


def dense(A) -> np.ndarray:
    """Host dense copy of a BSR matrix with 3x3 blocks. For checks only."""
    n = A.nrow
    nnz = A.nnz_sync()
    offsets = A.offsets.numpy()[: n + 1]
    cols = A.columns.numpy()[:nnz]
    vals = A.values.numpy()[:nnz]  # (nnz, 3, 3)
    rows = np.repeat(np.arange(n), np.diff(offsets))
    K = np.zeros((n, 3, A.ncol, 3))
    np.add.at(K, (rows, slice(None), cols, slice(None)), vals)
    return K.reshape(3 * n, 3 * A.ncol)


def sparse_host_factor(A):
    """The sparse LU of A on the host (SciPy SuperLU), for models too large
    for the dense check solve on machines without cuDSS. Returns SciPy's
    factor object, whose `solve` takes and returns host arrays."""
    try:
        import scipy.sparse
        import scipy.sparse.linalg
    except ImportError as err:
        raise ImportError('the "sparse" linear solver needs SciPy, which is not installed') from err

    n = A.nrow
    nnz = A.nnz_sync()
    matrix = scipy.sparse.bsr_matrix(
        (A.values.numpy()[:nnz], A.columns.numpy()[:nnz], A.offsets.numpy()[: n + 1]), shape=(3 * n, 3 * A.ncol)
    ).tocsc()
    # The pattern of a tangent is symmetric (blocks couple node pairs both
    # ways), so the minimum degree ordering of A + A^T fits it. SuperLU's
    # default, COLAMD, is meant for unsymmetric patterns and gave four times
    # the fill on a valve model: 9.6 s against 0.73 s for one solve of the
    # open mitral input (44,646 unknowns), the same solution to 1e-14.
    return scipy.sparse.linalg.splu(matrix, permc_spec="MMD_AT_PLUS_A")


def sparse_host_solve(A, b: wp.array) -> np.ndarray:
    """A x = b by the sparse LU on the host. Returns a host array."""
    return sparse_host_factor(A).solve(b.numpy().reshape(-1))


# ---------------------------------------------------------------------------
# factor, then back_solve


class Factors:
    """What `factor` returns: the factors of one matrix, or what stands in
    for them, with `back_solve(b)` for any number of right-hand sides.

    FEBio counterpart: a LinearSolver between Factor and the next Factor.
    `iterations` is the count of the last `back_solve`: 1 for a direct
    method, the Krylov iterations for an iterative one.
    """

    iterations = 1

    def back_solve(self, b: wp.array) -> wp.array:
        """x with A x = b, for the A that was factored; x and b are vec3d
        arrays on the device of A. Raises SolveError where the solve fails
        numerically."""
        t = time.perf_counter()
        x = self._back_solve(b)
        if b.device.is_cuda:
            wp.synchronize_device(b.device)
        STATS["back_solves"] += 1
        STATS["seconds_back_solve"] += time.perf_counter() - t
        return x

    def _back_solve(self, b: wp.array) -> wp.array:
        raise NotImplementedError

    def back_solve_many(self, B: wp.array) -> wp.array:
        """X with A X = B for several right-hand sides at once.

        B and X are two-dimensional vec3d arrays on the device of A, one
        right-hand side per row: shape (k, n_entries). A direct method does
        the k substitutions in one call where its library takes a matrix
        right-hand side (SciPy's SuperLU on the host; cuDSS when the factors
        were made with `factor(..., columns=...)`); the other methods solve
        the rows one after the other, which gives the same answer.

        FEBio counterpart: none in LinearSolver, whose BackSolve takes one
        vector; Pardiso itself takes several (its `nrhs`).
        """
        if B.ndim != 2:
            raise ValueError("back_solve_many takes a two-dimensional array, one right-hand side per row")
        t = time.perf_counter()
        X = self._back_solve_many(B)
        if B.device.is_cuda:
            wp.synchronize_device(B.device)
        STATS["back_solves"] += B.shape[0]
        STATS["seconds_back_solve"] += time.perf_counter() - t
        return X

    def _back_solve_many(self, B: wp.array) -> wp.array:
        # Row by row: what a method without a matrix right-hand side does.
        X = wp.empty(B.shape, dtype=wp.vec3d, device=B.device)
        for j in range(B.shape[0]):
            wp.copy(X[j], self._back_solve(B[j].contiguous()))
        return X


class _HostFactors(Factors):
    """The sparse LU on the host (SciPy), or without SciPy the dense matrix
    itself, which is then solved anew for each right-hand side: NumPy alone
    has no factor object, and that path is for small checks."""

    def __init__(self, A, method: str):
        self.method = method
        try:
            self.lu = sparse_host_factor(A) if method == "sparse" else None
        except RuntimeError as err:  # SuperLU: exactly singular
            raise SolveError(f"the sparse direct solve failed: {err}") from err
        self.dense = dense(A) if method == "direct" else None

    def _back_solve(self, b):
        rhs = b.numpy().reshape(-1)
        if self.lu is not None:
            x = self.lu.solve(rhs)
            if not np.isfinite(x).all():
                raise SolveError("the sparse direct solve returned a non-finite solution")
        else:
            try:
                x = np.linalg.solve(self.dense, rhs)
            except np.linalg.LinAlgError as err:
                raise SolveError(f"the dense direct solve failed: {err}") from err
        return wp.array(x.reshape(-1, 3), dtype=wp.vec3d, device=b.device)

    def _back_solve_many(self, B):
        # SuperLU and LAPACK take a matrix right-hand side, one column each.
        k = B.shape[0]
        rhs = B.numpy().reshape(k, -1).T
        if self.lu is not None:
            X = self.lu.solve(np.asfortranarray(rhs))
            if not np.isfinite(X).all():
                raise SolveError("the sparse direct solve returned a non-finite solution")
        else:
            try:
                X = np.linalg.solve(self.dense, rhs)
            except np.linalg.LinAlgError as err:
                raise SolveError(f"the dense direct solve failed: {err}") from err
        return wp.array(np.ascontiguousarray(X.T).reshape(k, -1, 3), dtype=wp.vec3d, device=B.device)


class _KrylovFactors(Factors):
    """An iterative method has no factors: it keeps a copy of the matrix and
    its preconditioner and solves each right-hand side with them, as FEBio's
    iterative solvers do in BackSolve."""

    def __init__(self, A, method: str, tol: float):
        # A copy: the system refills its matrix in place at the next tangent.
        self.A = warp.sparse.bsr_copy(A)
        self.A.nnz_sync()
        self.method, self.tol = method, tol
        self.M = warp.optim.linear.preconditioner(self.A, "diag")

    def _back_solve(self, b):
        x, self.iterations = _krylov(self.A, b, self.method, self.tol, self.M)
        return x


class _CudssFactors(Factors):
    """Factors held by one of the cuDSS solvers (cudss.py, cudss_reuse.py).
    A solver holds the factors of one matrix at a time, per device and size
    of system, so these are valid until the next factorization there; a
    `back_solve` after that is refused."""

    def __init__(self, solver, A):
        from . import cudss

        self.solver, self.errors = solver, cudss.CudssNumericalError
        try:
            self.generation = solver.factor(A)
        except self.errors as err:
            raise SolveError(str(err)) from err

    def _back_solve(self, b):
        if self.solver.generation != self.generation:
            raise RuntimeError(
                "these cuDSS factors have been replaced by a later factorization on the same device and size of system"
            )
        try:
            return self.solver.back_solve(b)
        except self.errors as err:
            raise SolveError(str(err)) from err

    def _back_solve_many(self, B):
        if not hasattr(self.solver, "back_solve_many"):
            return super()._back_solve_many(B)  # the padded solvers: row by row
        if self.solver.generation != self.generation:
            raise RuntimeError(
                "these cuDSS factors have been replaced by a later factorization on the same device and size of system"
            )
        try:
            return self.solver.back_solve_many(B)
        except self.errors as err:
            raise SolveError(str(err)) from err


def factor(A, method: str = "direct", tol: float = 1e-13, columns: int = 0) -> Factors:
    """Factor A once, for `back_solve` on what is returned.

    FEBio counterpart: LinearSolver::Factor. The methods are those of
    `solve`. "cudss" analyses the pattern when it differs from the last one;
    "cudss-padded" and "cudss-reuse" factor on the pattern that only grows
    (cudss_reuse.py; the reuse of older factors by a Krylov solve belongs to
    `solve` and has no part here, where the caller decides when to factor).
    An iterative method keeps the matrix and solves in `back_solve`.

    columns: how many right-hand sides `back_solve_many` will be given at a
    time, or 0 for factors that are used one right-hand side at a time. Only
    "cudss" reads it: a cuDSS solver is set up for one shape of right-hand
    side (by our reading of nvmath-python 1.0.1, whose `reset_operands`
    refuses another shape), so factors for a matrix right-hand side are
    those of a solver of their own, with its own analysis. The other
    methods take any number of rows whatever was said here.

    Raises SolveError if the factorization fails numerically (a singular
    matrix), so that the time stepper can cut the step.
    """
    if method not in METHODS:
        raise ValueError(f"linear solver must be one of {METHODS}")
    t = time.perf_counter()
    if method in ("direct", "sparse"):
        if method == "direct" and 3 * A.nrow > DENSE_LIMIT and importlib.util.find_spec("scipy") is not None:
            method = "sparse"  # as in `solve`; see DENSE_LIMIT
        factors = _HostFactors(A, method)
    elif method == "cudss":
        from . import cudss

        factors = _CudssFactors(cudss.solver_for(A, columns), A)
    elif method in ("cudss-padded", "cudss-reuse"):
        from . import cudss_reuse

        factors = _CudssFactors(cudss_reuse.solver_for(A), A)
    else:
        factors = _KrylovFactors(A, method, tol)
    if A.values.device.is_cuda:
        wp.synchronize_device(A.values.device)
    STATS["factorizations"] += 1
    STATS["seconds_factor"] += time.perf_counter() - t
    return factors


def solve(A, b: wp.array, method: str = "direct", tol: float = 1e-13):
    """Solve A x = b. Returns (x, iterations); x and b are vec3d arrays."""
    if method not in METHODS:
        raise ValueError(f"linear solver must be one of {METHODS}")
    n = b.shape[0]
    if method == "direct" and 3 * n > DENSE_LIMIT and importlib.util.find_spec("scipy") is not None:
        # The same direct answer from the sparse LU on the host, where SciPy
        # is installed (it is not a dependency of the package); see
        # DENSE_LIMIT for why also for small models.
        method = "sparse"
    # A solve that fails numerically (a singular matrix, a non-finite result)
    # is a failed step: SolveError, so the time stepper can cut the step. A
    # method that is not installed is not: that error is passed on as it is.
    if method == "direct":
        try:
            x = np.linalg.solve(dense(A), b.numpy().reshape(-1))
        except np.linalg.LinAlgError as err:
            raise SolveError(f"the dense direct solve failed: {err}") from err
        return wp.array(x.reshape(n, 3), dtype=wp.vec3d, device=b.device), 1
    if method == "sparse":
        # Sparse LU on the host (SciPy). A direct solve for models beyond
        # the dense check solve; the matrix makes one round trip.
        try:
            x = sparse_host_solve(A, b)
        except RuntimeError as err:  # SuperLU: exactly singular
            raise SolveError(f"the sparse direct solve failed: {err}") from err
        if not np.isfinite(x).all():
            raise SolveError("the sparse direct solve returned a non-finite solution")
        return wp.array(x.reshape(n, 3), dtype=wp.vec3d, device=b.device), 1
    if method in ("cudss-padded", "cudss-reuse"):
        # cuDSS on a pattern that only grows, optionally reusing factors
        # across solves (cudss_reuse.py, beside cudss.py).
        from . import cudss, cudss_reuse

        try:
            return cudss_reuse.solve(A, b, reuse=method == "cudss-reuse"), 1
        except cudss.CudssNumericalError as err:
            raise SolveError(str(err)) from err
    if method == "cudss":
        # Sparse direct solve on the device (NVIDIA cuDSS, optional).
        from . import cudss

        try:
            return cudss.solve(A, b), 1
        except cudss.CudssNumericalError as err:
            raise SolveError(str(err)) from err
    return _krylov(A, b, method, tol, warp.optim.linear.preconditioner(A, "diag"))


def _krylov(A, b: wp.array, method: str, tol: float, M):
    """A x = b by one of Warp's Krylov solvers with preconditioner M."""
    n = b.shape[0]
    x = wp.zeros(n, dtype=wp.vec3d, device=b.device)
    bnorm = float(np.sqrt(wp.utils.array_inner(b, b)))
    if bnorm == 0.0:
        return x, 0
    solver = getattr(warp.optim.linear, method)
    iterations, error, atol = solver(
        A,
        b,
        x,
        tol=tol,
        maxiter=max(200, 60 * n),
        M=M,
        check_every=1,
        use_cuda_graph=False,
    )
    if not np.isfinite(error) or error > max(atol, 10 * tol * bnorm):
        raise SolveError(f"linear solver {method} stopped at residual {error:.3e} after {iterations} iterations")
    return x, int(iterations)
