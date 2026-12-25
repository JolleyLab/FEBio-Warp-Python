"""cuDSS with a pattern that only grows, and factors reused across solves.

Design note: docs/design/linear_solve.md, section 6. It stands beside cudss.py
and changes nothing there. Optional, as cudss.py is: it needs nvmath-python,
CuPy and a CUDA device.

FEBio counterpart
    FEBio keeps one matrix profile and one set of factors and reuses both:
    BuildMatrixProfile is called when contact changes, and between
    reformations of the stiffness the quasi-Newton update (BFGS) solves
    with the factors it has (FENewtonSolver, BFGSSolver). On the public
    FINESSE input of the model repository FEBio factors 135 times in 877
    iterations.

Why this file
    Measured on that input with cudss.py: 602 solves, of which 261 repeated
    cuDSS's analysis (reordering and symbolic factorization) because the
    contact pattern had changed by a few blocks, and every solve factored.
    The analysis costs far more than a numeric factorization, and a
    factorization far more than a substitution.

Two things are done here
    A grow-only pattern. The solver keeps the union of every block pattern
    it has been given. A matrix whose blocks all lie in that union is
    scattered into it, with zeros elsewhere, and only factored. The analysis
    is repeated only when a block appears that was never seen, and the
    union then grows. As contact settles the union stops changing.
    ("cudss-padded")

    A lazy pattern (LazyCudssSolver below). The analysis is kept while the
    blocks outside its pattern are zero, and repeated on A's own pattern
    when one is not. Exact. ("cudss-lazy")

    Reuse of factors. With factors of an earlier matrix M at hand, the
    system A x = b is solved by GMRES on the device, preconditioned by
    those factors: each iteration costs one product with A and one pair of
    substitutions. A is the current exact tangent, so Newton's direction is
    the same as from a fresh factorization, to the tolerance of the Krylov
    solve. When GMRES needs more than `max_inner` iterations, A is factored
    and becomes the new M. ("cudss-reuse")

Differentiation
    Nothing here enters a gradient. The adjoint is solved with the exact
    tangent of the converged state, by whichever method (decision S1 of
    docs/design/sensitivity.md).

Precision
    FP32 factors with FP64 residuals, refinement and backward error test
    (cudss.factor_options) are a choice of a run here as in
    cudss.py, for every method of this file. With "cudss-reuse" the factors
    precondition GMRES, whose solution is tested in FP64 against the
    current matrix as in FP64.

Not here
    The transpose solve from the same factors.
"""

from __future__ import annotations

import math
import time

import numpy as np
import warp as wp

from ...contact.pattern import zero_blocks
from . import cudss
from .cudss import CudssNumericalError, CudssUnavailable, _modules

#: Relative residual at which the preconditioned Krylov solve stops.
RTOL = 1.0e-10
#: Krylov iterations after which the factors are judged too old.
MAX_INNER = 12
#: The test of a Krylov solution, against the current matrix A: its normwise
#: backward error ||A x - b|| / (||A|| ||x|| + ||b||) (infinity norms) must
#: not exceed this; and it must be finite. Not the row-wise test of a direct
#: back-solve (cudss.check): GMRES stops on the relative 2-norm of the whole
#: residual (RTOL), which leaves single rows far above cudss.ROWWISE_TOL in
#: healthy runs. An x that meets GMRES's test has a normwise error of at most
#: RTOL sqrt(N) (||r||_inf <= ||r||_2 <= RTOL ||b||_2 <= RTOL sqrt(N)
#: ||b||_inf), so 1e-7 refuses none for N up to 1e6; what it catches is a
#: solution whose true residual differs from GMRES's recurrence for it.
#: Measured (cuDSS 1.0.0, Quadro RTX 8000): 1,391 Krylov solutions of seven
#: healthy runs ("cudss-reuse", `febio_warp` preset: tv_small_deploy and its
#: short form, mc_clip_d, ou_rigid_lock and three valve closures) gave 2.4e-12
#: to 1.0e-10 normwise,
#: and up to 0.997 row-wise. Each substitution inside the Krylov solve is a
#: direct back-solve and passes cudss.check against the matrix factored.
KRYLOV_NORMWISE_TOL = 1.0e-7

#: Counters, for measurements: analyses, factorizations, solves, Krylov
#: iterations; the largest normwise error of a Krylov solution accepted, and
#: the reused solves whose Krylov solve failed a backward error test and
#: were solved again on new factors (`krylov_refused`); the loads of
#: "cudss-lazy" whose analysis an analysis gate kept (`gate_kept`); with
#: constrained_rows="leave_out", the analyses made because a row left out
#: was no longer an identity row (`freed_reanalysed`).
STATS = {
    "analyses": 0,
    "factorizations": 0,
    "solves": 0,
    "krylov_iterations": 0,
    "reused": 0,
    "seconds_analysis": 0.0,
    "seconds_factorization": 0.0,
    "seconds_krylov": 0.0,
    "seconds_load": 0.0,
    "union_blocks": 0,
    "lazy_kept": 0,
    "lazy_reanalysed": 0,
    "krylov_normwise_max": 0.0,
    "krylov_refused": 0,
    "gate_kept": 0,
    "freed_reanalysed": 0,
}
#: cuDSS reordering for the analysis: a name of nvmath.bindings.cudss.ReorderingAlg,
#: or None for the one of cudss.SETTINGS (DEFAULT); and the host threads it
#: may use. The matching is cudss.MATCHING, shared with cudss.py; every
#: other setting is pinned by cudss.pin_settings (through cudss.make_solver).
REORDERING = None
HOST_THREADS = None
#: Krylov iterations of a reused solve above which the next solve factors
#: first: the factors have grown stale.
STALE = 6
#: When a block appears that the union lacks, also add the blocks between
#: the structural neighbours of its two entries, so that a contact pair that
#: moves to the next node does not force another analysis. Off: on the
#: public FINESSE HLHS input it cut the analyses from 129 to 83 but made the
#: union 2.5 times larger, and the run slower (56 s against 53 s).
PAD_NEIGHBOURS = False


def _scalar_pattern(cp, n, off, col):
    """Scalar CSR index arrays of a block pattern with 3x3 blocks (block CSR
    offsets and columns on the device), and the map that gathers a
    (blocks, 3, 3) value buffer into CSR order. As cudss._csr_pattern."""
    nnz = int(col.shape[0])
    per_row = off[1:] - off[:-1]
    # Row of every block: the number of row starts at or before it, less one.
    block_row = cp.searchsorted(off, cp.arange(nnz, dtype=cp.int64), side="right") - 1
    local = cp.arange(nnz, dtype=cp.int64) - off[block_row]
    i = cp.arange(3, dtype=cp.int64)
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
    return indptr, indices, gather


@wp.kernel(enable_backward=False)
def _identity_mismatch(
    rows: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    values: wp.array3d(dtype=wp.float64),
    left_out: wp.array(dtype=wp.int32),
    found: wp.array(dtype=wp.int32),
):
    """Over the blocks in a row or column left out: found[0] counts those that
    differ from the identity (a zero block off the diagonal, the unit block
    on it; a NaN differs), found[1] the diagonal ones."""
    k = wp.tid()
    r, c = rows[k], cols[k]
    if left_out[r] == 0 and left_out[c] == 0:
        return
    if r == c:
        wp.atomic_add(found, 1, 1)
    for i in range(3):
        for j in range(3):
            want = wp.float64(0.0)
            if r == c and i == j:
                want = wp.float64(1.0)
            if not (values[k, i, j] == want):
                wp.atomic_add(found, 0, 1)
                return


class PaddedCudssSolver(cudss.FactorOptions):
    """One system size on one device: the union pattern, its analysis, the
    current factors, and the matrix those factors belong to. A call that
    fails (`factor`, `back_solve`, `back_solve_many`, `solve`) drops the
    solver from the cache that keeps it, as cudss.py does (cudss.discard).

    Args:
        n: Block rows of the systems.
        device: The CUDA device.
        symmetric: The symmetric indefinite type (LDL^T) in place of
            GENERAL, for symmetric matrices only (cudss.check_symmetry).
        factor_dtype: "float64" or "float32"; where not given, the run's
            (cudss.factor_options), else cudss.FACTOR_DTYPE.
        refine: Steps of refinement of every back-solve, 0 or 1, or "auto" or "stagnation"
            with FP32 factors; where not given, as
            cudss.resolve_factor_options makes it.
    """

    def __init__(
        self, n: int, device, symmetric: bool = False, factor_dtype: str | None = None, refine: int | None = None
    ):
        cp, csp, nsa = _modules()
        if not device.is_cuda:
            raise CudssUnavailable('the "cudss" linear solvers run on a CUDA device')
        self.cp, self.csp, self.nsa = cp, csp, nsa
        self._set_factor_options(symmetric, factor_dtype, refine)
        self.n = n
        self.device = device
        self.keys = None  # sorted block keys row * n + column of the union
        self.solver = None
        self.factored = False
        self.stale = False
        self.structure = None  # block pattern of the first matrix, as a boolean matrix
        #: Counts the factorizations: what tells one set of factors from the next.
        self.generation = 0
        # The backward error test's Warp views and output buffers (cudss.check).
        self._check_views, self._check_out = {}, {}
        # The scaling of the matrix factored (cudss.scale_held), set by `_factor`.
        self.scale = None

    def held(self):
        """The CSR matrix whose factors the solver holds: S M S, with M the
        matrix factored (cudss.scale_held). `current` stays unscaled."""
        return self.factored_matrix

    # -- pattern -------------------------------------------------------------

    def _block_keys(self, A):
        cp = self.cp
        nnz = A.nnz_sync()
        col = cp.asarray(A.columns)[:nnz].astype(cp.int64)
        # Row of every block, on the device (no round trip through the host).
        rows = cp.asarray(A.uncompress_rows())[:nnz].astype(cp.int64)
        return rows * self.n + col, nnz

    def _numbering(self, keys) -> tuple:
        """(block rows, block columns, block rows of the matrix factored) of
        the pattern `keys` in the matrix that cuDSS is given: A's own."""
        return keys // self.n, (keys % self.n).astype(self.cp.int32), self.n

    def _plan(self, keys):
        """A new analysis for the union pattern `keys`."""
        cp, csp = self.cp, self.csp
        if self.solver is not None:
            self.solver.free()
            self.solver = None
        # cuDSS allocates outside CuPy's pool. Blocks the pool keeps from the
        # arrays of the pattern before this one would stand in its way: on a
        # valve-size input with hundreds of analyses the next plan otherwise
        # fails to allocate.
        cp.get_default_memory_pool().free_all_blocks()
        self.keys = keys
        rows, col, n = self._numbering(keys)
        off = cp.zeros(n + 1, dtype=cp.int64)
        off[1:] = cp.cumsum(cp.bincount(rows, minlength=n))
        indptr, indices, self.gather = _scalar_pattern(cp, n, off, col)
        self.blocks = cp.zeros((int(keys.shape[0]), 3, 3), dtype=cp.float64)
        data = cp.zeros(9 * int(keys.shape[0]), dtype=cp.float64)
        # Two matrices on one pattern: the one cuDSS factors, and the
        # current one, which the Krylov solve multiplies with.
        self.factored_matrix = csp.csr_matrix((data, indices, indptr), shape=(3 * n, 3 * n))
        self.current = csp.csr_matrix((data.copy(), indices, indptr), shape=(3 * n, 3 * n))
        self._check_views, self._check_out = {}, {}
        # The FP64 `factored_matrix` is the one tested against; the solver
        # factors it, or a float32 copy of it (cudss.FactorOptions).
        self._make_solver(self.factored_matrix, REORDERING, HOST_THREADS)
        # The analysis itself is run by `_load`, once the values are in.
        self.planned = False
        self.factored = False

    def _load(self, A) -> None:
        """Scatter A into the union pattern (`self.current`), growing the
        union and repeating the analysis if A has a block never seen."""
        cp = self.cp
        keys, nnz = self._block_keys(A)
        if self.keys is None:
            first = cp.unique(keys)
            ones = cp.ones(int(first.shape[0]), dtype=cp.float32)
            self.structure = self.csp.coo_matrix(
                (ones, (first // self.n, first % self.n)), shape=(self.n, self.n)
            ).tocsr()
            self._plan(first)
        position = cp.searchsorted(self.keys, keys)
        inside = position < self.keys.shape[0]
        inside &= self.keys[cp.minimum(position, self.keys.shape[0] - 1)] == keys
        if not bool(inside.all()):
            grown = cp.union1d(self.keys, keys)
            if PAD_NEIGHBOURS and self.structure is not None:
                # Blocks (i, j) never seen: add (i', j') for the structural
                # neighbours i' of i and j' of j as well.
                fresh = keys[~inside]
                ones = cp.ones(int(fresh.shape[0]), dtype=cp.float32)
                N = self.csp.coo_matrix((ones, (fresh // self.n, fresh % self.n)), shape=(self.n, self.n)).tocsr()
                padded = (self.structure @ N @ self.structure).tocoo()
                grown = cp.union1d(grown, padded.row.astype(cp.int64) * self.n + padded.col.astype(cp.int64))
            self._plan(grown)
            position = cp.searchsorted(self.keys, keys)
        self.blocks[...] = 0.0
        self.blocks[position] = cp.asarray(A.values)[:nnz]
        self._finish_load()

    def _finish_load(self) -> None:
        """`self.blocks` into the CSR value buffer, and the analysis if the
        pattern is new."""
        cp = self.cp
        self.current.data[...] = self.blocks.reshape(-1)[self.gather]
        if not self.planned:
            # The analysis reads the values (the matching's permutation and
            # scaling are kept for every factorization), so it sees the
            # matrix as it will be factored: S M S (cudss.scale_held).
            self.factored_matrix.data[...] = self.current.data
            cudss.check_symmetry(self, self.factored_matrix, force=True)
            cudss.scale_held(self, self.factored_matrix)
            self._to_factors()
            t = time.perf_counter()
            self.solver.plan()
            cp.cuda.Stream.null.synchronize()
            STATS["seconds_analysis"] += time.perf_counter() - t
            self.planned = True
            STATS["analyses"] += 1
            STATS["union_blocks"] = int(self.keys.shape[0])

    # -- solves --------------------------------------------------------------

    def _factor(self) -> None:
        # The factors are of S M S, with the scaling of these values.
        self.factored_matrix.data[...] = self.current.data
        cudss.check_symmetry(self, self.factored_matrix)
        cudss.scale_held(self, self.factored_matrix)
        self._to_factors()
        t = time.perf_counter()
        self.solver.factorize()
        self.cp.cuda.Stream.null.synchronize()
        STATS["seconds_factorization"] += time.perf_counter() - t
        cudss.count_pivots(self.solver)
        self.factored = True
        self.stale = False
        self.generation += 1
        STATS["factorizations"] += 1

    def _substitute(self, r):
        """M^-1 r with the factors at hand, M being the matrix they are of:
        every direct back-solve of this class, the substitutions inside the
        Krylov solve included, passes here. The solver holds S M S
        (`factored_matrix`, cudss.scale_held): y of (S M S) y = s r passes
        the backward error test against it (cudss.check), or raises
        CudssNumericalError, and s y is returned, unscaled."""
        return cudss.solve_held(self, r * self.scale) * self.scale

    def _substitute_many(self, rows_in, rows_out, chunk: int) -> None:
        """rows_out[j] = M^-1 rows_in[j] for every row j (cudss.solve_columns)."""
        cudss.solve_columns(self, rows_in, rows_out, chunk)

    def _check_krylov(self, x, b) -> None:
        """The Krylov solution x of A x = b against the current A: finite, and
        its normwise backward error within KRYLOV_NORMWISE_TOL."""
        normwise = cudss.check(self, self.current, x, b, rowwise=False)
        STATS["krylov_normwise_max"] = max(STATS["krylov_normwise_max"], normwise)
        if not (normwise <= KRYLOV_NORMWISE_TOL):
            raise CudssNumericalError(
                f"the Krylov solution's normwise backward error {normwise:.3g} exceeds {KRYLOV_NORMWISE_TOL:g}"
            )

    def _finish(self, x) -> wp.array:
        """x, tested already, into a new vec3d array."""
        cp = self.cp
        out = wp.empty(self.n, dtype=wp.vec3d, device=self.device)
        cp.asarray(out).reshape(-1)[...] = x
        cp.cuda.Stream.null.synchronize()
        STATS["solves"] += 1
        return out

    def factor(self, A) -> int:
        """Scatter A into the union pattern and factor it there (FEBio:
        LinearSolver::Factor). The factors stay until the next factorization,
        by this call or by `solve`. Returns their generation number."""
        cp = self.cp
        wp.synchronize_device(self.device)
        with cp.cuda.Device(self.device.ordinal), cudss.discarded_on_failure(self):
            t = time.perf_counter()
            self._load(A)
            STATS["seconds_load"] += time.perf_counter() - t
            self._factor()
        return self.generation

    def back_solve(self, b: wp.array) -> wp.array:
        """x with A x = b for the A last factored (FEBio: BackSolve)."""
        cp = self.cp
        wp.synchronize_device(self.device)
        with cp.cuda.Device(self.device.ordinal), cudss.discarded_on_failure(self):
            return self._finish(self._substitute(cp.asarray(b).reshape(-1)))

    def back_solve_many(self, B: wp.array, chunk: int = 0) -> wp.array:
        """X with A X = B for the A last factored, B and X (k, n) vec3d, one
        right-hand side per row: in one call of cuDSS's solve phase, or at
        most `chunk` per call (cudss.solve_columns). Refused on factors
        made without AUTO pivoting (cudss.refuse_many_without_pivoting)."""
        cudss.refuse_many_without_pivoting(self)
        cp = self.cp
        k = B.shape[0]
        wp.synchronize_device(self.device)
        out = wp.empty((k, self.n), dtype=wp.vec3d, device=self.device)
        with cp.cuda.Device(self.device.ordinal), cudss.discarded_on_failure(self):
            cudss.check_symmetry(self, self.factored_matrix, force=True)
            self._substitute_many(cp.asarray(B).reshape(k, 3 * self.n), cp.asarray(out).reshape(k, 3 * self.n), chunk)
        STATS["solves"] += k
        return out

    def solve(self, A, b: wp.array, reuse: bool) -> wp.array:
        cp = self.cp
        wp.synchronize_device(self.device)
        with cp.cuda.Device(self.device.ordinal), cudss.discarded_on_failure(self):
            t = time.perf_counter()
            self._load(A)
            STATS["seconds_load"] += time.perf_counter() - t
            rhs = cp.asarray(b).reshape(-1).copy()
            if reuse and self.factored and not self.stale:
                t = time.perf_counter()
                before = STATS["krylov_iterations"]
                try:
                    x = self._krylov(rhs)
                    if x is not None:
                        self._check_krylov(x, rhs)
                except CudssNumericalError:
                    # A substitution inside GMRES that fails the backward
                    # error test against the matrix it factored, or a Krylov
                    # solution that fails its own test against the current
                    # one: handled as factors that do not converge, by a new
                    # factorization and a direct solve below, which is
                    # tested in full and raises if it fails.
                    STATS["krylov_refused"] += 1
                    x = None
                cp.cuda.Stream.null.synchronize()
                STATS["seconds_krylov"] += time.perf_counter() - t
                self.stale = STATS["krylov_iterations"] - before > STALE
                if x is not None:
                    STATS["reused"] += 1
                    return self._finish(x)
            self._factor()
            return self._finish(self._substitute(rhs))

    def _krylov(self, b):
        """Right-preconditioned GMRES for A x = b with the factors of an
        earlier matrix, at most MAX_INNER iterations. Returns x, or None if
        the residual has not fallen to RTOL by then."""
        cp = self.cp
        bnorm = float(cp.linalg.norm(b))
        if bnorm == 0.0:
            return cp.zeros_like(b)
        m = MAX_INNER
        V = cp.zeros((m + 1, b.shape[0]), dtype=cp.float64)
        Z = cp.zeros((m, b.shape[0]), dtype=cp.float64)
        H = np.zeros((m + 1, m))
        V[0] = b / bnorm
        g = np.zeros(m + 1)
        g[0] = bnorm
        cs, sn = np.zeros(m), np.zeros(m)
        for k in range(m):
            Z[k] = self._substitute(V[k])
            w = self.current @ Z[k]
            # Modified Gram-Schmidt, twice: the basis is small and the
            # second pass keeps it orthogonal in double precision.
            for _pass in range(2):
                h = V[: k + 1] @ w
                w -= h @ V[: k + 1]
                H[: k + 1, k] += cp.asnumpy(h)
            H[k + 1, k] = float(cp.linalg.norm(w))
            if H[k + 1, k] > 0.0:
                V[k + 1] = w / H[k + 1, k]
            for i in range(k):  # Givens rotations of the Hessenberg column
                H[i, k], H[i + 1, k] = cs[i] * H[i, k] + sn[i] * H[i + 1, k], -sn[i] * H[i, k] + cs[i] * H[i + 1, k]
            rho = np.hypot(H[k, k], H[k + 1, k])
            cs[k], sn[k] = H[k, k] / rho, H[k + 1, k] / rho
            H[k, k], H[k + 1, k] = rho, 0.0
            g[k + 1] = -sn[k] * g[k]
            g[k] = cs[k] * g[k]
            STATS["krylov_iterations"] += 1
            if abs(g[k + 1]) <= RTOL * bnorm:
                y = np.linalg.solve(np.triu(H[: k + 1, : k + 1]), g[: k + 1])
                return cp.asarray(y) @ Z[: k + 1]
        return None

    def close(self) -> None:
        if self.solver is not None:
            self.solver.free()
            self.solver = None
        # As CudssSolver.close: the arrays of the pattern go with the
        # analysis, and CuPy's pool gives their blocks back, since a solver
        # dropped after a failure (cudss.discard) is closed in the middle of
        # a run, where a valve-size pattern's arrays would otherwise stay
        # in the pool while cuDSS and Warp allocate outside it.
        self.blocks = self.factored_matrix = self.factor_matrix = self.current = self.gather = self.structure = None
        self.rhs = self.keys = self.scale = None
        # The views of the scaling point at memory freed with it.
        self._scale_view = self._scale_step = self._scale_step_view = None
        self._check_views, self._check_out = {}, {}
        self._abs_matrix = None  # |M| of refine="stagnation" (cudss._abs_held)
        with self.cp.cuda.Device(self.device.ordinal):
            self.cp.get_default_memory_pool().free_all_blocks()


class LazyCudssSolver(PaddedCudssSolver):
    """("cudss-lazy") The analysis is kept while every block of A outside its
    pattern is zero, and repeated, on the pattern of A itself, as soon as one
    is not.

    A contact term often hands the solver a block pattern that differs from
    the last one only by blocks that are zero (pairs that are listed but not
    pressing). Their values change nothing in A, so leaving them out of the
    factored matrix is exact: the matrix factored is A, to the last bit. A
    nonzero block outside the pattern can never be left out; it forces a new
    analysis. Unlike "cudss-padded", the new pattern is A's own, not the union
    of every pattern seen, so the factors do not grow with the history of the
    contact. Zero blocks that A carries but does not store (contact/pattern.py,
    "near") are asked for, and join the pattern, only at a new analysis.

    Measured (docs/design/linear_solve.md, section 6): on two public valve
    inputs with smooth contact, 0.76-0.87 of the wall time of "cudss"; on the
    project 152 baseline of the FEBio model repository, with the
    "neighbours" contact pattern, 99 analyses in place of 1,088 and 0.43 of
    the wall time, with the same steps, iterations and end state.

    Two choices of a run widen the rule (cudss.ANALYSIS_GATE, cudss.PATTERN_PAD; by default those in force,
    cudss.gate_in_force). With `analysis_gate` g > 0, nonzero blocks
    outside the pattern are left out as well where their Frobenius norm is
    at most g times that of every block of A outside the solver's first
    pattern (`first_keys`): the matrix factored is then not A, so a gate
    above 0 is exploration only. With `pattern_pad` "keep_last", a new
    analysis is on A's own pattern united with A's own pattern at the
    analysis before: zero blocks only, so the matrix factored is still A.
    The first pattern is kept per settings for the life of the process,
    not reset per run: a gated run's iterates can depend on gated runs
    before it in the same process. With the defaults, gate 0
    and "none", the solver is the lazy rule above, to the last bit: no norm
    is taken and no pattern kept beyond the one analysed.

    With `constrained_rows` "leave_out" (cudss.CONSTRAINED_ROWS), cuDSS is
    given A without its identity rows: the block rows with the unit block on
    the diagonal and nothing but zeros beside it, in the row and in the
    column, which is what the tangent has for a node whose three components
    are constrained. Such a row is an equation by itself, x_i = b_i, so the
    solution is that of A, and the ordering and the factors are of fewer
    rows. They are found from A's values at each analysis, and every later
    matrix is checked: where a row left out is no longer an identity row (a
    constraint released), the analysis is made again and the row is in it. A
    node constrained in one or two components stays, and so does a row that
    becomes an identity row after the analysis, until the next one. The
    backward error test is on the rows cuDSS solves; the others are exact.

    Args:
        n, device, symmetric, factor_dtype, refine: as PaddedCudssSolver.
        analysis_gate: The gate, a number >= 0; None: the one in force.
        pattern_pad: "none" or "keep_last"; None: the one in force.
        constrained_rows: "keep" or "leave_out"; None: the one in force.
        first_keys: The first pattern of a solver this one replaces after a
            failure (the gate's reference), or None: its own first.
    """

    def __init__(
        self,
        n: int,
        device,
        symmetric: bool = False,
        factor_dtype: str | None = None,
        refine: int | None = None,
        analysis_gate: float | None = None,
        pattern_pad: str | None = None,
        first_keys=None,
        constrained_rows: str | None = None,
    ):
        gate, pad = cudss.gate_in_force()
        gate = gate if analysis_gate is None else analysis_gate
        pad = pad if pattern_pad is None else pattern_pad
        cudss.check_gate(gate, pad)
        rows = cudss.constrained_rows_in_force() if constrained_rows is None else constrained_rows
        cudss.check_constrained_rows(rows)
        super().__init__(n, device, symmetric=symmetric, factor_dtype=factor_dtype, refine=refine)
        self.analysis_gate, self.pattern_pad = float(gate), pad
        #: The first pattern the solver analysed (the gate's reference), kept
        #: only with a gate above 0; `first_patterns[where]` keeps it for a
        #: solver made after a failure, where the cache sets them.
        self.first_keys = first_keys if self.analysis_gate > 0.0 else None
        self.first_patterns, self.where = None, None
        #: A's own pattern at the last analysis, kept only with "keep_last".
        self._last_own = None
        self.constrained_rows = rows
        #: With "leave_out", where the last analysis left rows out: a flag per
        #: block row of A (int32, on the device), else None; the unknowns
        #: kept, and the new number of each block row kept.
        self.left_out = self._kept = self._renumber = None

    # -- identity rows left out ----------------------------------------------

    def _find_left_out(self, keys, values) -> None:
        """The identity rows of A (its block keys and values), to leave out
        of the analysis about to be made; none where every row is one."""
        self.left_out = self._kept = self._renumber = None
        if self.constrained_rows != "leave_out":
            return
        cp = self.cp
        rows, cols = keys // self.n, keys % self.n
        diagonal = rows == cols
        unit = cp.zeros(self.n, dtype=bool)
        unit[rows[diagonal]] = (values[diagonal] == cp.eye(3)).all(axis=(1, 2))
        beside = (values != 0.0).any(axis=(1, 2)) & ~diagonal  # a NaN is not zero
        coupled = cp.bincount(cp.concatenate([rows[beside], cols[beside]]), minlength=self.n) > 0
        out = unit & ~coupled
        count = int(out.sum())
        if 0 < count < self.n:
            self.left_out = out.astype(cp.int32)
            kept = cp.flatnonzero(~out)
            self._kept = (3 * kept[:, None] + cp.arange(3)[None, :]).reshape(-1)
            self._renumber = cp.cumsum(~out) - 1

    @property
    def rows_left_out(self) -> int:
        """The block rows of A that the analysis at hand leaves out."""
        return 0 if self._kept is None else self.n - self._kept.shape[0] // 3

    def _their_own_solution(self, B):
        """B, whose rows left out are their own solution: finite there, as
        `cudss.check` asks of the rows cuDSS solves, or CudssNumericalError."""
        finite = self.cp.isfinite(B).reshape(-1, self.n, 3).all(axis=(0, 2))
        if not bool((finite | (self.left_out == 0)).all()):
            raise CudssNumericalError("the right-hand side is not finite in a constrained row left out")
        return B

    def _still_left_out(self, A, nnz: int) -> bool:
        """Whether every row left out is still an identity row of A."""
        found = wp.zeros(2, dtype=wp.int32, device=self.device)
        # `left_out` was written by CuPy; the launch runs on Warp's stream.
        self.cp.cuda.get_current_stream().synchronize()
        wp.launch(
            _identity_mismatch,
            dim=nnz,
            inputs=[A.uncompress_rows(), A.columns, A.scalar_values, cudss._view(self.left_out, wp.int32, self.device)],
            outputs=[found],
            device=self.device,
            record_tape=False,
        )
        mismatched, diagonal = found.numpy()
        return mismatched == 0 and diagonal == self.rows_left_out

    def _of_kept_rows(self, keys):
        """A flag per block of `keys`: in a row and a column that are kept."""
        return (self.left_out[keys // self.n] | self.left_out[keys % self.n]) == 0

    def _numbering(self, keys) -> tuple:
        rows, cols, n = super()._numbering(keys)
        if self.left_out is None:
            return rows, cols, n
        return self._renumber[rows], self._renumber[cols].astype(self.cp.int32), self._kept.shape[0] // 3

    def _analyse(self, A, keys, values):
        """A new analysis on A's own pattern, padded as asked and without the
        rows left out. Returns A's own pattern."""
        own = self._own_pattern(A, keys)
        pattern = self._new_pattern(own)
        self._find_left_out(keys, values)
        self._plan(pattern if self.left_out is None else pattern[self._of_kept_rows(pattern)])
        return own

    def _substitute(self, r):
        if self.left_out is None:
            return super()._substitute(r)
        x = self._their_own_solution(r).copy()  # x_i = b_i in the rows left out
        x[self._kept] = super()._substitute(r[self._kept])
        return x

    def _substitute_many(self, rows_in, rows_out, chunk: int) -> None:
        if self.left_out is None:
            super()._substitute_many(rows_in, rows_out, chunk)
            return
        kept = self.cp.empty((rows_in.shape[0], self._kept.shape[0]), dtype=self.cp.float64)
        super()._substitute_many(rows_in[:, self._kept], kept, chunk)
        rows_out[...] = self._their_own_solution(rows_in)
        rows_out[:, self._kept] = kept

    def _krylov(self, b):
        # The Krylov solve multiplies with A's own rows: with rows left out
        # the matrix is factored instead ("cudss-lazy" itself never reuses).
        return super()._krylov(b) if self.left_out is None else None

    # -- pattern --------------------------------------------------------------

    def _own_pattern(self, A, keys):
        """A's own pattern for a new analysis: its block keys, sorted and
        unique, and those of the zero blocks it carries (contact/pattern.py,
        "near"), which are not in A."""
        parts, held = [keys], []
        for blocks in zero_blocks(A):
            rows, cols = blocks()
            # CuPy reads them on its own stream: Warp is to have written them,
            # and not to free them before `unique` has waited for that stream.
            wp.synchronize_device(rows.device)
            held.append((rows, cols))
            if rows.shape[0]:
                parts.append(self.cp.asarray(rows).astype(self.cp.int64) * self.n + self.cp.asarray(cols))
        return self.cp.unique(self.cp.concatenate(parts) if len(parts) > 1 else keys)

    def _new_pattern(self, own):
        """The pattern of a new analysis for A's own sorted, unique block
        keys `own`: `own` itself, or with "keep_last" its union with A's own
        pattern at the analysis before."""
        if self.pattern_pad != "keep_last":
            return own
        new = own if self._last_own is None else self.cp.union1d(own, self._last_own)
        self._last_own = own
        return new

    def _gate_keeps(self, keys, values, inside) -> bool:
        """Whether the gate keeps the analysis for A, whose blocks outside
        the pattern (`~inside`) are not all zero: their norm is at most
        `analysis_gate` times the norm of A's blocks outside the first
        pattern. Counted (cudss_reuse.STATS and the run's record)."""
        if self.analysis_gate <= 0.0:
            return False
        cp = self.cp
        out_norm = float(cp.sqrt((values[~inside] ** 2).sum()))
        first = self.first_keys
        position = cp.searchsorted(first, keys)
        structural = position < first.shape[0]
        structural &= first[cp.minimum(position, first.shape[0] - 1)] == keys
        contact = float(cp.sqrt((values[~structural] ** 2).sum()))
        ratio = out_norm / contact if contact > 0.0 else math.inf
        if not ratio <= self.analysis_gate:
            return False
        STATS["gate_kept"] += 1
        record = cudss.run_refinement()
        record["gate_kept"] += 1
        record["gate_ratio_max"] = max(record["gate_ratio_max"], ratio)
        return True

    def _place(self, keys, values) -> tuple:
        """(keys, values, position, inside): A's blocks without those of the
        rows left out, where each is in the analysed pattern, and whether it
        is there."""
        cp = self.cp
        if self.left_out is not None:
            kept = self._of_kept_rows(keys)
            keys, values = keys[kept], values[kept]
        position = cp.searchsorted(self.keys, keys)
        inside = position < self.keys.shape[0]
        inside &= self.keys[cp.minimum(position, self.keys.shape[0] - 1)] == keys
        return keys, values, position, inside

    def _load(self, A) -> None:
        """Put A's blocks into the analysed pattern. Blocks outside it that are
        zero are left out; others cause a new analysis, unless the gate
        keeps the old one, and then they too are left out of what is factored."""
        cp = self.cp
        all_keys, nnz = self._block_keys(A)
        all_values = cp.asarray(A.values)[:nnz]
        if self.keys is None:
            own = self._analyse(A, all_keys, all_values)
            if self.analysis_gate > 0.0 and self.first_keys is None:
                self.first_keys = own
                if self.first_patterns is not None:
                    self.first_patterns[self.where] = own
        elif self.left_out is not None and not self._still_left_out(A, nnz):
            self._analyse(A, all_keys, all_values)
            STATS["lazy_reanalysed"] += 1
            STATS["freed_reanalysed"] += 1
        keys, values, position, inside = self._place(all_keys, all_values)
        keep = None
        if not bool(inside.all()):
            if bool(cp.any(values[~inside] != 0.0)):
                if self._gate_keeps(keys, values, inside):
                    keep = inside
                else:
                    self._analyse(A, all_keys, all_values)
                    keys, values, position, inside = self._place(all_keys, all_values)
                    STATS["lazy_reanalysed"] += 1
            else:
                keep = inside
                STATS["lazy_kept"] += 1
        self.blocks[...] = 0.0
        if keep is None:
            self.blocks[position] = values
        else:
            self.blocks[position[keep]] = values[keep]
        self._finish_load()

    def close(self) -> None:
        super().close()
        self.first_keys = self._last_own = None
        self.left_out = self._kept = self._renumber = None


# A solver whose analysis, factorization or solve fails leaves the cache
# (cudss.discard): the next call makes a new one.
_SOLVERS: dict = {}
# The first pattern of each gated "cudss-lazy" solver, by the key of
# `_SOLVERS`: the gate's reference, kept for the solver made after a
# failure drops the one before (LazyCudssSolver.first_keys).
_FIRST_PATTERNS: dict = {}


def solver_for(A, lazy: bool = False) -> PaddedCudssSolver:
    """The solver for the device and size of A, made at the first call: the
    grow-only one, or with lazy=True the lazy one ("cudss-lazy"), of the
    type in force (cudss.symmetric_in_force); one per setting it was made
    with as well (cudss.settings_key, appended to the
    key: warp_linear.drop_cudss_solvers reads its first two entries). A new
    one drops those of its size kept under other settings first, unless a
    run in progress made them (cudss.evict_other_settings)."""
    key = (A.values.device.alias, A.nrow, lazy, *cudss.settings_key())
    solver = _SOLVERS.get(key)
    if solver is None:
        cudss.evict_other_settings(_SOLVERS, key)
        if lazy:
            for kept in [k for k in _FIRST_PATTERNS if k[:2] == key[:2] and k != key]:
                del _FIRST_PATTERNS[kept]
            solver = LazyCudssSolver(
                A.nrow, A.values.device, symmetric=cudss.symmetric_in_force(), first_keys=_FIRST_PATTERNS.get(key)
            )
            solver.first_patterns, solver.where = _FIRST_PATTERNS, key
        else:
            solver = PaddedCudssSolver(A.nrow, A.values.device, symmetric=cudss.symmetric_in_force())
        _SOLVERS[key] = solver
        solver.registry = _SOLVERS
    return solver


def solve(A, b: wp.array, reuse: bool = False, lazy: bool = False) -> wp.array:
    """Solve A x = b with cuDSS on a grow-only pattern; with reuse=True, by
    GMRES preconditioned with the factors of an earlier matrix where that
    converges in a few iterations; with lazy=True, on the lazy pattern
    (LazyCudssSolver)."""
    return solver_for(A, lazy).solve(A, b, reuse)


def reset() -> None:
    """Forget every solver and zero the counters (for tests and measurements)."""
    for solver in _SOLVERS.values():
        solver.generation = -1  # factors handed out are no longer valid
        solver.close()
    _SOLVERS.clear()
    _FIRST_PATTERNS.clear()
    for k in STATS:
        STATS[k] = 0
