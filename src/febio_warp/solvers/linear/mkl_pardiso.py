"""Multithreaded sparse direct solve on the host with Intel MKL PARDISO.

PROTOTYPE (December 2026, branch JeffWeissUT/mkl-host-solver). For measurement
and discussion; not part of the design yet.

FEBio counterpart: the MKL solvers of NumCore (MKLDSSolver, PardisoSolver).
FEBio's default CPU solve, "mkl_dss", is PARDISO behind MKL's DSS interface
with a symmetric indefinite matrix (MKL_DSS_SYMMETRIC, MKL_DSS_INDEFINITE)
and the OpenMP nested dissection ordering (MKL_DSS_METIS_OPENMP_ORDER). The
methods here call PARDISO directly with the same choices:

  "mkl-sym"  real symmetric indefinite (mtype -2) on the upper triangle,
             FEBio's choice for a symmetric stiffness;
  "mkl"      real unsymmetric (mtype 11) on the whole matrix, the choice that
             makes no assumption, as "cudss" does on the device.

Both order with the parallel nested dissection (iparm[1] = 3) and keep the
analysis (ordering and symbolic factorization, phase 11) for as long as the
pattern of the matrix stays the same; a new tangent on the same pattern is
only factored again (phase 22). That is what makes the solve of a nonlinear
run cheap after its first iteration, on the host as cuDSS does on the device.

The threads are MKL's (MKL_NUM_THREADS, else OMP_NUM_THREADS, else all
cores). MKL itself comes from the "mkl" package of PyPI (pip install mkl);
its runtime library, mkl_rt, is found in the Python environment, or named by
the environment variable MKL_RT.
"""

from __future__ import annotations

import ctypes
import glob
import os
import sys
import time

import numpy as np
import warp as wp

from ...assembly.system import SolveError


#: Counters for measurements: analyses (phase 11), and the seconds of the
#: analysis, the numerical factorizations (phase 22, with the copy of the
#: values into PARDISO's order) and the solves (phase 33).
STATS = {"analyses": 0, "seconds_analysis": 0.0, "seconds_factorization": 0.0, "seconds_solve": 0.0}


def reset_stats() -> None:
    for k, value in STATS.items():
        STATS[k] = 0 if isinstance(value, int) else 0.0


class MklUnavailable(ImportError):
    """MKL's runtime library (mkl_rt) was not found."""


def _find_mkl_rt() -> str | None:
    if os.environ.get("MKL_RT"):
        return os.environ["MKL_RT"]
    if sys.platform == "win32":
        patterns = [os.path.join(sys.prefix, "Library", "bin", "mkl_rt*.dll")]
    else:
        patterns = [os.path.join(sys.prefix, "lib", "libmkl_rt.so*")]
    for pattern in patterns:
        found = sorted(glob.glob(pattern))
        if found:
            return found[-1]
    return None


def installed() -> bool:
    return _find_mkl_rt() is not None


def check_installed() -> None:
    if not installed():
        raise MklUnavailable(
            'the "mkl" and "mkl-sym" linear solvers need Intel MKL: pip install mkl (or uv pip install mkl), '
            "or name its runtime library with the environment variable MKL_RT"
        )


_lib = None
_INT = ctypes.c_int32  # mkl_rt's default interface is LP64
_IP = ctypes.POINTER(_INT)


def _load():
    global _lib  # noqa: PLW0603
    if _lib is None:
        check_installed()
        lib = ctypes.CDLL(_find_mkl_rt())
        lib.pardisoinit.argtypes = [ctypes.c_void_p, _IP, _IP]
        lib.pardisoinit.restype = None
        lib.pardiso.argtypes = [
            ctypes.c_void_p,  # pt
            _IP, _IP, _IP, _IP, _IP,  # maxfct, mnum, mtype, phase, n
            ctypes.c_void_p, _IP, _IP,  # a, ia, ja
            _IP, _IP, _IP, _IP,  # perm, nrhs, iparm, msglvl
            ctypes.c_void_p, ctypes.c_void_p, _IP,  # b, x, error
        ]
        lib.pardiso.restype = None
        _lib = lib
    return _lib


#: PARDISO's error codes (MKL reference, pardiso).
_ERRORS = {
    -1: "input inconsistent",
    -2: "not enough memory",
    -3: "reordering problem",
    -4: "zero pivot, numerical factorization or iterative refinement problem",
    -5: "unclassified (internal) error",
    -6: "reordering failed",
    -7: "diagonal matrix is singular",
    -8: "32-bit integer overflow problem",
    -9: "not enough memory for the out-of-core solver",
    -10: "error opening out-of-core files",
    -11: "read/write error with out-of-core files",
}
#: Errors that a smaller step can cure (a singular or ill-conditioned tangent).
_NUMERICAL = (-4, -7)


class _Pattern:
    """The scalar CSR pattern of a BSR matrix with 3x3 blocks, and the gather
    from the BSR values to the CSR values, in PARDISO's order (rows, then
    increasing columns), zero-based. Upper triangle only where `upper`."""

    def __init__(self, offsets: np.ndarray, columns: np.ndarray, n: int, upper: bool):
        nnz = columns.shape[0]
        brow = np.repeat(np.arange(n, dtype=np.int64), np.diff(offsets))
        a = np.arange(3, dtype=np.int64)
        row = (3 * brow[:, None, None] + a[None, :, None]) * np.ones((1, 1, 3), dtype=np.int64)
        col = (3 * columns.astype(np.int64)[:, None, None] + a[None, None, :]) * np.ones((1, 3, 1), dtype=np.int64)
        flat = np.arange(9 * nnz, dtype=np.int64)
        row, col = row.reshape(-1), col.reshape(-1)
        if upper:
            keep = col >= row
            row, col, flat = row[keep], col[keep], flat[keep]
        # Within a block row the blocks are in increasing column order, so the
        # flattened (block, a, b) order is already by increasing column for
        # each scalar row: a stable sort on the row alone gives CSR order.
        order = np.argsort(row, kind="stable")
        self.gather = flat[order]
        self.ja = col[order].astype(np.int32)
        self.ia = np.zeros(3 * n + 1, dtype=np.int32)
        np.cumsum(np.bincount(row, minlength=3 * n), out=self.ia[1:])
        self.offsets, self.columns = offsets.copy(), columns.copy()

    def same(self, offsets, columns) -> bool:
        return np.array_equal(self.offsets, offsets) and np.array_equal(self.columns, columns)


class PardisoSolver:
    """One PARDISO instance: the analysis of the last pattern, and the
    factors of the last matrix. `generation` counts the factorizations, so
    that factors held by a caller can tell when they have been replaced."""

    def __init__(self, symmetric: bool):
        self.symmetric = symmetric
        self.mtype = -2 if symmetric else 11
        self.pt = np.zeros(64, dtype=np.int64)
        self.iparm = np.zeros(64, dtype=np.int32)
        self.pattern: _Pattern | None = None
        self.values = None
        self.generation = 0
        self.analyses = 0
        lib = _load()
        lib.pardisoinit(self.pt.ctypes.data, ctypes.byref(_INT(self.mtype)), self.iparm.ctypes.data_as(_IP))
        self.iparm[0] = 1  # the values below, not all defaults
        self.iparm[1] = 3  # parallel (OpenMP) nested dissection: FEBio's MKL_DSS_METIS_OPENMP_ORDER
        self.iparm[7] = 1  # at most one iterative refinement step, as FEBio's PardisoSolver; MKL 2026's default made solves 4x slower
        self.iparm[23] = 10  # improved two-level parallel factorization: 1.29x on 64 cores (EPYC 9755, 48^3)
        self.iparm[34] = 1  # zero-based ia, ja
        # PROTOTYPE knob for measurements: MKL_PARDISO_IPARM="23:1,7:0" sets
        # iparm entries (zero-based index:value) after the choices above.
        for item in filter(None, os.environ.get("MKL_PARDISO_IPARM", "").split(",")):
            i, v = item.split(":")
            self.iparm[int(i)] = int(v)

    def _call(self, phase: int, n: int, b=None, x=None, nrhs: int = 1) -> int:
        lib = _load()
        error = _INT(0)
        p = self.pattern
        lib.pardiso(
            self.pt.ctypes.data,
            ctypes.byref(_INT(1)),
            ctypes.byref(_INT(1)),
            ctypes.byref(_INT(self.mtype)),
            ctypes.byref(_INT(phase)),
            ctypes.byref(_INT(n)),
            self.values.ctypes.data if self.values is not None else None,
            p.ia.ctypes.data_as(_IP) if p is not None else None,
            p.ja.ctypes.data_as(_IP) if p is not None else None,
            None,
            ctypes.byref(_INT(nrhs)),
            self.iparm.ctypes.data_as(_IP),
            ctypes.byref(_INT(0)),
            b.ctypes.data if b is not None else None,
            x.ctypes.data if x is not None else None,
            ctypes.byref(error),
        )
        return error.value

    def _check(self, error: int, what: str) -> None:
        if error == 0:
            return
        message = f"MKL PARDISO {what} failed: {_ERRORS.get(error, 'error')} ({error})"
        if error in _NUMERICAL:
            raise SolveError(message)
        raise RuntimeError(message)

    def release(self) -> None:
        if self.pattern is not None:
            self._call(-1, 3 * (len(self.pattern.offsets) - 1))
            self.pattern = None

    def __del__(self):
        try:
            self.release()
        except Exception:  # noqa: BLE001, S110 - interpreter shutdown
            pass

    def factor(self, A) -> int:
        n = A.nrow
        nnz = A.nnz_sync()
        offsets = A.offsets.numpy()[: n + 1]
        columns = A.columns.numpy()[:nnz]
        vals = A.values.numpy()[:nnz].reshape(-1)
        if self.pattern is None or not self.pattern.same(offsets, columns):
            t = time.perf_counter()
            self.release()
            self.pattern = _Pattern(offsets, columns, n, upper=self.symmetric)
            self.values = np.ascontiguousarray(vals[self.pattern.gather], dtype=np.float64)
            self._check(self._call(11, 3 * n), "analysis")
            self.analyses += 1
            STATS["analyses"] += 1
            STATS["seconds_analysis"] += time.perf_counter() - t
        else:
            self.values = np.ascontiguousarray(vals[self.pattern.gather], dtype=np.float64)
        t = time.perf_counter()
        self._check(self._call(22, 3 * n), "factorization")
        STATS["seconds_factorization"] += time.perf_counter() - t
        self.generation += 1
        return self.generation

    def back_solve_host(self, B: np.ndarray) -> np.ndarray:
        """X with A X = B; B has one right-hand side per row, (k, 3n)."""
        k, m = B.shape
        b = np.ascontiguousarray(B, dtype=np.float64)  # row-major (k, m) is PARDISO's column-major (m, k)
        x = np.empty_like(b)
        t = time.perf_counter()
        self._check(self._call(33, m, b, x, nrhs=k), "solve")
        STATS["seconds_solve"] += time.perf_counter() - t
        if not np.isfinite(x).all():
            raise SolveError("the MKL PARDISO solve returned a non-finite solution")
        return x


_solvers: dict[bool, PardisoSolver] = {}


def solver_for(symmetric: bool) -> PardisoSolver:
    """The PARDISO instance for the method: one per method in the process,
    as cudss.solver_for keeps one per device and size."""
    if symmetric not in _solvers:
        _solvers[symmetric] = PardisoSolver(symmetric)
    return _solvers[symmetric]


def stats() -> dict:
    return {("mkl-sym" if s else "mkl"): v.analyses for s, v in _solvers.items()}


def to_device(x: np.ndarray, device) -> wp.array:
    return wp.array(x.reshape(-1, 3), dtype=wp.vec3d, device=device)
