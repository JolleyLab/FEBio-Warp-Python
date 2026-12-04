"""Time MKL sparse matrix-vector products on the hex8 elasticity matrix in several storage forms.

Compares the call FEBio's CG solver makes (commit 45815f0c0: CSC of the lower
triangle, one-based, SPARSE_MATRIX_TYPE_SYMMETRIC, handle created and destroyed on
every product, no mkl_sparse_optimize) with alternatives, to see which change
would speed it up. All variants multiply the same full n x n matrix (the 64^3 cube
by default, assembled with hex8_numba) and are checked against SciPy.

Variants:
  febio          FEBio as written: create CSC lower + mv (symmetric) + destroy, per call
  sym_once       same matrix and descriptor, handle created once
  sym_opt        same, plus mkl_sparse_set_mv_hint + mkl_sparse_optimize
  csr_once       full scalar CSR, general, handle created once
  csr_opt        same, plus hint + optimize
  bsr_once       full 3x3 block BSR, general, handle created once
  bsr_opt        same, plus hint + optimize
  sparse_dot_mkl our benchmark's path: sparse_dot_mkl.dot_product_mkl on the BSR matrix
"""

import argparse
import ctypes
import glob
import json
import os
import statistics
import sys
import time

import numpy as np

# Locate the pip mkl runtime, as fem_solid_benchmark.MKL does.
if "MKL_RT" not in os.environ:
    found = sorted(glob.glob(os.path.join(sys.prefix, "Library", "bin", "mkl_rt*.dll")))
    os.add_dll_directory(os.path.dirname(found[-1]))
    os.environ["MKL_RT"] = found[-1]
import scipy.sparse as sp  # noqa: E402
import sparse_dot_mkl  # noqa: E402

import hex8_numba  # noqa: E402

lib = ctypes.CDLL(os.environ["MKL_RT"])

# MKL sparse enums (mkl_spblas.h)
INDEX_ZERO, INDEX_ONE = 0, 1
OP_NON_TRANSPOSE = 10
TYPE_GENERAL, TYPE_SYMMETRIC = 20, 21
FILL_LOWER, FILL_UPPER = 40, 41
DIAG_NON_UNIT = 50
LAYOUT_ROW_MAJOR = 101


class Descr(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("mode", ctypes.c_int), ("diag", ctypes.c_int)]


handle_t = ctypes.c_void_p
i32p = ctypes.POINTER(ctypes.c_int32)
f64p = ctypes.POINTER(ctypes.c_double)
lib.mkl_sparse_d_create_csc.argtypes = [
    ctypes.POINTER(handle_t),
    ctypes.c_int,
    ctypes.c_int32,
    ctypes.c_int32,
    i32p,
    i32p,
    i32p,
    f64p,
]
lib.mkl_sparse_d_create_csr.argtypes = lib.mkl_sparse_d_create_csc.argtypes
lib.mkl_sparse_d_create_bsr.argtypes = [
    ctypes.POINTER(handle_t),
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    i32p,
    i32p,
    i32p,
    f64p,
]
lib.mkl_sparse_d_mv.argtypes = [
    ctypes.c_int,
    ctypes.c_double,
    handle_t,
    Descr,
    f64p,
    ctypes.c_double,
    f64p,
]
lib.mkl_sparse_set_mv_hint.argtypes = [handle_t, ctypes.c_int, Descr, ctypes.c_int32]
lib.mkl_sparse_optimize.argtypes = [handle_t]
lib.mkl_sparse_destroy.argtypes = [handle_t]
for f in (
    "mkl_sparse_d_create_csc",
    "mkl_sparse_d_create_csr",
    "mkl_sparse_d_create_bsr",
    "mkl_sparse_d_mv",
    "mkl_sparse_set_mv_hint",
    "mkl_sparse_optimize",
    "mkl_sparse_destroy",
):
    getattr(lib, f).restype = ctypes.c_int
lib.MKL_Set_Num_Threads.argtypes = [ctypes.c_int]


def ptr(a, t):
    return a.ctypes.data_as(t)


def check(status, what):
    if status != 0:
        raise RuntimeError(f"{what} failed with status {status}")


class Compressed:
    """Arrays kept alive for an MKL handle, plus creation."""

    def __init__(self, kind, A, base, block=None):
        self.kind, self.base = kind, base
        if kind == "bsr":
            self.ptrs = (A.indptr + base).astype(np.int32)
            self.idx = (A.indices + base).astype(np.int32)
            self.val = np.ascontiguousarray(A.data, dtype=np.float64)
            self.nrow = A.shape[0] // 3
            self.block = 3
        else:
            self.ptrs = (A.indptr + base).astype(np.int32)
            self.idx = (A.indices + base).astype(np.int32)
            self.val = np.ascontiguousarray(A.data, dtype=np.float64)
            self.n = A.shape[0]

    def create(self):
        h = handle_t()
        if self.kind == "csc":
            s = lib.mkl_sparse_d_create_csc(
                ctypes.byref(h),
                self.base,
                self.n,
                self.n,
                ptr(self.ptrs, i32p),
                ptr(self.ptrs[1:], i32p),
                ptr(self.idx, i32p),
                ptr(self.val, f64p),
            )
        elif self.kind == "csr":
            s = lib.mkl_sparse_d_create_csr(
                ctypes.byref(h),
                self.base,
                self.n,
                self.n,
                ptr(self.ptrs, i32p),
                ptr(self.ptrs[1:], i32p),
                ptr(self.idx, i32p),
                ptr(self.val, f64p),
            )
        else:
            s = lib.mkl_sparse_d_create_bsr(
                ctypes.byref(h),
                self.base,
                LAYOUT_ROW_MAJOR,
                self.nrow,
                self.nrow,
                self.block,
                ptr(self.ptrs, i32p),
                ptr(self.ptrs[1:], i32p),
                ptr(self.idx, i32p),
                ptr(self.val, f64p),
            )
        check(s, f"create {self.kind}")
        return h


def optimize(h, descr, calls=1000):
    check(lib.mkl_sparse_set_mv_hint(h, OP_NON_TRANSPOSE, descr, calls), "set_mv_hint")
    check(lib.mkl_sparse_optimize(h), "optimize")


def mv(h, descr, x, y):
    check(
        lib.mkl_sparse_d_mv(
            OP_NON_TRANSPOSE, 1.0, h, descr, ptr(x, f64p), 0.0, ptr(y, f64p)
        ),
        "mv",
    )


def timed(f, repeats, warmup=5):
    for _ in range(warmup):
        f()
    ts = []
    for _ in range(repeats):
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts)


def build_matrix(n, threads=24):
    """Hex8 stiffness matrix (full, FP64, SciPy BSR with 3x3 blocks) of the n^3 cube
    of side 0.01 m, E = 1 MPa, nu = 0.3; returns (node coordinates, matrix)."""
    import numba

    m = n + 1
    h = 0.01 / n
    k, j, i = np.meshgrid(np.arange(m), np.arange(m), np.arange(m), indexing="ij")
    X = np.stack([i.ravel() * h, j.ravel() * h, k.ravel() * h], 1)
    node = np.arange(m**3, dtype=np.int32).reshape(m, m, m)  # [k, j, i]
    ek, ej, ei = (
        v.ravel()
        for v in np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")
    )
    corners = [
        (0, 0, 0),
        (1, 0, 0),
        (1, 1, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (1, 1, 1),
        (0, 1, 1),
    ]
    conn = np.stack([node[ek + c, ej + b, ei + a_] for a_, b, c in corners], 1).astype(
        np.int32
    )
    numba.set_num_threads(threads)
    lame, shear = 1e6 * 0.3 / (1.3 * 0.4), 1e6 / 2.6
    off, col, val = hex8_numba.assemble(X, conn, len(X), lame, shear)
    N = 3 * len(X)
    B = sp.bsr_matrix((val, col, off), shape=(N, N))
    B.sort_indices()
    return X, B


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--res", type=int, default=64)
    p.add_argument("--threads", type=int, nargs="+", default=[1, 8, 24])
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--output", default="outputs/fem_solid/mkl_spmv.json")
    a = p.parse_args()

    n = a.res
    X, B = build_matrix(n)
    N = B.shape[0]
    A = B.tocsr()
    A.sort_indices()
    L = sp.tril(A).tocsc()  # FEBio's storage: lower triangle, column-compressed
    L.sort_indices()
    asym = abs(A - A.T).max() / abs(A).max()
    print(
        f"{n}^3: {N} rows, full CSR nnz {A.nnz}, lower-triangle nnz {L.nnz}, BSR blocks {B.nnz // 9}, asymmetry {asym:.1e}"
    )

    x = np.random.default_rng(0).random(N)
    reference = A @ x
    sym = Descr(TYPE_SYMMETRIC, FILL_LOWER, DIAG_NON_UNIT)
    gen = Descr(TYPE_GENERAL, FILL_LOWER, DIAG_NON_UNIT)
    csc = Compressed("csc", L, INDEX_ONE)
    csr = Compressed("csr", A, INDEX_ZERO)
    bsr = Compressed("bsr", B, INDEX_ZERO)
    sizes = {
        "lower_csc_MB": (csc.val.nbytes + csc.idx.nbytes + csc.ptrs.nbytes) / 1e6,
        "full_csr_MB": (csr.val.nbytes + csr.idx.nbytes + csr.ptrs.nbytes) / 1e6,
        "full_bsr_MB": (bsr.val.nbytes + bsr.idx.nbytes + bsr.ptrs.nbytes) / 1e6,
    }
    print({k: round(v) for k, v in sizes.items()})

    rows = []
    for threads in a.threads:
        lib.MKL_Set_Num_Threads(threads)
        sparse_dot_mkl.mkl_set_num_threads(threads)
        y = np.zeros(N)
        results = {}

        def febio():
            hh = csc.create()
            mv(hh, sym, x, y)
            lib.mkl_sparse_destroy(hh)

        results["febio"] = (timed(febio, a.repeats), y.copy())
        for name, comp, descr, opt in (
            ("sym_once", csc, sym, False),
            ("sym_opt", csc, sym, True),
            ("csr_once", csr, gen, False),
            ("csr_opt", csr, gen, True),
            ("bsr_once", bsr, gen, False),
            ("bsr_opt", bsr, gen, True),
        ):
            hh = comp.create()
            if opt:
                optimize(hh, descr)
            results[name] = (timed(lambda: mv(hh, descr, x, y), a.repeats), y.copy())
            lib.mkl_sparse_destroy(hh)
        results["sparse_dot_mkl"] = (
            timed(
                lambda: sparse_dot_mkl.dot_product_mkl(B, x, out=y, out_scalar=0.0),
                a.repeats,
            ),
            y.copy(),
        )

        row = dict(res=n, threads=threads)
        for name, (t, yv) in results.items():
            err = float(np.max(np.abs(yv - reference)) / np.max(np.abs(reference)))
            if err > 1e-12:
                raise RuntimeError(f"{name}: result differs from SciPy by {err:.1e}")
            row[name + "_ms"] = 1e3 * t
        rows.append(row)
        print(
            f"threads {threads:2d}: "
            + ", ".join(
                f"{k[:-3]} {v:.2f} ms" for k, v in row.items() if k.endswith("_ms")
            ),
            flush=True,
        )
    with open(a.output, "w") as f:
        json.dump(dict(sizes=sizes, rows=rows), f, indent=2)


if __name__ == "__main__":
    main()
