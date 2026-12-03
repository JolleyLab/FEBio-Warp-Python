"""Reproduce FEBio's CG solve outside FEBio, then change one ingredient at a time.

Tests where the time per CG iteration goes in FEBio's "cg" linear solver (build
4.13.0.45815f0c0) by mirroring it on the same matrix:

  system   FEBio eliminates prescribed degrees of freedom, so every variant solves
           the reduced system K_ff u_f = -K_fd u_d (free nodes only) of the n^3
           cube with the affine boundary displacement.
  storage  "sym":  FEBio's form, CSC of the lower triangle, one-based, multiplied as
                   SPARSE_MATRIX_TYPE_SYMMETRIC with the MKL handle created and
                   destroyed on every product (as in RCICGSolver::matrix_vector_mult)
           "bsr":  full 3x3 block matrix, general, handle created once
  driver   "rci":  MKL's reverse-communication dcg with FEBio's settings
                   (ipar[8]=1 residual test, dpar[0]=tol on squared norms)
           "own":  our CG loop with MKL BLAS-1 calls (as in the Warp CPU benchmark),
                   stopping at |r| <= sqrt(tol) |b|, the same test

All four combinations reach the same tolerance; the exact solution checks them.
"""

import argparse
import ctypes
import json
import statistics
import time

import numpy as np
import scipy.sparse as sp

import mkl_spmv_test as mk

lib = mk.lib
for name in ("dcg_init", "dcg_check", "dcg", "dcg_get"):
    getattr(lib, name).restype = None
i32 = ctypes.c_int32
lib.cblas_ddot.argtypes = [i32, mk.f64p, i32, mk.f64p, i32]
lib.cblas_ddot.restype = ctypes.c_double
lib.cblas_daxpy.argtypes = [i32, ctypes.c_double, mk.f64p, i32, mk.f64p, i32]
lib.cblas_daxpy.restype = None
lib.cblas_dscal.argtypes = [i32, ctypes.c_double, mk.f64p, i32]
lib.cblas_dscal.restype = None

SYM = mk.Descr(mk.TYPE_SYMMETRIC, mk.FILL_LOWER, mk.DIAG_NON_UNIT)
GEN = mk.Descr(mk.TYPE_GENERAL, mk.FILL_LOWER, mk.DIAG_NON_UNIT)


def reduced_system(n):
    """Free-node block of the stiffness matrix and its right-hand side."""
    X, B = mk.build_matrix(n)
    h = 0.01 / n
    ijk = np.rint(X / h).astype(int)
    fixed_node = np.any((ijk == 0) | (ijk == n), axis=1)
    free = np.repeat(~fixed_node, 3)
    u_d = (X * np.array([0.001, -0.0002, 0.0003])).ravel()
    A = B.tocsr()
    Kff = A[free][:, free].tocsr()
    Kfd = A[free][:, ~free]
    b = -(Kfd @ u_d[~free])
    exact = u_d[free]
    Kff.sort_indices()
    return Kff, b, exact


class Product:
    """y = K x in FEBio's form ("sym") or full 3x3 blocks ("bsr")."""

    def __init__(self, kind, K):
        self.kind = kind
        if kind == "sym":
            L = sp.tril(K).tocsc()
            L.sort_indices()
            self.c = mk.Compressed("csc", L, mk.INDEX_ONE)
        else:
            Bf = K.tobsr(blocksize=(3, 3))
            Bf.sort_indices()
            self.c = mk.Compressed("bsr", Bf, mk.INDEX_ZERO)
            self.h = self.c.create()

    def __call__(self, x_ptr, y_ptr):
        if self.kind == "sym":
            h = self.c.create()
            mk.check(
                lib.mkl_sparse_d_mv(
                    mk.OP_NON_TRANSPOSE, 1.0, h, SYM, x_ptr, 0.0, y_ptr
                ),
                "mv",
            )
            lib.mkl_sparse_destroy(h)
        else:
            mk.check(
                lib.mkl_sparse_d_mv(
                    mk.OP_NON_TRANSPOSE, 1.0, self.h, GEN, x_ptr, 0.0, y_ptr
                ),
                "mv",
            )


def rci_cg(product, b, tol_sq, maxiter):
    """MKL dcg in reverse communication, set up exactly as FEBio's RCICGSolver::BackSolve."""
    n = i32(len(b))
    x = np.zeros(len(b))
    rhs = b.copy()
    tmp = np.zeros(4 * len(b))
    ipar = np.zeros(128, dtype=np.int32)
    dpar = np.zeros(128)
    rci = i32(0)
    args = (
        ctypes.byref(n),
        mk.ptr(x, mk.f64p),
        mk.ptr(rhs, mk.f64p),
        ctypes.byref(rci),
        mk.ptr(ipar, mk.i32p),
        mk.ptr(dpar, mk.f64p),
        mk.ptr(tmp, mk.f64p),
    )
    lib.dcg_init(*args)
    if rci.value != 0:
        raise RuntimeError("dcg_init failed")
    ipar[4] = maxiter  # max nr of iterations
    ipar[8] = 1  # do residual stopping test
    ipar[9] = 0  # no user-defined stopping test
    ipar[10] = 0  # no preconditioning
    dpar[0] = tol_sq  # relative tolerance (on squared norms)
    lib.dcg_check(*args)
    t_in = mk.ptr(tmp, mk.f64p)
    t_out = ctypes.cast(ctypes.addressof(t_in.contents) + 8 * len(b), mk.f64p)
    while True:
        lib.dcg(*args)
        if rci.value == 0:
            break
        if rci.value == 1:
            product(t_in, t_out)  # tmp[n:2n] = K tmp[0:n]
        else:
            raise RuntimeError(f"dcg returned rci_request {rci.value}")
    iters = i32(0)
    lib.dcg_get(*args, ctypes.byref(iters))
    return x, iters.value


def own_cg(product, b, tol_sq, maxiter):
    """The Warp CPU benchmark's CG loop (fem_solid_mixed.cpu_cg), same stopping test."""
    nn = len(b)
    x, r, p, q = np.zeros(nn), b.copy(), b.copy(), np.zeros(nn)
    X, R, P, Q = (mk.ptr(v, mk.f64p) for v in (x, r, p, q))
    rr = lib.cblas_ddot(nn, R, 1, R, 1)
    target = tol_sq * rr
    for k in range(maxiter):
        if rr <= target:
            return x, k
        product(P, Q)
        alpha = rr / lib.cblas_ddot(nn, P, 1, Q, 1)
        lib.cblas_daxpy(nn, alpha, P, 1, X, 1)
        lib.cblas_daxpy(nn, -alpha, Q, 1, R, 1)
        new = lib.cblas_ddot(nn, R, 1, R, 1)
        lib.cblas_dscal(nn, new / rr, P, 1)
        lib.cblas_daxpy(nn, 1.0, R, 1, P, 1)
        rr = new
    raise RuntimeError("own CG did not converge")


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--res", type=int, default=64)
    p.add_argument("--threads", type=int, nargs="+", default=[24])
    p.add_argument(
        "--tol",
        type=float,
        default=1e-20,
        help="squared-norm tolerance, as FEBio's cg tol",
    )
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--output", default="outputs/fem_solid/febio_mirror_cg.json")
    a = p.parse_args()
    K, b, exact = reduced_system(a.res)
    print(
        f"{a.res}^3 reduced system: {K.shape[0]} unknowns, {K.nnz} nonzeros", flush=True
    )
    rows = []
    for threads in a.threads:
        lib.MKL_Set_Num_Threads(threads)
        products = {kind: Product(kind, K) for kind in ("sym", "bsr")}
        mv_ms = {}
        xs = np.random.default_rng(0).random(K.shape[0])
        ys = np.zeros_like(xs)
        for kind, prod in products.items():
            mv_ms[kind] = 1e3 * mk.timed(
                lambda: prod(mk.ptr(xs, mk.f64p), mk.ptr(ys, mk.f64p)), 30
            )
        for driver, solve in (("rci", rci_cg), ("own", own_cg)):
            for kind, prod in products.items():
                times = []
                for _ in range(a.repeats):
                    t = time.perf_counter()
                    x, iters = solve(prod, b, a.tol, 5000)
                    times.append(time.perf_counter() - t)
                err = float(np.max(np.abs(x - exact)))
                total = statistics.median(times)
                row = dict(
                    res=a.res,
                    threads=threads,
                    driver=driver,
                    storage=kind,
                    iterations=iters,
                    solve_s=total,
                    ms_per_iteration=1e3 * total / iters,
                    product_ms=mv_ms[kind],
                    other_ms_per_iteration=1e3 * total / iters - mv_ms[kind],
                    max_error_m=err,
                )
                rows.append(row)
                print(
                    f"threads {threads:2d} {driver} + {kind}: {iters} iterations, {total:.2f} s, "
                    f"{row['ms_per_iteration']:.1f} ms/iteration (product {mv_ms[kind]:.1f} ms, "
                    f"other {row['other_ms_per_iteration']:.1f} ms), max error {err:.1e} m",
                    flush=True,
                )
    with open(a.output, "w") as f:
        json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
