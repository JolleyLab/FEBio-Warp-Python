"""FEBio-Warp on CPU and GPU, set up to be comparable with FEBio's CG solve.

The optimized and mixed configurations solve the reduced system: equations for
free nodes only, prescribed displacements moved to the right-hand side during
assembly (b = -K_fd u_d). The mirror solves FEBio's own system instead (see
full_pattern_system): every DOF is an equation and the full stiffness pattern is
stored, with prescribed couplings as zeros. Both give the same free-node
solution. The linear solve starts from zero and stops at |r|^2 <= 1e-20 |b|^2
(FEBio's cg with tol = 1e-20), and the solve ends with one FP64 internal-force
residual evaluation.

Configurations (all CPU runs use --threads for Numba and MKL):
  cpu_mirror  Numba assembly (FP64) of FEBio's full-pattern system; FEBio's linear
              solve: lower-triangle CSC, one-based, SPARSE_MATRIX_TYPE_SYMMETRIC
              with the MKL handle created on every product, MKL RCI dcg
  cpu_opt     Numba assembly (FP64); full 3x3-block MKL product (handle once)
              driven by a plain CG loop on MKL BLAS-1
  cpu_mixed   Numba assembly (FP32); correction steps with an FP64 residual,
              CG on the FP32 matrix with FP64 vectors (Numba product)
  gpu_opt     Warp hex8 assembly (FP64), Warp CG on the full 3x3-block matrix
  gpu_mixed   Warp hex8 assembly (FP32); correction steps with an FP64 residual

Timed parts: assembly (matrix and right-hand side), solve (linear solve, and for
mixed precision its correction steps with their residuals), residual (FP64
residual evaluations), total = their sum. Mesh set-up, equation numbering,
node-to-element maps and kernel compilation are excluded. Two set-up steps are
timed but excluded from the total because FEBio's equivalents happen inside its
assembly: conversion of the assembled matrix to FEBio's CSC form (cpu_mirror),
and creating the MKL matrix handle (cpu_opt).
"""

import argparse
import gc
import json
import statistics
import time

import numpy as np
import scipy.sparse as sp
import warp as wp
from warp.optim.linear import cg
from warp.sparse import bsr_set_from_triplets, bsr_zeros

import fem_solid_mixed as fsm
import febio_mirror_cg as mirror
import hex8_numba
import mkl_spmv_test as mk

YOUNG, POISSON = 1.0e6, 0.3
LAME = YOUNG * POISSON / ((1 + POISSON) * (1 - 2 * POISSON))
SHEAR = YOUNG / (2 * (1 + POISSON))
STRAIN = np.array([0.001, -0.0002, 0.0003])
TOL_SQ = 1e-20  # outer tolerance on squared norms (relative residual 1e-10)
lib = mk.lib


def tick():
    wp.synchronize()
    return time.perf_counter()


# ----------------------------------------------------------------------------- mesh


def mesh(n):
    """Cube of side 0.01 m, nodes x-fastest (the order FEBio and febio_cube.py use)."""
    m = n + 1
    h = 0.01 / n
    k, j, i = np.meshgrid(np.arange(m), np.arange(m), np.arange(m), indexing="ij")
    ii, jj, kk = i.ravel(), j.ravel(), k.ravel()
    X = np.stack([ii * h, jj * h, kk * h], 1)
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
    conn = np.stack([node[ek + c, ej + b, ei + a] for a, b, c in corners], 1).astype(
        np.int32
    )
    fixed = (ii == 0) | (ii == n) | (jj == 0) | (jj == n) | (kk == 0) | (kk == n)
    eq = np.full(len(X), -1, dtype=np.int32)
    free_nodes = np.nonzero(~fixed)[0].astype(np.int32)
    eq[free_nodes] = np.arange(len(free_nodes), dtype=np.int32)
    u_d = np.where(fixed[:, None], X * STRAIN, 0.0)
    exact = (X * STRAIN)[free_nodes]
    return dict(
        X=X,
        conn=conn,
        eq=eq,
        free_nodes=free_nodes,
        u_d=u_d,
        exact=exact,
        nfree=len(free_nodes),
    )


# ----------------------------------------------------------------------------- CPU


class CpuResidual:
    """r_f = -f_int(u)[free] in FP64 (no external load), element by element."""

    def __init__(self, M):
        self.M = M
        self.ne_offsets, self.ne_entries = hex8_numba.node_to_elements(
            M["conn"], len(M["X"])
        )
        self.Fe = np.empty((M["conn"].shape[0], 8, 3))
        self.f = np.empty((len(M["X"]), 3))
        self.U = M["u_d"].copy()

    def __call__(self, u_free):
        M = self.M
        self.U[M["free_nodes"]] = u_free.reshape(-1, 3)
        hex8_numba.internal_forces(
            M["X"],
            M["conn"],
            self.ne_offsets,
            self.ne_entries,
            self.U,
            LAME,
            SHEAR,
            self.Fe,
            self.f,
        )
        return -self.f[M["free_nodes"]].ravel()


def own_cg(matvec, b, tol_sq, maxiter=5000):
    """Plain CG from x = 0 with MKL BLAS-1; stops at |r|^2 <= tol_sq |b|^2."""
    n = len(b)
    x, r, p, q = np.zeros(n), b.copy(), b.copy(), np.zeros(n)
    X, R, P, Q = (mk.ptr(v, mk.f64p) for v in (x, r, p, q))
    rr = lib.cblas_ddot(n, R, 1, R, 1)
    target = tol_sq * rr
    for k in range(maxiter):
        if rr <= target:
            return x, k
        matvec(p, q)
        alpha = rr / lib.cblas_ddot(n, P, 1, Q, 1)
        lib.cblas_daxpy(n, alpha, P, 1, X, 1)
        lib.cblas_daxpy(n, -alpha, Q, 1, R, 1)
        new = lib.cblas_ddot(n, R, 1, R, 1)
        lib.cblas_dscal(n, new / rr, P, 1)
        lib.cblas_daxpy(n, 1.0, R, 1, P, 1)
        rr = new
    raise RuntimeError("CG did not converge")


def full_pattern_system(M, dtype=np.float64):
    """FEBio's system: an equation for every DOF, with the full stiffness pattern.

    FEBio (4.13, as its log shows: equations = all DOFs, nonzeros = the full
    matrix) keeps prescribed DOFs as equations. Their couplings stay in the
    sparsity pattern as stored zeros, their diagonal blocks are the identity, and
    their right-hand side is zero (the prescribed values are applied directly), so
    the free part of the solution is the same as for the reduced system. Returns
    (offsets, columns, values) of the 3x3-block matrix in `dtype` and the FP64
    right-hand side (N,).
    """
    nn = len(M["X"])
    off, col, val = hex8_numba.assemble(M["X"], M["conn"], nn, LAME, SHEAR, dtype)
    y = np.empty((nn, 3))
    hex8_numba.bsr_mv(off, col, val, M["u_d"], y)  # K u_d, before zeroing
    fixed_node = M["eq"] < 0
    rhs = np.where(fixed_node[:, None], 0.0, -y)
    brow = np.repeat(np.arange(nn, dtype=np.int32), np.diff(off))
    couple = fixed_node[brow] | fixed_node[col]
    val[couple] = 0
    val[couple & (brow == col)] = np.eye(3, dtype=dtype)
    return off, col, val, rhs.ravel()


def free_part(x_full, M):
    """Free-node entries of a full-system vector, in reduced equation order."""
    return x_full.reshape(-1, 3)[M["free_nodes"]].ravel()


def cpu_run(config, M, residual, inner_tol_sq):
    t = {}
    dtype = np.float32 if config == "cpu_mixed" else np.float64
    t0 = time.perf_counter()
    if config == "cpu_mirror":
        off, col, val, b_full = full_pattern_system(M)
        b = free_part(b_full, M)
    else:
        off, col, val, rhs = hex8_numba.assemble_reduced(
            M["X"], M["conn"], M["eq"], M["u_d"], LAME, SHEAR, dtype
        )
        b = rhs.ravel()
    t["assembly"] = time.perf_counter() - t0
    N = 3 * M["nfree"]
    info = {}
    if config == "cpu_mirror":
        start = time.perf_counter()
        Nf = len(b_full)
        K = sp.bsr_matrix((val, col, off), shape=(Nf, Nf)).tocsr()
        product = mirror.Product(
            "sym", K
        )  # lower-triangle CSC (stored zeros kept), one-based
        t["conversion_excluded"] = time.perf_counter() - start
        start = time.perf_counter()
        x_full, iters = mirror.rci_cg(product, b_full, TOL_SQ, 5000)
        t["solve"] = time.perf_counter() - start
        x = free_part(x_full, M)
        info.update(
            iterations=iters,
            steps=1,
            equations=Nf,
            stored_nonzeros_lower=int(product.c.val.size),
        )
    elif config == "cpu_opt":
        start = time.perf_counter()
        comp = mk.Compressed(
            "bsr", sp.bsr_matrix((val, col, off), shape=(N, N)), mk.INDEX_ZERO
        )
        handle = comp.create()
        t["handle_excluded"] = time.perf_counter() - start

        def matvec(p, q):
            mk.check(
                lib.mkl_sparse_d_mv(
                    mk.OP_NON_TRANSPOSE,
                    1.0,
                    handle,
                    mirror.GEN,
                    mk.ptr(p, mk.f64p),
                    0.0,
                    mk.ptr(q, mk.f64p),
                ),
                "mv",
            )

        start = time.perf_counter()
        x, iters = own_cg(matvec, b, TOL_SQ)
        t["solve"] = time.perf_counter() - start
        lib.mkl_sparse_destroy(handle)
        info.update(iterations=iters, steps=1)
    else:  # cpu_mixed: correction steps, FP32 matrix with FP64 vectors, FP64 residual

        def matvec(p, q):
            hex8_numba.bsr_mv(off, col, val, p.reshape(-1, 3), q.reshape(-1, 3))

        start = time.perf_counter()
        x = np.zeros(N)
        res_time = 0.0
        rs = time.perf_counter()
        r = residual(x)
        res_time += time.perf_counter() - rs
        r0_sq = float(r @ r)
        iters = steps = 0
        while float(r @ r) > TOL_SQ * r0_sq:
            if steps >= 30:
                raise RuntimeError("correction steps did not converge")
            dx, k = own_cg(matvec, r, inner_tol_sq)
            x += dx
            iters += k
            steps += 1
            rs = time.perf_counter()
            r = residual(x)
            res_time += time.perf_counter() - rs
        t["solve"] = time.perf_counter() - start - res_time
        t["residual"] = res_time
        info.update(iterations=iters, steps=steps)
    if config != "cpu_mixed":
        start = time.perf_counter()
        r = residual(x)  # FEBio's final residual evaluation
        t["residual"] = time.perf_counter() - start
    info["relative_residual"] = float(np.linalg.norm(r) / np.linalg.norm(b))
    info["max_error_m"] = float(np.max(np.abs(x.reshape(-1, 3) - M["exact"])))
    return t, info


# ----------------------------------------------------------------------------- GPU


def make_reduce_kernel(block, with_rhs):
    """Map full-node triplets to free equations; prescribed columns go to the rhs."""

    @wp.kernel(module="unique")
    def reduce_triplets(
        eq: wp.array(dtype=wp.int32),
        u_d: wp.array(dtype=wp.vec3d),
        rows: wp.array(dtype=int),
        cols: wp.array(dtype=int),
        blocks: wp.array(dtype=block),
        rhs: wp.array(dtype=wp.vec3d),
    ):
        t = wp.tid()
        r = eq[rows[t]]
        c = eq[cols[t]]
        if r >= 0 and c < 0 and with_rhs != 0:
            wp.atomic_sub(rhs, r, wp.mat33d(blocks[t]) * u_d[cols[t]])
        rows[t] = r
        if c < 0:
            rows[t] = -1  # drop: either a prescribed row or a prescribed column
        cols[t] = c

    return reduce_triplets


@wp.kernel
def scatter_free(
    u_free: wp.array(dtype=wp.vec3d),
    free_nodes: wp.array(dtype=wp.int32),
    U: wp.array(dtype=wp.vec3d),
):
    i = wp.tid()
    U[free_nodes[i]] = u_free[i]


@wp.kernel
def gather_negated(
    f: wp.array(dtype=wp.vec3d),
    free_nodes: wp.array(dtype=wp.int32),
    r: wp.array(dtype=wp.vec3d),
):
    i = wp.tid()
    r[i] = -f[free_nodes[i]]


@wp.kernel
def add_into(x: wp.array(dtype=wp.vec3d), dx: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    x[i] = x[i] + dx[i]


class GpuMesh:
    def __init__(self, M):
        self.M = M
        self.positions = wp.array(M["X"], dtype=wp.vec3d)
        self.conn = wp.array(M["conn"], dtype=int)
        self.eq = wp.array(M["eq"], dtype=wp.int32)
        self.u_d = wp.array(M["u_d"], dtype=wp.vec3d)
        self.free_nodes = wp.array(M["free_nodes"], dtype=wp.int32)
        self.U = wp.clone(self.u_d)
        self.f = wp.zeros_like(self.u_d)
        self.reduce = {
            p: make_reduce_kernel(fsm.kernels(p)["block"], 1 if p == "fp64" else 0)
            for p in ("fp64", "fp32")
        }

    def residual(self, u_free, r):
        """r = -f_int(u)[free], FP64."""
        wp.launch(
            scatter_free, dim=u_free.shape[0], inputs=[u_free, self.free_nodes, self.U]
        )
        self.f.zero_()
        wp.launch(
            fsm.hex8_internal_forces,
            dim=self.conn.shape[0],
            inputs=[
                self.positions,
                self.conn,
                self.U,
                wp.float64(LAME),
                wp.float64(SHEAR),
                self.f,
            ],
        )
        wp.launch(gather_negated, dim=r.shape[0], inputs=[self.f, self.free_nodes, r])


def gpu_assemble(G, precision):
    k = fsm.kernels(precision)
    count = G.conn.shape[0] * 64
    rows = wp.empty(count, dtype=int)
    cols = wp.empty(count, dtype=int)
    blocks = wp.empty(count, dtype=k["block"])
    scalar = wp.float32 if precision == "fp32" else wp.float64
    wp.launch(
        k["hex8"],
        dim=G.conn.shape[0],
        inputs=[G.positions, G.conn, scalar(LAME), scalar(SHEAR), rows, cols, blocks],
    )
    rhs = wp.zeros(G.M["nfree"], dtype=wp.vec3d)
    wp.launch(
        G.reduce[precision], dim=count, inputs=[G.eq, G.u_d, rows, cols, blocks, rhs]
    )
    K = bsr_zeros(G.M["nfree"], G.M["nfree"], block_type=k["block"])
    bsr_set_from_triplets(K, rows, cols, blocks)
    K.nnz_sync()  # exact count, so bsr_mv picks its untiled CUDA kernel
    return K, rhs


def gpu_run(config, G, inner_tol):
    t = {}
    t0 = tick()
    K, b = gpu_assemble(G, "fp32" if config == "gpu_mixed" else "fp64")
    t["assembly"] = tick() - t0
    info = {}
    r = wp.zeros_like(b)
    if config == "gpu_opt":
        x = wp.zeros_like(b)
        start = tick()
        iters, _, _ = cg(K, b, x, tol=1e-10, atol=0.0, maxiter=5000, check_every=10)
        t["solve"] = tick() - start
        start = tick()
        G.residual(x, r)
        t["residual"] = tick() - start
        info.update(iterations=int(iters), steps=1)
    else:
        operator = fsm.gpu_operator(K, "fp32")
        x = wp.zeros_like(b)
        dx = wp.zeros_like(b)
        start = tick()
        res_time = 0.0
        rs = tick()
        G.residual(x, r)
        res_time += tick() - rs
        r0 = fsm.norm(r)
        iters = steps = 0
        while fsm.norm(r) > 1e-10 * r0:
            if steps >= 30:
                raise RuntimeError("correction steps did not converge")
            dx.zero_()
            k, _, _ = cg(
                operator, r, dx, tol=inner_tol, atol=0.0, maxiter=5000, check_every=10
            )
            wp.launch(add_into, dim=x.shape[0], inputs=[x, dx])
            iters += int(k)
            steps += 1
            rs = tick()
            G.residual(x, r)
            res_time += tick() - rs
        t["solve"] = tick() - start - res_time
        t["residual"] = res_time
        info.update(iterations=iters, steps=steps)
    info["relative_residual"] = (
        fsm.norm(r) / fsm.norm(b) if config == "gpu_opt" else None
    )
    info["max_error_m"] = float(np.max(np.abs(x.numpy() - G.M["exact"])))
    return t, info


# ----------------------------------------------------------------------------- driver


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--sizes", type=int, nargs="+", default=[16, 32, 48, 64, 80])
    p.add_argument(
        "--configs",
        nargs="+",
        default=["cpu_mirror", "cpu_opt", "cpu_mixed", "gpu_opt", "gpu_mixed"],
    )
    p.add_argument("--threads", type=int, default=24)
    p.add_argument(
        "--inner-tol",
        type=float,
        default=1e-5,
        help="relative CG tolerance per correction step",
    )
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--output", default="outputs/fem_solid/febio_compare.json")
    a = p.parse_args()
    import numba

    numba.set_num_threads(a.threads)
    lib.MKL_Set_Num_Threads(a.threads)
    wp.config.quiet = True
    wp.init()
    rows = []
    for n in a.sizes:
        M = mesh(n)
        cpu_residual = (
            CpuResidual(M) if any(c.startswith("cpu") for c in a.configs) else None
        )
        G = None
        for config in a.configs:
            try:
                runs = []
                for _ in range(a.repeats + 1):  # first run warms up (JIT, allocation)
                    if config.startswith("cpu"):
                        runs.append(cpu_run(config, M, cpu_residual, a.inner_tol**2))
                    else:
                        with wp.ScopedDevice("cuda:0"):
                            G = G or GpuMesh(M)
                            runs.append(gpu_run(config, G, a.inner_tol))
                    gc.collect()
            except Exception as exc:
                row = dict(res=n, config=config, failed=repr(exc)[:400])
            else:
                timed = [r[0] for r in runs[1:]]
                row = dict(
                    res=n,
                    config=config,
                    free_dof=3 * M["nfree"],
                    threads=a.threads,
                    **runs[-1][1],
                )
                for key in timed[0]:
                    row[key + "_s"] = statistics.median(t[key] for t in timed)
                totals = [t["assembly"] + t["solve"] + t["residual"] for t in timed]
                row["total_s"] = statistics.median(totals)
                row["total_range_s"] = [min(totals), max(totals)]
                if row["max_error_m"] > 1e-10:
                    row["failed"] = (
                        f"accuracy check failed: max error {row['max_error_m']:.2e} m"
                    )
            rows.append(row)
            print(
                {
                    k: (float(f"{v:.4g}") if isinstance(v, float) else v)
                    for k, v in row.items()
                },
                flush=True,
            )
            with open(a.output, "w") as f:
                json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
