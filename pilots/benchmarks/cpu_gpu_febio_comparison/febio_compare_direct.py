"""FEBio-Warp on CPU and GPU with sparse direct solvers, set up to compare with FEBio's mkl_dss.

Systems: the mirror solves FEBio's own system (febio_compare.full_pattern_system:
every DOF an equation, full stiffness pattern, prescribed couplings stored as
zeros); the other configurations solve the reduced system (free nodes only,
prescribed displacements moved to the right-hand side during assembly). Every run
ends with an FP64 internal-force residual evaluation.

Configurations:
  cpu_dss_mirror        Numba assembly of FEBio's system; MKL DSS exactly as
                        FEBio's MKLDSSolver: upper-triangle CSR (= FEBio's lower
                        CSC), one-based, MKL_DSS_SYMMETRIC, METIS_OPENMP ordering,
                        MKL_DSS_INDEFINITE factorization
  cpu_dss_chol          reduced system; MKL DSS with MKL_DSS_POSITIVE_DEFINITE
  cpu_dss_indef         reduced system; MKL DSS with MKL_DSS_INDEFINITE (FEBio's type)
  gpu_cudss_chol        Warp hex8 assembly, reduced system; cuDSS (nvmath-python),
                        upper triangle, SPD (Cholesky)
  gpu_cudss_sym         same with a symmetric indefinite factorization
  *_mixed               (any of the above) FP32 matrix
                        and single-precision factorization; correction steps
                        x += A32^-1 r(x) with the FP64 residual r, reusing the one
                        factorization, until |r| <= 1e-10 |r(0)|

Timed: assembly; analysis (structure + reordering / symbolic factorization);
factorization; solve (all solves); residual (all FP64 residuals). Converting the assembled 3x3-block matrix to the
scalar triangle each solver takes is timed but excluded (FEBio assembles straight
into its format). --hybrid lets cuDSS keep part of the factor in host memory.
"""

import argparse
import ctypes
import gc
import json
import statistics
import time

import numpy as np
import scipy.sparse as sp
import warp as wp

import febio_compare as fc
import hex8_numba
import mkl_spmv_test as mk

lib = mk.lib
I32 = ctypes.c_int32
I32P = ctypes.POINTER(I32)
H = ctypes.c_void_p
# mkl_dss.h
DSS_DEFAULTS = 0
DSS_SYMMETRIC = 536870976
DSS_METIS_OPENMP_ORDER = 268435840
DSS_POSITIVE_DEFINITE = 134217792
DSS_INDEFINITE = 134217856
lib.dss_create_.argtypes = [ctypes.POINTER(H), I32P]
lib.dss_define_structure_.argtypes = [
    ctypes.POINTER(H),
    I32P,
    I32P,
    I32P,
    I32P,
    I32P,
    I32P,
]
lib.dss_reorder_.argtypes = [ctypes.POINTER(H), I32P, I32P]
lib.dss_factor_real_.argtypes = [ctypes.POINTER(H), I32P, ctypes.c_void_p]
lib.dss_solve_real_.argtypes = [
    ctypes.POINTER(H),
    I32P,
    ctypes.c_void_p,
    I32P,
    ctypes.c_void_p,
]
lib.dss_delete_.argtypes = [ctypes.POINTER(H), I32P]
for f in (
    "dss_create_",
    "dss_define_structure_",
    "dss_reorder_",
    "dss_factor_real_",
    "dss_solve_real_",
    "dss_delete_",
):
    getattr(lib, f).restype = I32


def ref(v):
    return ctypes.byref(I32(v))


def dss_check(err, what):
    if err != 0:
        raise RuntimeError(f"MKL DSS {what} failed with error {err}")


DSS_SINGLE_PRECISION = 65536
#: Cap on the correction steps of the mixed configurations (None: until the FP64
#: residual meets 1e-10; 1: one single-precision solve, as FEBio's precision=single).
MAX_STEPS = None
MIRROR_GENERAL = False  # --cudss-general: gpu mirror as GENERAL (LU), full matrix


def upper_csr_one_based(off, col, val, nblocks):
    """Upper triangle (incl. diagonal) of a 3x3-block matrix as one-based scalar CSR.

    Stored zeros are kept, so a full-pattern matrix keeps FEBio's nonzero count.
    """
    N = 3 * nblocks
    C = sp.bsr_matrix((val, col, off), shape=(N, N)).tocoo()
    keep = C.col >= C.row
    U = sp.csr_matrix((C.data[keep], (C.row[keep], C.col[keep])), shape=(N, N))
    U.sort_indices()
    return (
        (U.indptr + 1).astype(np.int32),
        (U.indices + 1).astype(np.int32),
        np.ascontiguousarray(U.data),
        N,
    )


class Dss:
    """MKL DSS as FEBio's MKLDSSolver drives it, in FP64 or single precision."""

    def __init__(self, rows, cols, vals, N, single):
        self.N, self.single = N, single
        self.vals = vals
        self.h = H()
        dss_check(
            lib.dss_create_(
                ctypes.byref(self.h),
                ref(DSS_SINGLE_PRECISION if single else DSS_DEFAULTS),
            ),
            "create",
        )
        dss_check(
            lib.dss_define_structure_(
                ctypes.byref(self.h),
                ref(DSS_SYMMETRIC),
                mk.ptr(rows, I32P),
                ref(N),
                ref(N),
                mk.ptr(cols, I32P),
                ref(len(vals)),
            ),
            "define_structure",
        )
        dss_check(
            lib.dss_reorder_(ctypes.byref(self.h), ref(DSS_METIS_OPENMP_ORDER), None),
            "reorder",
        )

    def factor(self, kind):
        dss_check(
            lib.dss_factor_real_(
                ctypes.byref(self.h), ref(kind), self.vals.ctypes.data
            ),
            "factor",
        )

    def solve(self, b):
        dtype = np.float32 if self.single else np.float64
        rhs = np.ascontiguousarray(b, dtype=dtype)
        x = np.zeros(self.N, dtype=dtype)
        dss_check(
            lib.dss_solve_real_(
                ctypes.byref(self.h),
                ref(DSS_DEFAULTS),
                rhs.ctypes.data,
                ref(1),
                x.ctypes.data,
            ),
            "solve",
        )
        return x.astype(np.float64)

    def delete(self):
        dss_check(lib.dss_delete_(ctypes.byref(self.h), ref(DSS_DEFAULTS)), "delete")


def cpu_run(config, M, residual):
    """cpu_dss_mirror[_mixed]: FEBio's full-pattern system, indefinite factorization.
    cpu_dss_chol[_mixed]: reduced system, Cholesky. *_mixed: single-precision matrix
    and factorization, FP64 residual, correction steps reusing the factorization."""
    t = {}
    mixed = config.endswith("_mixed")
    full = config.startswith("cpu_dss_mirror")
    dtype = np.float32 if mixed else np.float64
    t0 = time.perf_counter()
    if full:
        off, col, val, b_full = fc.full_pattern_system(M, dtype)
        nblocks = len(M["X"])
    else:
        off, col, val, rhs = hex8_numba.assemble_reduced(
            M["X"], M["conn"], M["eq"], M["u_d"], fc.LAME, fc.SHEAR, dtype
        )
        nblocks = M["nfree"]
    t["assembly"] = time.perf_counter() - t0
    start = time.perf_counter()
    rows, cols, vals, N = upper_csr_one_based(off, col, val, nblocks)
    t["conversion_excluded"] = time.perf_counter() - start
    free_idx = (3 * M["free_nodes"][:, None] + np.arange(3)).ravel() if full else None

    def to_system(r_free):
        if not full:
            return r_free
        v = np.zeros(N)
        v[free_idx] = r_free
        return v

    def from_system(x_sys):
        return x_sys[free_idx] if full else x_sys

    start = time.perf_counter()
    dss = Dss(rows, cols, vals, N, single=mixed)
    t["analysis"] = time.perf_counter() - start
    start = time.perf_counter()
    dss.factor(DSS_INDEFINITE if (full or "indef" in config) else DSS_POSITIVE_DEFINITE)
    t["factorization"] = time.perf_counter() - start
    t["solve"] = t["residual"] = 0.0
    if not mixed:
        b = from_system(b_full) if full else rhs.ravel()
        start = time.perf_counter()
        x = from_system(dss.solve(b_full if full else b))
        t["solve"] = time.perf_counter() - start
        start = time.perf_counter()
        r = residual(x)
        t["residual"] = time.perf_counter() - start
        steps = 1
    else:
        x = np.zeros(3 * M["nfree"])
        start = time.perf_counter()
        r = b = residual(x)
        t["residual"] += time.perf_counter() - start
        r0_sq = float(b @ b)
        steps = 0
        while float(r @ r) > fc.TOL_SQ * r0_sq:
            if MAX_STEPS and steps >= MAX_STEPS:
                break
            if steps >= 30:
                raise RuntimeError("correction steps did not converge")
            start = time.perf_counter()
            x += from_system(dss.solve(to_system(r)))
            t["solve"] += time.perf_counter() - start
            steps += 1
            start = time.perf_counter()
            r = residual(x)
            t["residual"] += time.perf_counter() - start
    dss.delete()
    info = dict(
        steps=steps,
        equations=N,
        stored_nonzeros_upper=len(vals),
        relative_residual=float(np.linalg.norm(r) / np.linalg.norm(b)),
        max_error_m=float(np.max(np.abs(x.reshape(-1, 3) - M["exact"]))),
    )
    return t, info


def _mtlayer():
    """cuDSS threading layer shipped with nvidia-cudss (Windows: vcomp, Linux: gomp)."""
    import glob, os, sys

    pattern = os.path.join(
        sys.prefix,
        "Lib",
        "site-packages",
        "nvidia",
        "cu13",
        "bin",
        "cudss_mtlayer_*.dll",
    )
    found = glob.glob(pattern) or glob.glob(
        os.path.join(
            sys.prefix,
            "lib*",
            "python*",
            "site-packages",
            "nvidia",
            "cu13",
            "lib",
            "libcudss_mtlayer_gomp.so*",
        )
    )
    return found[0] if found else None


def cudss_handle_with_threads():
    """A cuDSS handle with the threading layer attached, for nvmath's `handle` option.

    Passing the layer through nvmath's `multithreading_lib` option crashes the
    process on Windows (cuDSS 0.8, nvmath-python 1.0.1), but attaching it directly
    with cudssSetThreadingLayer works. Returns (library, handle).
    """
    import os

    folder = os.path.dirname(MTLAYER)
    os.add_dll_directory(folder)
    name = "cudss64_0.dll" if os.name == "nt" else "libcudss.so.0"
    lib = ctypes.CDLL(os.path.join(folder, name))
    handle = ctypes.c_void_p()
    if lib.cudssCreate(ctypes.byref(handle)) != 0:
        raise RuntimeError("cudssCreate failed")
    lib.cudssSetThreadingLayer.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    if lib.cudssSetThreadingLayer(handle, MTLAYER.encode()) != 0:
        raise RuntimeError("cudssSetThreadingLayer failed")
    return lib, handle


MTLAYER = _mtlayer()
MTLAYER_MIN_EQUATIONS = 50000


def gpu_mirror_run(config, G, use_mtlayer=False):
    """gpu_cudss_mirror[_mixed]: FEBio's own system (every DOF an equation,
    prescribed couplings stored as zeros; febio_compare.full_pattern_system) solved
    by cuDSS, symmetric indefinite, upper triangle. The system is assembled on the
    host with Numba (FEBio-Warp's GPU assembly makes the reduced system only);
    assembly is a small part of the total. The FP64 residual is evaluated on the GPU
    as in gpu_run."""
    import cupy
    import cupyx.scipy.sparse as csp
    from nvmath.sparse import advanced as adv

    def sync():
        wp.synchronize()
        cupy.cuda.Device().synchronize()
        return time.perf_counter()

    t = {}
    mixed = config.endswith("_mixed")
    dtype = np.float32 if mixed else np.float64
    M = G.M
    t0 = sync()
    off, col, val, b_full = fc.full_pattern_system(M, dtype)
    t["assembly"] = sync() - t0
    start = sync()
    nn = len(M["X"])
    N = 3 * nn
    C = sp.bsr_matrix((val, col, off), shape=(N, N)).tocoo()
    keep = np.ones_like(C.row, dtype=bool) if MIRROR_GENERAL else C.col >= C.row
    U = sp.csr_matrix((C.data[keep], (C.row[keep], C.col[keep])), shape=(N, N))
    U.sort_indices()
    A = csp.csr_matrix(
        (cupy.asarray(U.data), cupy.asarray(U.indices), cupy.asarray(U.indptr)),
        shape=(N, N),
    )
    del C, U, keep, val
    free_idx = cupy.asarray((3 * M["free_nodes"][:, None] + np.arange(3)).ravel())
    r = wp.zeros(M["nfree"], dtype=wp.vec3d)
    x = wp.zeros(M["nfree"], dtype=wp.vec3d)  # FP64 solution (free nodes)
    rc = cupy.asarray(r).reshape(-1)
    xc = cupy.asarray(x).reshape(-1)
    if mixed:
        G.residual(x, r)
        bc = cupy.zeros(N, dtype=cupy.float32)
        bc[free_idx] = rc.astype(cupy.float32)
    else:
        bc = cupy.asarray(b_full)
    t["conversion_excluded"] = sync() - start
    use_mtlayer = use_mtlayer and N >= MTLAYER_MIN_EQUATIONS
    threaded_lib, threaded_handle = (
        cudss_handle_with_threads() if use_mtlayer else (None, None)
    )
    options = adv.DirectSolverOptions(
        sparse_system_type=adv.DirectSolverMatrixType.GENERAL
        if MIRROR_GENERAL
        else adv.DirectSolverMatrixType.SYMMETRIC,
        sparse_system_view=adv.DirectSolverMatrixViewType.FULL
        if MIRROR_GENERAL
        else adv.DirectSolverMatrixViewType.UPPER,
        handle=threaded_handle.value if threaded_handle is not None else None,
    )
    with adv.DirectSolver(A, bc, options=options, execution=adv.ExecutionCUDA()) as solver:
        start = sync()
        solver.plan()
        t["analysis"] = sync() - start
        est = solver.plan_info.memory_estimates
        memory_estimates = {
            k: int(est[k])
            for k in ("permanent_device_memory", "peak_device_memory", "peak_host_memory")
        }
        start = sync()
        solver.factorize()
        t["factorization"] = sync() - start
        t["solve"] = t["residual"] = 0.0
        if not mixed:
            start = sync()
            xc[:] = solver.solve()[free_idx]
            t["solve"] = sync() - start
            start = sync()
            G.residual(x, r)
            t["residual"] = sync() - start
            steps = 1
            b_norm = float(cupy.linalg.norm(bc))
        else:
            b_norm = r0 = fc.fsm.norm(r)
            steps = 0
            while fc.fsm.norm(r) > 1e-10 * r0:
                if MAX_STEPS and steps >= MAX_STEPS:
                    break
                if steps >= 30:
                    raise RuntimeError("correction steps did not converge")
                start = sync()
                if steps > 0:
                    bc[:] = 0
                    bc[free_idx] = rc.astype(cupy.float32)
                    solver.reset_operands(b=bc)
                xc += solver.solve()[free_idx].astype(cupy.float64)
                t["solve"] += sync() - start
                steps += 1
                start = sync()
                G.residual(x, r)
                t["residual"] += sync() - start
    info = dict(
        steps=steps,
        equations=N,
        relative_residual=fc.fsm.norm(r) / b_norm,
        max_error_m=float(np.max(np.abs(x.numpy() - M["exact"]))),
        cudss_threading_layer=bool(use_mtlayer),
        cudss_matrix="general/full" if MIRROR_GENERAL else "symmetric/upper",
        cudss_memory_estimates=memory_estimates,
    )
    del A, bc, xc, rc, solver
    if threaded_handle is not None:
        threaded_lib.cudssDestroy(threaded_handle)
    cupy.get_default_memory_pool().free_all_blocks()
    return t, info


def gpu_run(config, G, hybrid, use_mtlayer=False):
    import cupy
    import cupyx.scipy.sparse as csp
    from nvmath.sparse import advanced as adv

    def sync():
        wp.synchronize()
        cupy.cuda.Device().synchronize()
        return time.perf_counter()

    t = {}
    mixed = config.endswith("_mixed")
    t0 = sync()
    K, b = fc.gpu_assemble(G, "fp32" if mixed else "fp64")
    t["assembly"] = sync() - t0
    start = sync()
    nnzb = K.nnz
    brow = cupy.repeat(
        cupy.arange(K.nrow, dtype=cupy.int32),
        cupy.diff(cupy.asarray(K.offsets)[: K.nrow + 1]).astype(cupy.int64),
    )
    bcol = cupy.asarray(K.columns)[:nnzb]
    bval = cupy.asarray(K.values)[:nnzb]  # (nnzb, 3, 3)
    ii, jj = cupy.meshgrid(
        cupy.arange(3, dtype=cupy.int32),
        cupy.arange(3, dtype=cupy.int32),
        indexing="ij",
    )
    rows = (3 * brow[:, None, None] + ii).ravel()
    cols = (3 * bcol[:, None, None] + jj).ravel()
    data = bval.reshape(-1)
    keep = cols >= rows  # upper triangle including the diagonal
    N = 3 * K.nrow
    A = csp.coo_matrix((data[keep], (rows[keep], cols[keep])), shape=(N, N)).tocsr()
    A.sort_indices()
    r = wp.zeros_like(b)
    x = wp.zeros_like(b)  # FP64 solution (free nodes)
    if mixed:
        G.residual(x, r)  # b = r(0) in FP64; the solver works on its FP32 copy
        bc = cupy.asarray(r).reshape(-1).astype(cupy.float32)
    else:
        bc = cupy.asarray(b).reshape(-1).copy()
    del brow, bcol, bval, rows, cols, data, keep
    t["conversion_excluded"] = sync() - start
    kind = (
        adv.DirectSolverMatrixType.SPD
        if config.startswith("gpu_cudss_chol")
        else adv.DirectSolverMatrixType.SYMMETRIC
    )
    # The threading layer crashes (access violation in its worker threads) on small
    # systems, e.g. the 16^3 cube with 10,125 equations, so it is only used above
    # MTLAYER_MIN_EQUATIONS; analysis there takes well under 0.1 s anyway.
    use_mtlayer = use_mtlayer and 3 * K.nrow >= MTLAYER_MIN_EQUATIONS
    threaded_lib, threaded_handle = (
        cudss_handle_with_threads() if use_mtlayer else (None, None)
    )
    options = adv.DirectSolverOptions(
        sparse_system_type=kind,
        sparse_system_view=adv.DirectSolverMatrixViewType.UPPER,
        # cuDSS's host-side analysis is single-threaded unless given its threading
        # layer (--cudss-mtlayer), attached through our own handle (see
        # cudss_handle_with_threads).
        handle=threaded_handle.value if threaded_handle is not None else None,
    )
    execution = adv.ExecutionCUDA(
        hybrid_memory_mode_options=adv.HybridMemoryModeOptions(
            hybrid_memory_mode=hybrid
        )
    )
    with adv.DirectSolver(A, bc, options=options, execution=execution) as solver:
        start = sync()
        solver.plan()
        t["analysis"] = sync() - start
        start = sync()
        solver.factorize()
        t["factorization"] = sync() - start
        xc = cupy.asarray(x).reshape(-1)  # FP64 view of the Warp solution
        t["solve"] = t["residual"] = 0.0
        if not mixed:
            start = sync()
            xc[:] = solver.solve()
            t["solve"] = sync() - start
            start = sync()
            G.residual(x, r)
            t["residual"] = sync() - start
            steps = 1
            b_norm = fc.fsm.norm(b)
        else:
            b_norm = r0 = fc.fsm.norm(r)
            steps = 0
            while fc.fsm.norm(r) > 1e-10 * r0:
                if MAX_STEPS and steps >= MAX_STEPS:
                    break
                if steps >= 30:
                    raise RuntimeError("correction steps did not converge")
                start = sync()
                if steps > 0:
                    solver.reset_operands(
                        b=cupy.asarray(r).reshape(-1).astype(cupy.float32)
                    )
                xc += solver.solve().astype(cupy.float64)
                t["solve"] += sync() - start
                steps += 1
                start = sync()
                G.residual(x, r)
                t["residual"] += sync() - start
    info = dict(
        steps=steps,
        relative_residual=fc.fsm.norm(r) / b_norm,
        max_error_m=float(np.max(np.abs(x.numpy() - G.M["exact"]))),
        hybrid_memory=hybrid,
    )
    del A, bc, xc, solver
    if threaded_handle is not None:
        threaded_lib.cudssDestroy(threaded_handle)
    info["cudss_threading_layer"] = bool(use_mtlayer)
    cupy.get_default_memory_pool().free_all_blocks()
    return t, info


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--sizes", type=int, nargs="+", default=[16, 32, 48, 64])
    p.add_argument(
        "--configs",
        nargs="+",
        default=["cpu_dss_mirror", "cpu_dss_chol", "gpu_cudss_chol", "gpu_cudss_sym"],
    )
    p.add_argument("--threads", type=int, default=24)
    p.add_argument(
        "--hybrid",
        action="store_true",
        help="cuDSS hybrid memory mode (factor partly in host memory)",
    )
    p.add_argument(
        "--cudss-mtlayer",
        action="store_true",
        help="use cuDSS's threading layer for host-side reordering",
    )
    p.add_argument(
        "--mixed-steps",
        type=int,
        default=None,
        help="cap the correction steps of *_mixed configs (1 = one FP32 solve, as FEBio)",
    )
    p.add_argument(
        "--cudss-general",
        action="store_true",
        help="gpu_cudss_mirror*: cuDSS GENERAL (LU) on the full matrix instead of "
        "SYMMETRIC on the upper triangle",
    )
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--output", default="outputs/fem_solid/febio_compare_direct.json")
    a = p.parse_args()
    global MAX_STEPS, MIRROR_GENERAL
    MAX_STEPS = a.mixed_steps
    MIRROR_GENERAL = a.cudss_general
    import numba

    numba.set_num_threads(a.threads)
    lib.MKL_Set_Num_Threads(a.threads)
    wp.config.quiet = True
    wp.init()
    rows = []
    for n in a.sizes:
        M = fc.mesh(n)
        cpu_residual = (
            fc.CpuResidual(M) if any(c.startswith("cpu") for c in a.configs) else None
        )
        G = None
        for config in a.configs:
            try:
                runs = []
                for _ in range(a.repeats + 1):  # first run warms up
                    if config.startswith("cpu"):
                        runs.append(cpu_run(config, M, cpu_residual))
                    else:
                        with wp.ScopedDevice("cuda:0"):
                            G = G or fc.GpuMesh(M)
                            if config.startswith("gpu_cudss_mirror"):
                                runs.append(gpu_mirror_run(config, G, a.cudss_mtlayer))
                            else:
                                runs.append(gpu_run(config, G, a.hybrid, a.cudss_mtlayer))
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
                parts = ("assembly", "analysis", "factorization", "solve", "residual")
                totals = [sum(t[k] for k in parts) for t in timed]
                row["total_s"] = statistics.median(totals)
                row["total_range_s"] = [min(totals), max(totals)]
                row["mixed_steps_cap"] = MAX_STEPS
                if row["max_error_m"] > 1e-10 and not MAX_STEPS:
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
