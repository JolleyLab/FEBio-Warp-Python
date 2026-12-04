"""Time the linear elastic solid pilot on CPU and GPU over increasing mesh sizes.

Same affine manufactured solution, forms and boundary conditions as fem_solid.py.
Each size runs once untimed (kernel compilation, allocation), then the median of
the timed repeats is reported. Warp's CPU kernels run on a single thread.

Two CG solvers are timed on the same system. "warp" is warp.optim.linear.cg as used
by the pilot; in Warp 1.19 its tiled dot product is evaluated redundantly on CPU
(512 logical threads per 512-entry tile), so it is not a fair CPU baseline. "plain"
is an unpreconditioned CG without tiles, for a like-for-like comparison.
"""

import argparse
import gc
import statistics
import time
import numpy as np
import warp as wp
import warp.fem as fem
from warp.optim.linear import cg
from warp.sparse import bsr_mv, bsr_set_from_triplets, bsr_zeros

from warp_febio_pilot.backends.warp_fem_elasticity import prescribed_displacement
from warp_febio_pilot.constraints.dirichlet import project_nodal_boundary
from warp_febio_pilot.elements.linear_elastic_solid import linear_elastic_stiffness
from warp_febio_pilot.io.results import write_report


def tick():
    wp.synchronize()
    return time.perf_counter()


@wp.kernel
def update_x_r(
    alpha: wp.float64,
    p: wp.array(dtype=wp.vec3d),
    q: wp.array(dtype=wp.vec3d),
    x: wp.array(dtype=wp.vec3d),
    r: wp.array(dtype=wp.vec3d),
):
    i = wp.tid()
    x[i] = x[i] + alpha * p[i]
    r[i] = r[i] - alpha * q[i]


@wp.kernel
def update_p(
    beta: wp.float64, r: wp.array(dtype=wp.vec3d), p: wp.array(dtype=wp.vec3d)
):
    i = wp.tid()
    p[i] = r[i] + beta * p[i]


def plain_cg(A, b, x, tol, atol, maxiter):
    """Unpreconditioned CG from x = 0, host-driven; returns iterations, residual, tol."""
    dot = wp.utils.array_inner
    r, p, q = wp.clone(b), wp.clone(b), wp.zeros_like(b)
    rr = dot(r, r)
    target = max(atol, tol * rr**0.5)
    for k in range(maxiter):
        if rr**0.5 <= target:
            return k, rr**0.5, target
        bsr_mv(A, p, q)
        alpha = rr / dot(p, q)
        wp.launch(update_x_r, dim=len(b), inputs=[alpha, p, q, x, r])
        new = dot(r, r)
        wp.launch(update_p, dim=len(b), inputs=[new / rr, r, p])
        rr = new
    raise RuntimeError("plain_cg did not converge")


class MKL:
    """Multithreaded CPU CG through Intel MKL: sparse products and BLAS-1 vector ops.

    Requires the optional packages sparse-dot-mkl, mkl and scipy. The pip mkl wheel
    puts mkl_rt in <venv>/Library/bin, which sparse_dot_mkl does not search on
    Windows, so it is located here.
    """

    def __init__(self):
        import ctypes
        import glob
        import os
        import sys

        if "MKL_RT" not in os.environ:
            found = sorted(
                glob.glob(os.path.join(sys.prefix, "Library", "bin", "mkl_rt*.dll"))
            )
            if found:
                os.add_dll_directory(os.path.dirname(found[-1]))
                os.environ["MKL_RT"] = found[-1]
        import scipy.sparse
        import sparse_dot_mkl

        self.sp, self.sdm = scipy.sparse, sparse_dot_mkl
        lib = ctypes.CDLL(os.environ["MKL_RT"]) if "MKL_RT" in os.environ else None
        if lib is None:
            raise ImportError("mkl_rt not found")
        ptr, i32, f64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
        self.ddot = lib.cblas_ddot
        self.ddot.argtypes, self.ddot.restype = [i32, ptr, i32, ptr, i32], f64
        self.daxpy = lib.cblas_daxpy
        self.daxpy.argtypes, self.daxpy.restype = [i32, f64, ptr, i32, ptr, i32], None
        self.dscal = lib.cblas_dscal
        self.dscal.argtypes, self.dscal.restype = [i32, f64, ptr, i32], None
        self.version = sparse_dot_mkl.get_version_string()

    def set_threads(self, n):
        self.sdm.mkl_set_num_threads(n)

    def export(self, matrix, fmt="csr"):
        """Copy a Warp 3x3-block BSR matrix to a SciPy matrix (host, int32 indices)."""
        nnz = matrix.nnz_sync()
        n = matrix.nrow * 3
        bsr = self.sp.bsr_matrix(
            (
                matrix.values.numpy()[:nnz],
                matrix.columns.numpy()[:nnz].astype(np.int32),
                matrix.offsets.numpy().astype(np.int32),
            ),
            shape=(n, n),
        )
        return bsr if fmt == "bsr" else bsr.tocsr()

    def cg(self, A, b, tol, atol, maxiter):
        """Same unpreconditioned CG as plain_cg, from x = 0; returns x, iterations, tol."""
        n = len(b)
        x, r, p, q = np.zeros(n), b.copy(), b.copy(), np.zeros(n)
        X, R, P, Q = (v.ctypes.data for v in (x, r, p, q))
        rr = self.ddot(n, R, 1, R, 1)
        target = max(atol, tol * rr**0.5)
        for k in range(maxiter):
            if rr**0.5 <= target:
                return x, k, target
            self.sdm.dot_product_mkl(A, p, out=q, out_scalar=0.0)
            alpha = rr / self.ddot(n, P, 1, Q, 1)
            self.daxpy(n, alpha, P, 1, X, 1)
            self.daxpy(n, -alpha, Q, 1, R, 1)
            new = self.ddot(n, R, 1, R, 1)
            self.dscal(n, new / rr, P, 1)
            self.daxpy(n, 1.0, R, 1, P, 1)
            rr = new
        raise RuntimeError("MKL cg did not converge")


@wp.func
def affine_displacement(x: wp.vec3d):
    # Same prescribed field as prescribed_displacement in the pilot backend.
    return wp.vec3d(
        wp.float64(0.001) * x[0], wp.float64(-0.0002) * x[1], wp.float64(0.0003) * x[2]
    )


@fem.integrand
def boundary_indicator(s: fem.Sample, v: fem.Field):
    return wp.dot(wp.vec3d(wp.float64(1.0)), v(s))


@wp.kernel
def mark_fixed_nodes(
    weights: wp.array(dtype=wp.vec3d),
    positions: wp.array(dtype=wp.vec3d),
    fixed: wp.array(dtype=wp.int32),
    values: wp.array(dtype=wp.vec3d),
):
    node = wp.tid()
    if wp.length_sq(weights[node]) > wp.float64(0.0):
        fixed[node] = 1
        values[node] = affine_displacement(positions[node])


@wp.kernel
def eliminate_fixed_rows_and_columns(
    offsets: wp.array(dtype=int),
    columns: wp.array(dtype=int),
    blocks: wp.array(dtype=wp.mat33d),
    fixed: wp.array(dtype=wp.int32),
    values: wp.array(dtype=wp.vec3d),
    rhs: wp.array(dtype=wp.vec3d),
):
    row = wp.tid()
    for k in range(offsets[row], offsets[row + 1]):
        col = columns[k]
        if fixed[row] != 0 or fixed[col] != 0:
            if row == col:
                blocks[k] = wp.identity(n=3, dtype=wp.float64)
            else:
                blocks[k] = wp.mat33d(wp.float64(0.0))
    if fixed[row] != 0:
        rhs[row] = values[row]


def eliminate_boundary(matrix, rhs, space, boundary):
    """Dirichlet conditions by direct elimination: one matrix-vector product and one
    pass over the stored blocks, instead of the pilot's (I-P) K (I-P) + P projection.
    Gives the same system; boundary rows keep their blocks, set to zero or identity.
    """
    # Nodal integration over the boundary is nonzero exactly at boundary nodes, the
    # same nodes the pilot's projector constrains.
    test = fem.make_test(space, domain=boundary)
    weights = fem.integrate(
        boundary_indicator, fields={"v": test}, assembly="nodal", output_dtype=wp.vec3d
    )
    fixed = wp.zeros(space.node_count(), dtype=wp.int32)
    values = wp.zeros_like(rhs)
    wp.launch(
        mark_fixed_nodes,
        dim=space.node_count(),
        inputs=[weights, space.node_positions(), fixed, values],
    )
    # Move the known boundary displacements to the right-hand side: rhs -= K u_D.
    bsr_mv(matrix, values, rhs, alpha=-1.0, beta=1.0)
    wp.launch(
        eliminate_fixed_rows_and_columns,
        dim=matrix.nrow,
        inputs=[matrix.offsets, matrix.columns, matrix.values, fixed, values, rhs],
    )
    # fem.integrate leaves matrix.nnz as an upper bound (the triplet count). bsr_mv
    # uses nnz to choose its CUDA kernel and picks the slower tiled one when nnz is
    # overstated, so read back the exact count (one small device-to-host copy).
    matrix.nnz_sync()


mat83d = wp.types.matrix(shape=(8, 3), dtype=wp.float64)


@wp.func
def hex8_corner(a: int):
    """Natural coordinates of node a: bottom face (-1,-1,-1), (1,-1,-1), (1,1,-1),
    (-1,1,-1), then the top face in the same order."""
    xi = wp.float64(-1.0)
    eta = wp.float64(-1.0)
    zeta = wp.float64(-1.0)
    if a == 1 or a == 2 or a == 5 or a == 6:
        xi = wp.float64(1.0)
    if a == 2 or a == 3 or a == 6 or a == 7:
        eta = wp.float64(1.0)
    if a >= 4:
        zeta = wp.float64(1.0)
    return wp.vec3d(xi, eta, zeta)


# Unrolling the nested fixed-size loops makes compilation impractically slow
# (more than 30 min on CPU), so loops are kept as loops.
@wp.kernel(module="unique", module_options={"max_unroll": 1})
def hex8_elasticity_triplets(
    positions: wp.array(dtype=wp.vec3d),
    connectivity: wp.array2d(dtype=int),
    lame: wp.float64,
    shear: wp.float64,
    rows: wp.array(dtype=int),
    cols: wp.array(dtype=int),
    blocks: wp.array(dtype=wp.mat33d),
):
    """Stiffness of one trilinear hexahedron as 64 3x3 node blocks (triplets).

    Isotropic small-strain elasticity, 2x2x2 Gauss quadrature, general (non-affine)
    element geometry. Block (a, b), entry (i, j), couples test node a, component i,
    with trial node b, component j:
        sum_q w_q det J_q [lame g_a g_b^T + shear g_b g_a^T + shear (g_a . g_b) I]
    where g_a is the spatial gradient of shape function a. Symmetric pairs are
    computed once.
    """
    e = wp.tid()
    base = e * 64
    zero = wp.mat33d(wp.float64(0.0))
    for a in range(8):
        for b in range(8):
            rows[base + a * 8 + b] = connectivity[e, a]
            cols[base + a * 8 + b] = connectivity[e, b]
            blocks[base + a * 8 + b] = zero

    eye = wp.identity(n=3, dtype=wp.float64)
    gauss = wp.float64(0.5773502691896257)  # 1/sqrt(3); all weights are 1
    eighth = wp.float64(0.125)
    one = wp.float64(1.0)
    for q in range(8):
        p = hex8_corner(q) * gauss
        # Reference gradients dN_a/dxi and Jacobian J_ij = sum_a x_a,i dN_a/dxi_j
        dN = mat83d(wp.float64(0.0))
        J = wp.mat33d(wp.float64(0.0))
        for a in range(8):
            c = hex8_corner(a)
            d = wp.vec3d(
                eighth * c[0] * (one + c[1] * p[1]) * (one + c[2] * p[2]),
                eighth * c[1] * (one + c[0] * p[0]) * (one + c[2] * p[2]),
                eighth * c[2] * (one + c[0] * p[0]) * (one + c[1] * p[1]),
            )
            dN[a] = d
            J += wp.outer(positions[connectivity[e, a]], d)
        weight = wp.determinant(J)
        inv_t = wp.transpose(wp.inverse(J))
        G = mat83d(wp.float64(0.0))
        for a in range(8):
            G[a] = inv_t * dN[a]
        for a in range(8):
            ga = G[a]
            for b in range(a, 8):
                gb = G[b]
                k = weight * (
                    lame * wp.outer(ga, gb)
                    + shear * wp.outer(gb, ga)
                    + shear * wp.dot(ga, gb) * eye
                )
                blocks[base + a * 8 + b] = blocks[base + a * 8 + b] + k
                if b != a:
                    blocks[base + b * 8 + a] = blocks[base + b * 8 + a] + wp.transpose(
                        k
                    )


def hex8_connectivity(space, device=None):
    """Element-to-node table (n_elements x 8) for this structured test mesh, built from
    the space's own node numbering and positions. Stands in for mesh input; it is
    not part of the timed assembly."""
    positions = space.node_positions()
    x = positions.numpy()
    axes = [np.unique(np.round(x[:, d], 12)) for d in range(3)]
    ijk = np.stack(
        [np.searchsorted(axes[d], np.round(x[:, d], 12)) for d in range(3)], 1
    )
    n = [len(axis) for axis in axes]
    node = np.empty(n, dtype=np.int32)
    node[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = np.arange(len(x), dtype=np.int32)
    i, j, k = np.meshgrid(*[np.arange(m - 1) for m in n], indexing="ij")
    i, j, k = i.ravel(), j.ravel(), k.ravel()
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
    conn = np.stack([node[i + di, j + dj, k + dk] for di, dj, dk in corners], 1)
    return positions, wp.array(conn, dtype=int, device=device)


def assemble_hex8(positions, connectivity, node_count, lame, shear):
    """Assemble the global block matrix from per-element triplets."""
    count = connectivity.shape[0] * 64
    rows = wp.empty(count, dtype=int)
    cols = wp.empty(count, dtype=int)
    blocks = wp.empty(count, dtype=wp.mat33d)
    wp.launch(
        hex8_elasticity_triplets,
        dim=connectivity.shape[0],
        inputs=[
            positions,
            connectivity,
            wp.float64(lame),
            wp.float64(shear),
            rows,
            cols,
            blocks,
        ],
    )
    matrix = bsr_zeros(node_count, node_count, block_type=wp.mat33d)
    bsr_set_from_triplets(matrix, rows, cols, blocks)
    return matrix


def assemble_numba(X, conn, node_count, lame, shear):
    """Multicore CPU assembly (hex8_numba.py), wrapped as a Warp CPU matrix without copying
    (zero-copy Warp arrays keep a reference to their NumPy buffers)."""
    import hex8_numba

    if wp.get_device().is_cuda:
        raise ValueError("numba assembly is CPU-only")
    offsets, columns, values = hex8_numba.assemble(X, conn, node_count, lame, shear)
    matrix = bsr_zeros(node_count, node_count, block_type=wp.mat33d)
    matrix.offsets = wp.array(offsets, dtype=int, copy=False)
    matrix.columns = wp.array(columns, dtype=int, copy=False)
    matrix.values = wp.array(values, dtype=wp.mat33d, copy=False)
    matrix.nnz = int(offsets[-1])
    return matrix


def solve(
    res,
    skip_warp_cg=False,
    mkl=None,
    mkl_threads=(),
    mkl_format="csr",
    bc="eliminate",
    assembly="hex8",
):
    # Mesh and function space set-up (and, for hex8, the element-to-node table that
    # a mesh file would provide) are excluded from the timed assembly.
    start = tick()
    geometry = fem.Grid3D(
        res=wp.vec3i(res, res, res),
        bounds_lo=wp.vec3d(0.0),
        bounds_hi=wp.vec3d(0.01),
        scalar_type=wp.float64,
    )
    space = fem.make_polynomial_space(geometry, degree=1, dtype=wp.vec3d)
    if assembly in ("hex8", "numba"):
        positions, connectivity = hex8_connectivity(space)
    if assembly == "numba":
        X = positions.numpy()
        conn = connectivity.numpy()
    young, poisson = 1.0e6, 0.3
    lame = young * poisson / ((1 + poisson) * (1 - 2 * poisson))
    shear = young / (2 * (1 + poisson))
    t0 = tick()
    if assembly == "hex8":
        matrix = assemble_hex8(positions, connectivity, space.node_count(), lame, shear)
    elif assembly == "numba":
        matrix = assemble_numba(X, conn, space.node_count(), lame, shear)
    else:
        cells = fem.Cells(geometry)
        matrix = fem.integrate(
            linear_elastic_stiffness,
            fields={
                "u": fem.make_trial(space, domain=cells),
                "v": fem.make_test(space, domain=cells),
            },
            values={"lame": wp.float64(lame), "shear": wp.float64(shear)},
        )
    t1 = tick()
    rhs = wp.zeros(space.node_count(), dtype=wp.vec3d)
    boundary = fem.BoundarySides(geometry)
    if bc == "eliminate":
        eliminate_boundary(matrix, rhs, space, boundary)
    else:
        project_nodal_boundary(matrix, rhs, space, boundary, prescribed_displacement)
    t2 = tick()
    times = dict(setup=t0 - start, assembly=t1 - t0, boundary=t2 - t1)
    info = dict(nodes=space.node_count(), dof=3 * space.node_count())
    expected = space.node_positions().numpy() * np.array([0.001, -0.0002, 0.0003])
    for name in ("plain", "warp"):
        if name == "warp" and skip_warp_cg:
            continue
        solution = wp.zeros_like(rhs)
        kw = dict(tol=1e-10, atol=1e-13, maxiter=5000)
        start = tick()
        if name == "plain":
            iterations, _, tolerance = plain_cg(matrix, rhs, solution, **kw)
        else:
            iterations, _, tolerance = cg(matrix, rhs, solution, check_every=10, **kw)
        times[name + "_cg"] = tick() - start
        error = float(np.max(np.abs(solution.numpy() - expected)))
        actual = wp.clone(rhs)
        bsr_mv(matrix, solution, actual, alpha=-1.0, beta=1.0)
        residual = float(np.linalg.norm(actual.numpy()))
        if error > 1e-10 or residual > max(1e-11, 10 * float(tolerance)):
            raise RuntimeError(f"{name} failed: error={error}, residual={residual}")
        info[name + "_iterations"] = int(iterations)
        info[name + "_max_error_m"] = error
        times["total_" + name] = t2 - t0 + times[name + "_cg"]
    if mkl is not None and mkl_threads:
        start = tick()
        A = mkl.export(matrix, mkl_format)
        b = rhs.numpy().ravel().copy()
        times["mkl_export"] = time.perf_counter() - start
        for threads in mkl_threads:
            mkl.set_threads(threads)
            name = f"mkl{threads}"
            start = time.perf_counter()
            x, iterations, tolerance = mkl.cg(A, b, tol=1e-10, atol=1e-13, maxiter=5000)
            times[name + "_cg"] = time.perf_counter() - start
            error = float(np.max(np.abs(x.reshape(-1, 3) - expected)))
            residual = float(np.linalg.norm(b - A @ x))
            if error > 1e-10 or residual > max(1e-11, 10 * float(tolerance)):
                raise RuntimeError(f"{name} failed: error={error}, residual={residual}")
            info[name + "_iterations"] = int(iterations)
            info[name + "_max_error_m"] = error
            times["total_" + name] = t2 - t0 + times["mkl_export"] + times[name + "_cg"]
    return times, info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes", type=int, nargs="+", default=[8, 16, 32, 48, 64])
    p.add_argument("--devices", nargs="+", default=["cpu", "cuda:0"])
    p.add_argument(
        "--max-cpu-warp-cg",
        type=int,
        default=32,
        help="skip Warp's slow built-in CG on CPU above this size",
    )
    p.add_argument(
        "--mkl-threads",
        type=int,
        nargs="*",
        default=[],
        help="also solve CPU runs with MKL CG at these thread counts (needs sparse-dot-mkl, mkl, scipy)",
    )
    p.add_argument("--mkl-format", choices=["csr", "bsr"], default="bsr")
    p.add_argument(
        "--bc",
        choices=["eliminate", "projector"],
        default="eliminate",
        help="direct row/column elimination, or the pilot's projector (fem.project_linear_system)",
    )
    p.add_argument(
        "--assembly",
        choices=["hex8", "fem"],
        default="hex8",
        help="custom hex8 element kernel, or the pilot's warp.fem integrate",
    )
    p.add_argument(
        "--cpu-assembly",
        choices=["hex8", "fem", "numba"],
        help="assembly for CPU runs (default: same as --assembly); numba is multicore",
    )
    p.add_argument(
        "--numba-threads",
        type=int,
        help="threads for numba assembly (default: Numba's)",
    )
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--output", default="outputs/fem_solid/benchmark.json")
    a = p.parse_args()
    wp.config.quiet = True
    wp.init()
    mkl = MKL() if a.mkl_threads else None
    if a.numba_threads:
        import numba

        numba.set_num_threads(a.numba_threads)
    if mkl is not None:
        print(mkl.version, flush=True)
    rows = []
    for res in a.sizes:
        for device in a.devices:
            try:
                with wp.ScopedDevice(device):
                    runs = []
                    for _ in range(a.repeats + 1):
                        runs.append(
                            solve(
                                res,
                                device == "cpu" and res > a.max_cpu_warp_cg,
                                mkl if device == "cpu" else None,
                                a.mkl_threads,
                                a.mkl_format,
                                a.bc,
                                (
                                    (a.cpu_assembly or a.assembly)
                                    if device == "cpu"
                                    else a.assembly
                                ),
                            )
                        )
                        gc.collect()
            except Exception as exc:
                row = dict(res=res, device=device, failed=repr(exc)[:300])
            else:
                timed = [r[0] for r in runs[1:]]
                row = dict(res=res, device=device, **runs[-1][1])
                for k in timed[0]:
                    row[k + "_s"] = statistics.median(t[k] for t in timed)
                totals = [t["total_plain"] for t in timed]
                row["total_plain_range_s"] = [min(totals), max(totals)]
                row["first_run_s"] = sum(
                    v for k, v in runs[0][0].items() if not k.startswith("total")
                )
            rows.append(row)
            print(row, flush=True)
            write_report(a.output, rows)
