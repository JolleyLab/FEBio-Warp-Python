"""FP64 versus mixed precision for the fem_solid benchmark problem, on CPU and GPU.

Four configurations, each assembling, applying boundary conditions and solving the
same linear-elastic cube problem as fem_solid_benchmark.py:

  CPU FP64   Numba multicore assembly (FP64) + MKL CG (FP64 matrix and vectors)
  CPU mixed  Numba multicore assembly (FP32) + CG with an FP32 matrix and FP64 vectors
             (Numba matrix-vector product, MKL vector operations) + FP64 residual
  GPU FP64   Warp hex8 assembly (FP64) + Warp CG (FP64 matrix and vectors)
  GPU mixed  Warp hex8 assembly (FP32) + Warp CG with an FP32 matrix and FP64 vectors
             (custom matrix-vector kernel) + FP64 residual

Mixed precision follows the structure of a Newton solve. The residual
r(u) = f_ext - f_int(u) is evaluated element by element in FP64 and only the matrix
(the tangent) is FP32. Starting from u = boundary values, each step solves
A32 du = r(u) by CG to a loose tolerance (--inner-tol), updates u += du and
re-evaluates r(u), until |r(u)| <= 1e-10 |r(u0)|, the same relative tolerance as the
FP64 CG. In a real Newton solve these correction steps coincide with Newton
iterations that happen anyway, so this linear benchmark charges mixed precision for
extra solves that a nonlinear simulation would not pay.

Every configuration's result is checked against the exact solution and its FP64
residual is recomputed without the matrix, so all four meet the same accuracy test.
Calibration runs replace the library matrix-vector product in the FP64 solves with
the custom one used by mixed precision (FP64 values), so differences between the
FP64 and mixed solves are not just differences in kernel quality.
"""

import argparse
import gc
import statistics
import time

import numpy as np
import warp as wp
import warp.fem as fem
from warp.optim.linear import LinearOperator, cg
from warp.sparse import bsr_mv, bsr_set_from_triplets, bsr_zeros

import fem_solid_benchmark as bench
import hex8_numba
from warp_febio_pilot.io.results import write_report

TOL = 1e-10
ATOL = 1e-13
YOUNG, POISSON = 1.0e6, 0.3
LAME = YOUNG * POISSON / ((1 + POISSON) * (1 - 2 * POISSON))
SHEAR = YOUNG / (2 * (1 + POISSON))
tick = bench.tick


# ----------------------------------------------------------------------------- Warp kernels


def make_hex8_kernel(scalar):
    """Warp hex8 element-triplet kernel computing in `scalar` (wp.float32 or wp.float64).

    Same formulation as fem_solid_benchmark.hex8_elasticity_triplets. Coordinates
    are made relative to the element's first node in FP64 before rounding.
    """
    vec3 = wp.types.vector(length=3, dtype=scalar)
    mat33 = wp.types.matrix(shape=(3, 3), dtype=scalar)
    mat83 = wp.types.matrix(shape=(8, 3), dtype=scalar)

    @wp.kernel(module="unique", module_options={"max_unroll": 1})
    def hex8_triplets(
        positions: wp.array(dtype=wp.vec3d),
        connectivity: wp.array2d(dtype=int),
        lame: scalar,
        shear: scalar,
        rows: wp.array(dtype=int),
        cols: wp.array(dtype=int),
        blocks: wp.array(dtype=mat33),
    ):
        e = wp.tid()
        base = e * 64
        zero = mat33(scalar(0.0))
        for a in range(8):
            for b in range(8):
                rows[base + a * 8 + b] = connectivity[e, a]
                cols[base + a * 8 + b] = connectivity[e, b]
                blocks[base + a * 8 + b] = zero
        eye = wp.identity(n=3, dtype=scalar)
        gauss = scalar(0.5773502691896257)
        eighth = scalar(0.125)
        one = scalar(1.0)
        x0 = positions[connectivity[e, 0]]
        for q in range(8):
            p = vec3(bench.hex8_corner(q)) * gauss
            dN = mat83(scalar(0.0))
            J = mat33(scalar(0.0))
            for a in range(8):
                c = vec3(bench.hex8_corner(a))
                d = vec3(
                    eighth * c[0] * (one + c[1] * p[1]) * (one + c[2] * p[2]),
                    eighth * c[1] * (one + c[0] * p[0]) * (one + c[2] * p[2]),
                    eighth * c[2] * (one + c[0] * p[0]) * (one + c[1] * p[1]),
                )
                dN[a] = d
                J += wp.outer(vec3(positions[connectivity[e, a]] - x0), d)
            weight = wp.determinant(J)
            inv_t = wp.transpose(wp.inverse(J))
            G = mat83(scalar(0.0))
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
                        blocks[base + b * 8 + a] = blocks[
                            base + b * 8 + a
                        ] + wp.transpose(k)

    return hex8_triplets, mat33


@wp.kernel(module="unique", module_options={"max_unroll": 1})
def hex8_internal_forces(
    positions: wp.array(dtype=wp.vec3d),
    connectivity: wp.array2d(dtype=int),
    u: wp.array(dtype=wp.vec3d),
    lame: wp.float64,
    shear: wp.float64,
    f: wp.array(dtype=wp.vec3d),
):
    """FP64 internal forces element by element (matrix-free), added to f atomically."""
    e = wp.tid()
    gauss = wp.float64(0.5773502691896257)
    eighth = wp.float64(0.125)
    one = wp.float64(1.0)
    eye = wp.identity(n=3, dtype=wp.float64)
    x0 = positions[connectivity[e, 0]]
    fe = bench.mat83d(wp.float64(0.0))
    for q in range(8):
        p = bench.hex8_corner(q) * gauss
        dN = bench.mat83d(wp.float64(0.0))
        J = wp.mat33d(wp.float64(0.0))
        for a in range(8):
            c = bench.hex8_corner(a)
            d = wp.vec3d(
                eighth * c[0] * (one + c[1] * p[1]) * (one + c[2] * p[2]),
                eighth * c[1] * (one + c[0] * p[0]) * (one + c[2] * p[2]),
                eighth * c[2] * (one + c[0] * p[0]) * (one + c[1] * p[1]),
            )
            dN[a] = d
            J += wp.outer(positions[connectivity[e, a]] - x0, d)
        weight = wp.determinant(J)
        inv_t = wp.transpose(wp.inverse(J))
        H = wp.mat33d(wp.float64(0.0))
        G = bench.mat83d(wp.float64(0.0))
        for a in range(8):
            G[a] = inv_t * dN[a]
            H += wp.outer(u[connectivity[e, a]], G[a])
        sigma = lame * wp.trace(H) * eye + shear * (H + wp.transpose(H))
        for a in range(8):
            fe[a] = fe[a] + weight * (sigma * G[a])
    for a in range(8):
        wp.atomic_add(f, connectivity[e, a], fe[a])


@wp.kernel
def negate_free(
    f: wp.array(dtype=wp.vec3d),
    fixed: wp.array(dtype=wp.int32),
    r: wp.array(dtype=wp.vec3d),
):
    """r = -f on free nodes (no external load), 0 on prescribed nodes."""
    i = wp.tid()
    if fixed[i] != 0:
        r[i] = wp.vec3d(wp.float64(0.0))
    else:
        r[i] = -f[i]


@wp.kernel
def add_into(x: wp.array(dtype=wp.vec3d), dx: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    x[i] = x[i] + dx[i]


def make_mv_kernel(scalar):
    """z = alpha A x + beta y with A stored in `scalar` precision and x, y, z, sums in FP64.

    One thread per scalar row (block row, component), the same layout as Warp's
    untiled bsr_mv kernel; matrix and vectors are passed as scalar views.
    """

    @wp.kernel(module="unique")
    def mv(
        offsets: wp.array(dtype=int),
        columns: wp.array(dtype=int),
        values: wp.array3d(dtype=scalar),
        x: wp.array2d(dtype=wp.float64),
        y: wp.array2d(dtype=wp.float64),
        z: wp.array2d(dtype=wp.float64),
        alpha: wp.float64,
        beta: wp.float64,
    ):
        row, i = wp.tid()
        acc = wp.float64(0.0)
        for k in range(offsets[row], offsets[row + 1]):
            c = columns[k]
            acc += (
                wp.float64(values[k, i, 0]) * x[c, 0]
                + wp.float64(values[k, i, 1]) * x[c, 1]
                + wp.float64(values[k, i, 2]) * x[c, 2]
            )
        if beta == wp.float64(0.0):
            z[row, i] = alpha * acc
        else:
            z[row, i] = alpha * acc + beta * y[row, i]

    return mv


def scalar_view(v):
    """(n, 3) FP64 view of an array of wp.vec3d, without copying."""
    view = wp.array(ptr=v.ptr, dtype=wp.float64, shape=(v.shape[0], 3), device=v.device)
    view._ref = v  # keep the vector array alive while the view is in use
    return view


def make_eliminate_kernel(block, scalar):
    """Zero prescribed rows and columns and put identity blocks on their diagonal."""

    @wp.kernel(module="unique")
    def eliminate(
        offsets: wp.array(dtype=int),
        columns: wp.array(dtype=int),
        blocks: wp.array(dtype=block),
        fixed: wp.array(dtype=wp.int32),
    ):
        row = wp.tid()
        for k in range(offsets[row], offsets[row + 1]):
            col = columns[k]
            if fixed[row] != 0 or fixed[col] != 0:
                if row == col:
                    blocks[k] = wp.identity(n=3, dtype=scalar)
                else:
                    blocks[k] = block(scalar(0.0))

    return eliminate


KERNELS = {}


def kernels(precision):
    if precision not in KERNELS:
        scalar = wp.float32 if precision == "fp32" else wp.float64
        hex8, block = make_hex8_kernel(scalar)
        KERNELS[precision] = dict(
            hex8=hex8,
            block=block,
            mv=make_mv_kernel(scalar),
            eliminate=make_eliminate_kernel(block, scalar),
        )
    return KERNELS[precision]


# ----------------------------------------------------------------------------- shared pieces


def mesh(res):
    geometry = fem.Grid3D(
        res=wp.vec3i(res, res, res),
        bounds_lo=wp.vec3d(0.0),
        bounds_hi=wp.vec3d(0.01),
        scalar_type=wp.float64,
    )
    space = fem.make_polynomial_space(geometry, degree=1, dtype=wp.vec3d)
    positions, connectivity = bench.hex8_connectivity(space)
    return geometry, space, positions, connectivity


def boundary_values(space, geometry):
    """fixed (int32 per node) and prescribed displacements u_D (FP64, zero elsewhere)."""
    test = fem.make_test(space, domain=fem.BoundarySides(geometry))
    weights = fem.integrate(
        bench.boundary_indicator,
        fields={"v": test},
        assembly="nodal",
        output_dtype=wp.vec3d,
    )
    fixed = wp.zeros(space.node_count(), dtype=wp.int32)
    values = wp.zeros(space.node_count(), dtype=wp.vec3d)
    wp.launch(
        bench.mark_fixed_nodes,
        dim=space.node_count(),
        inputs=[weights, space.node_positions(), fixed, values],
    )
    return fixed, values


def wrap_numba(offsets, columns, values, node_count, block):
    """Numba BSR arrays as a Warp CPU matrix, without copying."""
    matrix = bsr_zeros(node_count, node_count, block_type=block)
    matrix.offsets = wp.array(offsets, dtype=int, copy=False)
    matrix.columns = wp.array(columns, dtype=int, copy=False)
    matrix.values = wp.array(values, dtype=block, copy=False)
    matrix.nnz = int(offsets[-1])
    return matrix


def assemble(device_kind, precision, positions, connectivity, node_count):
    k = kernels(precision)
    if device_kind == "cpu":
        dtype = np.float32 if precision == "fp32" else np.float64
        offsets, columns, values = hex8_numba.assemble(
            positions.numpy(), connectivity.numpy(), node_count, LAME, SHEAR, dtype
        )
        return wrap_numba(offsets, columns, values, node_count, k["block"])
    count = connectivity.shape[0] * 64
    rows = wp.empty(count, dtype=int)
    cols = wp.empty(count, dtype=int)
    blocks = wp.empty(count, dtype=k["block"])
    scalar = wp.float32 if precision == "fp32" else wp.float64
    wp.launch(
        k["hex8"],
        dim=connectivity.shape[0],
        inputs=[
            positions,
            connectivity,
            scalar(LAME),
            scalar(SHEAR),
            rows,
            cols,
            blocks,
        ],
    )
    matrix = bsr_zeros(node_count, node_count, block_type=k["block"])
    bsr_set_from_triplets(matrix, rows, cols, blocks)
    matrix.nnz_sync()  # exact count, so bsr_mv picks its untiled CUDA kernel
    return matrix


def eliminate(matrix, fixed, precision):
    wp.launch(
        kernels(precision)["eliminate"],
        dim=matrix.nrow,
        inputs=[matrix.offsets, matrix.columns, matrix.values, fixed],
    )


class Residual:
    """FP64 residual r(u) = -f_int(u) on free nodes, 0 on prescribed nodes."""

    def __init__(self, device_kind, positions, connectivity, fixed):
        self.kind = device_kind
        self.positions, self.connectivity, self.fixed = positions, connectivity, fixed
        if device_kind == "cpu":
            self.X = positions.numpy()
            self.conn = connectivity.numpy()
            self.mask = fixed.numpy() != 0
            self.ne_offsets, self.ne_entries = hex8_numba.node_to_elements(
                self.conn, len(self.X)
            )
            self.Fe = np.empty((self.conn.shape[0], 8, 3))
            self.f = np.empty((len(self.X), 3))
        else:
            self.f = wp.zeros(fixed.shape[0], dtype=wp.vec3d)

    def __call__(self, u, r):
        if self.kind == "cpu":
            hex8_numba.internal_forces(
                self.X,
                self.conn,
                self.ne_offsets,
                self.ne_entries,
                u,
                LAME,
                SHEAR,
                self.Fe,
                self.f,
            )
            np.negative(self.f, out=r)
            r[self.mask] = 0.0
        else:
            self.f.zero_()
            wp.launch(
                hex8_internal_forces,
                dim=self.connectivity.shape[0],
                inputs=[
                    self.positions,
                    self.connectivity,
                    u,
                    wp.float64(LAME),
                    wp.float64(SHEAR),
                    self.f,
                ],
            )
            wp.launch(negate_free, dim=self.f.shape[0], inputs=[self.f, self.fixed, r])


def norm(v):
    if isinstance(v, np.ndarray):
        return float(np.linalg.norm(v))
    return float(wp.utils.array_inner(v, v)) ** 0.5


# ----------------------------------------------------------------------------- solvers


def cpu_cg(mkl, matvec, b, tol, atol, maxiter):
    """CG on (n, 3) FP64 arrays with MKL vector operations and a custom matvec(p, q)."""
    n = b.size
    x, r, p, q = np.zeros_like(b), b.copy(), b.copy(), np.zeros_like(b)
    X, R, P, Q = (v.ctypes.data for v in (x, r, p, q))
    rr = mkl.ddot(n, R, 1, R, 1)
    target = max(atol, tol * rr**0.5)
    for k in range(maxiter):
        if rr**0.5 <= target:
            return x, k
        matvec(p, q)
        alpha = rr / mkl.ddot(n, P, 1, Q, 1)
        mkl.daxpy(n, alpha, P, 1, X, 1)
        mkl.daxpy(n, -alpha, Q, 1, R, 1)
        new = mkl.ddot(n, R, 1, R, 1)
        mkl.dscal(n, new / rr, P, 1)
        mkl.daxpy(n, 1.0, R, 1, P, 1)
        rr = new
    raise RuntimeError("CPU CG did not converge")


def gpu_operator(matrix, precision):
    mv = kernels(precision)["mv"]
    n = matrix.nrow

    values = matrix.scalar_values

    def matvec(x, y, z, alpha, beta):
        wp.launch(
            mv,
            dim=(n, 3),
            inputs=[
                matrix.offsets,
                matrix.columns,
                values,
                scalar_view(x),
                scalar_view(y),
                scalar_view(z),
                wp.float64(alpha),
                wp.float64(beta),
            ],
        )

    return LinearOperator((3 * n, 3 * n), wp.float64, matrix.device, matvec)


def solve_fp64(device_kind, matrix, rhs, mkl, custom_mv=False):
    """Eliminated system with its FP64 right-hand side, one CG solve to TOL. Returns u, iterations."""
    if device_kind == "cpu":
        b = rhs.numpy()
        if custom_mv:
            off, col, val = (
                matrix.offsets.numpy(),
                matrix.columns.numpy(),
                matrix.values.numpy(),
            )
            u, iterations = cpu_cg(
                mkl,
                lambda p, q: hex8_numba.bsr_mv(off, col, val, p, q),
                b,
                TOL,
                ATOL,
                5000,
            )
        else:
            A = mkl.export(matrix, "bsr")
            u, iterations, _ = mkl.cg(A, b.ravel().copy(), TOL, ATOL, 5000)
            u = u.reshape(-1, 3)
        return u, iterations
    u = wp.zeros_like(rhs)
    A = gpu_operator(matrix, "fp64") if custom_mv else matrix
    iterations, _, _ = cg(A, rhs, u, tol=TOL, atol=ATOL, maxiter=5000, check_every=10)
    return u, int(iterations)


@wp.kernel
def fix_rhs(
    fixed: wp.array(dtype=wp.int32),
    values: wp.array(dtype=wp.vec3d),
    rhs: wp.array(dtype=wp.vec3d),
):
    i = wp.tid()
    if fixed[i] != 0:
        rhs[i] = values[i]


def solve_mixed(device_kind, matrix, residual, values, mkl, inner_tol, timings):
    """Correction steps: A32 du = r(u) by CG to inner_tol, u += du, until |r(u)| <= TOL |r(u0)|."""
    cg_iterations = steps = 0
    residual_time = 0.0
    if device_kind == "cpu":
        off, col, val = (
            matrix.offsets.numpy(),
            matrix.columns.numpy(),
            matrix.values.numpy(),
        )

        def matvec(p, q):
            hex8_numba.bsr_mv(off, col, val, p, q)

        u = values.numpy().copy()
        r = np.empty_like(u)
    else:
        operator = gpu_operator(matrix, "fp32")
        u = wp.clone(values)
        r = wp.zeros_like(values)
        du = wp.zeros_like(values)
    start = tick()
    residual(u, r)
    residual_time += tick() - start
    r0 = norm(r)
    while True:
        rn = norm(r)
        if rn <= max(TOL * r0, ATOL):
            break
        if steps >= 30:
            raise RuntimeError("mixed-precision correction steps did not converge")
        if device_kind == "cpu":
            du, iterations = cpu_cg(mkl, matvec, r, inner_tol, 0.0, 5000)
            u += du
        else:
            du.zero_()
            iterations, _, _ = cg(
                operator, r, du, tol=inner_tol, atol=0.0, maxiter=5000, check_every=10
            )
            wp.launch(add_into, dim=u.shape[0], inputs=[u, du])
        cg_iterations += int(iterations)
        steps += 1
        start = tick()
        residual(u, r)
        residual_time += tick() - start
    timings["residual"] = residual_time
    return u, cg_iterations, steps


# ----------------------------------------------------------------------------- one run


def run(res, device_kind, precision, mkl, inner_tol, calibrate):
    geometry, space, positions, connectivity = mesh(res)
    n = space.node_count()
    expected = space.node_positions().numpy() * np.array([0.001, -0.0002, 0.0003])
    fixed, values = boundary_values(space, geometry)
    # Mesh-derived set-up (node-to-element map, scratch storage), excluded like the mesh.
    residual = Residual(device_kind, positions, connectivity, fixed)
    t = {}
    t0 = tick()
    matrix = assemble(
        device_kind,
        "fp32" if precision == "mixed" else "fp64",
        positions,
        connectivity,
        n,
    )
    t1 = tick()
    if precision == "fp64":
        # Move the prescribed displacements to the right-hand side before elimination.
        rhs = wp.zeros_like(values)
        bsr_mv(matrix, values, rhs, alpha=-1.0, beta=1.0)
    eliminate(matrix, fixed, "fp32" if precision == "mixed" else "fp64")
    if precision == "fp64":
        wp.launch(fix_rhs, dim=rhs.shape[0], inputs=[fixed, values, rhs])
    t2 = tick()
    info = {}
    if precision == "fp64":
        u, iterations = solve_fp64(device_kind, matrix, rhs, mkl)
        info.update(cg_iterations=iterations, steps=1)
    else:
        u, iterations, steps = solve_mixed(
            device_kind, matrix, residual, values, mkl, inner_tol, t
        )
        info.update(cg_iterations=iterations, steps=steps)
    t3 = tick()
    t.update(assembly=t1 - t0, boundary=t2 - t1, solve=t3 - t2, total=t3 - t0)
    if calibrate and precision == "fp64":
        start = tick()
        u_cal, cal_iterations = solve_fp64(
            device_kind, matrix, rhs, mkl, custom_mv=True
        )
        t["solve_custom_mv"] = tick() - start
        info["custom_mv_cg_iterations"] = cal_iterations
    # Accuracy, the same for all configurations: exact solution and FP64 residual.
    u_host = u if isinstance(u, np.ndarray) else u.numpy()
    r = np.empty_like(u_host) if device_kind == "cpu" else wp.zeros_like(values)
    residual(u_host if device_kind == "cpu" else u, r)
    r0 = np.empty_like(u_host) if device_kind == "cpu" else wp.zeros_like(values)
    residual(values.numpy().copy() if device_kind == "cpu" else values, r0)
    info["max_error_m"] = float(np.max(np.abs(u_host - expected)))
    info["relative_residual"] = norm(r) / norm(r0)
    if info["max_error_m"] > 1e-10 or info["relative_residual"] > 10 * TOL:
        raise RuntimeError(f"accuracy check failed: {info}")
    info.update(nodes=n, dof=3 * n)
    return t, info


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--sizes", type=int, nargs="+", default=[16, 32, 48, 64, 80])
    p.add_argument(
        "--configs",
        nargs="+",
        default=["cpu:fp64", "cpu:mixed", "cuda:0:fp64", "cuda:0:mixed"],
    )
    p.add_argument(
        "--inner-tol",
        type=float,
        default=1e-5,
        help="relative CG tolerance per correction step",
    )
    p.add_argument(
        "--threads", type=int, default=24, help="CPU threads for Numba and MKL"
    )
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument(
        "--no-calibrate",
        action="store_true",
        help="skip the custom-matvec FP64 calibration solves",
    )
    p.add_argument("--output", default="outputs/fem_solid/mixed.json")
    a = p.parse_args()
    wp.config.quiet = True
    wp.init()
    import numba

    numba.set_num_threads(a.threads)
    mkl = bench.MKL()
    mkl.set_threads(a.threads)
    rows = []
    for res in a.sizes:
        for config in a.configs:
            device, precision = config.rsplit(":", 1)
            kind = "cpu" if device == "cpu" else "gpu"
            try:
                with wp.ScopedDevice(device):
                    runs = []
                    for _ in range(a.repeats + 1):
                        runs.append(
                            run(
                                res,
                                kind,
                                precision,
                                mkl,
                                a.inner_tol,
                                not a.no_calibrate,
                            )
                        )
                        gc.collect()
            except Exception as exc:
                row = dict(
                    res=res, device=device, precision=precision, failed=repr(exc)[:400]
                )
            else:
                timed = [r[0] for r in runs[1:]]
                row = dict(res=res, device=device, precision=precision, **runs[-1][1])
                for key in timed[0]:
                    row[key + "_s"] = statistics.median(t[key] for t in timed)
                totals = [t["total"] for t in timed]
                row["total_range_s"] = [min(totals), max(totals)]
                if precision == "mixed":
                    row["inner_tol"] = a.inner_tol
            rows.append(row)
            print(
                {
                    k: (float(f"{v:.4g}") if isinstance(v, float) else v)
                    for k, v in row.items()
                },
                flush=True,
            )
            write_report(a.output, rows)
