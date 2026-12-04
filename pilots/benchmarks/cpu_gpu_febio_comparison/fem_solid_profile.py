"""Profile assembly and boundary conditions of the fem_solid benchmark problem.

Wraps the warp.fem and warp.sparse functions that solve() calls with nested,
synchronized timers, and on CPU also times every native Warp kernel invocation.
Run once to warm up (compile), then profile one run. Diagnostic only: it patches
Warp internals of the pinned version (1.19.0).
"""

import argparse
import collections
import functools
import json
import time

import warp as wp
import warp._src.context as wp_context
import warp._src.fem.dirichlet as wp_dirichlet
import warp._src.fem.integrate as wp_integrate
import warp.fem as fem

from warp_febio_pilot.backends.warp_fem_elasticity import prescribed_displacement
from warp_febio_pilot.constraints import dirichlet as pilot_dirichlet
from warp_febio_pilot.elements.linear_elastic_solid import linear_elastic_stiffness

stage = collections.defaultdict(float)
calls = collections.Counter()
kernels = collections.defaultdict(float)
kernel_calls = collections.Counter()
stack = []
enabled = False


def timed(name, fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if not enabled:
            return fn(*args, **kwargs)
        stack.append(name)
        path = " > ".join(stack)
        wp.synchronize()
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            wp.synchronize()
            stage[path] += time.perf_counter() - start
            calls[path] += 1
            stack.pop()

    return wrapper


def patch(module, attr, name=None):
    setattr(module, attr, timed(name or attr, getattr(module, attr)))


patch(wp_integrate, "bsr_set_from_triplets")
for attr in (
    "normalize_dirichlet_projector",
    "project_system_rhs",
    "project_system_matrix",
    "bsr_copy",
    "bsr_mm",
    "bsr_assign",
    "bsr_axpy",
):
    patch(wp_dirichlet, attr)
fem.integrate = timed("fem.integrate", fem.integrate)
pilot_dirichlet.fem.integrate = fem.integrate
fem.project_linear_system = timed("project_linear_system", fem.project_linear_system)

_invoke = wp_context.invoke


def invoke(kernel, hooks, params, adjoint):
    if not enabled:
        return _invoke(kernel, hooks, params, adjoint)
    start = time.perf_counter()
    try:
        return _invoke(kernel, hooks, params, adjoint)
    finally:
        key = (" > ".join(stack) or "(top)", kernel.key)
        kernels[key] += time.perf_counter() - start
        kernel_calls[key] += 1


wp_context.invoke = invoke


def run(res):
    t = {}
    wp.synchronize()
    t0 = time.perf_counter()
    geometry = fem.Grid3D(
        res=wp.vec3i(res, res, res),
        bounds_lo=wp.vec3d(0.0),
        bounds_hi=wp.vec3d(0.01),
        scalar_type=wp.float64,
    )
    space = fem.make_polynomial_space(geometry, degree=1, dtype=wp.vec3d)
    cells = fem.Cells(geometry)
    test = fem.make_test(space, domain=cells)
    trial = fem.make_trial(space, domain=cells)
    wp.synchronize()
    t["setup (geometry, space, fields)"] = time.perf_counter() - t0
    young, poisson = 1.0e6, 0.3
    lame = young * poisson / ((1 + poisson) * (1 - 2 * poisson))
    shear = young / (2 * (1 + poisson))
    stack.append("ASSEMBLY")
    matrix = fem.integrate(
        linear_elastic_stiffness,
        fields={"u": trial, "v": test},
        values={"lame": wp.float64(lame), "shear": wp.float64(shear)},
    )
    stack.pop()
    wp.synchronize()
    t1 = time.perf_counter()
    t["assembly"] = t1 - t0
    rhs = wp.zeros(space.node_count(), dtype=wp.vec3d)
    boundary = fem.BoundarySides(geometry)
    stack.append("BOUNDARY")
    pilot_dirichlet.project_nodal_boundary(
        matrix, rhs, space, boundary, prescribed_displacement
    )
    stack.pop()
    wp.synchronize()
    t["boundary"] = time.perf_counter() - t1
    t["matrix blocks"] = matrix.nnz_sync()
    return t


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--res", type=int, default=64)
    p.add_argument("--devices", nargs="+", default=["cpu", "cuda:0"])
    p.add_argument("--output", default="outputs/fem_solid/profile.json")
    a = p.parse_args()
    wp.config.quiet = True
    wp.init()
    report = {}
    for device in a.devices:
        with wp.ScopedDevice(device):
            enabled = False
            run(a.res)  # warm-up: compile and allocate
            for d in (stage, calls, kernels, kernel_calls):
                d.clear()
            enabled = True
            totals = run(a.res)
            enabled = False
        report[device] = dict(
            totals_s=totals,
            stages=[
                dict(path=k, seconds=v, calls=calls[k])
                for k, v in sorted(stage.items(), key=lambda kv: -kv[1])
            ],
            cpu_kernels=[
                dict(stage=k[0], kernel=k[1], seconds=v, calls=kernel_calls[k])
                for k, v in sorted(kernels.items(), key=lambda kv: -kv[1])
            ],
        )
        print(device, json.dumps(totals), flush=True)
    import pathlib

    out = pathlib.Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print("saved", out)
