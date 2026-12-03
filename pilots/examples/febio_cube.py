"""Generate and run FEBio 4 models equivalent to the fem_solid benchmark cube.

A 10 mm cube of n x n x n trilinear hexahedra (E = 1 MPa, nu = 0.3), with the
affine displacement u = (0.001 X, -0.0002 Y, 0.0003 Z) prescribed on every boundary
node, solved in one static step with FEBio's MKL conjugate-gradient linear solver
("cg", unpreconditioned, tolerance --cg-tol) to match the Warp benchmark.

Differences from the Warp benchmark that cannot be removed in FEBio:
- FEBio has no small-strain solid analysis or material: "isotropic elastic" is
  St Venant-Kirchhoff and every solve goes through the Newton solver. By default
  the Newton convergence tests are relaxed so FEBio accepts its first iteration:
  one stiffness assembly at the undeformed state, where the St Venant-Kirchhoff
  tangent equals the small-strain elasticity matrix, and one linear solve, i.e.
  the same linear system as the Warp benchmark. --newton restores normal checks.
- Coordinates are in mm and stresses in MPa, FEBio's usual unit system (E = 1).

The solution is read back from a node-data log file and compared with the exact
displacement. Timings are parsed from FEBio's own log ("Solve time", "time in
linear solver", ...), and wall time is measured around the process.
"""

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np

FEBIO = r"C:\Program Files\FEBioStudio\bin\febio4.exe"
SIDE_MM = 10.0
STRAIN = (0.001, -0.0002, 0.0003)


def write_feb(
    path,
    n,
    cg_tol,
    max_iter,
    qn="BFGS",
    single_solve=True,
    linear_solver="cg",
    solver_params=None,
):
    """Write the model; returns (node coordinates, boundary mask)."""
    m = n + 1
    h = SIDE_MM / n
    i, j, k = np.meshgrid(np.arange(m), np.arange(m), np.arange(m), indexing="ij")
    # Node id = 1 + i + m*j + m*m*k (x fastest)
    order = np.lexsort((i.ravel(), j.ravel(), k.ravel()))
    ii, jj, kk = i.ravel()[order], j.ravel()[order], k.ravel()[order]
    X = np.stack([ii * h, jj * h, kk * h], 1)
    nid = lambda a, b, c: 1 + a + m * b + m * m * c
    ei, ej, ek = np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")
    order = np.lexsort((ei.ravel(), ej.ravel(), ek.ravel()))
    ei, ej, ek = ei.ravel()[order], ej.ravel()[order], ek.ravel()[order]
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
    conn = np.stack([nid(ei + a, ej + b, ek + c) for a, b, c in corners], 1)
    boundary = (ii == 0) | (ii == n) | (jj == 0) | (jj == n) | (kk == 0) | (kk == n)
    bnodes = np.nonzero(boundary)[0] + 1

    out = []
    w = out.append
    w('<?xml version="1.0" encoding="ISO-8859-1"?>')
    w('<febio_spec version="4.0">')
    w('\t<Module type="solid"/>')
    w("\t<Control>")
    w("\t\t<analysis>STATIC</analysis>")
    w("\t\t<time_steps>1</time_steps>")
    w("\t\t<step_size>1</step_size>")
    w("\t\t<plot_level>PLOT_NEVER</plot_level>")
    w("\t\t<output_level>OUTPUT_FINAL</output_level>")
    w('\t\t<solver type="solid">')
    w("\t\t\t<symmetric_stiffness>symmetric</symmetric_stiffness>")
    w("\t\t\t<optimize_bw>0</optimize_bw>")
    if single_solve:
        # Accept the first Newton iteration: one stiffness assembly and one linear
        # solve. At the undeformed state the St Venant-Kirchhoff tangent equals the
        # small-strain elasticity matrix, so this is the linear-elastic solve.
        w("\t\t\t<dtol>1e10</dtol>")
        w("\t\t\t<etol>1e10</etol>")
        w("\t\t\t<rtol>0</rtol>")
        w("\t\t\t<lstol>0</lstol>")
    else:
        w("\t\t\t<dtol>0.001</dtol>")
        w("\t\t\t<etol>0.01</etol>")
        w("\t\t\t<rtol>0</rtol>")
    w("\t\t\t<max_refs>25</max_refs>")
    w(f'\t\t\t<qn_method type="{qn}"/>')
    if linear_solver == "cg":
        # FEBio's cg = MKL RCI dcg; tol is applied to squared residual norms,
        # so 1e-20 here corresponds to a relative residual of 1e-10.
        w('\t\t\t<linear_solver type="cg">')
        w(f"\t\t\t\t<tol>{cg_tol:g}</tol>")
        w(f"\t\t\t\t<max_iter>{max_iter}</max_iter>")
        w("\t\t\t\t<print_level>0</print_level>")
        w("\t\t\t</linear_solver>")
    elif solver_params:
        # e.g. boomeramg: tol is hypre's relative residual norm (not squared).
        w(f'\t\t\t<linear_solver type="{linear_solver}">')
        for key, value in solver_params.items():
            w(f"\t\t\t\t<{key}>{value}</{key}>")
        w("\t\t\t</linear_solver>")
    else:
        w(f'\t\t\t<linear_solver type="{linear_solver}"/>')
    w("\t\t</solver>")
    w("\t</Control>")
    w("\t<Material>")
    w('\t\t<material id="1" name="cube" type="isotropic elastic">')
    w("\t\t\t<density>1</density>")
    w("\t\t\t<E>1</E>")
    w("\t\t\t<v>0.3</v>")
    w("\t\t</material>")
    w("\t</Material>")
    w("\t<Mesh>")
    w('\t\t<Nodes name="all">')
    w(
        "\n".join(
            f'\t\t\t<node id="{q + 1}">{x:.12g},{y:.12g},{z:.12g}</node>'
            for q, (x, y, z) in enumerate(X)
        )
    )
    w("\t\t</Nodes>")
    w('\t\t<Elements type="hex8" name="cube">')
    w(
        "\n".join(
            f'\t\t\t<elem id="{e + 1}">{",".join(map(str, row))}</elem>'
            for e, row in enumerate(conn)
        )
    )
    w("\t\t</Elements>")
    w('\t\t<NodeSet name="boundary">')
    w("\t\t\t" + ",".join(map(str, bnodes)))
    w("\t\t</NodeSet>")
    w("\t</Mesh>")
    w("\t<MeshDomains>")
    w('\t\t<SolidDomain name="cube" mat="cube"/>')
    w("\t</MeshDomains>")
    w("\t<Boundary>")
    for dof, axis, s in (
        ("x", "X", STRAIN[0]),
        ("y", "Y", STRAIN[1]),
        ("z", "Z", STRAIN[2]),
    ):
        w(f'\t\t<bc name="u{dof}" node_set="boundary" type="prescribed displacement">')
        w(f"\t\t\t<dof>{dof}</dof>")
        w(f'\t\t\t<value lc="1" type="math">{s:g}*{axis}</value>')
        w("\t\t\t<relative>0</relative>")
        w("\t\t</bc>")
    w("\t</Boundary>")
    w("\t<LoadData>")
    w('\t\t<load_controller id="1" name="ramp" type="loadcurve">')
    w("\t\t\t<interpolate>LINEAR</interpolate>")
    w("\t\t\t<points>")
    w("\t\t\t\t<pt>0,0</pt>")
    w("\t\t\t\t<pt>1,1</pt>")
    w("\t\t\t</points>")
    w("\t\t</load_controller>")
    w("\t</LoadData>")
    w("\t<Output>")
    w("\t\t<logfile>")
    w(f'\t\t\t<node_data data="ux;uy;uz" delim="," file="{Path(path).stem}_u.txt"/>')
    w("\t\t</logfile>")
    w("\t</Output>")
    w("</febio_spec>")
    Path(path).write_text("\n".join(out) + "\n", encoding="ISO-8859-1", newline="\n")
    return X, boundary


TIMING_KEYS = {
    "Input time": "input_s",
    "Initialization time": "init_s",
    "Solve time": "solve_s",
    "IO-time (plot, dmp, data)": "io_s",
    "reforming stiffness": "reform_stiffness_s",
    "evaluating stiffness": "stiffness_s",
    "evaluating residual": "residual_s",
    "model update": "update_s",
    "QN updates": "qn_s",
    "time in linear solver": "linear_solver_s",
    "Total elapsed time": "total_elapsed_s",
}


def parse_log(text):
    out = {}
    for label, key in TIMING_KEYS.items():
        m = re.search(
            re.escape(label) + r"\s*\.*\s*:\s*[^(]*\(([-0-9.eE+]+) sec\)", text
        )
        if m:
            out[key] = float(m.group(1))
    m = re.search(r"Total calls to linear solver\s*\.*\s*:\s*(\d+)", text)
    if m:
        out["linear_solves"] = int(m.group(1))
    m = re.search(r"Avg iterations per solve\s*\.*\s*:\s*([-0-9.eE+]+)", text)
    if m:
        out["cg_iterations_per_solve"] = float(m.group(1))
    m = re.findall(r"Total number of equilibrium iterations\s*\.*\s*:\s*(\d+)", text)
    if m:
        out["newton_iterations"] = int(m[-1])
    m = re.findall(r"Total number of stiffness reformations\s*\.*\s*:\s*(\d+)", text)
    if m:
        out["reformations"] = int(m[-1])
    out["normal_termination"] = "N O R M A L   T E R M I N A T I O N" in text
    return out


def read_displacements(path, count):
    """Last block of the node_data log file: rows 'id,ux,uy,uz'."""
    rows = [l for l in Path(path).read_text().splitlines() if l and l[0].isdigit()]
    data = np.array([[float(v) for v in r.split(",")] for r in rows[-count:]])
    u = np.empty((count, 3))
    u[data[:, 0].astype(int) - 1] = data[:, 1:4]
    return u


def run(
    n,
    workdir,
    threads,
    cg_tol,
    max_iter,
    qn,
    single_solve=True,
    linear_solver="cg",
    solver_params=None,
):
    workdir.mkdir(parents=True, exist_ok=True)
    feb = workdir / f"cube_{n}.feb"
    X, boundary = write_feb(
        feb, n, cg_tol, max_iter, qn, single_solve, linear_solver, solver_params
    )
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    start = time.perf_counter()
    proc = subprocess.run(
        [FEBIO, "-i", feb.name, "-silent", "-noconfig"],
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
    )
    wall = time.perf_counter() - start
    log = (
        (workdir / f"cube_{n}.log").read_text(errors="replace")
        if (workdir / f"cube_{n}.log").exists()
        else ""
    )
    row = dict(
        res=n,
        nodes=len(X),
        dof=3 * len(X),
        threads=threads,
        qn=qn,
        single_solve=single_solve,
        linear_solver=linear_solver,
        solver_params=solver_params,
        wall_s=wall,
        returncode=proc.returncode,
    )
    row.update(parse_log(log))
    u_file = workdir / f"cube_{n}_u.txt"
    if u_file.exists():
        u = read_displacements(u_file, len(X))
        exact = X * np.array(STRAIN)
        row["max_error_mm"] = float(np.max(np.abs(u - exact)))
        row["max_displacement_mm"] = float(np.max(np.abs(exact)))
    if not row.get("normal_termination"):
        row["stderr_tail"] = (proc.stdout + proc.stderr)[-1500:]
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--sizes", type=int, nargs="+", default=[16, 32, 48, 64, 80])
    p.add_argument("--threads", type=int, default=24)
    p.add_argument(
        "--cg-tol",
        type=float,
        default=1e-20,
        help="FEBio cg tol (squared-norm test; 1e-20 = relative residual 1e-10)",
    )
    p.add_argument("--max-iter", type=int, default=5000)
    p.add_argument(
        "--linear-solver",
        default="cg",
        help="FEBio linear_solver type: cg (MKL RCI CG) or pardiso (MKL direct)",
    )
    p.add_argument(
        "--qn", default="BFGS", help='qn_method type, e.g. "BFGS" or "Full Newton"'
    )
    p.add_argument(
        "--solver-param",
        action="append",
        default=[],
        help="extra linear_solver parameter key=value (non-cg solvers), repeatable",
    )
    p.add_argument(
        "--newton",
        action="store_true",
        help="normal Newton convergence checks instead of one linear solve",
    )
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--workdir", default="outputs/febio")
    p.add_argument("--output", default="outputs/fem_solid/febio.json")
    a = p.parse_args()
    rows = []
    for n in a.sizes:
        runs = [
            run(
                n,
                Path(a.workdir),
                a.threads,
                a.cg_tol,
                a.max_iter,
                a.qn,
                not a.newton,
                a.linear_solver,
                dict(kv.split("=", 1) for kv in a.solver_param),
            )
            for _ in range(a.repeats)
        ]
        row = dict(runs[-1])
        for key in (
            "wall_s",
            "solve_s",
            "linear_solver_s",
            "stiffness_s",
            "reform_stiffness_s",
            "residual_s",
            "total_elapsed_s",
        ):
            values = [r[key] for r in runs if key in r]
            if values:
                row[key] = float(np.median(values))
        rows.append(row)
        print(
            {
                k: (float(f"{v:.4g}") if isinstance(v, float) else v)
                for k, v in row.items()
            },
            flush=True,
        )
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        Path(a.output).write_text(json.dumps(rows, indent=2) + "\n")
