"""The open mitral clip input, first stage, compared with FEBio's completed run.

The input is `Dilation_Mitral.feb` of the FEBio model repository, project
134 (Aslan et al., arXiv:2509.22865): 7,230 quad4 Lee-Sacks shells, 95 chord
springs, leaflet self-contact by the contact potential, and a clip of three
rigid tet4 parts whose arms turn by 70 degrees, with two sticky interfaces
between the arms and the leaflets and a second contact potential declared
in the step. It is not stored in this repository: give its path, and the
folder of a completed FEBio run of it (the plot file `Dilation_Mitral.xplt`
and the log data files the input names).

As published the input is the first stage of the clip procedure: pressure
with the arms opening. In FEBio's run nothing attaches (the sticky
penalties are zero until the last time step and the arms stay more than 1.3
from the leaflets), so the leaflet result is a second closure with a clip
moving beside it (docs/design/valve_workflow.md, sections 3 and 7). What
this run shows is that the same happens here: the rigid parts move as the
input says, the attachment test of both sticky interfaces finds nothing,
and the leaflets close as in FEBio.

Reported, against FEBio: the displacement of the leaflet nodes and the
stress of the leaflet elements at FEBio's output times (this run
interpolated linearly in time, from FEBio's plot file, single precision);
the displacement of the nodes of the three rigid parts; the mean and the
95th percentile of `s1` and `E1` per leaflet region at the end, from the log
data files of the two runs; the contact area at the end; and the number of
nodes each sticky interface attached.

    python examples/valve/mitral_clip_first_stage.py INPUT FEBIO_FOLDER [device] [linear solver]
        [contact tier] [nonlinear] [material tangent] [folder]

The arguments after the two paths are those of mitral_closure.py. The
default linear solver is "cudss" (optional: nvmath-python and CuPy on a CUDA
device; solvers/linear/cudss.py), with which the run takes about two and a
half minutes on a Quadro RTX 8000. Without it the run falls back to
"direct", the sparse solve on the host, on whatever device is named; that
path was not timed on this input.

The input and FEBio's results are not in this repository. The input is in
the FEBio model repository (repo.febio.org, project 134). FEBio's run of it
(FEBio 4.13.0, 196 s with MKL Pardiso) writes a plot file of 139 MB and log
data files of 87 MB, too large to store here: run FEBio on the input and
give the folder.
"""

import pathlib
import sys
import time

import numpy as np
import warp as wp

from warp_febio.analysis.steps import build_system, run
from warp_febio.constraints import rigid
from warp_febio.contact import sticky
from warp_febio.io import read_feb, read_xplt, write_xplt
from warp_febio.output.logdata import read_data_file, write_logfile
from warp_febio.solvers.linear.cudss import CudssUnavailable, _modules

REGIONS = ("mitral", "A1", "A2", "A3", "P1", "P2", "P3")


def in_time(tables):
    """(times, values (states, items, columns), items) of a log data file
    read by `read_data_file`."""
    return np.array([t for _, t, *_ in tables]), np.stack([v for *_, v in tables]), tables[0][3]


def at_times(times, values, wanted):
    """`values` (states, ...) at `times`, interpolated linearly to `wanted`."""
    j = np.clip(np.searchsorted(times, wanted), 1, len(times) - 1)
    w = (wanted - times[j - 1]) / (times[j] - times[j - 1])
    w = w.reshape((-1,) + (1,) * (values.ndim - 1))
    return (1.0 - w) * values[j - 1] + w * values[j]


def first_stage(
    input_path,
    febio_folder,
    device=None,
    linear_solver="cudss",
    contact="febio",
    log=print,
    nonlinear="newton",
    material_tangent="exact",
    folder=None,
):
    wp.config.quiet = True
    input_path, febio = pathlib.Path(input_path), pathlib.Path(febio_folder)
    if linear_solver == "cudss":
        try:
            _modules()
            if not wp.get_device(device).is_cuda:
                raise CudssUnavailable("not a CUDA device")
        except CudssUnavailable as why:
            log(f'the "cudss" solver is not available ({str(why).split(":")[0]}); using "direct" on the host')
            linear_solver = "direct"
    model = read_feb(input_path)
    system = build_system(model, device=device, contact=contact, nonlinear=nonlinear, material_tangent=material_tangent)
    grasps = [t for t in system.all_terms if isinstance(t, sticky.Sticky)]
    attached = {t.name: 0 for t in grasps}

    def say(message):
        # The most nodes each sticky interface has attached at any converged step.
        if message.startswith("converged"):
            for t in grasps:
                attached[t.name] = max(attached[t.name], t.attached)

    start = time.perf_counter()
    results = run(system, log=say, linear_solver=linear_solver)
    wall = time.perf_counter() - start
    times = results.times
    iterations = sum(s.iterations for s in results.states[1:])
    log(f"{len(times) - 1} steps to time {times[-1]:g}, {iterations} Newton iterations, {wall:.0f} s")
    for name, count in attached.items():
        log(f"sticky interface {name!r}: most nodes attached at a converged step {count}")

    folder = pathlib.Path(folder) if folder else pathlib.Path(__file__).parent / "outputs"
    folder.mkdir(parents=True, exist_ok=True)
    write_xplt(model, results, folder / (input_path.stem + ".xplt"))
    written = write_logfile(model, results, folder / (input_path.stem + ".log"))
    log(f"wrote the plot file and {len(written)} log data files to {folder}")

    # FEBio's plot file: displacement per node, stress per element of each part.
    plot = read_xplt(febio / (input_path.stem + ".xplt"))
    t_febio = np.asarray(plot.times, dtype=np.float64)
    keep = (t_febio > 0.0) & (t_febio <= times[-1] * (1.0 + 1e-6))
    wanted = np.minimum(t_febio[keep], times[-1])
    u_febio = plot.variable("displacement")[keep]
    u_mine = at_times(times, np.stack([s.displacement for s in results.states]), wanted)
    rigid_parts = {t.name for t in system.all_terms if isinstance(t, rigid.FixedRigidPart)}
    out = dict(results=results, system=system, wall=wall, iterations=iterations, attached=attached, folder=folder)
    stress_febio = plot.variable("stress")
    for d, block in enumerate(model.mesh.blocks):
        nodes = np.unique(block.connectivity)
        diff = np.linalg.norm(u_mine[:, nodes] - u_febio[:, nodes], axis=2)
        size = np.linalg.norm(u_febio[:, nodes], axis=2)
        if block.name in rigid_parts:
            log(
                f"rigid part {block.name}: largest displacement {size.max():.3f}, largest difference from FEBio "
                f"{diff.max():.2e} (after the second output time {diff[2:].max():.2e})"
            )
            continue
        rms = np.sqrt((diff**2).mean(axis=1) / (size**2).mean(axis=1))
        log(
            f"part {block.name}: displacement at {len(wanted)} FEBio output times, largest {size.max():.3f}: "
            f"rms difference over rms value median {np.median(rms):.2e}, largest {rms.max():.2e}, "
            f"at the end {rms[-1]:.2e}; largest difference of a node at the end {diff[-1].max():.3e}"
        )
        s_febio = stress_febio[d][keep]
        s_mine = at_times(times, np.stack([s.stress[block.name] for s in results.states]), wanted)
        rms_s = np.sqrt(((s_mine - s_febio) ** 2).sum(axis=(1, 2)) / (s_febio**2).sum(axis=(1, 2)))
        log(
            f"part {block.name}: stress, largest component {abs(s_febio).max():.0f}: rms difference over rms value "
            f"median {np.median(rms_s):.2e}, largest {rms_s.max():.2e}, at the end {rms_s[-1]:.2e}"
        )
        out[block.name] = dict(displacement=rms, stress=rms_s)

    # s1 and E1 per region at the end, from the two sets of log data files.
    # The columns of a row are Ux, Uy, Uz, s1, E1.
    log(f"per region at time {times[-1]:g}, here / FEBio (s1 in kPa, E1 without unit):")
    metrics = {}
    for region in REGIONS:
        name = f"{region}_p2Prolapse.csv" if region != "mitral" else "mitral_p2Prolapse.csv"
        _, mine, items = in_time(read_data_file(folder / name))
        _, theirs, febio_items = in_time(read_data_file(febio / name))
        assert np.array_equal(items, febio_items)
        here, there = mine[-1], theirs[-1]
        m = metrics[region] = {
            q: {
                "mean": (float(here[:, c].mean()), float(there[:, c].mean())),
                "p95": (float(np.percentile(here[:, c], 95)), float(np.percentile(there[:, c], 95))),
                "rms": float(np.sqrt(((here[:, c] - there[:, c]) ** 2).mean() / (there[:, c] ** 2).mean())),
            }
            for q, c in (("s1", 3), ("E1", 4))
        }
        log(
            f"  {region:6s}: s1 mean {m['s1']['mean'][0]:7.2f} / {m['s1']['mean'][1]:7.2f}"
            f"  95th {m['s1']['p95'][0]:7.2f} / {m['s1']['p95'][1]:7.2f}  rms {m['s1']['rms']:.1e}"
            f"   E1 mean {m['E1']['mean'][0]:.4f} / {m['E1']['mean'][1]:.4f}"
            f"  95th {m['E1']['p95'][0]:.4f} / {m['E1']['p95'][1]:.4f}  rms {m['E1']['rms']:.1e}"
        )
    t_mine, mine, _ = in_time(read_data_file(folder / "contactarea_p2Prolapse_sev.csv"))
    t_theirs, theirs, _ = in_time(read_data_file(febio / "contactarea_p2Prolapse_sev.csv"))
    area, a_febio = mine[:, 0, 0], theirs[:, 0, 0]
    onset = (float(t_theirs[np.argmax(a_febio > 0)]), float(t_mine[np.argmax(area > 0)]))
    log(f"contact starts at time {onset[0]:.5f} in FEBio and {onset[1]:.5f} here")
    log(f"contact area at the end: FEBio {a_febio[-1]:.2f}, here {area[-1]:.2f}")
    out.update(metrics=metrics, area=area, febio_area=a_febio, onset=onset, times=times)
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) < 2:
        sys.exit(__doc__)
    first_stage(
        args[0],
        args[1],
        device=args[2] if len(args) > 2 else None,
        linear_solver=args[3] if len(args) > 3 else "cudss",
        contact=args[4] if len(args) > 4 else "febio",
        nonlinear=args[5] if len(args) > 5 else "newton",
        material_tangent=args[6] if len(args) > 6 else "exact",
        folder=args[7] if len(args) > 7 else None,
    )
