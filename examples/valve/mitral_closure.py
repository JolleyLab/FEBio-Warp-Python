"""Closure of the open mitral input, compared with FEBio in time.

The input is references/febio/originals/cardiofem/valve_pressurization/
mitral_p2prolapse.feb (FEBio model repository, project 134,
P2Prolapse_Mitral.feb; Aslan et al. 2025): 7,200 quad4 shells with an
isotropic Lee-Sacks material, 100 chord springs in 8 discrete sets, a
pressure of 13.3 kPa ramped on, mass damping, leaflet self-contact by the
contact potential, dynamic.

The FEBio results kept beside it (FEBio 4.9.0) are the log data files the
input asks for: per output time, `Ux;Uy;Uz;s1;E1` of every element of six
leaflet regions, the contact gap per facet and the contact area. That run
ends in an error termination at time 0.0135 of 0.02, so the comparison covers
the times up to there. The two codes take different time steps (FEBio used
BFGS, and the step size follows the iteration count), so this run is
interpolated linearly in time to FEBio's output times.

This run writes the same files (output/logdata.py), into `examples/valve/
outputs` unless a folder is given, with the plot file, and the comparison
reads both sets with one reader. Reported: the first principal stress `s1`
and the first principal Lagrange strain `E1` element by element, the mean
and the 95th percentile of each per leaflet region at FEBio's last time (the
measures of Wu et al. 2022 and 2023), and the contact area.

    uv run examples/valve/mitral_closure.py [device] [linear solver] [contact tier] [nonlinear] [material tangent] [folder]

On a GPU with the "cudss" solver (optional, see solvers/linear/cudss.py) the
run takes about 5 minutes; with "cg" much longer. The contact tier is "febio-dev"
(the default: FEBio's form of the law, as on FEBio develop since commit
95d1998a), "febio-4.13" (the law of FEBio 4.13.0, with current weights) or
"smooth" (the form for gradients:
no normal test, exclusion by reference distance, reference weights; see
contact/in_run.py), which takes a little over a minute. What was measured is in
docs/design/contact_in_run.md. The Newton strategy is "input" (the default
of a run, FEBio's: BFGS updates between reformations, as the input asks) or
"newton" (full Newton whatever the input asks). The material tangent is "exact" (the
default here: the input's tangent_scale of 10 is not applied, which is the
run of the input with tangent_scale set to 1) or "febio" (the default of a
run: the material's tangent_scale applied, as FEBio runs the input). "input" with "exact" was the fastest measured, and "input"
with "febio" is FEBio's iteration path (docs/design/linear_solve.md,
section 6).
"""

import pathlib
import sys
import time

import numpy as np
import warp as wp

from febio_warp.analysis.steps import build_system, run
from febio_warp.io import read_feb, write_xplt
from febio_warp.output.logdata import read_data_file, write_logfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
CASE = ROOT / "references" / "febio" / "originals" / "cardiofem" / "valve_pressurization"
REGIONS = ("A1", "A2", "A3", "P1", "P2", "P3")


def in_time(tables):
    """(times, values (states, items, columns), items) of a log data file
    read by `read_data_file`."""
    return np.array([t for _, t, *_ in tables]), np.stack([v for *_, v in tables]), tables[0][3]


def closure(
    device=None,
    linear_solver="cudss",
    contact="febio-dev",
    log=print,
    nonlinear="newton",
    material_tangent="exact",
    folder=None,
):
    wp.config.quiet = True
    model = read_feb(CASE / "mitral_p2prolapse.feb")
    system = build_system(model, device=device, contact=contact, nonlinear=nonlinear, material_tangent=material_tangent)
    start = time.perf_counter()
    results = run(system, linear_solver=linear_solver)
    wall = time.perf_counter() - start
    times = results.times
    (interface,) = results.states[-1].contact
    iterations = sum(s.iterations for s in results.states[1:])
    log(f"{len(times) - 1} steps to time {times[-1]:g}, {iterations} Newton iterations, {wall:.0f} s")
    log(f"{results.states[-1].contact[interface]['pairs']} active pairs at the end")
    # Facet pairs of the leaflets that cut through each other, per state: a
    # check on the contact points (contact/intersections.py).
    crossing = np.array([s.contact[interface].get("intersecting facet pairs", 0) for s in results.states])
    log(
        f"states with intersecting facet pairs: {int((crossing > 0).sum())} of {len(crossing)}"
        f" (most in one state {int(crossing.max())}, at the end {int(crossing[-1])})"
    )

    # The plot file and the log data the input asks for, as FEBio names them.
    folder = pathlib.Path(folder) if folder else pathlib.Path(__file__).parent / "outputs"
    folder.mkdir(parents=True, exist_ok=True)
    write_xplt(model, results, folder / "mitral_p2prolapse.xplt")
    written = write_logfile(model, results, folder / "mitral_p2prolapse.log")
    log(f"wrote the plot file and {len(written)} log data files to {folder}")
    febio = CASE / "febio_results"

    # s1 and E1 per element, by region, from the two sets of files. The
    # columns of a row are Ux, Uy, Uz, s1, E1.
    squares, reference, largest, metrics = {}, {}, 0.0, {}
    for region in REGIONS:
        t_mine, mine, items = in_time(read_data_file(folder / f"{region}_p2Prolapse.csv"))
        t_febio, theirs, febio_items = in_time(read_data_file(febio / f"{region}_p2Prolapse.csv"))
        assert np.array_equal(items, febio_items)
        last = None
        for k, t in enumerate(t_febio):
            if t == 0.0 or t > t_mine[-1]:
                continue
            j = min(int(np.searchsorted(t_mine, t)), len(t_mine) - 1)
            w = (t - t_mine[j - 1]) / (t_mine[j] - t_mine[j - 1])
            here = (1.0 - w) * mine[j - 1] + w * mine[j]
            squares[t] = squares.get(t, 0.0) + float(((here[:, 3] - theirs[k][:, 3]) ** 2).sum())
            reference[t] = reference.get(t, 0.0) + float((theirs[k][:, 3] ** 2).sum())
            largest = max(largest, float(abs(theirs[k][:, 3]).max()))
            last = (here, theirs[k], t)
        if last is None:
            raise ValueError(f"{region}: this run and FEBio's stored results share no time after zero")
        # The papers' measures at FEBio's last time: mean and 95th
        # percentile of s1 and of E1 over the elements of the region.
        here, there, t_last = last
        metrics[region] = {
            name: {
                "mean": (float(here[:, c].mean()), float(there[:, c].mean())),
                "p95": (float(np.percentile(here[:, c], 95)), float(np.percentile(there[:, c], 95))),
            }
            for name, c in (("s1", 3), ("E1", 4))
        }
        metrics[region]["at the end"] = {
            name: (float(mine[-1][:, c].mean()), float(np.percentile(mine[-1][:, c], 95)))
            for name, c in (("s1", 3), ("E1", 4))
        }
    relative = {t: np.sqrt(squares[t] / reference[t]) for t in squares}
    log(
        f"first principal stress, {len(relative)} FEBio output times up to {max(relative):.4f} (largest value {largest:.0f}):"
    )
    log(
        f"  rms difference over rms value: median {np.median(list(relative.values())):.2e}, largest {max(relative.values()):.2e}"
    )
    log(f"per region at time {t_last:.4f}, here / FEBio (s1 in kPa, E1 without unit):")
    for region, m in metrics.items():
        log(
            f"  {region}: s1 mean {m['s1']['mean'][0]:7.2f} / {m['s1']['mean'][1]:7.2f}"
            f"  95th {m['s1']['p95'][0]:7.2f} / {m['s1']['p95'][1]:7.2f}"
            f"   E1 mean {m['E1']['mean'][0]:.4f} / {m['E1']['mean'][1]:.4f}"
            f"  95th {m['E1']['p95'][0]:.4f} / {m['E1']['p95'][1]:.4f}"
        )
    log(f"per region at the end of this run (time {times[-1]:g}): mean, 95th percentile")
    for region, m in metrics.items():
        e = m["at the end"]
        log(f"  {region}: s1 {e['s1'][0]:7.2f} {e['s1'][1]:7.2f}   E1 {e['E1'][0]:.4f} {e['E1'][1]:.4f}")

    # Contact area, from the two `surface_data` files.
    _, mine, _ = in_time(read_data_file(folder / "contactarea_p2Prolapse_sev.csv"))
    t_febio, theirs, _ = in_time(read_data_file(febio / "contactarea_p2Prolapse_sev.csv"))
    area, a_febio = mine[:, 0, 0], theirs[:, 0, 0]
    a_mine = np.interp(t_febio, times, area)
    onset = (float(t_febio[np.argmax(a_febio > 0)]), float(times[np.argmax(area > 0)]))
    log(f"contact starts at time {onset[0]:.5f} in FEBio and {onset[1]:.5f} here")
    log(f"contact area at FEBio's last time ({t_febio[-1]:.4f}): FEBio {a_febio[-1]:.2f}, here {a_mine[-1]:.2f}")
    log(f"contact area at the end of this run: {area[-1]:.2f}")
    return dict(
        results=results,
        system=system,
        wall=wall,
        iterations=iterations,
        intersections=crossing,
        times=times,
        area=area,
        stress_error=relative,
        metrics=metrics,
        folder=folder,
        febio_area=(t_febio, a_febio),
        area_at_febio_times=a_mine,
        onset=onset,
    )


if __name__ == "__main__":
    args = sys.argv[1:]
    closure(
        device=args[0] if args else None,
        linear_solver=args[1] if len(args) > 1 else "cudss",
        contact=args[2] if len(args) > 2 else "febio-dev",
        nonlinear=args[3] if len(args) > 3 else "newton",
        material_tangent=args[4] if len(args) > 4 else "exact",
        folder=args[5] if len(args) > 5 else None,
    )
