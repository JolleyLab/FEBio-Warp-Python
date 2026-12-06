"""Store a run of FEBio-Warp itself on a small input, for a case that has no
FEBio reference for the settings it is run with.

Usage::

    python references/small_problems/make_own_runs.py --only mc_clip_d --device cuda:0

For each case named this runs the input with the preset `febio_warp`
(`--preset`; the smooth contact form, the exact material tangent) and writes
``febio_warp/<case>.json``: the iterations of each time step, the number of
augmentation reports of the rigid connectors, the attached nodes of each
sticky interface in each state, and the log data records of the input at
every logged time (or, with ``--end-only``, at the last), in the layout of a FEBio reference (``febio/``), with the
hash of the input, the commit of the code, the device and the linear solver.

It is not a reference for the mechanics: it holds a result of this code so
that a change that moves it is seen (tests/test_rigid_revolute.py,
`OnThePreset`). Remade only from a new run, with the reason given in the
README of this folder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import warp as wp

from febio_warp.analysis.choices import PRESETS
from febio_warp.analysis.steps import build_system, run
from febio_warp.constraints.rigid_lock import RigidLockTerm
from febio_warp.contact.anchored import AnchoredPoints
from febio_warp.io import read_feb
from febio_warp.output.logdata import log_records, record_values

HERE = Path(__file__).parent


def own_run(
    case: str, device: str, preset: str = "febio_warp", linear_solver: str = "auto", end_only: bool = False
) -> dict:
    """Run the input of `case` and return what the stored run holds; with
    `end_only`, the log records at the last state only (the counts are of
    every state either way)."""
    path = HERE / "inputs" / f"{case}.feb"
    model = read_feb(path)
    system = build_system(model, device=device, **PRESETS[preset])
    # Count the augmentation reports as FEBio prints them (AUGLAG only).
    reports = [0]
    for joint in [t for t in system.all_terms if isinstance(t, RigidLockTerm)]:
        augment = joint.augment

        def logged(state, naug, joint=joint, augment=augment):
            before = len(joint.augment_log)
            converged = augment(state, naug)
            reports[0] += len(joint.augment_log) - before
            return converged

        joint.augment = logged
    results = run(system, linear_solver=linear_solver)
    states = results.states
    sticky = [t.name for t in system.all_terms if isinstance(t, AnchoredPoints)]
    records = []
    kept = states[-1:] if end_only else states
    for r in log_records(model):
        if r.file is not None or r.problem:
            continue
        values = np.array([record_values(model, r, s) for s in kept])
        records.append(
            {
                "data": list(r.names),
                "items": [int(i) for i in r.items],
                "times": [float(s.time) for s in kept],
                "values": values.tolist(),
            }
        )
    return {
        "case": case,
        "input": f"inputs/{case}.feb",
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "febio_warp": {
            "commit": subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True, check=True
            ).stdout.strip(),
            "preset": preset,
            "choices": system.choices,
            "device": device,
            "device_name": wp.get_device(device).name,
            "linear_solver": linear_solver,
            "warp": wp.config.version,
        },
        "times": [float(s.time) for s in states],
        "iterations": [int(s.iterations) for s in states[1:]],
        "augmentation_reports": reports[0],
        "attached": {name: [int(s.contact.get(name, {}).get("attached nodes", 0)) for s in states] for name in sticky},
        "records": records,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--only", nargs="+", required=True, help="the cases to run")
    p.add_argument("--device", default="cpu")
    p.add_argument("--preset", default="febio_warp", choices=sorted(PRESETS))
    p.add_argument("--out", default="febio_warp", help="folder beside this script")
    p.add_argument("--end-only", action="store_true", help="the log records at the last state only")
    a = p.parse_args()
    out = HERE / a.out
    out.mkdir(exist_ok=True)
    for case in a.only:
        stored = own_run(case, a.device, a.preset, end_only=a.end_only)
        (out / f"{case}.json").write_text(json.dumps(stored, separators=(",", ":")) + "\n")
        print(f"{case}: {len(stored['iterations'])} time steps, {sum(stored['iterations'])} iterations")


if __name__ == "__main__":
    main()
