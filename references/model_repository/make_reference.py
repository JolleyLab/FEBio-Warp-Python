# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Run FEBio on an input of the FEBio model repository and keep a short reference.

    FEBIO_BIN=/path/to/febio4 uv run references/model_repository/make_reference.py \\
        /path/to/project_153/Parametric_Mitral.feb --project 153 --build "description of the build"

The inputs of the model repository (https://repo.febio.org/modelRepo) are
public and are not copied into this repository. What is kept is a short
JSON file per input, valid only for the input whose hash it carries:

    the last state of FEBio's plot file: the displacement of every
    `--stride`-th node, with the largest and the root mean square
    displacement over all nodes, and the axial force of every truss;
    the number of states, the time, FEBio's iteration count, its version
    and the description of the build.

FEBio has no plot variable for the axial force of a truss
(output/truss_force.py). It follows from "stress" and "truss stretch", so
the run is made on a copy of the input with "truss stretch" added to the
plot variables when the input does not ask for it. That changes what is
written and nothing of what is solved. The script records what FEBio
produced and checks nothing.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from febio_warp.io import read_feb, read_xplt
from febio_warp.output.truss_force import axial_force_from_febio

HERE = Path(__file__).resolve().parent
STRETCH = '<var type="truss stretch"/>'


def make(febio: str, deck: Path, project: str, build: str, stride: int, work: Path, reuse: bool = False) -> dict:
    model = read_feb(deck)
    text = deck.read_text(encoding="latin-1")
    trusses = [b for b in model.mesh.blocks if b.febio_type == "line2"]
    if trusses and "truss stretch" not in model.plot_variables():
        assert text.count("</plotfile>") == 1
        text = text.replace("</plotfile>", f"\t{STRETCH}\n\t\t</plotfile>")
    done = (work / "run.log").exists() and "N O R M A L   T E R M I N A T I O N" in (work / "run.log").read_text(errors="replace")
    if not (reuse and done):
        (work / "run.feb").write_text(text, encoding="latin-1")
        subprocess.run([febio, "-i", "run.feb", "-silent"], cwd=work, capture_output=True, check=False)
    log = (work / "run.log").read_text(errors="replace")
    if "N O R M A L   T E R M I N A T I O N" not in log:
        raise SystemExit(f"FEBio did not finish {deck.name}")
    plot = read_xplt(work / "run.xplt")
    u = np.asarray(plot.variable("displacement")[-1], dtype=np.float64)
    nodes = np.arange(0, len(u), stride)
    version = re.search(r"version (\d+\.\d+\.\d+)", log)
    iterations = re.search(r"Total number of equilibrium iterations[ .]*: (\d+)", log)
    ref = {
        "project": project,
        "input": deck.name,
        "input_sha256": hashlib.sha256(deck.read_bytes()).hexdigest(),
        "febio": {"version": version.group(1) if version else None, "build": build},
        "states": len(plot.states),
        "time": float(plot.times[-1]),
        "iterations": int(iterations.group(1)) if iterations else None,
        "displacement": {
            "largest": float(np.linalg.norm(u, axis=1).max()),
            "root_mean_square": float(np.sqrt((u**2).sum(axis=1).mean())),
            "node_ids": model.mesh.node_ids[nodes].tolist(),
            "values": u[nodes].tolist(),
        },
        "axial_force": {},
    }
    if trusses:
        # The domains of the plot file are the parts in mesh order; the
        # variables come as one array per domain that has them.
        stress = [s for s, b in zip(plot.variable("stress"), model.mesh.blocks) if b.febio_type == "line2"]
        stretch = plot.variable("truss stretch")
        for block, s, lam in zip(trusses, stress, stretch):
            domain = model.domain_of(block.name)
            area = float(domain.params.get("cross_sectional_area", 1.0))
            poisson = float(model.material(domain.material).value("v", 0.5))
            force = axial_force_from_febio(np.asarray(s[-1], np.float64), np.asarray(lam[-1], np.float64)[..., 0], area, poisson)
            ref["axial_force"][block.name] = force.tolist()
    return ref


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path)
    parser.add_argument("--project", required=True, help="number of the project in the model repository")
    parser.add_argument("--build", required=True, help="description of the FEBio build")
    parser.add_argument("--stride", type=int, default=50, help="keep the displacement of every n-th node")
    parser.add_argument("--work", type=Path, help="folder for FEBio's files, kept; a temporary one otherwise")
    parser.add_argument("--reuse", action="store_true", help="read a finished run in --work instead of running FEBio again")
    args = parser.parse_args()
    febio = os.environ.get("FEBIO_BIN") or shutil.which("febio4")
    if not febio:
        raise SystemExit("set FEBIO_BIN to the FEBio executable")
    with tempfile.TemporaryDirectory() as folder:
        work = args.work or Path(folder)
        work.mkdir(parents=True, exist_ok=True)
        ref = make(febio, args.input, args.project, args.build, args.stride, work, args.reuse)
    out = HERE / f"project_{args.project}_{args.input.stem}.json"
    out.write_text(json.dumps(ref, separators=(",", ":")) + "\n")
    print(out)


if __name__ == "__main__":
    main()
