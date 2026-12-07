"""E7 (branch mattjolley/edge-contact-febio-form) against its stored FEBio
reference, as the code is and with the beam's points kept over a failed
attempt (`keep`, as in run_ours.py). Run with that branch's src on PYTHONPATH:

    python compare_e7.py <AE worktree> [cpu|cuda:5] [keep]
"""

import json
import pathlib
import sys

import numpy as np
import warp as wp

from febio_warp.analysis.steps import build_system, run
from febio_warp.elements import beam_domain
from febio_warp.io import read_feb

root = pathlib.Path(sys.argv[1]) / "references/small_problems"
device = sys.argv[2] if len(sys.argv) > 2 else "cpu"
wp.config.quiet = True
if "keep" in sys.argv[3:]:

    def begin_time_step(self):
        wp.copy(self.Rp, self.R)
        wp.copy(self.Ri, self._identity)

    beam_domain.BeamDomain.begin_time_step = begin_time_step
    beam_domain.BeamDomain.rollback = lambda self: None

case = "es_e7_slide_with_retries"
ref = json.loads((root / "febio" / f"{case}.json").read_text())
model = read_feb(root / "inputs" / f"{case}.feb")
results = run(build_system(model, device=device))
times = np.array(ref["records"][0]["times"])
ours = np.array([s.time for s in results.states])
n = min(len(times), len(ours))
same = np.abs(ours[:n] - times[:n]) < 1e-9
upto = n if same.all() else int(np.argmin(same))
print(f"states: {len(ours)} here, {len(times)} in FEBio; times agree for the first {upto}")
print("iterations here:", [s.iterations for s in results.states[1:upto]])
for record in ref["records"]:
    field = "displacement" if record["data"][0] == "ux" else "reaction_force"
    nodes = model.mesh.node_index(record["items"])
    logged = np.array(record["values"])
    found = np.stack([getattr(s, field)[nodes] for s in results.states[:upto]])
    print(
        f"{field} ({len(nodes)} nodes): largest difference / largest value = "
        f"{abs(found - logged[:upto]).max() / abs(logged).max():.2e}"
    )
