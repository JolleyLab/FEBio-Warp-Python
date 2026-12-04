# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A contact potential against a rigid surface that the input moves (contact/in_run.py).

`cp_strip_moved_block` of references/small_problems (generate_clip.py): a
shell strip clamped at one end, pressed down by a small pressure, and a rigid
block below it that the input lifts and turns into the strip and back, with a
contact potential between the strip and the upper face of the block. The
contact of a clip arm with a leaflet in small (Handoff T, piece T1).

What it found. The nodes of a body that the input moves are prescribed, and
FEBio moves K times their increment to the first right-hand side of a time
step (FERigidSolver::RigidStiffnessSolid for the nodes of a body). The
contact potential keeps its tangent in a matrix of its own with those
columns zeroed, and left that part out: from the first step that starts with
pairs active (step 3) the first iterate was not FEBio's, the iterations no
longer agreed (15 against 12 in step 3), and the run failed in step 18 with
a non-finite stress. `apply_own_tangent` of the contact term adds it.

    febio-dev   against FEBio develop at a2a2bdac (`febio_dev/`), FEBio's
                value in every area: FEBio's iterations in each of the 20
                time steps (174 in all), the logged displacement and stress
                at every time. Measured December 4, 2026: 1.5e-12 and 1.2e-11
                of the largest value on CPU, 1.5e-12 and 8e-12 on a P100
    smooth      the preset of this code (smooth contact form): completes, on
                FEBio's times (the step where contact starts is cut once and
                the must points bring the run back to the grid). Measured
                against FEBio develop, the same day, CPU and P100 alike: the
                tip displacement within 0.04 at every time (largest 3.1),
                the largest nodal difference 10.6 percent of the largest
                displacement and the stress difference 1.8 times the largest
                stress (3 kPa), both at time 0.5, where the strip wraps the
                lifted block and the two laws spread the contact force
                differently; 0.4 and 2 percent at the last time. A record of
                the difference of two contact models, held against a gross
                change only
"""

import json
import pathlib
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import FEBIO, FEBIO_WARP
from febio_warp.analysis.steps import build_system, run
from febio_warp.io import read_feb
from febio_warp.output.logdata import log_records, record_values

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
CASE = "cp_strip_moved_block"
#: FEBio develop's iterations in each time step.
FEBIO_ITERATIONS = [7, 13, 12, 9, 9, 6, 7, 7, 9, 9, 9, 9, 8, 7, 7, 8, 8, 11, 9, 10]
#: The tip node (x = 10, y = 1): node 22 of the input, item 22 of the record.
TIP = 22


def run_case(choices):
    ref = json.loads((CASES / "febio_dev" / f"{CASE}.json").read_text())
    model = read_feb(CASES / ref["input"])
    system = build_system(model, device=DEVICE, **choices)
    results = run(system)
    times = np.array([s.time for s in results.states])
    records = [r for r in log_records(model) if r.file is None and not r.problem]
    out = []
    for r, theirs in zip(records, ref["records"], strict=True):
        at = [int(np.argmin(abs(times - t))) for t in theirs["times"]]
        np.testing.assert_allclose(times[at], theirs["times"], rtol=0, atol=1e-9)
        mine = np.array([record_values(model, r, results.states[k]) for k in at])
        out.append((r.names, theirs["items"], mine, np.array(theirs["values"])))
    return system, results, out


class ContactPotentialAgainstAMovedBlock(unittest.TestCase):
    def test_febio_dev_law_step_for_step(self):
        system, results, records = run_case(FEBIO)
        self.assertEqual(system.choices["contact"], "febio-dev")
        self.assertEqual([s.iterations for s in results.states[1:]], FEBIO_ITERATIONS)
        for names, _, mine, logged in records:
            with self.subTest(record=";".join(names)):
                self.assertLessEqual(abs(mine - logged).max(), 1e-10 * abs(logged).max())

    def test_smooth_form_completes(self):
        system, results, records = run_case(FEBIO_WARP)
        self.assertEqual(system.choices["contact"], "smooth")
        self.assertAlmostEqual(results.states[-1].time, 1.0, places=12)
        (names, items, u, logged_u), (_, _, s, logged_s) = records
        self.assertEqual(names, ["ux", "uy", "uz"])
        tip = items.index(TIP)
        self.assertLess(abs(u[:, tip, 2] - logged_u[:, tip, 2]).max(), 0.06)
        self.assertLess(abs(u - logged_u).max(), 0.15 * abs(logged_u).max())
        self.assertLess(abs(s - logged_s).max(), 2.5 * abs(logged_s).max())
        # The last time, after the block is back where it started.
        self.assertLess(abs(u[-1] - logged_u[-1]).max(), 0.01 * abs(logged_u).max())


if __name__ == "__main__":
    unittest.main()
