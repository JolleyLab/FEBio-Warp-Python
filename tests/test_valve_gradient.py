# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The gradient of a closing valve: the reverse sweep (`run_gradient`) against
central differences of whole runs on the same time grid.

    SmallValve      a generated valve of two leaflets of 1 mm elements, chords,
                    pressure, mass damping and self-contact.
    MitralClosure   the open mitral closure (7,200 shells, 100 chords), in a
                    process of its own with both deterministic modes on.

The test shows that the sweep is the derivative of the run at fixed settings,
not that the gradient is converged in the time step or the tolerance: that of
the closure's contact area is not (docs/design/sensitivity.md, section 17).

Outputs, parameters and the runs are in tests/valve_gradient_runs.py. FEBio has
no gradient, so the reference is this code's own runs. Each comparison is of
derivatives, within a tolerance ten times the largest relative difference
measured, rounded up to one digit. On the closure the pressure is not held: its
sweep agreed with differences at a relative step of 1e-5 to 5e-8 (displacement)
and 2.4e-5 (contact area), the latter falling with the square of the step, so
truncation of the difference and no error of the sweep.
"""

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import warp as wp
from support import DEVICE, all_tier, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401
from valve_gradient_runs import SMALL, check, path_text, small_valve

from febio_warp.io import read_feb
from febio_warp.solvers.linear.warp_linear import cudss_installed


class Agreement(unittest.TestCase):
    """What both cases hold; it has no test of its own."""

    def hold(self, report, steps, moves, tolerance):
        """Every run on one grid of `steps` steps; two outputs for each of
        `moves` moves, every difference not zero and the sweep within
        `tolerance` of it."""
        runs = report["runs"]
        path = path_text(runs)
        self.assertEqual(len(runs[0]["times"]) - 1, steps, f"{report['case']}: time steps of the base run\n{path}")
        for r in runs[1:]:
            np.testing.assert_allclose(
                r["times"], runs[0]["times"], rtol=1e-12, err_msg=f"{report['case']}: times of {r['label']}\n{path}"
            )
        self.assertEqual(len(report["rows"]), 2 * moves)
        for row in report["rows"]:
            with self.subTest(output=row["output"], parameter=row["parameter"]):
                text = (
                    f"\n{report['case']}, p dJ/dp of {row['output']} in {row['parameter']}: sweep {row['sweep']:.9e}, "
                    f"central difference {row['difference']:.9e}, relative difference {row['relative']:.2e}, "
                    f"tolerance {tolerance:.0e}\n{path}"
                )
                self.assertNotEqual(row["difference"], 0.0, text)
                self.assertLessEqual(row["relative"], tolerance, text)


@comprehensive_tier(
    "the gradient of a small valve through closure, seven runs and two sweeps: 11 to 13 s on CPU, about 75 s on a busy GPU (warm)"
)
class SmallValve(Agreement):
    def test_sweep_against_differences(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "small_valve.feb"
            path.write_text(small_valve())
            model = read_feb(path)
        self.hold(check(SMALL, model, DEVICE), steps=40, moves=3, tolerance=4e-6)


@unittest.skipUnless(DEVICE.startswith("cuda") and cudss_installed(), "needs a CUDA device and cuDSS (the gpu extra)")
@all_tier(
    "the gradient of the open mitral closure, five runs and two sweeps: 37 min on a shared Quadro RTX 8000 (warm)"
)
class MitralClosure(Agreement):
    def test_sweep_against_differences(self):
        """The child prints a line per run to stderr, so that half an hour shows where it is."""
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "report.json"
            script = pathlib.Path(__file__).with_name("valve_gradient_runs.py")
            env = dict(os.environ, FEBIO_WARP_TEST_DEVICE=DEVICE)
            done = subprocess.run(
                [sys.executable, str(script), str(out)], env=env, stdout=subprocess.DEVNULL, timeout=4 * 3600
            )
            report = json.loads(out.read_text()) if out.exists() else {"error": "no report; its error is above"}
        self.assertNotIn("error", report, report.get("error"))
        self.assertEqual(done.returncode, 0)
        self.assertEqual(report["deterministic"], str(wp.DeterministicMode.RUN_TO_RUN))
        self.hold(report, steps=408, moves=2, tolerance=5e-7)


if __name__ == "__main__":
    unittest.main()
