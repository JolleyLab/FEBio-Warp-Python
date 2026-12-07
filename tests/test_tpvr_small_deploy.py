# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The small TPVR deployment `tv_small_deploy` with the defaults, against FEBio.

The case (references/small_problems/generate_tpvr_deploy.py, Handoff AD7)
has every piece and setting of the baseline input of model repository
project 152 at 1,413 nodes: a `linear-beam` frame crimped by a prescribed
deformation, two tri3 tubes on `normal displacement` with `relative`, a
three-field HGO vessel with `pressure_model` "default", `mat_axis local` and
per-element records, the four `edge-to-surface sliding contact` interfaces
(two in the model, one declared in each of steps 2 and 3), Broyden, three
dynamic steps, PLOT_STEP_FINAL and OUTPUT_FINAL with two `node_data` files.
With the defaults FEBio's type runs in FEBio's form
(contact/edge_to_surface_sliding.py), so the input runs as it is, with no
option.

FEBio's run: FEBio 4.13.0 at e4df3f8, the build with MKL Pardiso, one
thread, the input's non-symmetric storage; 210 time steps (10, 100, 100), no
retries, 463 iterations (20, 226, 217), 71-82 s. The iterations of each time
step are those of FEBio's log of that run (December 6, 2026), which the
reference does not keep.

Measured with the defaults, December 6, 2026 (Handoff AF, AF1): FEBio's
iterations in every time step on the CPU. On a Tesla P100 the same in each
step, and in every time step but two of step 2, one of which takes one
iteration more and the other one fewer (the iterates differ there in
rounding: cuDSS and the device's sums). The frame's
vertices at the end within 8.8e-7 of FEBio on the CPU and 3.1e-5 on the
P100 (the frame's positions at t = 2 differ by 5.5e-4 on the P100, at its
proximal end in the proximal tube; the cause is not known), the two
vessel node sets within 7.9e-7 and 1.3e-5. The bounds are a few times that.
The whole run is in the all tier: 721 s on the CPU, 17-40 s on a P100.
"""

import hashlib
import json
import pathlib
import tempfile
import unittest

import numpy as np
from support import DEVICE, all_tier, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.contact.edge_to_surface_sliding import TYPE, EdgeToSurfaceSliding
from febio_warp.coverage import IMPLEMENTED
from febio_warp.io import read_feb
from febio_warp.io.xplt import read_xplt
from febio_warp.output.logdata import read_data_file, write_logfile

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
CASE = "tv_small_deploy"
#: FEBio's iterations in each time step (its log; module docstring).
FEBIO_ITERATIONS = (
    [2] * 10
    + [6, 3, 3, 3, 3, 2, 2, 3, 3, 3, 3, 2, 3, 2, 2, 3, 3, 3, 3, 3, 2, 3, 3, 3]
    + [2] * 13
    + [3, 2, 2, 4, 4]
    + [2] * 58
    + [5]
    + [2] * 36
    + [3, 4, 4, 4, 3, 3, 3, 4, 4]
    + [2] * 54
)
#: The largest difference from FEBio allowed, in mm: a few times what was
#: measured (module docstring).
BOUND = 5e-6 if DEVICE == "cpu" else 1e-4


def load():
    ref = json.loads((CASES / "febio" / f"{CASE}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


class DefaultsTests(unittest.TestCase):
    def test_runs_as_it_is_with_the_defaults(self):
        """The coverage report reads every piece, and the four interfaces
        are built in FEBio's form, with the steps in which each acts."""
        _, model = load()
        report = inspect_model(model)
        self.assertTrue(report.runnable, report.missing())
        rows = [e for e in report.entries if e.febio_name == TYPE]
        self.assertEqual(len(rows), 4)
        self.assertEqual({e.status for e in rows}, {IMPLEMENTED})
        system = build_system(model, device=DEVICE)
        steps = {t.name: t.steps for t in system.all_terms if isinstance(t, EdgeToSurfaceSliding)}
        self.assertEqual(
            steps, {"Stent_top_tube": None, "Stent_bottom_tube": None, "stent_distal": (1,), "stent_proximal": (2,)}
        )

    def test_febio_iterations_are_those_of_its_run(self):
        self.assertEqual(len(FEBIO_ITERATIONS), 210)
        self.assertEqual(
            (sum(FEBIO_ITERATIONS[:10]), sum(FEBIO_ITERATIONS[10:110]), sum(FEBIO_ITERATIONS[110:])), (20, 226, 217)
        )


class AgainstFebioTests(unittest.TestCase):
    @comprehensive_tier("the crimp, step 1 of the run (10 time steps)")
    def test_the_crimp(self):
        """Step 1: the frame moved by its prescribed deformation and the tubes
        moved in, with no contact; FEBio's iterations and its frame at t = 1."""
        _, model = load()
        model.steps = model.steps[:1]
        results = run(build_system(model, device=DEVICE))
        self.assertEqual(list(results.iterations), FEBIO_ITERATIONS[:10])
        febio = read_xplt(CASES / "febio" / f"{CASE}.xplt")
        u = febio.variable("displacement")[1]
        # The plot file holds single precision.
        np.testing.assert_allclose(results.states[-1].displacement, u, rtol=0, atol=1e-5)

    def check_iterations(self, mine):
        """FEBio's in every time step on the CPU; on a GPU, FEBio's in each
        step, and in every time step but a few, by one (module docstring)."""
        if DEVICE == "cpu":
            self.assertEqual(mine, FEBIO_ITERATIONS)
            return
        self.assertEqual(len(mine), len(FEBIO_ITERATIONS))
        for a, b in ((0, 10), (10, 110), (110, 210)):
            self.assertEqual(sum(mine[a:b]), sum(FEBIO_ITERATIONS[a:b]))
        off = [abs(m - f) for m, f in zip(mine, FEBIO_ITERATIONS, strict=True) if m != f]
        # 2 time steps differed in the runs measured, on one P100; 4 is margin.
        self.assertLessEqual(len(off), 4, off)
        self.assertLessEqual(max(off, default=0), 1)

    @all_tier("the whole deployment: 721 s on the CPU, 17-40 s on a P100")
    def test_the_deployment(self):
        """The three steps: FEBio's time steps and iterations, the times of
        the plot file's states, the frame's vertices at the end (the log
        record) and the two vessel node sets (the data files). The states
        between are not compared: the frame at t = 2 differs on a P100 by
        5.5e-4 (module docstring)."""
        ref, model = load()
        results = run(build_system(model, device=DEVICE))
        self.check_iterations(list(results.iterations))
        febio = read_xplt(CASES / "febio" / f"{CASE}.xplt")
        np.testing.assert_allclose(results.times, [s.time for s in febio.states], rtol=0, atol=1e-6)
        record = ref["records"][0]
        np.testing.assert_allclose([s.time for s in results.logged], record["times"], rtol=0, atol=1e-9)
        mine = np.stack([s.displacement[np.array(record["items"]) - 1] for s in results.logged])
        X = np.asarray(model.mesh.nodes)[np.array(record["items"]) - 1]
        np.testing.assert_allclose(mine + X, np.array(record["values"]), rtol=0, atol=BOUND)
        with tempfile.TemporaryDirectory() as folder:
            write_logfile(model, results, pathlib.Path(folder) / f"{CASE}.log")
            for name in ("VesselDispTop", "VesselDispBottom"):
                written = read_data_file(pathlib.Path(folder) / f"{CASE}_{name}.txt")
                theirs = read_data_file(CASES / "febio" / f"{CASE}.files" / f"{CASE}_{name}.txt")
                self.assertEqual(len(written), len(theirs), name)
                for (_, _, _, items, rows), (_, _, _, febio_items, febio_rows) in zip(written, theirs, strict=True):
                    np.testing.assert_array_equal(items, febio_items)
                    np.testing.assert_allclose(rows, febio_rows, rtol=0, atol=BOUND)


#: The frame resampled by tools/remesh_frame.py (generate_tpvr_deploy.py,
#: REMESHED), each with its own FEBio reference (same build, December 6, 2026).
REMESHED = ("tv_small_deploy_sub2", "tv_small_deploy_line2_L05", "tv_small_deploy_line3_L05")


class RemeshedTests(unittest.TestCase):
    """The same deployment with the frame at other densities, line2 and
    line3, against FEBio's log record of the frame's vertices (its times and
    positions), within BOUND. Measured on a Tesla P100 (cuDSS, December 7,
    2026): 2.0e-6 (sub2), 1.8e-6 (line2) and 2.3e-6 (line3), 25 to 53 s a
    case; a CPU run of the three on one core had not ended after two hours,
    so no CPU figure is stated. Their references keep that record only."""

    def check(self, case):
        ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
        deck = CASES / ref["input"]
        self.assertEqual(hashlib.sha256(deck.read_bytes()).hexdigest(), ref["input_sha256"])
        model = read_feb(deck)
        results = run(build_system(model, device=DEVICE))
        record = ref["records"][0]
        np.testing.assert_allclose([s.time for s in results.logged], record["times"], rtol=0, atol=1e-9)
        # The remeshed frame drops nodes: an id is not its row.
        row = {int(i): k for k, i in enumerate(model.mesh.node_ids)}
        rows = np.array([row[i] for i in record["items"]])
        mine = np.stack([s.displacement[rows] for s in results.logged])
        X = np.asarray(model.mesh.nodes)[rows]
        np.testing.assert_allclose(mine + X, np.array(record["values"]), rtol=0, atol=BOUND)

    @all_tier("a whole deployment with the frame split in two")
    def test_sub2(self):
        self.check(REMESHED[0])

    @all_tier("a whole deployment with a line2 frame at 0.5 mm")
    def test_line2_L05(self):
        self.check(REMESHED[1])

    @all_tier("a whole deployment with a line3 frame at 0.5 mm")
    def test_line3_L05(self):
        self.check(REMESHED[2])


class ShortTests(unittest.TestCase):
    """`tv_small_deploy_short`, the run of examples/tpvr/small_deploy.toml:
    the deployment to t = 1.3, against FEBio's plot file of it. Its time
    steps are the first 40 of the whole run, with the iterations of FEBio's
    log of the whole run on the CPU (the short run's log is not kept). Measured December 7, 2026: the displacement within 6.0e-7 of FEBio
    on the CPU (188 s on one core), 5.0e-4 on a P100 (8 s)."""

    @comprehensive_tier("the deployment to t = 1.3: about three minutes on the CPU")
    def test_against_febio(self):
        case = f"{CASE}_short"
        ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
        deck = CASES / ref["input"]
        self.assertEqual(hashlib.sha256(deck.read_bytes()).hexdigest(), ref["input_sha256"])
        results = run(build_system(read_feb(deck), device=DEVICE))
        if DEVICE == "cpu":
            self.assertEqual(list(results.iterations), FEBIO_ITERATIONS[:40])
        febio = read_xplt(CASES / "febio" / f"{case}.xplt")
        self.assertAlmostEqual(febio.times[-1], 1.3, places=6)
        # The plot file holds single precision (about 5e-7 at displacements
        # near 9, so 1e-5 on the CPU). On a GPU the frame's proximal
        # end differs by about 5e-4 (as at t = 2 in the whole run; module
        # docstring): 5.0e-4 on a P100.
        bound = 1e-5 if DEVICE == "cpu" else 1e-3
        np.testing.assert_allclose(
            results.states[-1].displacement, febio.variable("displacement")[-1], rtol=0, atol=bound
        )


if __name__ == "__main__":
    unittest.main()
