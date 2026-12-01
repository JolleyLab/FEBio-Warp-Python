# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Load curves outside the times of their points: FEBio's extend modes.

DRAFT (loads, November 2026).

Against FEBio: references/small_problems, case lc_extend_modes (FEBio 4.13.0
at e4df3f8, the source build without MKL; the reference names its build and
the hash of its input). The x displacement of each of 16 nodes is prescribed
as 0.001 times a load curve of its own, so FEBio's log of ux is a table of
PointCurve::value for 16 curves at 30 times, before, between and after their
points: EXTRAPOLATE, REPEAT and REPEAT OFFSET with each of the four
interpolations, and a curve whose points are not in time order. The log has
12 digits, so the comparison is to 1e-11 of the largest value of a curve.
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.io import read_feb
from febio_warp.model.model import EXTEND_MODES, LoadController, Record

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
SCALE = 0.001  # the prescribed displacement is this times the curve


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def curve(points, interpolate="LINEAR", extend="CONSTANT"):
    params = Record("load_controller", {"id": "1", "type": "loadcurve"})
    params.set("interpolate", interpolate)
    params.set("extend", extend)
    return LoadController(1, "loadcurve", params, np.array(points, dtype=np.float64))


class FebioAgreementTests(unittest.TestCase):
    def test_sixteen_curves_at_thirty_times(self):
        """`LoadController.value` against what FEBio prescribed. Node i
        follows load controller i."""
        ref, model = load("lc_extend_modes")
        record = ref["records"][0]
        logged = np.array(record["values"])[:, :, 0]  # (state, node)
        # FEBio's time is the running sum of its steps of 0.05, and so is the
        # time here: one of the points is at 0.45, where a STEP curve jumps,
        # and the ninth sum is just below 0.45 (the log prints 0.45).
        times = np.concatenate([[0.0], np.cumsum(np.full(len(logged) - 1, 0.05))])
        np.testing.assert_allclose(times, record["times"], rtol=0, atol=1e-12)
        self.assertLess(times[9], 0.45)
        seen = set()
        for column, node_id in enumerate(record["items"]):
            lc = model.load_controller(node_id)
            seen.add((lc.interpolate, lc.extend))
            with self.subTest(curve=node_id, interpolate=lc.interpolate, extend=lc.extend):
                # State 0 is the reference state, before any value is prescribed.
                mine = np.array([SCALE * lc.value(t) for t in times[1:]])
                np.testing.assert_allclose(mine, logged[1:, column], rtol=0, atol=1e-11 * abs(logged[:, column]).max())
        # Every extend mode with every interpolation this code has.
        for extend in EXTEND_MODES[1:]:
            for interpolate in ("LINEAR", "STEP", "SMOOTH", "SMOOTH STEP"):
                self.assertIn((interpolate, extend), seen)

    def test_the_same_through_a_run(self):
        """The input is runnable and the run prescribes the same values."""
        ref, model = load("lc_extend_modes")
        report = inspect_model(model)
        self.assertTrue(report.runnable)
        results = run(build_system(model, device=DEVICE))
        logged = np.array(ref["records"][0]["values"])[:, :, 0]
        mine = np.stack([s.displacement[:, 0] for s in results.states])
        np.testing.assert_allclose(mine, logged, rtol=0, atol=1e-11 * abs(logged).max())
        # The curve that is out of time order is said in the report.
        notes = [e.note for e in report.entries if e.category == "load controller" and e.note]
        self.assertEqual(len(notes), 1)
        self.assertIn("not in time order", notes[0])


class ExtendModes(unittest.TestCase):
    POINTS = [(1.0, 2.0), (2.0, 4.0), (3.0, 3.0)]

    def test_constant(self):
        lc = curve(self.POINTS)
        self.assertEqual(lc.value(0.0), 2.0)
        self.assertEqual(lc.value(9.0), 3.0)

    def test_extrapolate_follows_the_end_segments(self):
        """PointCurve::ExtendValue, LINEAR: lerp along the first and the last segment."""
        lc = curve(self.POINTS, extend="EXTRAPOLATE")
        self.assertAlmostEqual(lc.value(0.5), 2.0 + (4.0 - 2.0) * (0.5 - 1.0), places=14)
        self.assertAlmostEqual(lc.value(4.5), 4.0 + (3.0 - 4.0) * (4.5 - 2.0), places=14)
        # STEP and SMOOTH STEP stay constant.
        for interpolate in ("STEP", "SMOOTH STEP"):
            lc = curve(self.POINTS, interpolate, "EXTRAPOLATE")
            self.assertEqual((lc.value(0.5), lc.value(4.5)), (2.0, 3.0))

    def test_repeat_and_repeat_offset(self):
        """The curve repeats with its span, 2, as the period; REPEAT OFFSET
        raises each period by the rise over the span, 3 - 2."""
        inside = curve(self.POINTS)
        repeat = curve(self.POINTS, extend="REPEAT")
        offset = curve(self.POINTS, extend="REPEAT OFFSET")
        for t in (1.25, 1.5, 2.75):
            for k in (-2, -1, 1, 3):
                self.assertAlmostEqual(repeat.value(t + 2.0 * k), inside.value(t), places=12)
                self.assertAlmostEqual(offset.value(t + 2.0 * k), inside.value(t) + k * 1.0, places=12)

    def test_modes_by_number(self):
        """FEBio's parameters are enums, so an input may give the number."""
        lc = curve(self.POINTS, interpolate=2, extend=3)
        self.assertEqual((lc.interpolate, lc.extend), ("SMOOTH", "REPEAT OFFSET"))
        self.assertEqual(curve(self.POINTS, "smooth step", "repeat").interpolate, "SMOOTH STEP")

    def test_points_out_of_order_are_not_sorted(self):
        """One curve of Dilation_Mitral.feb (model repository, project 134),
        the penalty of a sticky interface: 0,0; 0.00999,0; 0.001,1; 1,150.
        FEBio does not sort the points. Its binary search gives zero up to
        0.00999 and then the line through the last two points, 2.34 at time
        0.01 (docs/design/valve_workflow.md, section 3). The sorted points
        would give 1 at time 0.001."""
        lc = curve([(0.0, 0.0), (0.00999, 0.0), (0.001, 1.0), (1.0, 150.0)])
        self.assertFalse(lc.points_in_order)
        self.assertEqual(lc.value(0.001), 0.0)
        self.assertEqual(lc.value(0.005), 0.0)
        self.assertAlmostEqual(lc.value(0.01), 1.0 + 149.0 * (0.01 - 0.001) / (1.0 - 0.001), places=12)
        self.assertAlmostEqual(lc.value(0.01), 2.34, places=2)
        self.assertTrue(curve(self.POINTS).points_in_order)

    def test_repeat_needs_a_span(self):
        with self.assertRaises(ValueError):
            curve([(2.0, 0.0), (1.0, 1.0)], extend="REPEAT").value(5.0)

    def test_repeat_without_a_span_is_refused_by_the_coverage_report(self):
        """So that the error above is met before a run and not in it. The
        same points with CONSTANT are accepted (with the note on their
        order)."""
        _, model = load("lc_extend_modes")
        lc = model.load_controllers[0]
        lc.points = np.array([(2.0, 0.0), (1.0, 1.0)])

        def entry():
            report = inspect_model(model)
            return report.runnable, next(
                e for e in report.entries if e.category == "load controller" and e.where == f"id {lc.id}"
            )

        for extend in ("REPEAT", "REPEAT OFFSET"):
            lc.params.set("extend", extend)
            runnable, e = entry()
            self.assertFalse(runnable)
            self.assertEqual(e.status, "not yet supported")
            self.assertIn("last point later than the first", e.note)
        lc.params.set("extend", "CONSTANT")
        runnable, e = entry()
        self.assertTrue(runnable)
        self.assertIn("not in time order", e.note)


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
