# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""`plot_range` of <Control>: when FEBio applies it, and what is done here.

FEBio (our reading of FEBioModel::Write, FEBioLib/FEBioModel.cpp, at e4df3f8)
    plot_range is two step numbers, nmin and nmax (-1: no upper limit). A
    step is tested against them only when it has no time stepper. With a
    time stepper every converged step is written, and the initial state too.

Seen with the pinned build (FEBio 4.13.0 from source at e4df3f8, GCC 11.5,
no MKL) on `vl_fold_truss_chords` of
references/small_problems (60 steps of 1e-4) with these lines added to its
<Control>; the states are those of FEBio's plot file:

    time stepper (dtmax 1e-4), no range     86 states, from time 0 (the
                                            stepper cuts some steps back)
    time stepper, plot_range 400,-1         the same 86 states, and the same
                                            log, digit for digit
    no time stepper, plot_range 400,-1      1 state: the last step
    no time stepper, plot_range 10,-1       51 states: steps 10 to 60
    time stepper, plot_stride 7, with       14 states both, at other steps:
      and without plot_range 400,-1         the stride counts from nmin

The range is without effect where FEBio does not apply it, except that the
stride counts from its first number (tests/test_plot_stride.py), and refused
where FEBio applies it.
"""

import pathlib
import unittest

import numpy as np

from febio_warp.analysis.steps import inspect_model
from febio_warp.io import read_feb
from febio_warp.model import Record

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"


def entry(plot_range=None, stepper=False, stride=None):
    model = read_feb(CASES / "inputs" / "vl_fold_truss_chords.feb")
    control = model.steps[0].control
    if plot_range is not None:
        control.set("plot_range", np.array([float(x) for x in plot_range.split(",")]))
    if stride is not None:
        control.set("plot_stride", stride)
    if stepper:
        control.children.append(Record("time_stepper", {"type": "default"}, children=[Record("dtmax", value=1e-4)]))
    report = inspect_model(model)
    found = [e for e in report.entries if e.febio_name == "plot_range"]
    return report, (found[0] if found else None)


class PlotRange(unittest.TestCase):
    def test_the_default_range(self):
        for stepper in (False, True):
            report, row = entry("0,-1", stepper)
            self.assertTrue(report.runnable)
            self.assertEqual(
                (row.status, row.note), ("no effect here", "0,-1: no limit; the plot level selects the states")
            )
        self.assertIsNone(entry()[1])

    def test_a_range_with_a_time_stepper_is_not_applied_by_febio(self):
        report, row = entry("400,-1", stepper=True)
        self.assertTrue(report.runnable)
        self.assertEqual(row.status, "no effect here")
        self.assertIn("only without a time stepper", row.note)
        self.assertNotIn("plot_stride", row.note)
        _, row = entry("400,-1", stepper=True, stride=7)
        self.assertEqual(row.status, "no effect here")
        self.assertIn("plot_stride counts from its first number", row.note)

    def test_a_range_without_a_time_stepper_is_refused(self):
        for plot_range in ("400,-1", "10,-1", "0,30", "-5,-1"):
            report, row = entry(plot_range)
            self.assertFalse(report.runnable, plot_range)
            self.assertEqual(row.status, "not yet supported", plot_range)
            self.assertIn("not followed", row.note)
            self.assertEqual([e.febio_name for e in report.missing()], ["plot_range"])


if __name__ == "__main__":
    unittest.main()
