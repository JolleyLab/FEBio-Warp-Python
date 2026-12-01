# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A load written inside the single step of a model.

DRAFT (run path template, November 2026).

FEBio activates such a load when the step starts (FEAnalysis::Activate). With
one step that is the whole analysis, so it is built as a load of the model.
"""

import copy
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.io import read_feb

# Two runs of the same model, with the load declared in two places, do the
# same operations: identical on CPU, 1e-15 on CUDA, where sums are
# accumulated in an order that can change. Not compared bitwise; 1e-11 of
# the largest displacement loses nothing.
SAME_RUN = 1e-11

INPUT = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_meshes" / "two_material_pressure.feb"


class LoadsInAStep(unittest.TestCase):
    def moved(self):
        model = read_feb(INPUT)
        model.steps[0].loads, model.loads = model.loads, []
        return model

    def test_same_result_as_a_load_of_the_model(self):
        in_model = run(build_system(read_feb(INPUT), device=DEVICE))
        model = self.moved()
        entry = next(e for e in inspect_model(model).entries if e.category == "load")
        self.assertEqual(entry.status, "implemented")
        self.assertIn("step 1", entry.where)
        in_step = run(build_system(model, device=DEVICE))
        self.assertEqual(len(in_step.states), len(in_model.states))
        scale = abs(in_model.states[-1].displacement).max()
        self.assertGreater(scale, 0.0)
        for a, b in zip(in_step.states, in_model.states):
            np.testing.assert_allclose(a.displacement, b.displacement, rtol=0.0, atol=SAME_RUN * scale)

    def test_with_several_steps_it_acts_in_its_step_only(self):
        """The load of a step acts while that step runs (FEBio activates it
        when the step starts and deactivates it when the step ends). With
        the load declared in the first of two steps, the first step is the
        run above and the term does not act in the second."""
        model = self.moved()
        second = copy.deepcopy(model.steps[0])
        second.id, second.loads = model.steps[0].id + 1, []
        model.steps.append(second)
        report = inspect_model(model)
        self.assertTrue(report.runnable)
        entry = next(e for e in report.entries if e.category == "load")
        self.assertEqual(entry.status, "implemented")
        self.assertTrue(entry.where.startswith("step "))
        system = build_system(model, device=DEVICE)
        self.assertEqual([t.steps for t in system.all_terms if t.steps is not None], [(0,)])
        one = run(build_system(self.moved(), device=DEVICE))
        two = run(system)
        count = len(one.states)
        scale = abs(one.states[-1].displacement).max()
        for a, b in zip(one.states, two.states[:count]):
            np.testing.assert_allclose(b.displacement, a.displacement, rtol=0.0, atol=SAME_RUN * scale)


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
