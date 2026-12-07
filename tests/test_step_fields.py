# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The field table per analysis step (discretization/fields.py, StepFields).

DRAFT (several steps, November 2026; docs/design/steps.md).

The state of every component in every step, laid on the entries from the
activity table of the model (model/activity.py, tested in test_activity.py
against FEBio's rules). Checked here: the mapping to entries, the prescribed
conditions of each step, `set_step`, and that a model with one step has the
table it had before steps were read. No FEBio result is compared here: the
run takes its masks from these tables, and the tests of the run compare
with FEBio.
"""

import copy
import os
import pathlib
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system
from febio_warp.discretization.fields import FIXED, FREE, PRESCRIBED, build_field_table
from febio_warp.io import read_feb
from febio_warp.model import Record

ROOT = pathlib.Path(__file__).resolve().parents[1]
SMALL_MESHES = ROOT / "references" / "small_meshes"
SMALL_PROBLEMS = ROOT / "references" / "small_problems" / "inputs"
SUITE = os.environ.get("FEBIO_TEST_SUITE")

BOTTOM, TOP = np.arange(0, 9), np.arange(18, 27)  # node sets of hex_block


def fixed(name, node_set, dofs="xyz", shell=False):
    kind = "zero shell displacement" if shell else "zero displacement"
    r = Record("bc", {"name": name, "node_set": node_set, "type": kind})
    for d in "xyz":
        r.set(("s" if shell else "") + d + "_dof", int(d in dofs))
    return r


def prescribed(name, node_set, dof, value=0.1, lc=None):
    r = Record("bc", {"name": name, "node_set": node_set, "type": "prescribed displacement"})
    r.set("dof", dof)
    r.set("value", value)
    if lc is not None:
        r.child("value").attrs["lc"] = str(lc)
    r.set("relative", 0)
    return r


def block(steps=2):
    model = read_feb(SMALL_MESHES / "hex_block.feb")
    model.boundary = []
    first = model.steps[0]
    model.steps = []
    for s in range(steps):
        step = copy.deepcopy(first)
        step.id, step.name = s + 1, f"Step{s + 1}"
        model.steps.append(step)
    return model


class OneStep(unittest.TestCase):
    def test_the_table_of_a_one_step_model(self):
        # FixBottom fixes x, y, z of Bottom; PullTop prescribes z of Top by
        # 0.3 on load curve 1.
        model = read_feb(SMALL_MESHES / "hex_block.feb")
        table = build_field_table(model)
        self.assertEqual(len(table.steps), 1)
        self.assertIs(table.bc, table.steps[0].bc)
        self.assertTrue((table.bc[BOTTOM] == FIXED).all())
        np.testing.assert_array_equal(table.bc[TOP], np.tile([FREE, FREE, PRESCRIBED], (9, 1)))
        self.assertEqual(int((table.bc != FREE).sum()), 27 + 9)
        (p,) = table.prescribed
        np.testing.assert_array_equal(p.entries, TOP)
        self.assertEqual((p.component, p.load_controller), (2, 1))
        np.testing.assert_allclose(p.scale, 0.3)
        np.testing.assert_array_equal(table.free, (table.bc == FREE).astype(np.float64))
        self.assertFalse(table.steps[0].released.any())

    def test_every_small_input_has_one_step_and_a_consistent_table(self):
        # Each stored input: the prescribed list and the kinds agree, and
        # the system's mask on the device is the table's.
        for path in sorted(SMALL_MESHES.glob("*.feb")) + sorted(
            p
            for p in SMALL_PROBLEMS.glob("sh_*.feb")
            if "two_step" not in p.name and "relative_hold" not in p.name  # several steps
        ):
            with self.subTest(path.name):
                model = read_feb(path)
                table = build_field_table(model)
                self.assertEqual(len(table.steps), 1)
                marked = np.zeros((table.count, 3), dtype=bool)
                for p in table.prescribed:
                    marked[p.entries, p.component] = True
                np.testing.assert_array_equal(marked, table.bc == PRESCRIBED)

    def test_the_system_takes_its_mask_from_the_table(self):
        model = read_feb(SMALL_MESHES / "hex_block.feb")
        system = build_system(model, device=DEVICE)
        np.testing.assert_array_equal(system.free.numpy(), system.fields.free)


class SeveralSteps(unittest.TestCase):
    def two(self):
        model = block(2)
        model.boundary = [fixed("hold", "Bottom")]
        model.steps[0].boundary = [prescribed("pull", "Top", "z", 0.2, lc=1)]
        model.steps[1].boundary = [fixed("clamp", "Top", "x")]
        return model

    def test_one_table_per_step(self):
        table = build_field_table(self.two())
        first, second = table.steps
        np.testing.assert_array_equal(first.bc[TOP], np.tile([FREE, FREE, PRESCRIBED], (9, 1)))
        np.testing.assert_array_equal(second.bc[TOP], np.tile([FIXED, FREE, FREE], (9, 1)))
        for step in table.steps:
            self.assertTrue((step.bc[BOTTOM] == FIXED).all())
        self.assertEqual(len(first.prescribed), 1)
        self.assertEqual(second.prescribed, [])
        # z of Top is released; x of Top is taken by the fixed condition of
        # step 2, which returns it to zero (FEFixedBC::Activate).
        np.testing.assert_array_equal(second.released[TOP], np.tile([False, False, True], (9, 1)))
        np.testing.assert_array_equal(second.zeroed[TOP], np.tile([True, False, False], (9, 1)))
        self.assertEqual(int(second.released.sum()), 9)
        self.assertEqual(int(second.zeroed.sum()), 9)

    def test_set_step_moves_the_current_table(self):
        model = self.two()
        table = build_field_table(model)
        self.assertEqual(table.step, 0)
        self.assertEqual(float(table.free[TOP, 2].sum()), 0.0)
        target = table.prescribed_values(model, 1.0)
        np.testing.assert_allclose(target[TOP, 2], 0.2 * model.load_controller(1).value(1.0))
        table.set_step(1)
        self.assertEqual(table.step, 1)
        self.assertIs(table.bc, table.steps[1].bc)
        self.assertEqual(float(table.free[TOP, 2].sum()), 9.0)
        self.assertEqual(float(table.free[TOP, 0].sum()), 0.0)
        self.assertFalse(table.prescribed_values(model, 1.5).any())
        table.set_step(0)
        self.assertIs(table.bc, table.steps[0].bc)

    def test_a_condition_holds_only_the_components_it_took(self):
        # Two prescribed conditions on z of Top in one step: the later one
        # holds them (FEPrescribedNodeSet::Activate overrides), and the list
        # of the step has the earlier one with no entries.
        model = block(1)
        model.boundary = [prescribed("first", "Top", "z", 0.1), prescribed("second", "Top", "z", 0.5)]
        table = build_field_table(model)
        self.assertEqual([len(p.entries) for p in table.prescribed], [0, 9])
        np.testing.assert_allclose(table.prescribed_values(model, 1.0)[TOP, 2], 0.5)

    def test_a_fixed_condition_does_not_take_a_prescribed_component(self):
        # FEFixedBC::Activate takes only open components, so z of Top stays
        # prescribed whichever of the two is written first.
        for order in (1, -1):
            model = block(1)
            model.boundary = [prescribed("pull", "Top", "z"), fixed("clamp", "Top")][::order]
            table = build_field_table(model)
            np.testing.assert_array_equal(table.bc[TOP], np.tile([FIXED, FIXED, PRESCRIBED], (9, 1)))

    def test_shell_components_go_to_the_shell_entries(self):
        model = read_feb(SMALL_PROBLEMS / "sh_lee_sacks_pressure.feb")
        first = model.steps[0]
        second = copy.deepcopy(first)
        second.id = first.id + 1
        model.steps = [first, second]
        name = next(iter(model.mesh.node_sets))
        nodes = model.mesh.node_set_indices(name)
        model.boundary = []
        first.boundary = [fixed("back", name, "z", shell=True)]
        second.boundary = []
        table = build_field_table(model)
        shell = table.entries_of("shell displacement", nodes)
        front = table.entries_of("displacement", nodes)
        self.assertTrue((shell >= 0).all())
        np.testing.assert_array_equal(table.steps[0].bc[shell], np.tile([FREE, FREE, FIXED], (len(nodes), 1)))
        self.assertTrue((table.steps[0].bc[front] == FREE).all())
        self.assertTrue((table.steps[1].bc == FREE).all())
        self.assertEqual(int(table.steps[1].released.sum()), len(nodes))


@unittest.skipUnless(SUITE, "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite")
class SuiteTwoStepProblems(unittest.TestCase):
    """The masks the two-step suite problems will run with (suite at 986005f)."""

    def table(self, name):
        return build_field_table(read_feb(pathlib.Path(SUITE) / "Verify" / f"{name}.feb"))

    def test_ms03(self):
        # One hex8, 8 entries. Step 1: 12 fixed and x of nodes 5 to 8
        # prescribed, so 8 free. Step 2: the four released, 12 free.
        table = self.table("ms03")
        self.assertEqual([int((s.bc == FREE).sum()) for s in table.steps], [8, 12])
        self.assertEqual([len(s.prescribed) for s in table.steps], [1, 0])
        self.assertEqual(int(table.steps[1].released.sum()), 4)

    def test_ms05(self):
        # The top-level prescribed condition acts in both steps; the fixed
        # set of step 1 is released in step 2.
        table = self.table("ms05")
        self.assertEqual([len(s.prescribed) for s in table.steps], [1, 1])
        np.testing.assert_array_equal(table.steps[0].bc == PRESCRIBED, table.steps[1].bc == PRESCRIBED)
        self.assertEqual(int(table.steps[1].released.sum()), 75)
        self.assertFalse(table.steps[1].zeroed.any())


if __name__ == "__main__":
    unittest.main()
