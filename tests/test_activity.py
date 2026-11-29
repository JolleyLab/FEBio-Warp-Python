# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Activity by step: which records act in which step (model/activity.py).

DRAFT (several steps, November 2026; docs/design/steps.md).

The kinds of the components are checked against FEBio's rules written out by
hand for small cases: FEFixedBC and FEPrescribedNodeSet (Activate, Deactivate)
and the order of FEModel::Activate and FEAnalysis::Activate, read at FEBio
commit e4df3f8. Three of the rules were also seen in FEBio 4.13.0 runs (built
on WS02 from that commit) on variants of suite input ms03: a fixed condition
that starts in step 2 returns its node to zero; a condition of step 1 is
released in step 2; and a component fixed at the top level and prescribed in
step 1 is open in step 2. No FEBio
result is compared here: the two-step runs against FEBio come with the code
that runs several steps.

Nothing here is on the device except `inspect_model`, which reads the run
path's support functions; the module runs under the device of the test run.
"""

import copy
import os
import pathlib
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from warp_febio.analysis.steps import build_system, inspect_model
from warp_febio.coverage import NOT_SUPPORTED, CoverageError
from warp_febio.io import read_feb
from warp_febio.model import Record
from warp_febio.model.activity import (
    COMPONENTS,
    FIXED,
    OPEN,
    PRESCRIBED,
    build_activity,
    coverage_rows,
    records_and_steps,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
SMALL_MESHES = ROOT / "references" / "small_meshes"
SUITE = os.environ.get("FEBIO_TEST_SUITE")

X, Y, Z = (COMPONENTS.index(c) for c in "xyz")


def fixed(name, node_set, dofs="xyz"):
    r = Record("bc", {"name": name, "node_set": node_set, "type": "zero displacement"})
    for d in "xyz":
        r.set(d + "_dof", int(d in dofs))
    return r


def prescribed(name, node_set, dof):
    r = Record("bc", {"name": name, "node_set": node_set, "type": "prescribed displacement"})
    r.set("dof", dof)
    r.set("value", 0.1)
    r.set("relative", 0)
    return r


def block(steps=2, analysis=("STATIC", "DYNAMIC", "STATIC")):
    """hex_block of references/small_meshes (27 nodes; node sets Bottom, nodes
    0 to 8, and Top, nodes 18 to 26) with no conditions and `steps` steps."""
    model = read_feb(SMALL_MESHES / "hex_block.feb")
    model.boundary = []
    first = model.steps[0]
    model.steps = []
    for s in range(steps):
        step = copy.deepcopy(first)
        step.id, step.name = s + 1, f"Step{s + 1}"
        step.control.set("analysis", analysis[s])
        model.steps.append(step)
    return model


BOTTOM, TOP = np.arange(0, 9), np.arange(18, 27)


class Spans(unittest.TestCase):
    def test_a_step_starts_where_the_last_one_ended(self):
        model = block(3)
        model.steps[1].control.set("time_steps", 4)
        model.steps[1].control.set("step_size", 0.5)
        spans = build_activity(model).spans
        # FEAnalysis::Activate: end = start + time_steps * step_size.
        # Products and sums of step sizes on the host: compared to 1e-9.
        np.testing.assert_allclose(
            [(s.start, s.end) for s in spans], [(0.0, 1.0), (1.0, 3.0), (3.0, 4.0)], rtol=0.0, atol=1e-9
        )
        self.assertEqual([s.analysis for s in spans], ["STATIC", "DYNAMIC", "STATIC"])


class WhichRecordsAct(unittest.TestCase):
    def test_top_level_in_every_step_and_a_steps_own_in_that_step(self):
        model = block(2)
        model.boundary = [fixed("hold", "Bottom")]
        model.steps[0].boundary = [prescribed("pull", "Top", "z")]
        load = Record("nodal_load", {"name": "push", "node_set": "Top", "type": "nodal_force"})
        model.steps[1].loads = [load]
        table = build_activity(model)
        steps_of = {a.record.name: (a.family, a.declared, a.steps) for a in table.records}
        self.assertEqual(steps_of["hold"], ("boundary", None, (0, 1)))
        self.assertEqual(steps_of["pull"], ("boundary", 0, (0,)))
        self.assertEqual(steps_of["push"], ("load", 1, (1,)))
        self.assertEqual([a.record.name for a in table.acting(0)], ["hold", "pull"])
        self.assertEqual([a.record.name for a in table.acting(1)], ["hold", "push"])
        self.assertEqual([a.record.name for a in table.acting(1, "load")], ["push"])

    def test_every_family_of_record(self):
        """Loads, contact interfaces and constraints of the top level act in
        every step; a load, an interface or any other section of a step acts
        in that step. `records_and_steps` is the same listing by family,
        which the builders of loads, mass damping and contact read."""
        model = block(3, analysis=("STATIC", "STATIC", "DYNAMIC"))
        model.loads = [Record("body_load", {"name": "damp", "type": "mass damping"})]
        model.contact = [Record("contact", {"name": "touch", "type": "contact potential"})]
        constraints = Record("Constraints")
        constraints.children.append(Record("constraint", {"name": "line", "type": "slide-line"}))
        model.other_sections = [*model.other_sections, constraints]
        model.steps[1].loads = [Record("body_load", {"name": "damp2", "type": "mass damping"})]
        model.steps[2].contact = [Record("contact", {"name": "late", "type": "contact potential"})]
        model.steps[2].other = [Record("Constraints")]
        found = {a.label.split(" (")[0]: (a.family, a.declared, a.steps) for a in build_activity(model).records}
        self.assertEqual(found["damp"], ("load", None, (0, 1, 2)))
        self.assertEqual(found["touch"], ("contact", None, (0, 1, 2)))
        self.assertEqual(found["line"], ("constraint", None, (0, 1, 2)))
        self.assertEqual(found["damp2"], ("load", 1, (1,)))
        self.assertEqual(found["late"], ("contact", 2, (2,)))
        self.assertEqual(found["Constraints"], ("Constraints", 2, (2,)))
        self.assertEqual(
            [(r.name, steps) for r, steps in records_and_steps(model, "load")], [("damp", None), ("damp2", (1,))]
        )
        self.assertEqual(
            [(r.name, steps) for r, steps in records_and_steps(model, "contact")], [("touch", None), ("late", (2,))]
        )

    def test_one_step_is_the_special_case(self):
        model = read_feb(SMALL_MESHES / "hex_block.feb")
        table = build_activity(model)
        self.assertEqual(len(table.spans), 1)
        self.assertTrue(all(a.steps == (0,) for a in table.records))
        # FixBottom fixes x, y, z of Bottom; PullTop prescribes z of Top.
        self.assertTrue((table.kind[0][BOTTOM][:, :3] == FIXED).all())
        self.assertTrue((table.kind[0][TOP, Z] == PRESCRIBED).all())
        self.assertEqual(int((table.kind[0] != OPEN).sum()), 27 + 9)
        self.assertFalse(table.released.any())


class KindsFollowFEBiosOrder(unittest.TestCase):
    def test_a_condition_of_a_step_is_released_when_it_ends(self):
        # The form of suite problems ms02, ms03 (prescribed) and ms05 (fixed).
        model = block(2)
        model.boundary = [fixed("hold", "Bottom")]
        model.steps[0].boundary = [prescribed("pull", "Top", "z"), fixed("guide", "Top", "xy")]
        table = build_activity(model)
        self.assertTrue((table.kind[0][TOP, Z] == PRESCRIBED).all())
        self.assertTrue((table.kind[0][TOP][:, [X, Y]] == FIXED).all())
        self.assertTrue((table.kind[1][TOP] == OPEN).all())
        self.assertTrue((table.kind[1][BOTTOM][:, :3] == FIXED).all())
        self.assertEqual(int(table.released[1].sum()), 27)
        self.assertTrue(table.released[1][TOP][:, :3].all())
        self.assertFalse(table.released[0].any())
        # The holder names the condition that set each kind.
        self.assertEqual({table.records[i].record.name for i in np.unique(table.holder[0][TOP, Z])}, {"pull"})
        self.assertTrue((table.holder[1][TOP] == -1).all())

    def test_a_fixed_condition_from_a_later_step_sets_its_components_to_zero(self):
        # FEFixedBC::Activate sets the value to zero (seen in a FEBio 4.13.0
        # run: a node at 0.1 is at 0 after the first time step of the step).
        model = block(2)
        model.boundary = [fixed("hold", "Bottom")]
        model.steps[0].boundary = [prescribed("pull", "Top", "z")]
        model.steps[1].boundary = [fixed("clamp", "Top", "z")]
        table = build_activity(model)
        self.assertTrue((table.kind[1][TOP, Z] == FIXED).all())
        self.assertTrue(table.zeroed[1][TOP, Z].all())
        self.assertEqual(int(table.zeroed[1].sum()), 9)
        self.assertFalse(table.released[1].any())  # prescribed, then fixed: never open
        rows = coverage_rows(model, table)
        self.assertEqual([(r[1], r[2], r[3]) for r in rows], [("fixed from a later step", True, "step 2")])
        self.assertIn("9 components of clamp", rows[0][4])

    def test_a_fixed_condition_takes_only_open_components(self):
        # Top level: z of Top is prescribed first, then a fixed condition
        # names x, y, z of Top. FEFixedBC::Activate leaves z prescribed.
        model = block(1)
        model.boundary = [prescribed("pull", "Top", "z"), fixed("clamp", "Top")]
        table = build_activity(model)
        self.assertTrue((table.kind[0][TOP, Z] == PRESCRIBED).all())
        self.assertTrue((table.kind[0][TOP][:, [X, Y]] == FIXED).all())
        # In the other order the prescribed condition overrides the fixed one.
        model.boundary = model.boundary[::-1]
        np.testing.assert_array_equal(build_activity(model).kind, table.kind)

    def test_deactivation_opens_a_component_another_condition_still_names(self):
        # Fixed at the top level, prescribed in step 1. Entering step 1 makes
        # it prescribed; leaving step 1 writes "open" (FEPrescribedNodeSet::
        # Deactivate), and nothing fixes it again. Seen in a FEBio 4.13.0 run
        # on a variant of ms03, where the face then vibrates freely in step
        # 2 (decision ST5 of docs/design/steps.md).
        model = block(2)
        model.boundary = [fixed("hold", "Top", "z")]
        model.steps[0].boundary = [prescribed("pull", "Top", "z")]
        table = build_activity(model)
        self.assertTrue((table.kind[0][TOP, Z] == PRESCRIBED).all())
        self.assertTrue((table.kind[1][TOP, Z] == OPEN).all())
        # Taken as a set, the top-level condition would still hold it.
        self.assertTrue((table.kind_as_set()[1][TOP, Z] == FIXED).all())
        rows = coverage_rows(model, table)
        self.assertEqual([(r[1], r[3]) for r in rows], [("overlapping conditions", "step 2")])
        self.assertIn("9 components", rows[0][4])

    def test_without_overlap_the_sequence_and_the_set_agree(self):
        model = block(3)
        model.boundary = [fixed("hold", "Bottom")]
        model.steps[0].boundary = [prescribed("pull", "Top", "z")]
        model.steps[2].boundary = [prescribed("push", "Top", "x")]
        table = build_activity(model)
        np.testing.assert_array_equal(table.kind, table.kind_as_set())

    def test_a_condition_the_replay_does_not_read_changes_nothing(self):
        model = block(2)
        model.steps[0].boundary = [Record("bc", {"name": "odd", "node_set": "Top", "type": "normal displacement"})]
        table = build_activity(model)
        self.assertTrue((table.kind == OPEN).all())
        self.assertEqual(table.acting(0)[0].record.name, "odd")


class CoverageReportPerStep(unittest.TestCase):
    def two_steps(self):
        model = block(2)
        model.boundary = [fixed("hold", "Bottom")]
        model.steps[0].boundary = [prescribed("pull", "Top", "z")]
        return model

    def test_the_report_describes_each_step(self):
        report = inspect_model(self.two_steps())
        text = report.table()
        self.assertIn('step 1 "Step1": STATIC, time 0 to 1', text)
        self.assertIn('step 2 "Step2": DYNAMIC, time 1 to 2', text)
        self.assertIn("acting, declared in this step: boundary pull (prescribed displacement)", text)
        self.assertIn("released when the step starts: 9 components", text)
        # A condition of a step is listed with its step.
        self.assertIn("step 1: pull", [e.where for e in report.entries if e.category == "boundary condition"])

    def test_several_steps_are_still_refused_and_only_for_that(self):
        model = self.two_steps()
        report = inspect_model(model)
        self.assertFalse(report.runnable)
        self.assertEqual([(e.category, e.febio_name) for e in report.missing()], [("analysis", "2 steps")])
        with self.assertRaises(CoverageError):
            build_system(model, device=DEVICE)

    def test_a_load_of_a_step_is_reported_for_what_it_is(self):
        # With several steps a supported load of a step is no longer listed
        # as missing: the row about the steps is what keeps the model from
        # running. An unknown load still is.
        model = self.two_steps()
        load = Record("nodal_load", {"name": "push", "node_set": "Top", "type": "nodal_force"})
        load.set("value", np.array([0.0, 0.0, 1.0]))
        model.steps[1].loads = [load, Record("surface_load", {"name": "odd", "type": "no such load"})]
        missing = [(e.category, e.febio_name, e.where) for e in inspect_model(model).missing()]
        self.assertIn(("load", "no such load", "step 2: odd"), missing)
        self.assertNotIn("nodal_force", [m[1] for m in missing])

    def test_a_static_step_after_a_dynamic_one_is_refused(self):
        model = block(3)
        report = inspect_model(model)
        entry = next(e for e in report.entries if e.febio_name == "STATIC after DYNAMIC")
        self.assertEqual((entry.status, entry.where), (NOT_SUPPORTED, "step 3"))
        with self.assertRaises(CoverageError):
            build_system(model, device=DEVICE)
        # The other orders are not refused.
        for analysis in (("STATIC", "STATIC"), ("STATIC", "DYNAMIC"), ("DYNAMIC", "DYNAMIC")):
            names = [e.febio_name for e in inspect_model(block(2, analysis=analysis)).entries]
            self.assertNotIn("STATIC after DYNAMIC", names)

    def test_a_prescribed_condition_under_a_released_one_is_refused(self):
        """A prescribed condition of the top level and a condition of step 1
        on the same components. When step 1 ends FEBio opens the components
        although the top-level condition still acts and still writes its
        value to the nodes. FEBio 4.13.0 (commit e4df3f8, with and without
        MKL) ends in error in the next step on both inputs tried, a variant
        of suite input ms03 with a fixed and with a prescribed condition in
        step 1 (November 29, 2026; not stored: there is no result to
        compare). So the model is refused, and the row says what to do."""
        for own in (fixed("grip", "Top", "z"), prescribed("pull harder", "Top", "z")):
            with self.subTest(step_condition=own.type):
                model = block(2)
                model.boundary = [fixed("hold", "Bottom"), prescribed("pull", "Top", "z")]
                model.steps[0].boundary = [own]
                table = build_activity(model)
                self.assertTrue((table.kind[1][TOP, Z] == OPEN).all())  # FEBio's sequence
                rows = [r for r in coverage_rows(model, table) if r[1] == "prescribed condition under a released one"]
                self.assertEqual([(r[2], r[3]) for r in rows], [(False, "step 2")])
                self.assertIn("9 components", rows[0][4])
                # Not also counted as an overlap that is followed.
                self.assertNotIn(
                    "step 2", [r[3] for r in coverage_rows(model, table) if r[1] == "overlapping conditions"]
                )
                names = [e.febio_name for e in inspect_model(model).missing()]
                self.assertIn("prescribed condition under a released one", names)
        # The other way round is FEBio's sequence, which is followed: fixed
        # at the top level, prescribed in step 1, open after it.
        model = block(2)
        model.boundary = [fixed("hold", "Bottom"), fixed("also", "Top", "z")]
        model.steps[0].boundary = [prescribed("pull", "Top", "z")]
        rows = coverage_rows(model, build_activity(model))
        self.assertEqual([(r[1], r[2], r[3]) for r in rows], [("overlapping conditions", True, "step 2")])
        # And a prescribed condition of the top level alone stays prescribed.
        model = block(2)
        model.boundary = [fixed("hold", "Bottom"), prescribed("pull", "Top", "z")]
        self.assertEqual(coverage_rows(model, build_activity(model)), [])

    def test_one_step_reports_as_before(self):
        model = read_feb(SMALL_MESHES / "hex_block.feb")
        report = inspect_model(model)
        self.assertIsNone(report.activity)
        self.assertNotIn("Steps\n", report.table())
        self.assertTrue(report.runnable)
        self.assertEqual(
            [e.where for e in report.entries if e.category == "boundary condition"], ["FixBottom", "PullTop"]
        )


@unittest.skipUnless(SUITE, "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite")
class SuiteTwoStepProblems(unittest.TestCase):
    """The two-step problems of the FEBio test suite (commit 986005f): what
    the report says of each. They are run in test_steps.py."""

    def report(self, name):
        return inspect_model(read_feb(pathlib.Path(SUITE) / "Verify" / f"{name}.feb"))

    def test_ms02_ms03_ms05_miss_only_the_steps(self):
        for name in ("ms02", "ms03", "ms05"):
            with self.subTest(name):
                report = self.report(name)
                self.assertEqual([(e.category, e.febio_name) for e in report.missing()], [("analysis", "2 steps")])
                self.assertEqual([s.analysis for s in report.activity.spans], ["STATIC", "DYNAMIC"])

    def test_ms03_releases_its_prescribed_face(self):
        table = self.report("ms03").activity
        # One hex8: nodes 5 to 8 have x prescribed in step 1, released in step 2.
        self.assertEqual(int((table.kind[0] == PRESCRIBED).sum()), 4)
        self.assertEqual(int((table.kind[1] == PRESCRIBED).sum()), 0)
        self.assertEqual(int(table.released[1].sum()), 4)
        np.testing.assert_allclose((table.spans[1].start, table.spans[1].end), (1.0, 26.0), rtol=0.0, atol=1e-9)

    def test_ms05_releases_a_fixed_set_and_keeps_its_prescribed_one(self):
        table = self.report("ms05").activity
        self.assertEqual(int((table.kind[0] == PRESCRIBED).sum()), int((table.kind[1] == PRESCRIBED).sum()))
        self.assertGreater(int(table.released[1].sum()), 0)
        np.testing.assert_array_equal(table.kind, table.kind_as_set())

    def test_ms01_has_a_load_that_ends_with_its_step(self):
        report = self.report("ms01")
        loads = [a for a in report.activity.records if a.family == "load"]
        self.assertEqual([(a.record.type, a.declared, a.steps) for a in loads], [("nodal_force", 0, (0,))])


if __name__ == "__main__":
    unittest.main()
