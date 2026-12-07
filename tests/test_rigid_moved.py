# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Rigid bodies that the input moves, kept as geometry (constraints/rigid_parts.py).

A rigid body whose six components are fixed or prescribed in every step has
no unknowns: its nodes are prescribed to the displacement its motion gives
them (decision W1 (a) of docs/design/valve_workflow.md). What is covered:

    moved       `bk_rigid_lid_moved` of references/small_problems against
                FEBio 4.13.0: a rigid lid on an elastic block, moved through
                four static steps by `rigid_displacement` and
                `rigid_rotation` declared in the steps, with `relative`, a
                fixed component that holds, FEBio's rule for the rotation
                vector of a step that prescribes a rotation (a fixed
                rotation component returns to zero), FEBio's way to keep a
                rotation instead (all three prescribed with `relative`), and
                a center of mass FEBio computes from the mesh. Displacement
                of all 48 nodes and stress of the 8 elastic elements at all
                20 time steps
    top level   `bk_rigid_lid_top_level`: conditions of the model beside
                conditions of two steps, for FEBio's order of activation. A
                `relative` displacement of the model takes its reference
                once, at the start of the run. A rotation prescribed in
                step 1 over a fixed condition of the model, and fixed again
                by a condition of step 2, which keeps it
    dynamic     `bk_rigid_lid_dynamic`: the lid moved through an implicit
                dynamic step; the elastic block has mass, the lid none
    joint       `bk_rigid_lid_joint`: the lid turned by a rigid revolute
                joint with a prescribed rotation. Since December 2026 the
                joint is a term, as in FEBio (constraints/rigid_revolute.py),
                and its two bodies are bodies with unknowns, not geometry:
                FEBio's iterations and augmentations, and its log
    reading     the motion read from an input, the rotation and the centroid
                written out, a fixed component of a body that a joint joins,
                and what is refused: a body with a component the input
                leaves open, among them one that FEBio opens when a
                condition declared in a step ends although a fixed
                condition of the model names it; `relative` on some
                rotations only (an error in FEBio); a prescribed nodal
                condition on a rigid node (an error in FEBio)
    coverage    the report gives the inputs as runnable, names a body that
                can move as not supported, and says where a fixed nodal
                condition has no effect on rigid nodes

Which combinations of conditions of the model and of a step, fixed and
prescribed, relative or not, were run in FEBio is in
docs/design/constraints.md, section 6.

Tolerances. FEBio's log has 12 digits. Prescribed values are a closed form
of the load curve, and the elastic block converges in 3 iterations per time
step in FEBio and here, 4 in one time step of FEBio (the first of step 3 of
`moved`, where a rotation returns to zero), with full Newton in both codes
(the inputs ask for `max_ups` 0). The difference is round-off and the
digits of the log, and 1e-10 where that one time step takes another
iterate: observed on CPU and on a Quadro RTX 8000, relative to the largest
value, 1.0e-10 and 1.7e-10 (`moved`), 2.3e-12 and 5.7e-13 (`top level`),
2.6e-12 and 6.3e-13 (`dynamic`); compared at 1e-9. Iterations per analysis
step are compared with FEBio's within 2: FEBio's are 15, 15, 16, 15
(`moved`), 15, 10 (`top level`) and 30 (`dynamic`). `joint`: FEBio's
iterations in each of its five time steps (5, 3, 5, 4, 4, with the seven
augmentations, two of which raise a penalty), rerun December 4, 2026 on the
pinned build for its log; observed 4.0e-12 (displacement) and 1.9e-12
(stress) relative on CPU, compared at 1e-10. Until then the lid was placed
at the angle (within the joint's angtol of FEBio, compared at 1e-6).
"""

import copy
import hashlib
import json
import pathlib
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.constraints import rigid_parts, rigid_system
from febio_warp.constraints.rigid_revolute import RigidRevoluteJointTerm
from febio_warp.discretization.fields import PRESCRIBED, build_field_table
from febio_warp.io import read_feb
from febio_warp.model import Record

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"

MOVED = 1e-9
JOINT = 1e-10
#: FEBio 4.13.0 on `bk_rigid_lid_joint`, the pinned build: iterations per
#: time step, augmentations of the joint, and the penalties it raised.
JOINT_ITERATIONS = [5, 3, 5, 4, 4]
JOINT_AUGMENTATIONS = 7
# Iterations of an analysis step against FEBio's: a count is a sum of
# decisions at thresholds; one time step of `moved` differs by one.
COUNT = 2


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    if hashlib.sha256(deck.read_bytes()).hexdigest() != ref["input_sha256"]:
        raise ValueError(f"{deck.name} is not the input its FEBio reference was made from")
    return ref, read_feb(deck)


def against_febio(case, ref, model, results):
    """Largest difference from FEBio's log over all states, relative to the
    largest logged value: (displacement, stress)."""
    nodes_rec = next(r for r in ref["records"] if "ux" in r["data"])
    stress_rec = next(r for r in ref["records"] if "sx" in r["data"])
    logged_u, logged_s = np.array(nodes_rec["values"]), np.array(stress_rec["values"])
    nodes = model.mesh.node_index(nodes_rec["items"])
    u = np.stack([s.displacement[nodes] for s in results.states])
    stress = np.stack([s.stress["Part1"] for s in results.states])
    case.assertEqual(u.shape, logged_u.shape)
    case.assertEqual(stress.shape, logged_s.shape)
    return abs(u - logged_u).max() / abs(logged_u).max(), abs(stress - logged_s).max() / abs(logged_s).max()


class FebioAgreementTests(unittest.TestCase):
    def test_moved_through_four_steps(self):
        ref, model = load("bk_rigid_lid_moved")
        results = run(build_system(model, device=DEVICE))
        self.assertEqual(len(results.states), 21)
        du, ds = against_febio(self, ref, model, results)
        self.assertLess(du, MOVED)
        self.assertLess(ds, MOVED)
        iterations = [s.iterations for s in results.states[1:]]
        for step, febio in enumerate((15, 15, 16, 15)):
            self.assertLessEqual(abs(sum(iterations[5 * step : 5 * step + 5]) - febio), COUNT)
        # The rigid part has no stress, as in FEBio's plot file.
        self.assertNotIn("Part2", results.states[-1].stress)

    def test_the_steps_do_what_the_note_says(self):
        """Read from the result, so that the comparison above is known to
        cover each rule: the lid's rotation about z is held through step 2
        and gone after the first time step of step 3; in step 4 the
        rotation about x is kept, by `relative`, while z is turned again."""
        _, model = load("bk_rigid_lid_moved")
        table = build_field_table(model)
        motion = table.rigid_motions["lid"]

        def at(step, time):
            return motion.components(model, table.rigid_motions, step, time)

        np.testing.assert_allclose(at(0, 1.0), [0.1, 0, 0, 0, 0, 0.15], atol=1e-15)
        np.testing.assert_allclose(at(1, 1.5), [0.1, 0, -0.025, 0, 0, 0.15], atol=1e-15)  # held, and relative
        np.testing.assert_allclose(at(2, 2.2), [0.1, 0, -0.05, 0.02, 0, 0], atol=1e-15)  # Rw is zero again
        np.testing.assert_allclose(at(3, 3.5), [0.1, 0, -0.05, 0.1, 0, 0.05], atol=1e-15)  # Ru kept
        self.assertEqual(rigid_parts.rotations_returned_to_zero(model), [("lid", 3, ["Rw"])])
        # The center of mass is the centroid of the skewed lid, not of its nodes.
        lid = np.unique(model.mesh.block("Part2").connectivity)
        self.assertGreater(float(np.linalg.norm(motion.center - model.mesh.nodes[lid].mean(axis=0))), 1e-3)

    def test_conditions_of_the_model_beside_those_of_steps(self):
        ref, model = load("bk_rigid_lid_top_level")
        results = run(build_system(model, device=DEVICE))
        du, ds = against_febio(self, ref, model, results)
        self.assertLess(du, MOVED)
        self.assertLess(ds, MOVED)
        iterations = [s.iterations for s in results.states[1:]]
        self.assertLessEqual(abs(sum(iterations[:5]) - 15), COUNT)
        self.assertLessEqual(abs(sum(iterations[5:]) - 10), COUNT)
        # What the comparison covers: the `relative` x of the model is
        # relative to the start of the run (0.05 and 0.1 at the step ends,
        # not 0.05 and 0.15), and the rotation of step 1 is kept by the
        # fixed condition of step 2.
        table = build_field_table(model)
        motion = table.rigid_motions["lid"]
        np.testing.assert_allclose(
            motion.components(model, table.rigid_motions, 0, 1.0), [0.05, 0, 0, 0, 0, 0.15], atol=1e-15
        )
        np.testing.assert_allclose(
            motion.components(model, table.rigid_motions, 1, 2.0), [0.1, 0, -0.05, 0, 0, 0.15], atol=1e-15
        )

    def test_moved_through_a_dynamic_step(self):
        ref, model = load("bk_rigid_lid_dynamic")
        results = run(build_system(model, device=DEVICE))
        du, ds = against_febio(self, ref, model, results)
        self.assertLess(du, MOVED)
        self.assertLess(ds, MOVED)
        self.assertLessEqual(abs(sum(s.iterations for s in results.states[1:]) - 30), COUNT)

    def test_nodes_tied_to_a_moved_body(self):
        """`bk_rigid_tied_nodes`: the upper face of an elastic block tied
        (boundary condition "rigid", FERigidNodeSet) to a rigid body that
        shares no node with it and is moved in x and turned about z. The
        tied nodes turn about the body's center, which is beside the block.
        Displacement of all 35 nodes and stress of the 8 elastic elements
        against FEBio 4.13.0 at the 5 time steps; observed 1.8e-12 and
        6.4e-13, with FEBio's 3 iterations in every time step."""
        ref, model = load("bk_rigid_tied_nodes")
        report = inspect_model(model)
        self.assertTrue(report.runnable, report.table())
        results = run(build_system(model, device=DEVICE))
        du, ds = against_febio(self, ref, model, results)
        self.assertLess(du, MOVED)
        self.assertLess(ds, MOVED)
        self.assertLessEqual(abs(sum(s.iterations for s in results.states[1:]) - 15), COUNT)
        # The comparison covers the tie: the tied nodes move, and by the
        # body's rotation about its own center (0.15 about z, 0.1 in x).
        top = model.mesh.node_set_indices("top")
        r = model.mesh.nodes[top] - build_field_table(model).rigid_motions["lid"].center
        c, s = np.cos(0.15), np.sin(0.15)
        turned = r @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]).T
        np.testing.assert_allclose(results.states[-1].displacement[top], turned - r + [0.1, 0.0, 0.0], atol=1e-12)
        self.assertGreater(abs(results.states[-1].displacement[top]).min(axis=0)[1], 0.05)

    def test_revolute_joint_with_a_prescribed_rotation(self):
        ref, model = load("bk_rigid_lid_joint")
        system = build_system(model, device=DEVICE)
        results = run(system)
        self.assertEqual([s.iterations for s in results.states[1:]], JOINT_ITERATIONS)
        du, ds = against_febio(self, ref, model, results)
        self.assertLess(du, JOINT)
        self.assertLess(ds, JOINT)
        (joint,) = [t for t in system.all_terms if isinstance(t, RigidRevoluteJointTerm)]
        self.assertEqual(len(joint.augment_log), JOINT_AUGMENTATIONS)
        # body_a turns by minus the joint's rotation, to the joint's angtol.
        rotation = system.rigid.Q[[b.material for b in system.rigid.bodies].index("lid")]
        np.testing.assert_allclose(rigid_system.rotation_vector(rotation), [-0.2, 0, 0], atol=1e-7)


class ReadingTests(unittest.TestCase):
    def test_rotation_and_centroid(self):
        """A quarter turn about z, and the centroid of two tetrahedra and of
        a hexahedron written out."""
        R = rigid_parts.rotation_matrix(np.array([0.0, 0.0, 0.5 * np.pi]))
        np.testing.assert_allclose(R @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-15)
        np.testing.assert_allclose(rigid_parts.rotation_matrix(np.zeros(3)), np.eye(3), atol=0)
        _, model = load("bk_rigid_lid_joint")
        # The base is a cube of side 0.5 at (3, 0, 0).
        np.testing.assert_allclose(rigid_parts.volume_centroid(model, "base"), [3.25, 0.25, 0.25], rtol=1e-14)

    def test_nodes_of_a_moved_body_are_prescribed(self):
        _, model = load("bk_rigid_lid_moved")
        table = build_field_table(model)
        lid = np.unique(model.mesh.block("Part2").connectivity)
        self.assertEqual(len(table.steps), 4)
        for step in table.steps:
            self.assertTrue((step.bc[table.entries_of("displacement", lid)] == PRESCRIBED).all())
        # At the end of step 1 every node of the lid is where the rigid motion puts it.
        table.set_step(0)
        target = table.prescribed_values(model, 1.0)[table.entries_of("displacement", lid)]
        motion = table.rigid_motions["lid"]
        r = model.mesh.nodes[lid] - motion.center
        c, s = np.cos(0.15), np.sin(0.15)
        turned = r @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]).T
        np.testing.assert_allclose(target, turned - r + [0.1, 0.0, 0.0], atol=1e-14)

    def test_nodes_tied_to_a_moved_body_follow_it(self):
        """The boundary condition "rigid" (FERigidNodeSet) makes the nodes of
        a node set nodes of a rigid body. Here a row of nodes of the elastic
        block is tied to the lid: they are prescribed in every step and
        move with the lid's rotation and translation about its center.
        Compared with FEBio in `test_nodes_tied_to_a_moved_body` above, and
        in tests/test_sticky.py (co42 of the suite)."""
        _, model = load("bk_rigid_lid_moved")
        lid = np.unique(model.mesh.block("Part2").connectivity)
        row = np.setdiff1d(model.mesh.node_set_indices("block"), lid)[9:12]
        model.mesh.node_sets["row"] = row.astype(np.int32)
        tie = Record("bc", {"name": "tie", "node_set": "row", "type": "rigid"}, children=[Record("rb", value="lid")])
        model.boundary.append(tie)
        report = inspect_model(model)
        self.assertTrue(report.runnable, report.table())
        entry = next(e for e in report.entries if e.where == "tie")
        self.assertIn("3 nodes follow rigid body 'lid', which is moved by the input", entry.note)
        np.testing.assert_array_equal(rigid_parts.tied_nodes(model)["lid"], row)
        self.assertTrue(np.isin(row, rigid_parts.moving_rigid_nodes(model)["lid"]).all())
        table = build_field_table(model)
        entries = table.entries_of("displacement", row)
        for step in table.steps:
            self.assertTrue((step.bc[entries] == PRESCRIBED).all())
        table.set_step(0)
        target = table.prescribed_values(model, 1.0)[entries]
        r = model.mesh.nodes[row] - table.rigid_motions["lid"].center
        c, s = np.cos(0.15), np.sin(0.15)
        turned = r @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]).T
        np.testing.assert_allclose(target, turned - r + [0.1, 0.0, 0.0], atol=1e-14)
        # The run takes it: the tied nodes end where the lid's motion puts them.
        results = run(build_system(model, device=DEVICE))
        table.set_step(len(table.steps) - 1)
        end = table.prescribed_values(model, results.times[-1])[entries]
        np.testing.assert_allclose(results.states[-1].displacement[row], end, atol=1e-12)

    def test_tied_nodes_that_are_refused(self):
        _, model = load("bk_rigid_lid_moved")
        model.mesh.node_sets["row"] = np.array([9, 10, 11], dtype=np.int32)
        record = lambda **more: Record(
            "bc",
            {"name": "tie", "node_set": "row", "type": "rigid"},
            children=[Record("rb", value=more.pop("rb", "lid"))] + [Record(k, value=v) for k, v in more.items()],
        )
        elsewhere = record()
        elsewhere.attrs["node_set"] = "nowhere"
        for tie, in_step, reason in (
            (record(rb="m"), False, "rigid body 'm' not found"),
            (record(penalty=1), False, "setting 'penalty'"),
            (elsewhere, False, "node set 'nowhere' not resolved"),
        ):
            with self.subTest(reason):
                changed = copy.deepcopy(model)
                (changed.steps[1].boundary if in_step else changed.boundary).append(tie)
                report = inspect_model(changed)
                self.assertFalse(report.runnable)
                entry = next(e for e in report.entries if e.where.endswith("tie"))
                self.assertIn(reason, entry.note)
        # Read since December 2026: `clamp_shells` away from shells, and the
        # condition declared in a step (tests/test_rigid_nodes_in_step.py).
        for tie, in_step, note in (
            (record(clamp_shells=0), False, "3 nodes follow rigid body 'lid'"),
            (record(), True, "while step 2 runs, from where they are when it starts"),
        ):
            with self.subTest(note):
                changed = copy.deepcopy(model)
                (changed.steps[1].boundary if in_step else changed.boundary).append(tie)
                report = inspect_model(changed)
                self.assertTrue(report.runnable, report.table())
                self.assertIn(note, next(e for e in report.entries if e.where.endswith("tie")).note)
        # Nodes of a shell part: FEBio also clamps their shell displacements
        # to the body (`clamp_shells`), which is not built. The pinned edge
        # of the shell patch of `st_grasp_tri3`, tied to its rigid arm.
        _, grasp = load("st_grasp_tri3")
        grasp.boundary.append(
            Record("bc", {"name": "tie", "node_set": "edge", "type": "rigid"}, children=[Record("rb", value="arm")])
        )
        report = inspect_model(grasp)
        self.assertFalse(report.runnable)
        entry = next(e for e in report.entries if e.where == "tie")
        self.assertIn("nodes of shell part 'Leaflet'", entry.note)
        # A body with a component the input leaves open: an unknown in FEBio.
        _, tied = load("bk_rigid_tied_nodes")
        self.assertTrue(inspect_model(tied).runnable)
        section = next(r for r in tied.other_sections if r.tag == "Rigid")
        section.children = [c for c in section.children if c.name != "twist"]
        # Refused until December 2, 2026; since then the body has unknowns
        # and the tie is read (`bk_rigid_tied_free`, tests/test_rigid_unknowns.py).
        report = inspect_model(tied)
        self.assertTrue(report.runnable, report.table())
        entry = next(e for e in report.entries if e.where == "tie")
        self.assertIn("rigid body 'lid', which has unknowns", entry.note)

    def test_what_is_refused(self):
        _, model = load("bk_rigid_lid_moved")
        # A component named by no condition in a step: an unknown in FEBio.
        loose = copy.deepcopy(model)
        section = next(r for r in loose.steps[1].other if r.tag == "Rigid")
        section.children = [c for c in section.children if c.type != rigid_parts.DISPLACEMENT]
        motions, problems = rigid_parts.rigid_motions(loose)
        self.assertNotIn("lid", motions)
        self.assertIn("neither fixed nor prescribed in step 2", problems["lid"])
        # Not geometry: since December 2, 2026 a body with unknowns, compared
        # with FEBio on this very change (`bk_rigid_lid_released`,
        # tests/test_rigid_unknowns.py).
        self.assertIn("lid", rigid_parts.rigid_unknowns(loose))
        report = inspect_model(loose)
        self.assertTrue(report.runnable, report.table())
        self.assertIn("rigid body with unknowns", report.table())
        # `relative` on one prescribed rotation and not on all three
        # components: FEBio stops with "All or none rigid rotations must
        # have relative flag set" (seen in FEBio 4.13.0 on this change).
        mixed = copy.deepcopy(model)
        section = next(r for r in mixed.steps[3].other if r.tag == "Rigid")
        next(c for c in section.children if c.name == "keep v").set("relative", 0)
        motions, problems = rigid_parts.rigid_motions(mixed)
        self.assertNotIn("lid", motions)
        self.assertIn("FEBio stops with an error", problems["lid"])

    def test_a_component_opened_when_a_step_condition_ends(self):
        """FEBio opens a component when a condition declared in a step ends,
        whatever a condition of the model says of it
        (FERigidPrescribedBC::Deactivate, FERigidFixedBCNew::Deactivate).
        Seen in FEBio 4.13.0: with a rigid_fixed of the model on all six
        components and a displacement prescribed in step 1 only, the lid is
        back at zero at the end of step 2. Such a body is not geometry;
        since December 2, 2026 it has unknowns in the step where a
        component is open (`bk_rigid_lid_reopened`,
        tests/test_rigid_unknowns.py, against FEBio)."""
        _, model = load("bk_rigid_lid_top_level")
        # Without the fixed condition of step 2, Rw is open there.
        freed = copy.deepcopy(model)
        section = next(r for r in freed.steps[1].other if r.tag == "Rigid")
        section.children = [c for c in section.children if c.name != "again"]
        motions, problems = rigid_parts.rigid_motions(freed)
        self.assertNotIn("lid", motions)
        self.assertIn("Rw is neither fixed nor prescribed in step 2", problems["lid"])
        self.assertIn("open since 'twist' of step 1 ended", problems["lid"])
        self.assertIn("lid", rigid_parts.rigid_unknowns(freed))
        report = inspect_model(freed)
        self.assertTrue(report.runnable, report.table())
        self.assertIn("open components, step 1: none; step 2: Rw", report.table())
        # A condition of step 1 on a component that a prescribed condition
        # of the model holds: when step 1 ends, FEBio opens it as well.
        twice = copy.deepcopy(model)
        section = next(r for r in twice.steps[0].other if r.tag == "Rigid")
        section.children.append(
            Record(
                "rigid_bc",
                {"name": "x of step 1", "type": "rigid_displacement"},
                None,
                [
                    Record("rb", {}, "lid"),
                    Record("dof", {}, "x"),
                    Record("value", {"lc": "1"}, 0.2),
                    Record("relative", {}, 0),
                ],
            )
        )
        motions, problems = rigid_parts.rigid_motions(twice)
        self.assertNotIn("lid", motions)
        self.assertIn("open since 'x of step 1' of step 1 ended", problems["lid"])

    def test_nodal_conditions_on_rigid_nodes(self):
        """Seen in FEBio 4.13.0 on this input: a fixed nodal condition on
        nodes of the lid changes nothing, and a prescribed one stops the
        run at initialization ("Rigid nodes cannot be prescribed")."""
        _, model = load("bk_rigid_lid_dynamic")
        lid = np.unique(model.mesh.block("Part2").connectivity)
        fixed = copy.deepcopy(model)
        fixed.boundary.append(
            Record(
                "bc",
                {"name": "on the block", "node_set": "block", "type": "zero displacement"},
                None,
                [Record("x_dof", {}, 0), Record("y_dof", {}, 1), Record("z_dof", {}, 0)],
            )
        )
        report = inspect_model(fixed)
        self.assertTrue(report.runnable, report.table())
        self.assertIn(f"no effect on {len(lid)} node(s) of rigid body 'lid'", report.table())
        table = build_field_table(fixed)
        self.assertTrue((table.bc[table.entries_of("displacement", lid)] == PRESCRIBED).all())
        prescribed = copy.deepcopy(model)
        prescribed.boundary.append(
            Record(
                "bc",
                {"name": "push", "node_set": "block", "type": "prescribed displacement"},
                None,
                [Record("dof", {}, "z"), Record("value", {"lc": "1"}, 0.3), Record("relative", {}, 0)],
            )
        )
        report = inspect_model(prescribed)
        self.assertFalse(report.runnable)
        self.assertIn("Rigid nodes cannot be prescribed", report.table())

    def test_a_joint_does_not_turn_a_fixed_component(self):
        """The joint input with Ru of the lid fixed as well. In FEBio the
        component has no equation and the joint stays 0.2 rad from its
        angle to the end (seen in FEBio 4.13.0). Here too: both bodies have
        unknowns, which the joint joins, and Ru of the lid is fixed."""
        _, hinged = load("bk_rigid_lid_joint")
        hinged = copy.deepcopy(hinged)
        fixed = next(c for r in hinged.other_sections if r.tag == "Rigid" for c in r.children if c.name == "lid fixed")
        fixed.set("Ru_dof", 1)
        unknowns = rigid_parts.rigid_unknowns(hinged)
        self.assertEqual(set(unknowns), {"lid", "base"})
        self.assertEqual([how.kind for how in unknowns["lid"].steps[0]], ["fixed"] * 6)


class CoverageTests(unittest.TestCase):
    def test_reports(self):
        for case, rows in (
            ("bk_rigid_lid_moved", 3),
            ("bk_rigid_lid_top_level", 3),
            ("bk_rigid_lid_dynamic", 3),
        ):
            _, model = load(case)
            report = inspect_model(model)
            self.assertTrue(report.runnable, report.table())
            table = report.table()
            self.assertIn("rigid body moved by the input", table)
            self.assertGreaterEqual(table.count("the body is moved by the input: no unknowns"), rows)
            # The report says where FEBio's rule moves the body: step 3 of
            # the first input, and nowhere in the second.
            self.assertEqual(table.count("return to zero"), 1 if case == "bk_rigid_lid_moved" else 0)
        report = inspect_model(load("bk_rigid_lid_joint")[1])
        self.assertTrue(report.runnable, report.table())
        self.assertIn("holds the axis and the prescribed angle", report.table())


if __name__ == "__main__":
    unittest.main()
