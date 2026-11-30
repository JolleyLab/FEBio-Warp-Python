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
    joint       `bk_rigid_lid_joint`: the lid turned by a rigid revolute
                joint with a prescribed rotation. FEBio enforces the angle
                by a penalty with augmentations; here the body is placed at
                the angle
    reading     the motion read from an input, the rotation and the centroid
                written out, a fixed component that a joint does not turn,
                and what is refused: a body with a component the input
                leaves open, a joint away from the center of mass, `relative`
                on some rotations only (an error in FEBio)
    coverage    the report gives both inputs as runnable and names a body
                that can move as not supported

Tolerances. FEBio's log has 12 digits. `moved`: prescribed values are a
closed form of the load curve, and the elastic block converges in 4
iterations per time step with full Newton in both codes (FEBio's input
asks for `max_ups` 0), so the difference is round-off and the digits of the
log: observed 1.6e-11 of the largest displacement and 1.9e-11 of the
largest stress on CPU and on a Quadro RTX 8000, compared at 1e-9. `joint`:
FEBio's angle is within the joint's `angtol`, 1e-8 rad, of the prescribed
one, on a lever of about 1 and a largest displacement of 0.2: observed
4.7e-8 relative, compared at 1e-6.
"""

import copy
import hashlib
import json
import pathlib
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from warp_febio.analysis.steps import build_system, inspect_model, run
from warp_febio.constraints import rigid_parts
from warp_febio.discretization.fields import PRESCRIBED, build_field_table
from warp_febio.io import read_feb

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"

MOVED = 1e-9
JOINT = 1e-6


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

    def test_revolute_joint_with_a_prescribed_rotation(self):
        ref, model = load("bk_rigid_lid_joint")
        results = run(build_system(model, device=DEVICE))
        du, ds = against_febio(self, ref, model, results)
        self.assertLess(du, JOINT)
        self.assertLess(ds, JOINT)
        # body_a turns by minus the joint's rotation.
        table = build_field_table(model)
        q = table.rigid_motions["lid"].components(model, table.rigid_motions, 0, 1.0)
        np.testing.assert_allclose(q, [0, 0, 0, -0.2, 0, 0], atol=1e-15)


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

    def test_what_is_refused(self):
        _, model = load("bk_rigid_lid_moved")
        # A component named by no condition in a step: an unknown in FEBio.
        loose = copy.deepcopy(model)
        section = next(r for r in loose.steps[1].other if r.tag == "Rigid")
        section.children = [c for c in section.children if c.type != rigid_parts.DISPLACEMENT]
        motions, problems = rigid_parts.rigid_motions(loose)
        self.assertNotIn("lid", motions)
        self.assertIn("neither fixed nor prescribed in step 2", problems["lid"])
        report = inspect_model(loose)
        self.assertFalse(report.runnable)
        self.assertIn("a rigid body that can move", report.table())
        # A joint whose origin is not the center of mass of the body it turns.
        _, hinged = load("bk_rigid_lid_joint")
        hinged = copy.deepcopy(hinged)
        hinged.material("lid").params.set("center_of_mass", np.array([0.6, 0.5, 1.0]))
        motions, problems = rigid_parts.rigid_motions(hinged)
        self.assertNotIn("lid", motions)
        self.assertIn("not the center of mass", problems["lid"])
        self.assertIn("base", motions)
        # `relative` on one prescribed rotation and not on all three
        # components: FEBio stops with "All or none rigid rotations must
        # have relative flag set" (seen in FEBio 4.13.0 on this change).
        mixed = copy.deepcopy(model)
        section = next(r for r in mixed.steps[3].other if r.tag == "Rigid")
        next(c for c in section.children if c.name == "keep v").set("relative", 0)
        motions, problems = rigid_parts.rigid_motions(mixed)
        self.assertNotIn("lid", motions)
        self.assertIn("FEBio stops with an error", problems["lid"])

    def test_a_joint_does_not_turn_a_fixed_component(self):
        """The joint input with Ru of the lid fixed as well. In FEBio the
        component has no equation and the joint stays 0.2 rad from its
        angle to the end (seen in FEBio 4.13.0); here the lid is fixed."""
        _, hinged = load("bk_rigid_lid_joint")
        hinged = copy.deepcopy(hinged)
        fixed = next(c for r in hinged.other_sections if r.tag == "Rigid" for c in r.children if c.name == "lid fixed")
        fixed.set("Ru_dof", 1)
        motions, problems = rigid_parts.rigid_motions(hinged)
        self.assertEqual(problems, {})
        self.assertFalse(motions["lid"].moves)


class CoverageTests(unittest.TestCase):
    def test_reports(self):
        for case, rows in (("bk_rigid_lid_moved", 3), ("bk_rigid_lid_joint", 1)):
            _, model = load(case)
            report = inspect_model(model)
            self.assertTrue(report.runnable, report.table())
            table = report.table()
            self.assertIn("rigid body moved by the input", table)
            self.assertGreaterEqual(table.count("the body is moved by the input: no unknowns"), rows)
            # The report says where FEBio's rule moves the body: step 3 of
            # the first input, and nowhere in the second.
            self.assertEqual(table.count("return to zero"), 1 if case == "bk_rigid_lid_moved" else 0)
        self.assertIn("body_a is placed at the angle", table)
        self.assertIn("the body is fixed in all six components", table)


if __name__ == "__main__":
    unittest.main()
