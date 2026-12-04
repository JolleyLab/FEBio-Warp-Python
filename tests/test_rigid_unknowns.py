# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Rigid bodies with unknowns (constraints/rigid_system.py, rigid_parts.py).

A rigid body with a component the input leaves open is solved for: two
entries per body in the field table, its nodes as dependent entries
(tests/test_reduction.py has the elimination on its own), FEBio's update of
the rotation. What is covered:

    suite       four inputs of FEBio's test suite that need nothing else, with
                FEBio's strategy: its time steps, its iterations and the norm
                of its solution, which counts the unknowns of the bodies.
                `ri01`: a body free in all six components, tied to an
                elastic block (boundary condition `rigid`) and loaded by a
                `rigid_force`. `ri03`: two translations open, a translation
                and a rotation prescribed, two rotations fixed. `ri07`: a
                knee, the patella free to turn about one axis between two
                bodies the input moves, held by springs. `co42`: the peel
                input of the sticky contact as published, with its pulling
                body free in x and in the rotation about y (until now it was
                compared with those two held, tests/test_sticky.py)
    two paths   `bk_rigid_lid_moved` and `bk_rigid_lid_top_level` of
                references/small_problems, whose lid the input moves in all
                six components, run with the lid given entries by force:
                the same displacements as on the path of November 29, where
                the lid is geometry, and so FEBio's. This holds FEBio's
                rules for a prescribed rotation (all three known; a fixed
                one returns to zero), `relative`, and the first right-hand
                side of a time step on the new path
    rotations   the quaternion functions against closed forms, and the
                composition of increments through the Cayley transform
    a free body equilibrium of a body under a load: what the elastic block
                gives the nodes of the body is the load, as force and as
                moment about the center of mass
    reading     the entries of a body in the field table, its nodes as
                dependent entries, the coverage report naming the open
                components per step; and what is refused: a prescribed
                rotation beside an open one (an error in FEBio), a dynamic
                step after a static one, the load type that is not built,
                gradients

Tolerances. Suite: observed on CPU and on a Tesla P100 (December 2, 2026)
steps and iterations equal to FEBio's and the norm within 4e-13 (`ri01`),
2e-12 (`ri03`), 3e-13 (`ri07`), 5e-13 (`co42`); compared at 1e-10, and at
1e-6 where a count is not FEBio's, with the slack on counts of
tests/test_febio_suite.py. Two paths: the lid's nodes are written from the
body on one path and prescribed on the other, and the elastic block is
solved to the same tolerance from the same iterates: observed 3e-15 and
below, compared at 1e-11 of the largest displacement. Rotations: 1e-14.
Equilibrium: the residual Newton leaves, compared at 1e-7 of the load.
"""

import copy
import json
import os
import pathlib
import unittest
from unittest import mock

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import FEBIO_4_13
from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.constraints import rigid_parts
from febio_warp.constraints import rigid_system as rs
from febio_warp.discretization.fields import DEPENDENT, FIXED, FREE, PRESCRIBED, build_field_table
from febio_warp.io import read_feb
from febio_warp.model import Record
from febio_warp.sensitivity.adjoint import adjoint_solve

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
SUITE = os.environ.get("FEBIO_TEST_SUITE")

NORM = 1e-10
OTHER_PATH = 1e-6
ITERATION_SLACK = 2
TWO_PATHS = 1e-11
ROTATION = 1e-14
QUICK = ("ri01", "co42")
FULL = ("ri03", "ri07")


def suite(name):
    return read_feb(pathlib.Path(SUITE) / "Verify" / f"{name}.feb")


def small(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    return read_feb(CASES / ref["input"])


@unittest.skipUnless(SUITE, "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite")
class SuiteTests(unittest.TestCase):
    def compare(self, names):
        from test_febio_suite import stored_values

        stored = stored_values()
        for name in names:
            with self.subTest(problem=name):
                model = suite(name)
                report = inspect_model(model)
                self.assertTrue(report.runnable, report.table())
                self.assertIn("rigid body with unknowns", report.table())
                system = build_system(model, device=DEVICE, **FEBIO_4_13)
                results, states = run(system, keep_states=True)
                steps, iterations, norm = stored[name]
                mine = sum(s.iterations for s in results.states[1:])
                self.assertEqual(len(results.states) - 1, steps)
                self.assertLessEqual(abs(mine - iterations), ITERATION_SLACK)
                # FEBio's norm counts the equations of the bodies; here they
                # are the free components of the entries of the bodies.
                found = float(np.linalg.norm(states[-1].u.numpy()[system.fields.bc == FREE]))
                same_path = mine == iterations and not DEVICE.startswith("cuda")
                self.assertLess(abs(found - norm) / norm, NORM if same_path else OTHER_PATH)

    def test_a_free_body_and_the_peel_as_published(self):
        self.compare(QUICK)

    @comprehensive_tier("a body with prescribed and open components, and a knee; about 20 s on CPU or on a GPU")
    def test_prescribed_beside_open_components_and_a_knee(self):
        self.compare(FULL)

    def test_a_load_is_carried_by_the_block(self):
        """`ri01` at its end: the forces the elastic block puts on the nodes
        of the body add up to minus the load, 0.05 in x at that time, and
        their moment about the center of mass is zero, since the load is a
        force at the center."""
        model = suite("ri01")
        system = build_system(model, device=DEVICE, **FEBIO_4_13)
        _, states = run(system, keep_states=True)
        state = states[-1]
        system.update(state)
        R = wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE)
        for term in system.terms:
            if term is not system.rigid:
                term.residual(state, None, R)
        system.reduction.carry_residual(R)
        body = system.fields.bodies[0]
        load = body.unknown.loads[0]
        applied = load.value * model.load_controller(load.load_controller).value(state.time)
        force, moment = R.numpy()[body.displacement], R.numpy()[body.rotation]
        self.assertGreater(abs(applied), 1e-3)
        np.testing.assert_allclose(force, [-applied, 0.0, 0.0], atol=1e-7 * abs(applied))
        np.testing.assert_allclose(moment, 0.0, atol=1e-7 * abs(applied))


class FebioAgreementTests(unittest.TestCase):
    """Three inputs of references/small_problems against FEBio 4.13.0
    (e4df3f8): each is a stored input of a body moved by the input with one
    rigid condition taken out, so that a component is open.

        bk_rigid_lid_released   the lid moved through four steps, without the
                                displacement of step 2: z is prescribed
                                before that step and after it, and open in
                                it, where the lid goes to where the block
                                pushes it
        bk_rigid_lid_reopened   the rotation about z prescribed in step 1 by
                                a condition of the step, over a fixed
                                condition of the model: FEBio opens it when
                                the step ends, and in step 2 the lid turns
                                back
        bk_rigid_tied_free      nodes of the block tied to a body whose
                                rotation about z is open

    Displacement of every node of the block and stress of its elements at
    every state: observed 2.7e-12, 2.2e-12 and 4.3e-12 of the largest value
    on CPU (the log has 12 digits), compared at 1e-9. The iterations are
    FEBio's 52, 30 and 26, compared within 2.
    """

    def against_febio(self, case, febio_iterations):
        ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
        model = read_feb(CASES / ref["input"])
        self.assertIn("lid", rigid_parts.rigid_unknowns(model))
        results = run(build_system(model, device=DEVICE))
        nodes_rec = next(r for r in ref["records"] if "ux" in r["data"])
        stress_rec = next(r for r in ref["records"] if "sx" in r["data"])
        logged_u, logged_s = np.array(nodes_rec["values"]), np.array(stress_rec["values"])
        u = np.stack([s.displacement[model.mesh.node_index(nodes_rec["items"])] for s in results.states])
        stress = np.stack([s.stress["Part1"] for s in results.states])
        self.assertEqual(u.shape, logged_u.shape)
        self.assertEqual(stress.shape, logged_s.shape)
        self.assertLess(abs(u - logged_u).max() / abs(logged_u).max(), 1e-9)
        self.assertLess(abs(stress - logged_s).max() / abs(logged_s).max(), 1e-9)
        self.assertLessEqual(abs(sum(s.iterations for s in results.states[1:]) - febio_iterations), 2)
        return results

    def test_a_component_open_in_one_step_of_four(self):
        results = self.against_febio("bk_rigid_lid_released", 52)
        self.assertEqual(len(results.states), 21)  # four steps of five time steps

    def test_a_rotation_opened_when_a_step_condition_ends(self):
        self.against_febio("bk_rigid_lid_reopened", 30)

    def test_tied_nodes_and_a_free_rotation(self):
        self.against_febio("bk_rigid_tied_free", 26)

    def test_released_by_target_loads(self):
        """`bk_rigid_lid_target`: the lid is moved in x and turned about z
        in step 1; in step 2 those components are open and a `rigid_force`
        and a `rigid_moment` of load_type TARGET go from the reaction of
        the lid at the start of the step to -0.01 and to 0; in step 3 a
        `rigid_force` with `relative` adds 0.005 to the reaction at the
        start of that step. Observed 2.7e-12 against FEBio, with FEBio's
        iterations in every time step (3 3 3 3 3, 6 6 5 4 5, 3 1 1 1 1), on
        CPU and on a Tesla P100."""
        ref = json.loads((CASES / "febio" / "bk_rigid_lid_target.json").read_text())
        model = read_feb(CASES / ref["input"])
        report = inspect_model(model)
        self.assertTrue(report.runnable, report.table())
        self.assertIn("load_type TARGET", report.table())
        self.assertIn("(relative)", report.table())
        system = build_system(model, device=DEVICE)
        results, states = run(system, keep_states=True)
        record = next(r for r in ref["records"] if "ux" in r["data"])
        logged = np.array(record["values"])
        u = np.stack([s.displacement[model.mesh.node_index(record["items"])] for s in results.states])
        self.assertLess(abs(u - logged).max() / abs(logged).max(), 1e-9)
        self.assertLessEqual(abs(sum(s.iterations for s in results.states[1:]) - 48), 2)
        # What the loads read. The TARGET loads took the force and the
        # torque that held the lid at the end of step 1, which are not
        # zero; the relative load took the reaction at the end of step 2,
        # which on an open component in equilibrium is the load applied
        # there, -0.01.
        loads = {load.name: load for load in system.rigid._loads}
        self.assertGreater(abs(loads["let go x"].reference), 1e-3)
        self.assertGreater(abs(loads["let go w"].reference), 1e-3)
        self.assertAlmostEqual(loads["more x"].reference, -0.01, delta=1e-8)
        # And where the lid ends: with the moment gone the rotation about z
        # is back at zero, and the force in x is -0.005.
        body = system.fields.bodies[0]
        self.assertAlmostEqual(states[10].u.numpy()[body.rotation][2], 0.0, delta=1e-8)
        self.assertAlmostEqual(system.rigid.reaction[0, 0], -0.005, delta=1e-8)


def as_unknowns(reading):
    """The reading of rigid_parts with every body that the input moves given
    unknowns instead: a body whose six components are all prescribed or
    fixed, on the path of a body with open ones."""

    def changed(model):
        motions, problems, unknowns, locks = reading(model)
        for name, motion in list(motions.items()):
            if not motion.moves:
                continue
            center = motion.center if motion.center is not None else rigid_parts.volume_centroid(model, name)
            unknowns[name] = rigid_parts.RigidUnknown(name, center, motion.steps, motion.ends)
            del motions[name]
        return motions, problems, unknowns, locks

    return changed


class TwoPathTests(unittest.TestCase):
    def both(self, case):
        model = small(case)
        geometry = run(build_system(model, device=DEVICE))
        with mock.patch.object(rigid_parts, "_reading", as_unknowns(rigid_parts._reading)):
            system = build_system(small(case), device=DEVICE)
            self.assertEqual(len(system.fields.bodies), 1)
            # Nothing is open: the body's six components are prescribed or
            # fixed in every step, and its nodes are dependent entries.
            body = system.fields.bodies[0]
            for step in system.fields.steps:
                self.assertFalse((step.bc[[body.displacement, body.rotation]] == FREE).any())
                self.assertTrue((step.bc[body.node_entries] == DEPENDENT).all())
            unknowns = run(system)
        self.assertEqual(len(unknowns.states), len(geometry.states))
        largest = max(abs(s.displacement).max() for s in geometry.states)
        for a, b in zip(unknowns.states, geometry.states):
            np.testing.assert_allclose(a.displacement, b.displacement, atol=TWO_PATHS * largest)
            self.assertLessEqual(abs(a.iterations - b.iterations), 1)

    def test_moved_through_four_steps(self):
        self.both("bk_rigid_lid_moved")

    def test_conditions_of_the_model_beside_those_of_steps(self):
        self.both("bk_rigid_lid_top_level")


class RotationTests(unittest.TestCase):
    def test_quaternions_as_febio_has_them(self):
        quarter = rs.quat_of_vector(np.array([0.0, 0.0, 0.5 * np.pi]))
        np.testing.assert_allclose(rs.rotation_matrix(quarter) @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=ROTATION)
        np.testing.assert_allclose(rs.quat_of_vector(np.zeros(3)), rs.IDENTITY, atol=0)
        # a b is b first, then a.
        about_x = rs.quat_of_vector(np.array([0.5 * np.pi, 0.0, 0.0]))
        both = rs.rotation_matrix(rs.quat_multiply(about_x, quarter))
        np.testing.assert_allclose(both, rs.rotation_matrix(about_x) @ rs.rotation_matrix(quarter), atol=ROTATION)
        # The rotation vector comes back, with an angle in [0, 2 pi]: a
        # turn of 1.5 pi about z stays 1.5 pi about z.
        v = np.array([0.3, -0.2, 0.5])
        np.testing.assert_allclose(rs.rotation_vector(rs.quat_of_vector(v)), v, atol=ROTATION)
        far = np.array([0.0, 0.0, 1.5 * np.pi])
        np.testing.assert_allclose(rs.rotation_vector(rs.quat_of_vector(far)), far, atol=ROTATION)

    def test_the_cayley_transform(self):
        """q(v) turns by 2 atan(|v| / 2) about v, and `cayley_vector` is its
        inverse. Two increments about one axis compose to the Cayley vector
        of the sum of their angles, not to the sum of the vectors."""
        v = np.array([0.4, 0.1, -0.3])
        q = rs.quat_of_cayley(v)
        self.assertAlmostEqual(rs.quat_angle(q), 2.0 * np.arctan(0.5 * np.linalg.norm(v)), delta=ROTATION)
        np.testing.assert_allclose(rs.cayley_vector(q), v, atol=ROTATION)
        a, b = np.array([0.0, 0.0, 0.6]), np.array([0.0, 0.0, 0.8])
        total = rs.cayley_vector(rs.quat_multiply(rs.quat_of_cayley(a), rs.quat_of_cayley(b)))
        angle = 2.0 * np.arctan(0.3) + 2.0 * np.arctan(0.4)
        np.testing.assert_allclose(total, [0.0, 0.0, 2.0 * np.tan(0.5 * angle)], atol=ROTATION)
        self.assertGreater(abs(total[2] - 1.4), 0.1)


class ReadingTests(unittest.TestCase):
    def freed(self):
        """`bk_rigid_tied_free`: `bk_rigid_tied_nodes` with the rotation of
        its body about z left open."""
        return small("bk_rigid_tied_free")

    def test_entries_and_dependent_nodes(self):
        model = self.freed()
        self.assertEqual(list(rigid_parts.rigid_unknowns(model)), ["lid"])
        self.assertIn("lid", rigid_parts.rigid_motions(model)[1])  # not geometry
        table = build_field_table(model)
        nodes = len(model.mesh.nodes)
        body = table.bodies[0]
        self.assertEqual((body.displacement, body.rotation, table.count), (nodes, nodes + 1, nodes + 2))
        # The nodes of the part and the nodes tied to the body.
        tied = model.mesh.node_set_indices("top")
        self.assertTrue(np.isin(tied, body.nodes).all())
        self.assertGreater(len(body.nodes), len(tied))
        self.assertTrue((table.bc[body.node_entries] == DEPENDENT).all())
        np.testing.assert_array_equal(table.bc[body.displacement], [PRESCRIBED, FIXED, FIXED])
        np.testing.assert_array_equal(table.bc[body.rotation], [FIXED, FIXED, FREE])

    def test_the_report_names_the_open_components(self):
        model = self.freed()
        report = inspect_model(model)
        self.assertTrue(report.runnable, report.table())
        table = report.table()
        self.assertIn("rigid body with unknowns: its nodes follow it; open components, step 1: Rw", table)
        self.assertIn("nodes follow rigid body 'lid', which has unknowns", table)
        self.assertIn("the body has unknowns; open components, step 1: Rw", table)
        # It runs, and the lid turns: nothing holds its rotation about z
        # but the block it is tied to.
        system = build_system(model, device=DEVICE)
        _, states = run(system, keep_states=True)
        rotation = states[-1].u.numpy()[system.fields.bodies[0].rotation]
        np.testing.assert_allclose(rotation[:2], 0.0, atol=0)
        self.assertGreater(abs(rotation[2]), 1e-4)

    def test_what_is_refused(self):
        # A prescribed rotation beside an open one: an error in FEBio.
        model = small("bk_rigid_lid_moved")
        section = next(r for r in model.steps[0].other if r.tag == "Rigid")
        fixed = next(c for c in section.children if c.type == rigid_parts.FIXED)
        self.assertEqual(int(fixed.get("Ru_dof")), 1)
        fixed.set("Ru_dof", 0)
        self.assertNotIn("lid", rigid_parts.rigid_unknowns(model))
        self.assertIn("cannot mix prescribed and free components", rigid_parts.rigid_motions(model)[1]["lid"])
        self.assertFalse(inspect_model(model).runnable)
        # Static and dynamic steps in one run: FEBio gives a rigid body
        # velocities in a static step, which are not built
        # (tests/test_rigid_dynamics.py has the dynamic steps that run).
        model = small("bk_rigid_lid_released")
        model.steps[2].control.set("analysis", "DYNAMIC")
        self.assertIn("lid", rigid_parts.rigid_unknowns(model))
        report = inspect_model(model)
        self.assertFalse(report.runnable)
        self.assertIn("static and dynamic steps in one run with a rigid body", report.table())
        # A dynamic step with alpha_f below 1 (rhoi 0.5).
        damped = small("rb_spin")
        damped.steps[0].control.child("solver").children.append(Record("rhoi", {}, 0.5))
        report = inspect_model(damped)
        self.assertFalse(report.runnable)
        self.assertIn("with a rigid body that has open components: built for alpha_f = 1", report.table())
        # Load types that are not built, and a load that is not read.
        base = self.freed()
        for extra, reason in (([Record("load_type", {}, "FOLLOW")], "load_type FOLLOW is not built"),):
            model = copy.deepcopy(base)
            load = Record(
                "rigid_load",
                {"name": "push", "type": "rigid_moment"},
                None,
                [Record("rb", {}, "lid"), Record("dof", {}, "Rw"), Record("value", {"lc": "1"}, 0.1), *extra],
            )
            next(r for r in model.other_sections if r.tag == "Rigid").children.append(load)
            self.assertNotIn("lid", rigid_parts.rigid_unknowns(model))
            self.assertIn(reason, rigid_parts.rigid_motions(model)[1]["lid"])
            self.assertFalse(inspect_model(model).runnable)

    def test_a_moment_turns_the_body(self):
        """A `rigid_moment` about z on the freed lid turns it further the
        same way a positive moment should: the rotation about z grows with
        the moment."""
        angles = []
        for value in (0.0, 0.02):
            model = self.freed()
            load = Record(
                "rigid_load",
                {"name": "turn", "type": "rigid_moment"},
                None,
                [Record("rb", {}, "lid"), Record("dof", {}, "Rw"), Record("value", {"lc": "1"}, value)],
            )
            next(r for r in model.other_sections if r.tag == "Rigid").children.append(load)
            report = inspect_model(model)
            self.assertTrue(report.runnable, report.table())
            self.assertIn("load_type LOAD", report.table())
            system = build_system(model, device=DEVICE)
            _, states = run(system, keep_states=True)
            angles.append(states[-1].u.numpy()[system.fields.bodies[0].rotation][2])
        self.assertGreater(angles[1] - angles[0], 1e-4)

    def test_target_loads_in_dynamic_steps(self):
        """`bk_rigid_lid_target_dynamic`: the release input with its three
        steps dynamic. The reaction the loads read then also holds the
        inertial force of the elements at the nodes of the lid. Observed
        1.4e-12 against FEBio 4.13.0, with FEBio's iterations in every time
        step (3 3 3 3 3, 5 5 5 5 4, 5 5 5 5 6: 64 in all)."""
        ref = json.loads((CASES / "febio" / "bk_rigid_lid_target_dynamic.json").read_text())
        model = read_feb(CASES / ref["input"])
        self.assertTrue(inspect_model(model).runnable)
        system = build_system(model, device=DEVICE)
        results = run(system)
        record = next(r for r in ref["records"] if "ux" in r["data"])
        logged = np.array(record["values"])
        u = np.stack([s.displacement[model.mesh.node_index(record["items"])] for s in results.states])
        self.assertLess(abs(u - logged).max() / abs(logged).max(), 1e-9)
        self.assertLessEqual(abs(sum(s.iterations for s in results.states[1:]) - 64), 2)
        # In motion the reaction is not the load applied: the relative load
        # of step 3 took something other than the -0.01 of the static case.
        loads = {load.name: load for load in system.rigid._loads}
        self.assertGreater(abs(loads["more x"].reference + 0.01), 0.1)

    def test_target_loads_beside_alpha_f_and_mixed_steps(self):
        """A body with `TARGET` loads meets the same two refusals as every
        body with unknowns: static and dynamic steps in one run (FEBio gives
        a body velocities in a static step), and a dynamic step with alpha_f
        below 1. The reaction a `TARGET` load reads would be taken across
        such a step boundary, or at the interpolated configuration, and
        neither is built."""
        mixed = small("bk_rigid_lid_target")
        mixed.steps[1].control.set("analysis", "DYNAMIC")
        report = inspect_model(mixed)
        self.assertFalse(report.runnable)
        self.assertIn("static and dynamic steps in one run with a rigid body", report.table())
        damped = small("bk_rigid_lid_target")
        for step in damped.steps:
            step.control.set("analysis", "DYNAMIC")
            step.control.child("solver").children.append(Record("rhoi", {}, 0.5))
        report = inspect_model(damped)
        self.assertFalse(report.runnable)
        self.assertIn("with a rigid body that has open components: built for alpha_f = 1", report.table())

    def test_gradients_are_refused(self):
        system = build_system(self.freed(), device=DEVICE)
        _, states = run(system, keep_states=True)
        self.assertFalse(system.rigid.adjoint_ready)
        with self.assertRaisesRegex(NotImplementedError, "dependent entries"):
            adjoint_solve(system, states[-1], np.zeros((system.n, 3)))


if __name__ == "__main__":
    unittest.main()
