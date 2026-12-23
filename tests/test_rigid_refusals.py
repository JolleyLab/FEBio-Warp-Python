# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Rigid bodies that the input moves: what the reading refuses, the centroid
of a tet4 body, and gradients with a moved body (constraints/rigid_parts.py).

tests/test_rigid_moved.py compares the motion with FEBio. This file covers
what that comparison does not reach:

    refusals    every reason `rigid_motions` gives for not keeping a body as
                geometry, one input per reason, made from a stored input by
                one change. A refused body is named in `problems` with the
                reason and is absent from `motions`; the coverage report
                then says the input does not run. None of these is compared
                with FEBio: the point is that the input is not run with a
                reading that was never checked
    centroid    `volume_centroid` of tet4 parts against closed forms (the
                stored rigid inputs are hex8): a cube cut into five
                tetrahedra of two sizes, and the cube with a skewed pyramid
                on top. Also what it refuses: an element type it does not
                integrate, and a body without positive volume
    gradients   the adjoint gradient of a displacement of the elastic block
                with respect to its material parameters, against central
                differences of the whole run, with a moved rigid body in
                the model (static steps, a dynamic step), and the refusal
                with a revolute joint, whose bodies have unknowns. The
                values of the rigid motion are not parameters

Tolerances. Centroid: sums of a few products of numbers of order 1, compared
at 1e-14 relative. Gradients: central differences with a relative step of
1e-4 on a run converged to dtol 1e-11; observed relative differences on CPU
and on a Quadro RTX 8000 are 2e-10 to 7e-9, compared at 1e-6, as
tests/test_sensitivity_over_steps.py does. In the static cases nothing but
prescribed displacement loads the block, so its displacement does not
depend on E: there the two derivatives are compared with zero at 1e-8 of
the derivative with respect to v (observed 7e-10 of it or less by the
adjoint, 2e-11 or less by differences).
"""

import copy
import json
import os
import pathlib
import tempfile
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.constraints import rigid_parts
from febio_warp.io import read_feb
from febio_warp.model import Record
from febio_warp.sensitivity.check import check_parameter_gradients

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"

CENTROID = 1e-14
GRADIENT = 1e-6
NO_DEPENDENCE = 1e-8


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    return read_feb(CASES / ref["input"])


def rigid_section(model, step=None):
    """The Rigid section of the model, or of analysis step `step` (from 0)."""
    sections = model.other_sections if step is None else model.steps[step].other
    return next(r for r in sections if r.tag == "Rigid")


def entry(model, name, step=None):
    return next(c for c in rigid_section(model, step).children if c.name == name)


def prescribed(name, kind, body, dof, value=0.1, relative=0):
    return Record(
        "rigid_bc",
        {"name": name, "type": kind},
        None,
        [
            Record("rb", {}, body),
            Record("dof", {}, dof),
            Record("value", {"lc": "1"}, value),
            Record("relative", {}, relative),
        ],
    )


class RefusalTests(unittest.TestCase):
    def refused(self, model, body, text):
        motions, problems = rigid_parts.rigid_motions(model)
        self.assertNotIn(body, motions)
        self.assertIn(body, problems)
        self.assertIn(text, problems[body])
        return motions, problems

    def test_the_stored_inputs_are_not_refused(self):
        """The inputs the refusals below are made from: read without a problem.
        The two bodies of the joint input are bodies with unknowns, which the
        joint joins (constraints/rigid_revolute.py), and not geometry."""
        for case in ("bk_rigid_lid_moved", "se_patch_to_target"):
            motions, problems = rigid_parts.rigid_motions(load(case))
            self.assertEqual(problems, {}, case)
            self.assertTrue(motions, case)
        model = load("bk_rigid_lid_joint")
        self.assertEqual(set(rigid_parts.rigid_unknowns(model)), {"lid", "base"})
        self.assertEqual([j.name for j in rigid_parts.rigid_locks(model)], ["hinge"])

    def test_a_prescribed_condition_whose_dof_or_value_is_not_read(self):
        base = load("bk_rigid_lid_moved")
        # A dof that is not one of the three of its type.
        for kind, dof in (
            (rigid_parts.DISPLACEMENT, "q"),
            (rigid_parts.DISPLACEMENT, "Ru"),
            (rigid_parts.ROTATION, "x"),
        ):
            model = copy.deepcopy(base)
            rigid_section(model, 0).children.append(prescribed("odd", kind, "lid", dof))
            self.refused(model, "lid", f"{kind} odd: dof or value not read")
        # A value that is not a number (FEBio takes a math expression here).
        model = copy.deepcopy(base)
        condition = prescribed("odd", rigid_parts.DISPLACEMENT, "lid", "y", value="0.1*t")
        rigid_section(model, 0).children.append(condition)
        self.refused(model, "lid", "rigid_displacement odd: dof or value not read")
        # No value at all.
        model = copy.deepcopy(base)
        condition = prescribed("odd", rigid_parts.DISPLACEMENT, "lid", "y")
        condition.children = [c for c in condition.children if c.tag != "value"]
        rigid_section(model, 0).children.append(condition)
        self.refused(model, "lid", "dof or value not read")
        report = inspect_model(model)
        self.assertFalse(report.runnable)
        self.assertIn("dof or value not read", report.table())

    def test_a_rigid_condition_of_another_type(self):
        """FEBio 4.13.0 also has `rigid_rotation_vector` and
        `rigid_euler_angles` as rigid_bc types; neither is read."""
        base = load("bk_rigid_lid_moved")
        for kind in ("rigid_rotation_vector", "rigid_euler_angles"):
            model = copy.deepcopy(base)
            rigid_section(model, 0).children.append(
                Record("rigid_bc", {"name": "turn", "type": kind}, None, [Record("rb", {}, "lid")])
            )
            self.refused(model, "lid", f"rigid condition {kind!r} is not read")
            self.assertFalse(inspect_model(model).runnable)

    def test_a_connector_of_another_type(self):
        """A connector other than the lock and the revolute joint is not
        built: both of its bodies are refused, whatever the fixed conditions
        say, since it would act on them."""
        base = load("bk_rigid_lid_joint")
        for kind in ("rigid spherical joint", "rigid spring", "rigid prismatic joint"):
            model = copy.deepcopy(base)
            entry(model, "hinge").attrs["type"] = kind
            _, problems = rigid_parts.rigid_motions(model)
            self.assertIn(f"connector {kind!r} is not built", problems["lid"])
            self.assertIn(f"connector {kind!r} is not built", problems["base"])
            self.assertEqual(rigid_parts.rigid_unknowns(model), {})
            self.assertFalse(inspect_model(model).runnable)

    def test_what_the_revolute_joint_reading_refuses(self):
        """The parameters of FERigidRevoluteJoint that are not built, each
        where it would act; and a joint without a prescribed rotation, which
        is read."""
        base = load("bk_rigid_lid_joint")
        for tag, value, text in (
            ("moment", 0.5, "a prescribed moment (moment) is not built"),
            ("force_damping", 1.0, "force damping (force_damping) is not built"),
            ("moment_damping", 1.0, "moment damping (moment_damping) is not built"),
            ("torsion_stiffness", 2.0, "a torsion stiffness (torsion_stiffness) is not built"),
            ("laugon", "LAGMULT", "laugon LAGMULT (Lagrange multipliers) is not built"),
            ("laugon", 2, "laugon LAGMULT (Lagrange multipliers) is not built"),
            ("rotation", "0.2*t", "the rotation is not a number"),
            ("body_b", "nothing", "body_a and body_b must be two rigid bodies"),
        ):
            model = copy.deepcopy(base)
            entry(model, "hinge").set(tag, value)
            _, problems = rigid_parts.rigid_motions(model)
            self.assertIn(f"rigid revolute joint hinge: {text}", problems["lid"], tag)
            self.assertEqual(rigid_parts.rigid_locks(model), [], tag)
            self.assertFalse(inspect_model(model).runnable, tag)
        # A load curve is followed on the rotation only (the input has one),
        # and on no setting of a lock.
        for kind, tag in ((rigid_parts.REVOLUTE, "moment_penalty"), (rigid_parts.LOCK, "force_penalty")):
            model = copy.deepcopy(base)
            joint = entry(model, "hinge")
            joint.attrs["type"] = kind
            joint.children = [c for c in joint.children if c.tag != "rotation" or kind == rigid_parts.REVOLUTE]
            joint.set(tag, 1.0, lc="1")
            _, problems = rigid_parts.rigid_motions(model)
            self.assertIn(f"{kind} hinge: a load curve on {tag} is not followed", problems["lid"])
            self.assertFalse(inspect_model(model).runnable)
        # Zero damping, moment and torsion stiffness, as FEBio's defaults: read.
        model = copy.deepcopy(base)
        for tag in ("moment", "force_damping", "moment_damping", "torsion_stiffness"):
            entry(model, "hinge").set(tag, 0.0)
        self.assertEqual(len(rigid_parts.rigid_locks(model)), 1)
        # Without a prescribed rotation the joint holds the axis only: read.
        model = copy.deepcopy(base)
        entry(model, "hinge").set("prescribed_rotation", 0)
        (joint,) = rigid_parts.rigid_locks(model)
        self.assertFalse(joint.prescribed_rotation)
        self.assertTrue(inspect_model(model).runnable)

    def test_other_entries_of_the_rigid_section(self):
        """A rigid load whose entries are not read acts on a body in ways
        that are not known: every rigid body of the model is refused. An
        initial condition is read for a body with unknowns (Handoff AG,
        piece 4h); one without a value, one declared in a step, and a
        velocity on a body kept as geometry are refused for that body."""
        base = load("bk_rigid_lid_joint")
        model = copy.deepcopy(base)
        rigid_section(model).children.append(
            Record("rigid_load", {"name": "more", "type": "rigid_force"}, None, [Record("rb", {}, "lid")])
        )
        _, problems = self.refused(model, "lid", "Rigid entry <rigid_load> is not read")
        self.assertIn("<rigid_load>", problems["base"])
        self.assertFalse(inspect_model(model).runnable)
        model = copy.deepcopy(base)
        rigid_section(model).children.append(
            Record(
                "rigid_ic", {"name": "more", "type": "initial_rigid_angular_velocity"}, None, [Record("rb", {}, "lid")]
            )
        )
        self.refused(model, "lid", "initial_rigid_angular_velocity more: value not read")
        self.assertFalse(inspect_model(model).runnable)
        # The same initial condition with a value, on a body kept as geometry.
        model = load("bk_rigid_lid_moved")
        model.other_sections.append(
            Record(
                "Rigid",
                {},
                None,
                [
                    Record(
                        "rigid_ic",
                        {"name": "spin", "type": "initial_rigid_angular_velocity"},
                        None,
                        [Record("rb", {}, "lid"), Record("value", {}, np.array([0.0, 0.0, 1.0]))],
                    )
                ],
            )
        )
        self.refused(model, "lid", "an initial velocity on a body the input fixes or moves is not read")
        # Declared in a step.
        model = load("bk_rigid_lid_moved")
        rigid_section(model, 2).children.append(
            Record(
                "rigid_ic",
                {"name": "spin", "type": "initial_rigid_velocity"},
                None,
                [Record("rb", {}, "lid"), Record("value", {}, np.array([1.0, 0.0, 0.0]))],
            )
        )
        self.refused(model, "lid", "an initial condition declared in step")
        # The same in the Rigid section of a step.
        model = load("bk_rigid_lid_moved")
        rigid_section(model, 2).children.append(
            Record("rigid_load", {"name": "more", "type": "rigid_moment"}, None, [])
        )
        self.refused(model, "lid", "Rigid entry <rigid_load> is not read")

    def test_a_rigid_shell_part_that_moves(self):
        """`se_patch_to_target` has a fixed rigid shell surface. Moved, it is
        read since December 6, 2026 (Handoff AG3: a rigid shell node has no
        shell unknowns, as in FEBio; tests/test_rigid_shells.py). A rigid
        shell part that shares a node with a deformable shell is refused: FEBio
        clamps the director there, which is not built."""
        base = load("se_patch_to_target")
        model = copy.deepcopy(base)
        rigid_section(model).children.append(prescribed("push", rigid_parts.DISPLACEMENT, "target", "z"))
        motions, problems = rigid_parts.rigid_motions(model)
        self.assertIn("target", motions)
        self.assertNotIn("target", problems)
        # Turned, it needs a center: this surface has no thickness in the
        # input, so no volume (FEBio gives it zero mass and puts its center
        # at the origin), and no center_of_mass.
        model = copy.deepcopy(base)
        rigid_section(model).children.append(prescribed("push", rigid_parts.ROTATION, "target", "Rw"))
        self.refused(model, "target", "has no volume")
        model = copy.deepcopy(base)
        rigid_section(model).children.append(prescribed("push", rigid_parts.DISPLACEMENT, "target", "z"))
        deformable = next(b for b in model.mesh.blocks if model.domain_of(b.name).material != "target")
        target = next(b for b in model.mesh.blocks if model.domain_of(b.name).material == "target")
        target.connectivity[0, 0] = deformable.connectivity[0, 0]
        self.refused(model, "target", "shares nodes with a deformable shell")
        self.assertFalse(inspect_model(model).runnable)


# A unit cube cut into five tetrahedra (four at corners, of volume 1/6, and
# the one between them, of volume 1/3), and a pyramid on its top face cut
# into two, its apex off the axis. Node order gives positive volumes.
CUBE = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
APEX = (0.2, 0.9, 2.5)
CUBE_TETS = [(1, 2, 4, 5), (2, 3, 4, 7), (2, 7, 5, 6), (4, 5, 7, 8), (2, 4, 5, 7)]
PYRAMID_TETS = [(5, 6, 7, 9), (5, 7, 8, 9)]
OFFSET = np.array([3.0, -2.0, 0.5])


def body_input(element_type, elements, rotation=True, center=None):
    """Text of an input with one rigid body, "body", of the given elements."""
    nodes = [np.array(p, dtype=float) + OFFSET for p in (*CUBE, APEX)]
    lines = [f'\t\t\t<node id="{i + 1}">{",".join(repr(float(c)) for c in p)}</node>' for i, p in enumerate(nodes)]
    elems = [f'\t\t\t<elem id="{i + 1}">{",".join(str(n) for n in e)}</elem>' for i, e in enumerate(elements)]
    declared = "" if center is None else f"<center_of_mass>{center[0]},{center[1]},{center[2]}</center_of_mass>"
    turn = (
        '<rigid_bc name="turn" type="rigid_rotation"><rb>body</rb><dof>Rw</dof><value lc="1">0.1</value>'
        "<relative>0</relative></rigid_bc>"
        if rotation
        else ""
    )
    return f"""<?xml version="1.0" encoding="ISO-8859-1"?>
<febio_spec version="4.0">
	<Module type="solid"/>
	<Material>
		<material id="1" name="body" type="rigid body">
			<density>1</density><E>1</E><v>0</v>{declared}
		</material>
	</Material>
	<Mesh>
		<Nodes name="Object1">
{chr(10).join(lines)}
		</Nodes>
		<Elements type="{element_type}" name="Part1">
{chr(10).join(elems)}
		</Elements>
	</Mesh>
	<MeshDomains>
		<SolidDomain name="Part1" mat="body"/>
	</MeshDomains>
	<Rigid>
		<rigid_bc name="hold" type="rigid_fixed">
			<rb>body</rb>
			<Rx_dof>1</Rx_dof><Ry_dof>1</Ry_dof><Rz_dof>1</Rz_dof>
			<Ru_dof>1</Ru_dof><Rv_dof>1</Rv_dof><Rw_dof>{0 if rotation else 1}</Rw_dof>
		</rigid_bc>
		{turn}
	</Rigid>
	<Control>
		<analysis>STATIC</analysis>
		<time_steps>2</time_steps>
		<step_size>0.5</step_size>
		<solver type="solid"/>
	</Control>
	<LoadData>
		<load_controller id="1" type="loadcurve">
			<interpolate>LINEAR</interpolate>
			<points><pt>0,0</pt><pt>1,1</pt></points>
		</load_controller>
	</LoadData>
</febio_spec>
"""


def read_text(text):
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / "body.feb"
        path.write_text(text)
        return read_feb(path)


class CentroidTests(unittest.TestCase):
    def test_tetrahedra_against_closed_forms(self):
        # The cube alone: its center, although the five volumes differ.
        cube = read_text(body_input("tet4", CUBE_TETS))
        np.testing.assert_allclose(rigid_parts.volume_centroid(cube, "body"), OFFSET + 0.5, rtol=CENTROID)
        # With the pyramid: volume 1 at the center of the cube, and volume
        # 1/2 (base 1, height 3/2) at a quarter of the way from the center
        # of the base to the apex.
        both = read_text(body_input("tet4", CUBE_TETS + PYRAMID_TETS))
        pyramid = 0.75 * np.array([0.5, 0.5, 1.0]) + 0.25 * np.array(APEX)
        expected = OFFSET + (1.0 * np.array([0.5, 0.5, 0.5]) + 0.5 * pyramid) / 1.5
        np.testing.assert_allclose(expected - OFFSET, [0.475, 1.6 / 3.0, 2.375 / 3.0], rtol=1e-15)
        np.testing.assert_allclose(rigid_parts.volume_centroid(both, "body"), expected, rtol=CENTROID)
        # The body turns about it.
        motions, problems = rigid_parts.rigid_motions(both)
        self.assertEqual(problems, {})
        np.testing.assert_allclose(motions["body"].center, expected, rtol=CENTROID)

    def test_the_cube_as_a_hexahedron(self):
        """The same cube as one hex8, by the 2x2x2 Gauss rule."""
        hexahedron = read_text(body_input("hex8", [tuple(range(1, 9))]))
        np.testing.assert_allclose(rigid_parts.volume_centroid(hexahedron, "body"), OFFSET + 0.5, rtol=CENTROID)

    def test_a_declared_center_is_used_as_it_is(self):
        model = read_text(body_input("tet4", CUBE_TETS, center=(7.0, 8.0, 9.0)))
        motions, problems = rigid_parts.rigid_motions(model)
        self.assertEqual(problems, {})
        np.testing.assert_array_equal(motions["body"].center, [7.0, 8.0, 9.0])

    def test_what_the_centroid_refuses(self):
        # An element type that is not integrated here: only a body that
        # turns without a declared center needs the centroid.
        wedge = [(1, 2, 3, 5, 6, 7), (1, 3, 4, 5, 7, 8)]
        model = read_text(body_input("penta6", wedge))
        with self.assertRaisesRegex(rigid_parts.RigidMotionError, "centroid of a penta6 part is not computed"):
            rigid_parts.volume_centroid(model, "body")
        motions, problems = rigid_parts.rigid_motions(model)
        self.assertNotIn("body", motions)
        self.assertIn("turns and has no center_of_mass", problems["body"])
        self.assertFalse(inspect_model(model).runnable)
        for text in (body_input("penta6", wedge, rotation=False), body_input("penta6", wedge, center=(0.5, 0.5, 0.5))):
            motions, problems = rigid_parts.rigid_motions(read_text(text))
            self.assertEqual(problems, {})
            self.assertIn("body", motions)
        # Elements numbered inside out have no positive volume.
        inverted = [(e[1], e[0], e[2], e[3]) for e in CUBE_TETS]
        model = read_text(body_input("tet4", inverted))
        with self.assertRaisesRegex(rigid_parts.RigidMotionError, "has no volume"):
            rigid_parts.volume_centroid(model, "body")
        _, problems = rigid_parts.rigid_motions(model)
        self.assertIn("has no volume", problems["body"])
        # A material that no part uses.
        with self.assertRaisesRegex(rigid_parts.RigidMotionError, "has no volume"):
            rigid_parts.volume_centroid(model, "nobody")


def largest_free_displacement(system, u):
    k = np.unravel_index(np.argmax(abs(u) * system.fields.free), u.shape)

    def output(u, k=k):
        dJ = np.zeros_like(u)
        dJ[k] = 1.0
        return float(u[k]), dJ

    return output


class GradientTests(unittest.TestCase):
    """FEBio has no adjoint, so the reference is this code run twice per
    parameter. The moved body enters the gradient only as prescribed values
    of its nodes, which the adjoint holds at zero as it does every
    prescribed entry."""

    def rows(self, case):
        model = load(case)
        for step in model.steps:
            step.control.child("solver").set("dtol", 1e-11)
        system = build_system(model, device=DEVICE)
        # The parameters are those of the elastic block; the values of the
        # rigid motion, its center and the joint's rotation are not among them.
        self.assertEqual(set(system.parameters()), {"Part1.material"})
        _, states = run(system, keep_states=True)
        output = largest_free_displacement(system, states[-1].u.numpy())
        rows = check_parameter_gradients(system, output, rel_step=1e-4)
        self.assertEqual([r.index for r in rows], [(0, 0), (0, 1)])
        return rows

    def displacement_driven(self, case):
        e, v = self.rows(case)
        self.assertGreater(abs(v.finite_difference), 1e-2)
        self.assertLess(v.relative_error, GRADIENT)
        self.assertLess(abs(e.adjoint), NO_DEPENDENCE * abs(v.adjoint))
        self.assertLess(abs(e.finite_difference), NO_DEPENDENCE * abs(v.adjoint))

    def test_static_steps(self):
        """Four static steps; the gradient is taken at the final state."""
        self.displacement_driven("bk_rigid_lid_moved")

    def test_conditions_of_the_model_beside_those_of_steps(self):
        self.displacement_driven("bk_rigid_lid_top_level")

    def test_a_joint(self):
        """The joint is a term between two bodies with unknowns
        (constraints/rigid_revolute.py), and the rigid system is not
        followed by the adjoint: the gradient is refused, as for every body
        with unknowns."""
        model = load("bk_rigid_lid_joint")
        system = build_system(model, device=DEVICE)
        _, states = run(system, keep_states=True)
        output = largest_free_displacement(system, states[-1].u.numpy())
        with self.assertRaisesRegex(NotImplementedError, "a rigid body with unknowns"):
            check_parameter_gradients(system, output, rel_step=1e-4)

    def test_a_dynamic_step(self):
        """With mass, the displacement depends on E as well; the gradient
        goes back through the ten time steps."""
        rows = self.rows("bk_rigid_lid_dynamic")
        for r in rows:
            self.assertGreater(abs(r.finite_difference), 1e-2, msg=str(r.index))
            self.assertLess(r.relative_error, GRADIENT, msg=str(r.index))


class MergedMaterialTests(unittest.TestCase):
    """Rigid materials whose parts share a node. FEBio makes them one rigid
    body (FERigidSystem::CreateObjects: the body of a node is that of the
    last rigid part that has it, and two materials are merged whenever an
    element of one has a node that carries the other). Here a body is one
    material, so such materials are refused with the reason; before
    December 2, 2026 an input with two such materials and open components
    was reported runnable and then stopped with "a dependent entry is
    listed twice" (`co27` of FEBio's test suite, a foot whose bones and
    joints are eleven rigid materials in two chains)."""

    def split_lid(self, case="bk_rigid_lid_released"):
        """The stored input with the last element of its rigid lid given to
        a second rigid material, "cap": the two share four nodes."""
        from febio_warp.model.model import ElementBlock

        model = load(case)
        lid = next(b for b in model.mesh.blocks if model.domain_of(b.name).material == "lid")
        cap = ElementBlock("Cap", lid.febio_type, lid.connectivity[-1:].copy(), lid.ids[-1:].copy())
        lid.connectivity, lid.ids = lid.connectivity[:-1], lid.ids[:-1]
        model.mesh.blocks.append(cap)
        domain = copy.deepcopy(model.domain_of(lid.name))
        domain.name, domain.material = "Cap", "cap"
        model.domains.append(domain)
        material = copy.deepcopy(model.material("lid"))
        material.name, material.id = "cap", max(m.id for m in model.materials) + 1
        model.materials.append(material)
        return model

    def test_materials_that_share_nodes_are_one_body_in_febio(self):
        self.assertEqual(rigid_parts.merged_materials(load("bk_rigid_lid_released")), {})
        self.assertEqual(rigid_parts.merged_materials(load("bk_rigid_lid_joint")), {})  # two bodies apart
        model = self.split_lid()
        self.assertEqual(rigid_parts.merged_materials(model), {"lid": ["cap"], "cap": ["lid"]})
        motions, problems = rigid_parts.rigid_motions(model)
        self.assertEqual(motions, {})
        self.assertEqual(rigid_parts.rigid_unknowns(model), {})
        for name in ("lid", "cap"):
            self.assertIn("FEBio makes them one rigid body", problems[name])
        report = inspect_model(model)
        self.assertFalse(report.runnable)
        self.assertIn("its parts share nodes with rigid material(s) 'cap'", report.table())
        # The same for bodies the input moves in every component: read as
        # two bodies, the conditions of one would not reach the other.
        moved = self.split_lid("bk_rigid_lid_moved")
        self.assertFalse(inspect_model(moved).runnable)

    @unittest.skipUnless(
        os.environ.get("FEBIO_TEST_SUITE"), "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite"
    )
    def test_the_foot_of_the_suite(self):
        """`co27`: FEBio runs it, with its eleven rigid materials merged
        into two bodies beside the floor; here it is refused for that."""
        model = read_feb(pathlib.Path(os.environ["FEBIO_TEST_SUITE"]) / "Verify" / "co27.feb")
        merged = rigid_parts.merged_materials(model)
        self.assertEqual(len(merged), 12)
        self.assertEqual(sorted(merged["DPHAL"]), ["PPHAL", "PPHAL-DPHAL"])
        self.assertEqual(len(merged["TALUS"]), 8)
        self.assertNotIn("floor", merged)
        report = inspect_model(model)
        self.assertFalse(report.runnable)
        self.assertIn("FEBio makes them one rigid body", report.table())


if __name__ == "__main__":
    unittest.main()
