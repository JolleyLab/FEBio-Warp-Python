# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A rigid body with unknowns in a dynamic step (constraints/rigid_system.py).

Mass and inertia of a body, FEBio's update of its angular velocity and
acceleration, the inertial force and moment, the rotational mass block, a
body force on a rigid part, and the initial accelerations. What is covered:

    spinning    `rb_spin` and `rb_spin_from_zero` of references/small_problems
                against FEBio 4.13.0 (e4df3f8): one skewed rigid hex8, free
                in all six components, spun up by two moments about axes
                that are not principal axes and pushed by a force, over ten
                dynamic time steps. `rb_spin`: loads on a curve, a symmetric
                stiffness, a reformation in every iteration.
                `rb_spin_from_zero`: loads from time zero, so that FEBio's
                initial accelerations act; a non-symmetric stiffness with
                BFGS updates (FEBio's reference is of its MKL Pardiso build:
                its skyline solver takes no non-symmetric matrix).
                Displacement of the eight nodes at every state, and FEBio's
                iterations in every time step
    suite       `dy05`: one rigid hex8 under a body force (`const`), which
                reaches the body through the nodes of its part; FEBio's
                steps, iterations and norm
    mass        mass, center of mass and inertia of a hex8 cube and of tet4
                parts against closed forms, with FEBio's rules (one
                integration point for a tet4; a given center used as it is)
    the block   the rotational mass block Newton gets is the lower triangle
                mirrored where the input asks for a symmetric stiffness, and
                the block itself otherwise and for the adjoint

Tolerances. FEBio's log has 12 digits and the runs converge to dtol 1e-7
on the same iterates: observed, relative to the largest displacement, 2.5e-12
(`rb_spin`) and 8.1e-13 (`rb_spin_from_zero`) on CPU and on a Tesla P100
(December 2, 2026), compared at 1e-9. The iterations per time step were
FEBio's exactly on both devices (3 3 4 4 5 5 5 6 6 6, and 4 4 5 6 6 6 6 7 8
8); the total is compared within 2. Before the symmetric storage was
followed, the first case converged faster than FEBio, which is how that
rule was found. `dy05`: observed 9e-16, compared at 1e-10. Closed forms:
1e-13.
"""

import json
import os
import pathlib
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import FEBIO_4_13
from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.constraints import rigid_parts
from febio_warp.discretization.fields import FREE
from febio_warp.io import read_feb

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
SUITE = os.environ.get("FEBIO_TEST_SUITE")

AGREEMENT = 1e-9
CLOSED_FORM = 1e-13


def small(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    return ref, read_feb(CASES / ref["input"])


class FebioAgreementTests(unittest.TestCase):
    def against_febio(self, case, febio_iterations):
        ref, model = small(case)
        report = inspect_model(model)
        self.assertTrue(report.runnable, report.table())
        system = build_system(model, device=DEVICE)
        results, states = run(system, keep_states=True)
        record = next(r for r in ref["records"] if "ux" in r["data"])
        logged = np.array(record["values"])
        u = np.stack([s.displacement[model.mesh.node_index(record["items"])] for s in results.states])
        self.assertEqual(u.shape, logged.shape)
        self.assertLess(abs(u - logged).max() / abs(logged).max(), AGREEMENT)
        iterations = [s.iterations for s in results.states[1:]]
        self.assertLessEqual(abs(sum(iterations) - sum(febio_iterations)), 2)
        # The body turns by a visible angle about an axis that is none of
        # the coordinate axes, and moves.
        body = system.fields.bodies[0]
        rotation = states[-1].u.numpy()[body.rotation]
        self.assertGreater(np.linalg.norm(rotation), 0.2)
        self.assertGreater(abs(rotation).min(), 0.02)
        self.assertGreater(abs(states[-1].u.numpy()[body.displacement][1]), 0.01)
        return system, states

    def test_spun_up_by_moments(self):
        self.against_febio("rb_spin", (3, 3, 4, 4, 5, 5, 5, 6, 6, 6))

    def test_loads_from_time_zero_and_a_non_symmetric_stiffness(self):
        system, states = self.against_febio("rb_spin_from_zero", (4, 4, 5, 6, 6, 6, 6, 7, 8, 8))
        # FEBio's initial accelerations: the translation starts with
        # force / mass, and the rotation with what FEBio's mass matrix of
        # time zero gives, beta dt^2 times the angular acceleration of the
        # moments (FEBio sets 1 / (beta dt^2) to 1 for the translations only).
        body = system.fields.bodies[0]
        a0 = states[0].a.numpy()
        np.testing.assert_allclose(a0[body.displacement], [0.0, 0.3 / body.unknown.mass, 0.0], atol=1e-12)
        expected = 0.25 * 0.1**2 * np.linalg.solve(body.unknown.inertia, [0.4, 0.0, 0.25])
        np.testing.assert_allclose(a0[body.rotation], expected, rtol=1e-10)
        # Every node of the body starts with the acceleration of the center.
        np.testing.assert_allclose(a0[body.node_entries], np.tile(a0[body.displacement], (8, 1)), atol=1e-12)

    def test_the_rotational_mass_block(self):
        """`rb_spin` asks for a symmetric stiffness: Newton's block of the
        rotation is the lower triangle of FEBio's block mirrored (MKL
        Pardiso's CompactSymmMatrix), and the
        block for the adjoint is the block itself, which is not symmetric
        once the body turns."""
        _, model = small("rb_spin")
        system = build_system(model, device=DEVICE)
        _, states = run(system, keep_states=True)
        state = states[-1]
        rigid = system.rigid
        ti = system.time_integration
        full = rigid._rotational_mass(state, ti)[0]
        self.assertGreater(abs(full - full.T).max(), 1e-3 * abs(full).max())
        rigid.linearize(state, None, False)
        newton = rigid.vals.numpy()[1]
        np.testing.assert_allclose(newton, np.tril(full) + np.tril(full, -1).T, atol=CLOSED_FORM * abs(full).max())
        rigid.linearize(state, None, True)
        np.testing.assert_allclose(rigid.vals.numpy()[1], full, atol=CLOSED_FORM * abs(full).max())
        # The translation block is left to the mass of the system.
        np.testing.assert_array_equal(rigid.vals.numpy()[0], np.zeros((3, 3)))
        np.testing.assert_allclose(rigid.mass_coefficients(), [rigid.mass[0], 0.0], atol=0)


@unittest.skipUnless(SUITE, "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite")
class SuiteTests(unittest.TestCase):
    def test_a_rigid_element_under_a_body_force(self):
        from test_febio_suite import stored_values

        steps, iterations, norm = stored_values()["dy05"]
        model = read_feb(pathlib.Path(SUITE) / "Verify" / "dy05.feb")
        report = inspect_model(model)
        self.assertTrue(report.runnable, report.table())
        system = build_system(model, device=DEVICE, **FEBIO_4_13)
        results, states = run(system, keep_states=True)
        self.assertEqual(len(results.states) - 1, steps)
        self.assertLessEqual(abs(sum(s.iterations for s in results.states[1:]) - iterations), 2)
        found = float(np.linalg.norm(states[-1].u.numpy()[system.fields.bc == FREE]))
        self.assertLess(abs(found - norm) / norm, 1e-10)


class MassTests(unittest.TestCase):
    def test_a_cube(self):
        """The rigid hex8 of `bk_rigid_tied_nodes`: a cube of side 0.5 at
        (1.6, 0.2, 1.3), density 1. Mass 1/8, the center in the middle, and
        the inertia m s^2 / 6 about every axis."""
        _, model = small("bk_rigid_tied_nodes")
        mass, center, inertia, nodes, nodal = rigid_parts.mass_properties(model, "lid")
        self.assertAlmostEqual(mass, 0.125, delta=CLOSED_FORM)
        np.testing.assert_allclose(center, [1.85, 0.45, 1.55], rtol=CLOSED_FORM)
        np.testing.assert_allclose(inertia, 0.125 * 0.25 / 6.0 * np.eye(3), atol=CLOSED_FORM)
        # The nodes of the part share the mass equally.
        self.assertEqual(len(nodes), 8)
        np.testing.assert_allclose(nodal, 0.125 / 8.0, rtol=CLOSED_FORM)
        # A center that is given is used as it is, also for the inertia:
        # FEBio subtracts m ((c . c) I - c c^T) with that center from the
        # inertia about the origin.
        c = np.array([1.0, 0.0, 1.0])
        _, given, about_given, _, _ = rigid_parts.mass_properties(model, "lid", c)
        np.testing.assert_array_equal(given, c)
        shift = lambda p: mass * ((p @ p) * np.eye(3) - np.outer(p, p))
        np.testing.assert_allclose(about_given, inertia + shift(center) - shift(c), atol=CLOSED_FORM)

    def test_tetrahedra_have_one_integration_point(self):
        """FEBio integrates a tet4 with one point, so each tetrahedron
        counts as its mass at its centroid: the inertia of a body of tet4
        is that of those point masses."""
        from febio_warp.model.model import ElementBlock

        _, model = small("bk_rigid_tied_nodes")
        block = next(b for b in model.mesh.blocks if rigid_parts._block_material(model, b) == "lid")
        corners = block.connectivity[0]
        # Five tetrahedra of the hexahedron (FEBio's node order of a hex8).
        local = np.array([[0, 1, 3, 4], [1, 2, 3, 6], [1, 5, 4, 6], [3, 7, 6, 4], [1, 3, 4, 6]])
        tets = corners[local].astype(np.int32)
        # Oriented so that every volume is positive, as FEBio requires.
        x = model.mesh.nodes[tets]
        inverted = np.einsum("ei,ei->e", x[:, 1] - x[:, 0], np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 0])) < 0
        tets[inverted] = tets[inverted][:, [0, 2, 1, 3]]
        block.connectivity = tets
        block.febio_type = "tet4"
        block.ids = np.arange(1, 6, dtype=np.int32)
        self.assertIsInstance(block, ElementBlock)
        mass, center, inertia, _, _ = rigid_parts.mass_properties(model, "lid")
        x = model.mesh.nodes[block.connectivity]
        volume = np.einsum("ei,ei->e", x[:, 1] - x[:, 0], np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 0])) / 6.0
        centroid = x.mean(axis=1)
        self.assertAlmostEqual(mass, 0.125, delta=CLOSED_FORM)
        np.testing.assert_allclose(center, [1.85, 0.45, 1.55], rtol=CLOSED_FORM)
        r = centroid - center
        points = sum(v * ((p @ p) * np.eye(3) - np.outer(p, p)) for v, p in zip(volume, r))
        np.testing.assert_allclose(inertia, points, atol=CLOSED_FORM)
        # Less than the inertia of the cube: the spread inside each
        # tetrahedron is left out.
        self.assertLess(np.trace(inertia), 0.9 * 3 * 0.125 * 0.25 / 6.0)


if __name__ == "__main__":
    unittest.main()
