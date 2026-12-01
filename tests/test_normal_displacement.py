# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FEBio's `normal displacement` (constraints/normal_displacement.py).

FEBio counterpart: FEPrescribedNormalDisplacement. At activation, for every
corner of every facet of the surface, the cross product of the two edges at
that corner in the reference configuration is added to the node, and the
sums are normalized; the value of a node is its normal times `scale`, on the
three displacement components, plus, with `relative`, the displacement the
node had at activation.

The pieces are checked on their own here: the normals on a flat patch and on
a cylinder, with quad4 and with tri3 facets; the values with `scale` on a
load curve; `relative` on and off; the gradient with respect to `scale`. The
comparison with FEBio is on `bk_normal_displacement_tube` of
references/small_problems: an elliptic tube pressed inward in two steps, the
second with `relative`.
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.constraints import normal_displacement
from febio_warp.constraints.normal_displacement import nodal_normals
from febio_warp.discretization.fields import PRESCRIBED, build_field_table
from febio_warp.io import read_feb
from febio_warp.sensitivity.adjoint import parameter_gradient
from febio_warp.sensitivity.forward import unit_directions

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
CASE = "bk_normal_displacement_tube"


def tube():
    return read_feb(CASES / "inputs" / f"{CASE}.feb")


def load(case=CASE):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def record(ref, name):
    rec = next(r for r in ref["records"] if name in r["data"])
    return np.array(rec["values"])


def one_step(model, relative=0, scale=None):
    """The tube with one static step of five time steps: the condition of
    step 1 alone, at the top level of the input."""
    condition = model.steps[0].boundary.pop(0)
    condition.set("relative", relative)
    if scale is not None:
        condition.child("scale").value = scale
    model.boundary.append(condition)
    del model.steps[1:]
    return model


def cylinder(count=16, layers=3, radius=2.0, height=1.5, triangles=False, flip=False):
    """Nodes and facets of a cylinder about z, normals outward (or inward)."""
    X, index = [], {}
    for k in range(layers + 1):
        for j in range(count):
            angle = 2.0 * np.pi * j / count
            index[j, k] = len(X)
            X.append((radius * np.cos(angle), radius * np.sin(angle), height * k / layers))
    facets = []
    for k in range(layers):
        for j in range(count):
            jn = (j + 1) % count
            quad = [index[j, k], index[jn, k], index[jn, k + 1], index[j, k + 1]]
            pieces = [quad[:3], [quad[0], quad[2], quad[3]]] if triangles else [quad]
            facets += [p[::-1] if flip else p for p in pieces]
    return np.array(X), [np.array(f) for f in facets]


class NormalTests(unittest.TestCase):
    """FEBio's rule for the nodal normals. Host arithmetic: no device."""

    def test_flat_patch_of_quads_and_of_triangles(self):
        # A 3 x 2 patch in the plane z = 0.3, distorted in the plane.
        rng = np.random.default_rng(0)
        X = np.array([(i, j, 0.3) for j in range(3) for i in range(4)], dtype=float)
        X[:, :2] += 0.2 * rng.uniform(-1, 1, size=(12, 2))
        quads = [np.array([i + 4 * j, i + 1 + 4 * j, i + 5 + 4 * j, i + 4 + 4 * j]) for j in range(2) for i in range(3)]
        triangles = [t for q in quads for t in (q[[0, 1, 2]], q[[0, 2, 3]])]
        for name, facets in (("quad4", quads), ("tri3", triangles)):
            with self.subTest(name):
                nodes, normals = nodal_normals(X, facets)
                self.assertEqual(sorted(nodes.tolist()), list(range(12)))
                np.testing.assert_allclose(normals, np.tile([0.0, 0.0, 1.0], (12, 1)), atol=1e-15)
                # The other orientation of the facets gives the other side.
                _, flipped = nodal_normals(X, [f[::-1] for f in facets])
                np.testing.assert_allclose(flipped, -normals, atol=1e-15)

    def test_cylinder_of_quads_is_radial(self):
        for flip in (False, True):
            with self.subTest(flip=flip):
                X, facets = cylinder(flip=flip)
                nodes, normals = nodal_normals(X, facets)
                radial = X[nodes] * [1.0, 1.0, 0.0] / 2.0
                # By symmetry: radial at every node, the end rings included.
                np.testing.assert_allclose(normals, -radial if flip else radial, atol=1e-14)

    def test_cylinder_of_triangles_follows_the_corner_sums(self):
        """With triangles the diagonals break the symmetry, so the normals
        lean off the radius by a known amount: against the rule written out
        corner by corner, and within a few degrees of radial."""
        X, facets = cylinder(triangles=True)
        nodes, normals = nodal_normals(X, facets)
        expected = np.zeros_like(X)
        for a, b, c in facets:
            for here, ahead, behind in ((a, b, c), (b, c, a), (c, a, b)):
                expected[here] += np.cross(X[ahead] - X[here], X[behind] - X[here])
        expected /= np.linalg.norm(expected, axis=1)[:, None]
        np.testing.assert_allclose(normals, expected[nodes], atol=1e-15)
        radial = X[nodes] * [1.0, 1.0, 0.0] / 2.0
        cosine = np.einsum("ij,ij->i", normals, radial)
        self.assertGreater(cosine.min(), np.cos(np.radians(5.0)))
        self.assertLess(cosine.min(), 1.0 - 1e-6)  # and not exactly radial

    def test_a_node_weights_its_facets_by_their_size(self):
        """Two quads that meet at a right angle along an edge, one twice as
        long as the other: the corner vectors are twice as large on the long
        one, so the normal of a shared node leans towards its normal."""
        X = np.array([(0, 0, 0), (0, 1, 0), (2, 0, 0), (2, 1, 0), (0, 0, 1), (0, 1, 1)], dtype=float)
        facets = [np.array([0, 2, 3, 1]), np.array([4, 0, 1, 5])]  # z = 0 (normal +z), x = 0 (normal +x)
        nodes, normals = nodal_normals(X, facets)
        shared = normals[nodes.tolist().index(0)]
        np.testing.assert_allclose(shared, np.array([1.0, 0.0, 2.0]) / np.sqrt(5.0), atol=1e-15)

    def test_other_facets_are_refused(self):
        X, _ = cylinder()
        with self.assertRaises(ValueError):
            nodal_normals(X, [np.arange(6)])


class CoverageTests(unittest.TestCase):
    def test_the_tube_is_supported(self):
        report = inspect_model(tube())
        self.assertTrue(report.runnable, msg=report.table())
        rows = [e for e in report.entries if e.febio_name == normal_displacement.TYPE]
        self.assertEqual(len(rows), 2)
        self.assertIn("36 nodes", rows[0].note)
        self.assertIn("relative", rows[1].note)

    def test_what_is_not_read_is_refused(self):
        def note(change):
            model = tube()
            change(model.steps[0].boundary[0], model)
            report = inspect_model(model)
            self.assertFalse(report.runnable)
            return next(e.note for e in report.missing() if e.febio_name == normal_displacement.TYPE)

        self.assertIn("surface_hint", note(lambda r, m: r.set("surface_hint", 1)))
        self.assertIn("not resolved", note(lambda r, m: r.attrs.update(surface="nowhere")))
        self.assertIn("setting", note(lambda r, m: r.set("offset", 1.0)))

        def six_node_facets(r, m):
            m.mesh.surfaces["outer"].facet_types[0] = "tri6"

        self.assertIn("tri6", note(six_node_facets))


class FieldTableTests(unittest.TestCase):
    def test_three_components_of_every_surface_node_are_prescribed(self):
        model = tube()
        table = build_field_table(model)
        nodes, normals = normal_displacement.condition_normals(model, model.steps[0].boundary[0])
        entries = table.entries_of("displacement", nodes)
        inner = np.setdiff1d(np.arange(table.count), entries)
        for step in (0, 1):
            table.set_step(step)
            self.assertTrue((table.bc[entries] == PRESCRIBED).all())
            self.assertFalse((table.bc[inner] == PRESCRIBED).any())
        self.assertEqual(sorted(table.parameters), ["further.scale", "press.scale"])

    def test_values_follow_scale_and_the_load_curve(self):
        model = tube()
        table = build_field_table(model)
        nodes, normals = normal_displacement.condition_normals(model, model.steps[0].boundary[0])
        entries = table.entries_of("displacement", nodes)
        table.set_step(0)
        for time in (0.0, 0.2, 0.7, 1.0):
            target = table.prescribed_values(model, time)
            np.testing.assert_allclose(target[entries], -0.1 * time * normals, atol=1e-16)
        # The parameter is what the values read.
        table.parameters["press.scale"].assign([0.3])
        np.testing.assert_allclose(table.prescribed_values(model, 0.5)[entries], 0.15 * normals, atol=1e-16)

    def test_relative_adds_the_displacement_at_activation(self):
        model = tube()
        table = build_field_table(model)
        nodes, normals = normal_displacement.condition_normals(model, model.steps[1].boundary[0])
        entries = table.entries_of("displacement", nodes)
        u = np.random.default_rng(1).normal(size=(table.count, 3))
        table.set_step(1)
        # Before activation the offset is zero; then it is the displacement
        # the step starts from, at the components the condition holds.
        np.testing.assert_allclose(table.prescribed_values(model, 1.5)[entries], -0.025 * normals, atol=1e-16)
        table.activate(1, u)
        np.testing.assert_allclose(
            table.prescribed_values(model, 1.5)[entries], u[entries] - 0.025 * normals, atol=1e-15
        )
        # A condition without `relative` takes nothing.
        table.set_step(0)
        table.activate(0, u)
        np.testing.assert_allclose(table.prescribed_values(model, 0.5)[entries], -0.05 * normals, atol=1e-16)

    def test_relative_off_in_the_second_step_returns_to_the_surface(self):
        model = tube()
        model.steps[1].boundary[0].set("relative", 0)
        table = build_field_table(model)
        nodes, normals = normal_displacement.condition_normals(model, model.steps[1].boundary[0])
        entries = table.entries_of("displacement", nodes)
        table.set_step(1)
        table.activate(1, np.ones((table.count, 3)))
        np.testing.assert_allclose(table.prescribed_values(model, 2.0)[entries], -0.05 * normals, atol=1e-16)


class RunTests(unittest.TestCase):
    def test_the_surface_follows_its_normals_through_both_steps(self):
        """Without FEBio: the outer nodes are where the condition puts them
        at every state, step 2 continuing from the end of step 1, and the
        free inner surface moves."""
        model = tube()
        nodes, normals = normal_displacement.condition_normals(model, model.steps[0].boundary[0])
        results = run(build_system(model, device=DEVICE))
        self.assertEqual(len(results.states), 11)
        for k, state in enumerate(results.states):
            time = 0.2 * k
            depth = -0.1 * min(time, 1.0) - 0.05 * max(time - 1.0, 0.0)
            np.testing.assert_allclose(state.displacement[nodes], depth * normals, atol=1e-14)
        inner = np.setdiff1d(np.arange(len(model.mesh.nodes)), nodes)
        self.assertGreater(abs(results.states[-1].displacement[inner]).max(), 0.05)


class FebioAgreementTests(unittest.TestCase):
    def test_tube_pressed_in_two_steps(self):
        """Displacement and reaction force of every node and stress of every
        element at every state, against FEBio (4.13.0 at commit e4df3f8; the
        reference names its build). Static steps with full Newton, converged
        to dtol 1e-7 in the displacement increment on both sides, so the
        two agree far inside that; the tolerance is 1e-8 of the largest
        value of each record, and FEBio's log has 12 digits."""
        ref, model = load()
        results = run(build_system(model, device=DEVICE))
        u_ref, R_ref, s_ref = record(ref, "ux"), record(ref, "Rx"), record(ref, "sx")
        self.assertEqual(len(results.states), len(u_ref))
        u = np.stack([s.displacement for s in results.states])
        R = np.stack([s.reaction_force for s in results.states])
        s = np.stack([s.stress["Part1"] for s in results.states]).reshape(s_ref.shape)
        self.assertGreater(abs(R_ref).max(), 1e-4)
        for name, ours, theirs in (("displacement", u, u_ref), ("reaction force", R, R_ref), ("stress", s, s_ref)):
            with self.subTest(name):
                np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-8 * abs(theirs).max())


class GradientTests(unittest.TestCase):
    def output(self, system, model):
        """The mean radial displacement of the inner surface."""
        outer, _ = normal_displacement.condition_normals(model, model.boundary[0])
        inner = np.setdiff1d(np.arange(len(model.mesh.nodes)), outer)
        entries = system.fields.entries_of("displacement", inner)
        direction = np.zeros((system.n, 3))
        direction[entries, :2] = model.mesh.nodes[inner, :2] / len(inner)

        def output(u):
            return float((u * direction).sum()), direction

        return output

    def test_scale_is_a_parameter_with_a_gradient(self):
        """Adjoint against central differences for every parameter of the
        system: the material parameters and the `scale` of the condition,
        which acts through the prescribed displacements and not through the
        residual."""
        from febio_warp.sensitivity.check import check_parameter_gradients

        model = one_step(tube())
        # Converged well inside the step of the differences (1e-4 of each
        # parameter), so that they measure the derivative and not the
        # tolerance of the solve.
        model.steps[0].control.child("solver").set("dtol", 1e-11)
        system = build_system(model, device=DEVICE)
        self.assertIn("press.scale", system.parameters())
        rows = check_parameter_gradients(system, self.output(system, model), rel_step=1e-4)
        by_name = {r.parameter: r for r in rows if r.parameter == "press.scale"}
        self.assertGreater(abs(by_name["press.scale"].finite_difference), 1e-2)
        # Against the largest derivative of the set, not each its own: the
        # surface is moved and nothing else loads the tube, so the solution
        # does not depend on the modulus at all. Its derivative is zero, the
        # adjoint gives 1e-17 and the differences give round-off, and their
        # ratio means nothing. Measured: 6e-12 for `scale` and 4e-9 for
        # Poisson's ratio, relative to their own values, on CPU and a GPU.
        self.assertLess(by_name["press.scale"].relative_error, 1e-8)
        largest = max(abs(r.finite_difference) for r in rows)
        for r in rows:
            self.assertLess(abs(r.adjoint - r.finite_difference), 1e-6 * largest, msg=f"{r.parameter}{r.index}")
        modulus = next(r for r in rows if r.parameter == "Part1.material" and r.index == (0, 0))
        self.assertLess(abs(modulus.adjoint), 1e-10 * largest)

    def test_gradient_through_a_dynamic_run(self):
        """The same through the time steps of a dynamic run, where the
        prescribed surface also moves the free nodes through its velocity
        and acceleration (sensitivity/over_steps.py)."""
        from febio_warp.sensitivity.check import check_parameter_gradients

        model = one_step(tube())
        control = model.steps[0].control
        control.set("analysis", "DYNAMIC")
        control.set("time_steps", 3)
        control.child("solver").set("dtol", 1e-10)
        system = build_system(model, device=DEVICE)
        rows = check_parameter_gradients(system, self.output(system, model), rel_step=1e-4, parameters=["press.scale"])
        self.assertEqual(len(rows), 1)
        self.assertGreater(abs(rows[0].finite_difference), 1e-3)
        self.assertLess(rows[0].relative_error, 1e-5)

    def test_an_output_on_the_surface_itself(self):
        """An output that reads a prescribed component directly: its
        derivative with respect to `scale` is the load curve value times the
        component of the normal, with no solve in it."""
        model = one_step(tube())
        system = build_system(model, device=DEVICE)
        nodes, normals = normal_displacement.condition_normals(model, model.boundary[0])
        entry = system.fields.entries_of("displacement", nodes)[3]
        _, states = run(system, keep_states=True)
        dJ_du = np.zeros((system.n, 3))
        dJ_du[entry, 0] = 1.0
        gradients, _ = parameter_gradient(system, states[-1], dJ_du)
        np.testing.assert_allclose(gradients["press.scale"], normals[3, 0], rtol=1e-12)

    def test_forward_sensitivities_leave_it_out(self):
        model = one_step(tube())
        system = build_system(model, device=DEVICE)
        _, labels = unit_directions(system)
        self.assertNotIn("press.scale", [key for key, _ in labels])
        from febio_warp.sensitivity.forward import parameter_sensitivity

        _, states = run(system, keep_states=True)
        with self.assertRaises(NotImplementedError):
            parameter_sensitivity(system, states[-1], [{"press.scale": np.ones(1)}])

    def test_relative_from_a_later_step_is_refused(self):
        model = tube()
        system = build_system(model, device=DEVICE)
        _, states = run(system, keep_states=True)
        with self.assertRaises(NotImplementedError):
            parameter_gradient(system, states[-1], np.zeros((system.n, 3)))


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
