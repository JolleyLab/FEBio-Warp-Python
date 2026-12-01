# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Material axes per element, from <ElementData type="mat_axis">
(materials/febio.py, element_axes; materials/geometry.py).

FEBio counterpart: FEBioMeshDataSection4::ParseMaterialAxes. Each row gives
vectors a and d, and the frame is mat3d(a, d): e1 = a, e3 = a x d,
e2 = e3 x e1, each normalized. For a material with the property `mat_axis`
(Holzapfel-Gasser-Ogden, coupled and uncoupled) the frames are a map over
the part's elements that replaces the material's own <mat_axis>.

Here: the frame from a and d; what is read and what is refused; that a
domain holds one frame per element, on the dedicated kernel and through
warp.fem; gradients. Against FEBio on `bk_hgo_element_axes` of
references/small_problems: eight hex8 with eight frames, and free nodes
whose displacements depend on them.
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.coverage import CoverageError
from febio_warp.io import read_feb
from febio_warp.materials.febio import bind_material, element_axes
from febio_warp.materials.geometry import axes_from_element_vectors, axes_from_vectors
from febio_warp.model.model import Record

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
CASE = "bk_hgo_element_axes"
ROW = "ElementData mat_axis, part Part1"


def load(case=CASE):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def axis_record(model):
    return next(r for r in model.mesh_data if r.attrs.get("type") == "mat_axis")


def frames_of(model):
    block = model.mesh.blocks[0]
    bound, _ = bind_material(model.material(model.domain_of(block.name).material), model)
    return element_axes(model, block, bound)


def status_of(model):
    return {e.febio_name: (e.status, e.note) for e in inspect_model(model).entries}[ROW]


class FrameTests(unittest.TestCase):
    def test_frame_from_a_and_d(self):
        """mat3d(a, d) for three elements, against the frame written out:
        neither vector is a unit vector and d is not perpendicular to a."""
        a = np.array([(2.0, 0.0, 0.0), (0.0, 0.0, 3.0), (1.0, 1.0, 0.0)])
        d = np.array([(1.0, 5.0, 0.0), (0.5, 0.0, 1.0), (0.0, 1.0, 1.0)])
        Q = axes_from_element_vectors(a, d)
        self.assertEqual(Q.shape, (3, 3, 3))
        # Element 1: e1 = x, e3 = x cross (1, 5, 0) = z, e2 = z cross x = y.
        np.testing.assert_allclose(Q[0], np.eye(3), atol=1e-15)
        # Element 2: e1 = z, e3 = z cross (0.5, 0, 1) = y, e2 = y cross z = x.
        np.testing.assert_allclose(Q[1], [[0, 1, 0], [0, 0, 1], [1, 0, 0]], atol=1e-15)
        # Element 3, column by column.
        r2, r3, r6 = np.sqrt(2.0), np.sqrt(3.0), np.sqrt(6.0)
        np.testing.assert_allclose(Q[2][:, 0], [1 / r2, 1 / r2, 0], atol=1e-15)
        np.testing.assert_allclose(Q[2][:, 2], [1 / r3, -1 / r3, 1 / r3], atol=1e-15)
        np.testing.assert_allclose(Q[2][:, 1], [-1 / r6, 1 / r6, 2 / r6], atol=1e-15)
        for q in Q:
            np.testing.assert_allclose(q.T @ q, np.eye(3), atol=1e-15)
            self.assertAlmostEqual(np.linalg.det(q), 1.0, places=14)

    def test_same_frame_as_the_materials_vector_form(self):
        """Away from parallel vectors, <mat_axis type="vector"> on a
        material builds the same frame (FEMat3dVectorMap)."""
        rng = np.random.default_rng(0)
        a, d = rng.normal(size=(5, 3)), rng.normal(size=(5, 3))
        Q = axes_from_element_vectors(a, d)
        for i in range(5):
            np.testing.assert_allclose(Q[i], axes_from_vectors(a[i], d[i]), atol=1e-14)

    def test_parallel_or_zero_vectors_are_an_error(self):
        """FEBio has no replacement for d here, unlike the material's
        vector form: its frame is not a number."""
        good = np.array([(1.0, 0.0, 0.0)])
        with self.assertRaisesRegex(ValueError, r"lid.*\[2\]"):
            axes_from_element_vectors([(1, 0, 0), (1, 2, 3)], [(0, 1, 0), (2, 4, 6)])
        with self.assertRaises(ValueError):
            axes_from_element_vectors(np.zeros((1, 3)), good)


class ReadingTests(unittest.TestCase):
    def test_frames_of_the_input(self):
        """Eight frames, those of the rows; not the material's own axes,
        which are the global ones."""
        _, model = load()
        axes, issues = frames_of(model)
        self.assertEqual(axes.shape, (8, 3, 3))
        self.assertEqual([i.status for i in issues], ["implemented"])
        rows = axis_record(model).children
        for lid in (1, 4, 8):
            row = rows[lid - 1]
            self.assertEqual(row.attrs["lid"], str(lid))
            a = np.asarray(row.child("a").value, dtype=float)
            np.testing.assert_allclose(axes[lid - 1][:, 0], a / np.linalg.norm(a), atol=1e-15)
        self.assertGreater(abs(axes - np.eye(3)).max(), 0.5)
        self.assertGreater(abs(axes[0] - axes[1]).max(), 0.1)
        self.assertEqual(status_of(model)[0], "implemented")

    def test_rows_in_any_order(self):
        _, model = load()
        expected, _ = frames_of(model)
        record = axis_record(model)
        record.children = record.children[::-1]
        np.testing.assert_allclose(frames_of(model)[0], expected, atol=0)

    def test_a_part_without_the_record_keeps_the_materials_axes(self):
        _, model = load()
        model.mesh_data.clear()
        self.assertEqual(frames_of(model), (None, []))
        self.assertTrue(inspect_model(model).runnable)

    def test_what_is_refused(self):
        """A row missing (FEBio leaves that element's frame at zero), a lid
        outside the part, a generator, frames per integration point, and
        vectors that give no frame."""

        def missing(model):
            axis_record(model).children.pop(3)

        def outside(model):
            axis_record(model).children[0].attrs["lid"] = "9"

        def generator(model):
            axis_record(model).attrs["generator"] = "const"

        def per_point(model):
            axis_record(model).attrs["format"] = "mat_points"

        def parallel(model):
            row = axis_record(model).children[2]
            row.child("d").value = 2.0 * np.asarray(row.child("a").value, dtype=float)

        for change in (missing, outside, generator, per_point, parallel):
            with self.subTest(change.__name__):
                _, model = load()
                change(model)
                self.assertEqual(status_of(model)[0], "not yet supported")
                self.assertFalse(inspect_model(model).runnable)
                with self.assertRaises(CoverageError):
                    build_system(model, device=DEVICE)

    def test_an_element_set_that_is_not_a_part_is_refused(self):
        _, model = load()
        axis_record(model).attrs["elem_set"] = "half"
        report = inspect_model(model)
        self.assertFalse(report.runnable)
        self.assertIn("ElementData mat_axis", [e.febio_name for e in report.missing()])

    def test_no_effect_on_an_isotropic_material(self):
        """A material without the property `mat_axis`: FEBio writes the
        frame to the integration points, where nothing reads it."""
        _, model = load()
        material = model.materials[0]
        material.params = Record(
            "material",
            {**material.params.attrs, "type": "neo-Hookean"},
            children=[Record("density", value=1.0), Record("E", value=1.0), Record("v", value=0.3)],
        )
        self.assertEqual(status_of(model), ("no effect here", "isotropic model"))
        self.assertTrue(inspect_model(model).runnable)


class DomainTests(unittest.TestCase):
    def test_one_geometry_row_per_element(self):
        """The domain's geometry array holds the eight frames, row by row,
        on the dedicated hex8 kernel and through warp.fem."""
        _, model = load()
        expected, _ = frames_of(model)
        for solids in ("dedicated", "warp.fem"):
            with self.subTest(solids):
                term = build_system(model, device=DEVICE, solids=solids).terms[0]
                np.testing.assert_allclose(term.geom.numpy().reshape(8, 3, 3), expected, atol=0)

    def test_same_frame_in_every_element_is_the_materials_mat_axis(self):
        """Element data that repeats one a and d gives the run of a material
        with those vectors as its own <mat_axis>."""
        a, d = np.array([1.0, 0.4, -0.2]), np.array([-0.3, 1.0, 0.5])
        _, by_element = load()
        for row in axis_record(by_element).children:
            row.child("a").value = a.copy()
            row.child("d").value = d.copy()
        _, by_material = load()
        by_material.mesh_data.clear()
        axis = by_material.materials[0].params.child("mat_axis")
        axis.child("a").value = a.copy()
        axis.child("d").value = d.copy()
        first = run(build_system(by_element, device=DEVICE)).states[-1]
        second = run(build_system(by_material, device=DEVICE)).states[-1]
        self.assertGreater(abs(second.displacement[:, 1:]).max(), 1e-3)
        np.testing.assert_allclose(first.displacement, second.displacement, atol=1e-13)
        np.testing.assert_allclose(first.stress["Part1"], second.stress["Part1"], atol=1e-13)


class FebioAgreementTests(unittest.TestCase):
    def compare(self, results, ref, tolerance):
        records = {rec["data"][0]: np.array(rec["values"]) for rec in ref["records"]}
        nodal = records["ux"]
        u = np.stack([s.displacement for s in results.states])
        R = np.stack([s.reaction_force for s in results.states])
        stress = np.stack([s.stress["Part1"] for s in results.states]).reshape(records["sx"].shape)
        for name, mine, logged in (
            ("u", u, nodal[..., :3]),
            ("R", R, nodal[..., 3:]),
            ("stress", stress, records["sx"]),
        ):
            with self.subTest(name):
                self.assertGreater(abs(logged).max(), 1e-3)
                np.testing.assert_allclose(mine, logged, rtol=0, atol=tolerance * abs(logged).max())
        return nodal

    def test_block_with_a_frame_per_element(self):
        """Displacement, reaction force and stress of every node and element
        at every state against FEBio (4.13.0 at e4df3f8), to 1e-9 of the
        largest value (measured 1e-12 and 4e-12, on CPU and on a Tesla
        P100), in FEBio's 34 iterations. The block is pulled in x, and its
        free nodes move 0.024 in y and z, which is the frames' doing."""
        ref, model = load()
        results = run(build_system(model, device=DEVICE))
        nodal = self.compare(results, ref, 1e-9)
        self.assertEqual(sum(s.iterations for s in results.states), 34)
        self.assertGreater(abs(nodal[..., 1:3]).max(), 0.02)

    def test_through_warp_fem(self):
        """The same through warp.fem, to 1e-7: on a Tesla P100 one state is
        1.2e-9 away in displacement, where the iterates of this path differ
        in their last digits and the input's convergence tolerances decide."""
        ref, model = load()
        self.compare(run(build_system(model, device=DEVICE, solids="warp.fem")), ref, 1e-7)

    def test_the_reference_tells_the_frames_from_the_materials_axes(self):
        """Without the element data the same input is 17 percent away in
        displacement: the comparison above does hold the frames."""
        ref, model = load()
        model.mesh_data.clear()
        results = run(build_system(model, device=DEVICE))
        logged = next(np.array(r["values"]) for r in ref["records"] if r["data"][0] == "ux")[..., :3]
        mine = np.stack([s.displacement for s in results.states])
        self.assertGreater(abs(mine - logged).max(), 0.1 * abs(logged).max())


class GradientTests(unittest.TestCase):
    def test_adjoint_gradient_matches_finite_differences(self):
        """The material parameters, with the frames in place, against
        central differences. The frames themselves are geometry, not
        parameters: no gradient with respect to them is exposed."""
        from febio_warp.sensitivity.check import check_parameter_gradients

        _, model = load()
        model.steps[0].control.child("solver").set("dtol", 1e-11)
        system = build_system(model, device=DEVICE)
        node = system.fields.entries_of("displacement", model.mesh.node_index([14]))[0]  # the middle node

        def output(u):
            dJ = np.zeros_like(u)
            dJ[node] = 1.0
            return float(u[node].sum()), dJ

        rows = check_parameter_gradients(system, output, rel_step=1e-4, entries=6)
        self.assertGreaterEqual(len(rows), 6)
        largest = max(abs(r.finite_difference) for r in rows)
        self.assertGreater(largest, 1e-6)
        for r in rows:
            self.assertLess(abs(r.adjoint - r.finite_difference), 1e-5 * largest, msg=f"{r.parameter}{r.index}")


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
