# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Prescribed displacement with one value per node, from a NodeData map.

DRAFT (shape enforcement, November 2026). What is covered:

    reader      the rows of a NodeData are read by their "lid", whatever
                their tag (FEBio Studio writes <node lid="i">), and written
                back; Model.node_data finds a map by name
    values      constraints/prescribed.nodal_scale: a constant, a map named
                by type="map", a map named by a math expression; what is
                refused
    run         `sh_annulus_map` of references/small_problems against FEBio
                4.13.0 (source build at e4df3f8): nodal displacement and
                element stress at every one of the ten steps
    coverage    the report says a per-node value is read, and refuses a
                general math expression

The quantity compared with FEBio is the logged displacement of all 49 nodes
and the stress of all 36 elements, relative to the largest value, at 1e-10
(measured: 6e-13 and 1.5e-12, on CPU and on CUDA), and the iteration counts.
"""

import copy
import hashlib
import json
import pathlib
import tempfile
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from warp_febio.analysis.steps import build_system, inspect_model, run
from warp_febio.constraints.prescribed import PrescribedValueError, nodal_scale
from warp_febio.discretization.fields import build_field_table
from warp_febio.io import read_feb, write_feb

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def record(ref, name):
    rec = next(r for r in ref["records"] if name in r["data"])
    return rec["items"], np.array(rec["values"]), rec["data"]


def bc(model, name):
    return next(r for r in model.boundary if r.name == name)


class ReaderTests(unittest.TestCase):
    def test_node_data_rows_are_read_by_lid(self):
        _, model = load("sh_annulus_map")
        data = model.node_data("annulus_dz")
        self.assertEqual(data.attrs["node_set"], "annulus")
        self.assertEqual(data.value.shape, (24, 1))
        # The map of the generator: 0.6 (a^2 - b^2) / 25 about the centre (5, 5).
        nodes = model.mesh.node_set_indices("annulus")
        a, b = (model.mesh.nodes[nodes, :2] - 5.0).T
        np.testing.assert_allclose(data.value[:, 0], 0.6 * (a * a - b * b) / 25.0, rtol=0, atol=1e-15)
        self.assertIsNone(model.node_data("no such map"))

    def test_round_trip(self):
        _, model = load("sh_annulus_map")
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "again.feb"
            write_feb(model, path)
            again = read_feb(path)
        self.assertTrue(model.equals(again))
        np.testing.assert_array_equal(again.node_data("annulus_dx").value, model.node_data("annulus_dx").value)


class NodalScaleTests(unittest.TestCase):
    def setUp(self):
        _, self.model = load("sh_annulus_map")

    def test_map_named_by_math_and_by_map(self):
        for axis in "xyz":  # x and y use type="math", z uses type="map"
            scale = nodal_scale(self.model, bc(self.model, f"annulus_{axis}"))
            np.testing.assert_array_equal(scale, self.model.node_data(f"annulus_d{axis}").value[:, 0])

    def test_constant(self):
        r = copy.deepcopy(bc(self.model, "annulus_x"))
        value = r.child("value")
        value.value, value.attrs = 0.25, {"lc": "1"}
        np.testing.assert_array_equal(nodal_scale(self.model, r), np.full(24, 0.25))

    def test_refused(self):
        def changed(**edit):
            r = copy.deepcopy(bc(self.model, "annulus_x"))
            for k, v in edit.items():
                setattr(r.child("value"), k, v)
            return r

        for r, text in (
            (changed(value="2*annulus_dx"), "only a number or the name"),
            (changed(value="missing"), "no NodeData named"),
            (changed(value="annulus_dx", attrs={"type": "function"}), "is not read"),
        ):
            with self.assertRaisesRegex(PrescribedValueError, text):
                nodal_scale(self.model, r)

    def test_map_on_other_nodes_is_refused(self):
        # FEBio would read row i of the map for node i of the condition. Here
        # a map whose node set lists the nodes in another order is refused.
        self.model.mesh.node_sets["reversed"] = self.model.mesh.node_sets["annulus"][::-1].copy()
        r = copy.deepcopy(bc(self.model, "annulus_x"))
        r.attrs["node_set"] = "reversed"
        with self.assertRaisesRegex(PrescribedValueError, "same order"):
            nodal_scale(self.model, r)

    def test_field_table_holds_one_value_per_entry(self):
        table = build_field_table(self.model)
        self.assertEqual(len(table.prescribed), 3)
        target = table.prescribed_values(self.model, 0.5)  # the load curve is 0.5 at t = 0.5
        nodes = self.model.mesh.node_set_indices("annulus")
        entries = table.entries_of("displacement", nodes)
        for k, axis in enumerate("xyz"):
            np.testing.assert_allclose(
                target[entries, k], 0.5 * self.model.node_data(f"annulus_d{axis}").value[:, 0], rtol=1e-15
            )
        self.assertEqual(np.count_nonzero(target), np.count_nonzero(target[entries]))


class FebioAgreementTests(unittest.TestCase):
    def test_shell_patch_boundary_follows_the_map(self):
        ref, model = load("sh_annulus_map")
        results = run(build_system(model, device=DEVICE))
        # FEBio 4.13.0 at e4df3f8 takes 5 equilibrium iterations in each of the 10 steps.
        self.assertEqual([s.iterations for s in results.states[1:]], [5] * 10)
        items, logged, _ = record(ref, "ux")
        nodes = model.mesh.node_index(items)
        u = np.stack([s.displacement[nodes] for s in results.states])
        self.assertEqual(u.shape, logged.shape)
        self.assertLess(abs(u - logged).max() / abs(logged).max(), 1e-10)
        # The boundary is where the map put it at the end time.
        edge = model.mesh.node_set_indices("annulus")
        want = np.column_stack([model.node_data(f"annulus_d{a}").value[:, 0] for a in "xyz"])
        np.testing.assert_allclose(results.states[-1].displacement[edge], want, rtol=0, atol=1e-14)
        _, logged, _ = record(ref, "sx")
        stress = np.stack([s.stress["Part1"] for s in results.states])
        self.assertLess(abs(stress - logged).max() / abs(logged).max(), 1e-10)


class CoverageTests(unittest.TestCase):
    def test_report(self):
        _, model = load("sh_annulus_map")
        report = inspect_model(model)
        self.assertTrue(report.runnable, report.table())
        table = report.table()
        self.assertIn("NodeData, scalar", table)
        self.assertIn("one value per node, from a NodeData map", table)

    def test_general_math_expression_is_refused(self):
        _, model = load("sh_annulus_map")
        bc(model, "annulus_x").child("value").value = "0.5*annulus_dx"
        report = inspect_model(model)
        self.assertFalse(report.runnable)
        self.assertIn("only a number or the name of a nodal map", report.table())


if __name__ == "__main__":
    unittest.main()
