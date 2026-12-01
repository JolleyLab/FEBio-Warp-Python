# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Edges of the mesh as ordered segments.

DRAFT (shape enforcement, November 2026). FEBio's line constraints ("slide-line",
"tied-line") act between two <Edge> items, and need each as segments, not as
a set of nodes. Mesh.edge returns them; the reader and the writer carry the
<Edge> element unchanged, as before.

No Warp here: this is the model layer.
"""

import pathlib
import tempfile
import unittest

import numpy as np

from febio_warp.analysis.steps import inspect_model
from febio_warp.io import read_feb, write_feb

ROOT = pathlib.Path(__file__).resolve().parents[1]

# Six nodes with IDs that are not 1..N and not in order, one quad4 shell, and
# two edges: a chain of two segments written against its geometric order, and
# one with a three-node segment.
DECK = """<?xml version="1.0" encoding="ISO-8859-1"?>
<febio_spec version="4.0">
	<Module type="solid"/>
	<Control><analysis>STATIC</analysis><time_steps>1</time_steps><step_size>1</step_size></Control>
	<Material><material id="1" name="m" type="neo-Hookean"><E>1</E><v>0.3</v></material></Material>
	<Mesh>
		<Nodes name="Object1">
			<node id="10">0,0,0</node>
			<node id="40">1,0,0</node>
			<node id="20">1,1,0</node>
			<node id="30">0,1,0</node>
			<node id="7">0.5,2,0</node>
			<node id="8">1,2,0</node>
		</Nodes>
		<Elements type="quad4" name="Part1"><elem id="1">10,40,20,30</elem></Elements>
		<Edge name="free">
			<line2 id="1">20,30</line2>
			<line2 id="2">40,20</line2>
		</Edge>
		<Edge name="curved">
			<line3 id="1">30,8,7</line3>
		</Edge>
		<NodeSet name="all">10,40,20,30</NodeSet>
	</Mesh>
	<MeshDomains><ShellDomain name="Part1" mat="m"><shell_thickness>0.1</shell_thickness></ShellDomain></MeshDomains>
</febio_spec>
"""


class EdgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = pathlib.Path(self.tmp.name) / "edges.feb"
        self.path.write_text(DECK)
        self.model = read_feb(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_segments_in_file_order_as_node_indices(self):
        mesh = self.model.mesh
        self.assertEqual(mesh.edge_names(), ["free", "curved"])
        segments = mesh.edge("free")
        self.assertEqual(segments.dtype, np.int32)
        # Node IDs 20, 30 and 40 are rows 2, 3 and 1 of the node array.
        np.testing.assert_array_equal(segments, [[2, 3], [1, 2]])
        np.testing.assert_array_equal(mesh.node_ids[segments], [[20, 30], [40, 20]])

    def test_same_nodes_as_the_node_set_form(self):
        mesh = self.model.mesh
        np.testing.assert_array_equal(np.unique(mesh.edge("free")), mesh.node_set_indices("@edge:free"))

    def test_line3_and_unknown_names(self):
        with self.assertRaisesRegex(ValueError, "only line2"):
            self.model.mesh.edge("curved")
        with self.assertRaises(KeyError):
            self.model.mesh.edge("absent")

    def test_nodes_that_no_element_uses_are_fixed(self):
        # Nodes 7 and 8 of the deck belong to an edge and to no element.
        # FEBio excludes such nodes (FEMesh::RemoveIsolatedVertices); here
        # they keep an entry with every component fixed.
        from febio_warp.discretization.fields import FIXED, FREE, build_field_table, isolated_nodes

        mesh = self.model.mesh
        isolated = isolated_nodes(self.model)
        np.testing.assert_array_equal(np.sort(mesh.node_ids[isolated]), [7, 8])
        table = build_field_table(self.model)
        self.assertTrue((table.bc[table.entries_of("displacement", isolated)] == FIXED).all())
        used = mesh.node_index([10, 40, 20, 30])
        self.assertTrue((table.bc[table.entries_of("displacement", used)] == FREE).all())

    def test_round_trip(self):
        again_path = pathlib.Path(self.tmp.name) / "again.feb"
        write_feb(self.model, again_path)
        again = read_feb(again_path)
        self.assertTrue(self.model.equals(again))
        np.testing.assert_array_equal(again.mesh.edge("free"), self.model.mesh.edge("free"))

    def test_coverage_report(self):
        table = inspect_model(self.model).table()
        self.assertIn("2 line2 segments", table)
        self.assertIn("only line2 segments are read", table)

    def test_an_edge_written_by_febio_studio(self):
        # A user example stored with the repository: 1863 quad4 shells with named edges.
        deck = ROOT / "references/febio/originals/patchwarp/pressure_dynamic/patch.feb"
        mesh = read_feb(deck).mesh
        self.assertTrue(mesh.edge_names())
        for name in mesh.edge_names():
            segments = mesh.edge(name)
            self.assertEqual(segments.shape[1], 2)
            self.assertGreater(len(segments), 0)
            # Every segment is a side of some element of the mesh.
            sides = set()
            for b in mesh.blocks:
                c = b.connectivity
                for i in range(c.shape[1]):
                    for a, d in zip(c[:, i], c[:, (i + 1) % c.shape[1]]):
                        sides.add((min(a, d), max(a, d)))
            self.assertTrue(all((min(a, d), max(a, d)) in sides for a, d in segments), name)


if __name__ == "__main__":
    unittest.main()
