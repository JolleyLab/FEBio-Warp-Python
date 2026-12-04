# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A part list where a <SurfacePair> expects a surface.

FEBio (our reading of FEBModel::Part::FindSurface, FEBModel::BuildPart and
FEMesh::DomainBoundary at e4df3f8, version 4.13.0)
    <primary>@part_list:Name</primary> makes a surface called Name, the
    boundary of the parts of the list: every face of their elements that no
    other element has, or that only an element outside the list has. A shell
    element is its own one face, a truss has none. The surface is one of the
    mesh from then on, so a log request can name it.
    model.Mesh.part_list_boundary and add_part_list_surfaces have the source.

Checked against the pinned build (FEBio 4.13.0 from source at e4df3f8, GCC
11.5, no MKL, skyline, one thread; November 30, 2026):

    facets     FEBio writes its surfaces to the plot file. For two hex8
               blocks as two lists (`bk_contact_potential_patch` with its
               pair changed to "@part_list:up" and "@part_list:low") the
               facets FEBio wrote are FEBIO_UP and FEBIO_LOW below, and for
               the shell of `vl_fold_truss_chords` as a list they are those
               of its own surface `leaflet`. Compared exactly: they are
               integers, in FEBio's order.
    results    `vl_fold_truss_chords` with its pair as
               "@part_list:skin" (the list of Leaflet) and its contact area
               logged for the surface `skin`: FEBio's log is that of the
               stored input, digit for digit. So the stored reference is
               FEBio's result for it, compared at the tolerances of the
               case (tests/test_truss_chordae.py): 1e-6 of the largest
               value, 1e-4 of the largest contact area.
    refusals   A list of truss parts alone stops FEBio ("Missing contact
               primary surface"), and so does a list that names a part the
               model does not have ("Failed building parts").

Observed beside it, and not part of this: with the pair on the list, a
`surface_data` request for `leaflet`, which nothing uses any more, stops
FEBio ("invalid value for attribute surface"); FEBio's log finds only the
surfaces that a load or an interface uses.
"""

import json
import pathlib
import tempfile
import unittest

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import FEBIO_4_13
from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.io import read_feb, write_feb
from febio_warp.model import ElementBlock, Mesh, Record, Surface

wp.config.quiet = True

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"

# Node IDs of the facets FEBio 4.13.0 (e4df3f8) wrote to its plot file for the
# lists `up` (PartUpper, 4 hex8) and `low` (PartLower, 9 hex8).
FEBIO_UP = [[33, 34, 43, 42], [36, 33, 42, 45], [33, 36, 37, 34], [42, 43, 46, 45], [34, 35, 44, 43], [35, 38, 47, 44],
            [34, 37, 38, 35], [43, 44, 47, 46], [40, 39, 48, 49], [39, 36, 45, 48], [36, 39, 40, 37], [45, 46, 49, 48],
            [38, 41, 50, 47], [41, 40, 49, 50], [37, 40, 41, 38], [46, 47, 50, 49]]  # fmt: skip
FEBIO_LOW = [[1, 2, 18, 17], [5, 1, 17, 21], [1, 5, 6, 2], [17, 18, 22, 21], [2, 3, 19, 18], [2, 6, 7, 3],
             [18, 19, 23, 22], [3, 4, 20, 19], [4, 8, 24, 20], [3, 7, 8, 4], [19, 20, 24, 23], [9, 5, 21, 25],
             [5, 9, 10, 6], [21, 22, 26, 25], [6, 10, 11, 7], [22, 23, 27, 26], [8, 12, 28, 24], [7, 11, 12, 8],
             [23, 24, 28, 27], [14, 13, 29, 30], [13, 9, 25, 29], [9, 13, 14, 10], [25, 26, 30, 29], [15, 14, 30, 31],
             [10, 14, 15, 11], [26, 27, 31, 30], [12, 16, 32, 28], [16, 15, 31, 32], [11, 15, 16, 12],
             [27, 28, 32, 31]]  # fmt: skip


def read_text(text):
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / "generated.feb"
        path.write_text(text)
        return read_feb(path)


def blocks_as_lists():
    """`bk_contact_potential_patch` with its surface pair on two part lists."""
    text = (CASES / "inputs" / "bk_contact_potential_patch.feb").read_text()
    pair = "\t\t\t<primary>primary</primary>\n\t\t\t<secondary>secondary</secondary>\n"
    assert pair in text
    text = text.replace(pair, "\t\t\t<primary>@part_list:up</primary>\n\t\t\t<secondary>@part_list:low</secondary>\n")
    lists = '\t\t<PartList name="up">PartUpper</PartList>\n\t\t<PartList name="low">PartLower</PartList>\n'
    return read_text(text.replace('\t\t<SurfacePair name="pair">', lists + '\t\t<SurfacePair name="pair">'))


def fold(parts="Leaflet", area="skin", extra=""):
    """`vl_fold_truss_chords` with its self-contact pair on the part list
    `skin` and its contact area logged for the surface named `area`."""
    text = (CASES / "inputs" / "vl_fold_truss_chords.feb").read_text()
    pair = "\t\t\t<primary>leaflet</primary>\n\t\t\t<secondary>leaflet</secondary>\n"
    assert pair in text
    text = text.replace(pair, pair.replace("leaflet", "@part_list:skin"))
    lists = f'\t\t<PartList name="skin">{parts}</PartList>\n' + extra
    text = text.replace('\t\t<SurfacePair name="self">', lists + '\t\t<SurfacePair name="self">')
    return read_text(text.replace('surface="leaflet"/>', f'surface="{area}"/>'))


def hexes(*parts):
    """Unit cubes stacked along z, one per name given, each a part of its own;
    then a mesh of them. Cube k has nodes 4k ... 4k + 7."""
    count = len(parts)
    nodes = np.array([[x, y, z] for z in range(count + 1) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))], dtype=float)
    blocks = [
        ElementBlock(name, "hex8", np.arange(4 * k, 4 * k + 8, dtype=np.int32)[None], np.array([k + 1], dtype=np.int32))
        for k, name in enumerate(parts)
    ]
    return Mesh(nodes=nodes, node_ids=np.arange(1, len(nodes) + 1, dtype=np.int32), blocks=blocks)


def add_list(mesh, name, parts):
    mesh.add_part_list(name, parts)


def outward(mesh, surface):
    """Dot product of each facet's normal with the direction from the centre
    of the mesh's nodes to the facet: positive for a facet that points out."""
    centre = mesh.nodes.mean(axis=0)
    out = []
    for facet in surface.facets:
        x = mesh.nodes[facet]
        out.append(float(np.dot(np.cross(x[1] - x[0], x[2] - x[0]), x.mean(axis=0) - centre)))
    return np.array(out)


def facet_sets(surface):
    return sorted(tuple(sorted(f.tolist())) for f in surface.facets)


class BoundaryOfParts(unittest.TestCase):
    """The rule, on meshes small enough to count by hand."""

    def test_one_solid_part_of_two(self):
        """The face shared with a part outside the list is on the boundary."""
        mesh = hexes("A", "B")
        add_list(mesh, "a", "A")
        surface = mesh.part_list_boundary("a")
        self.assertEqual(surface.facet_types, ["quad4"] * 6)
        self.assertIn((4, 5, 6, 7), facet_sets(surface))
        self.assertTrue((outward(hexes("A"), surface) > 0).all())
        np.testing.assert_array_equal(surface.ids, np.arange(1, 7))
        self.assertEqual((surface.name, surface.part_list), ("a", "a"))

    def test_both_solid_parts(self):
        """The face between two parts of the list is not."""
        mesh = hexes("A", "B")
        add_list(mesh, "ab", "B, A")
        surface = mesh.part_list_boundary("ab")
        self.assertEqual(len(surface.facets), 10)
        self.assertNotIn((4, 5, 6, 7), facet_sets(surface))
        self.assertTrue((outward(mesh, surface) > 0).all())
        # Part by part in the order of the list: the five faces of B first.
        self.assertTrue(all(f.min() >= 4 for f in surface.facets[:5]))
        self.assertTrue(all(f.max() <= 7 for f in surface.facets[5:]))

    def test_faces_in_febio_order(self):
        """FEElement::GetFace for hex8: face 0 is nodes 1, 2, 6, 5 of the element."""
        mesh = hexes("A")
        add_list(mesh, "a", "A")
        np.testing.assert_array_equal(mesh.part_list_boundary("a").facets[0], [0, 1, 5, 4])
        np.testing.assert_array_equal(mesh.part_list_boundary("a").facets[4], [0, 3, 2, 1])

    def test_tet4_and_penta6_point_outward(self):
        nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]], dtype=float)
        ids = np.arange(1, 7, dtype=np.int32)
        one = np.array([1], dtype=np.int32)
        for febio_type, rows, quads in (("tet4", [0, 1, 2, 3], 0), ("penta6", [0, 1, 2, 3, 4, 5], 3)):
            block = ElementBlock("P", febio_type, np.array([rows], dtype=np.int32), one)
            mesh = Mesh(nodes=nodes[rows], node_ids=ids[: len(rows)], blocks=[block])
            add_list(mesh, "p", "P")
            surface = mesh.part_list_boundary("p")
            self.assertEqual(surface.facet_types.count("quad4"), quads, febio_type)
            self.assertEqual(len(surface.facets), 4 if febio_type == "tet4" else 5)
            self.assertTrue((outward(mesh, surface) > 0).all(), febio_type)

    def test_a_shell_part_is_its_elements(self):
        """Each shell element is one facet, with its nodes in its order."""
        mesh = Mesh(
            nodes=np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0]], dtype=float),
            node_ids=np.arange(1, 6, dtype=np.int32),
            blocks=[
                ElementBlock("Q", "quad4", np.array([[0, 1, 2, 3]], dtype=np.int32), np.array([1], dtype=np.int32)),
                ElementBlock("T", "tri3", np.array([[4, 2, 1]], dtype=np.int32), np.array([2], dtype=np.int32)),
                ElementBlock("L", "line2", np.array([[0, 4]], dtype=np.int32), np.array([3], dtype=np.int32)),
            ],
        )
        add_list(mesh, "all", "T,L,Q")
        surface = mesh.part_list_boundary("all")
        self.assertEqual(surface.facet_types, ["tri3", "quad4"])
        np.testing.assert_array_equal(surface.facets[0], [4, 2, 1])
        np.testing.assert_array_equal(surface.facets[1], [0, 1, 2, 3])
        add_list(mesh, "truss", "L")
        self.assertEqual(mesh.part_list_boundary("truss").facets, [])

    def test_a_shell_on_a_solid(self):
        """The shell's face and the solid's face under it are each other's
        neighbor: with both parts in the list neither is on the boundary,
        with one part each keeps its own."""
        mesh = hexes("A")
        mesh.blocks.append(
            ElementBlock("Skin", "quad4", np.array([[4, 5, 6, 7]], dtype=np.int32), np.array([2], dtype=np.int32))
        )
        for name, parts, count in (("skin", "Skin", 1), ("solid", "A", 6), ("both", "A,Skin", 5)):
            add_list(mesh, name, parts)
            self.assertEqual(len(mesh.part_list_boundary(name).facets), count, name)
        self.assertNotIn((4, 5, 6, 7), facet_sets(mesh.part_list_boundary("both")))

    def test_what_is_not_there(self):
        mesh = hexes("A")
        add_list(mesh, "bad", "A,Nope")
        for name in ("bad", "none"):
            with self.assertRaises(KeyError, msg=name):
                mesh.part_list_boundary(name)


class SurfacesOfAPair(unittest.TestCase):
    def test_facets_are_febios(self):
        model = blocks_as_lists()
        mesh = model.mesh
        self.assertEqual(mesh.surface_pair("pair"), ("up", "low"))
        # After the surfaces of the input, in the order of the pair.
        self.assertEqual(list(mesh.surfaces), ["primary", "secondary", "up", "low"])
        for name, febio in (("up", FEBIO_UP), ("low", FEBIO_LOW)):
            np.testing.assert_array_equal(mesh.node_ids[np.array(mesh.surfaces[name].facets)], febio)
        self.assertTrue(inspect_model(model).runnable)

    def test_the_shell_of_the_fold(self):
        """What FEBio wrote for `skin` is what it wrote for `leaflet`."""
        mesh = fold().mesh
        skin, leaflet = mesh.surfaces["skin"], mesh.surfaces["leaflet"]
        self.assertEqual(skin.facet_types, leaflet.facet_types)
        np.testing.assert_array_equal(np.array(skin.facets), np.array(leaflet.facets))
        # Trusses in the list add nothing, in any place.
        again = fold("Chords , Leaflet,FlapChord").mesh.surfaces["skin"]
        np.testing.assert_array_equal(np.array(again.facets), np.array(leaflet.facets))

    def test_a_surface_with_the_name_of_the_list_is_used(self):
        """FEBModel::Part::FindSurface looks for a surface of the list's name
        before it makes one. Here the list is of the trusses, and the pair
        gets the surface `leaflet` all the same."""
        text = (CASES / "inputs" / "vl_fold_truss_chords.feb").read_text()
        pair = "\t\t\t<primary>leaflet</primary>\n\t\t\t<secondary>leaflet</secondary>\n"
        text = text.replace(pair, pair.replace("leaflet", "@part_list:leaflet"))
        lists = '\t\t<PartList name="leaflet">Chords</PartList>\n'
        model = read_text(text.replace('\t\t<SurfacePair name="self">', lists + '\t\t<SurfacePair name="self">'))
        self.assertEqual(model.mesh.surface_pair("self"), ("leaflet", "leaflet"))
        self.assertIsNone(model.mesh.surfaces["leaflet"].part_list)
        self.assertEqual(len(model.mesh.surfaces["leaflet"].facets), 54)
        self.assertTrue(inspect_model(model).runnable)

    def test_written_back_as_the_list(self):
        model = fold()
        self.assertIn("skin", model.mesh.surfaces)
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "again.feb"
            write_feb(model, path)
            text = path.read_text()
            again = read_feb(path)
        self.assertNotIn('<Surface name="skin">', text)
        self.assertIn("<primary>@part_list:skin</primary>", text)
        self.assertTrue(model.equals(again))
        np.testing.assert_array_equal(
            np.array(again.mesh.surfaces["skin"].facets), np.array(model.mesh.surfaces["skin"].facets)
        )

    def test_a_list_defined_after_the_pair(self):
        """FEBio resolves the surfaces as it reads the pair, and stops:
        invalid value "@part_list:skin". Refused here by the reader."""
        text = (CASES / "inputs" / "vl_fold_truss_chords.feb").read_text()
        pair = "\t\t\t<primary>leaflet</primary>\n\t\t\t<secondary>leaflet</secondary>\n"
        text = text.replace(pair, pair.replace("<primary>leaflet", "<primary>@part_list:skin"))
        text = text.replace("\t</Mesh>", '\t\t<PartList name="skin">Leaflet</PartList>\n\t</Mesh>')
        model = read_text(text)
        (entry,) = [e for e in inspect_model(model).entries if e.status == "not yet supported"]
        self.assertEqual((entry.category, entry.febio_name), ("input", "Mesh/SurfacePair 'self'"))
        self.assertEqual(entry.note, "part list 'skin' is not defined before the pair")

    def test_added_in_code(self):
        mesh = hexes("A", "B")
        add_list(mesh, "a", "A")
        mesh.other.append(Record("SurfacePair", {"name": "p"}, children=[Record("primary", value="@part_list:a")]))
        mesh.other[-1].children.append(Record("secondary", value="given"))
        mesh.surfaces["given"] = Surface("given", ["quad4"], [np.array([8, 9, 10, 11], dtype=np.int32)], np.array([1]))
        self.assertEqual(
            mesh.surface_pair_problem("p"), "surface pair 'p': the surface of part list 'a' has not been made"
        )
        mesh.add_part_list_surfaces()
        self.assertEqual(mesh.surface_pair_problem("p"), "")
        self.assertEqual(len(mesh.surfaces["a"].facets), 6)
        self.assertIsNone(mesh.surface_pair("q"))

    def refusal(self, model):
        (entry,) = [
            e for e in inspect_model(model).entries if e.status == "not yet supported" and e.category == "contact"
        ]
        return entry.note

    def test_refusals(self):
        # A list of trusses alone: FEBio stops ("Missing contact primary surface").
        self.assertEqual(self.refusal(fold("Chords,FlapChord", area="pressure_face")), "surface 'skin' has no facets")
        # A part the model does not have: FEBio stops ("Failed building parts").
        self.assertEqual(
            self.refusal(fold("Leaflets", area="pressure_face")),
            "surface pair 'self': part list 'skin' names part 'Leaflets', which is not in the model",
        )
        # A list the model does not have.
        model = fold(area="pressure_face")
        del model.mesh.part_lists["skin"]
        del model.mesh.surfaces["skin"]
        self.assertEqual(self.refusal(model), "surface pair 'self': part list 'skin' is not in the model")
        # A surface or a pair the model does not have, as before.
        model = fold()
        next(r for r in model.mesh.other if r.tag == "SurfacePair").child("primary").value = "nowhere"
        self.assertEqual(self.refusal(model), "surface pair 'self': surface 'nowhere' is not in the model")
        model.contact[0].attrs["surface_pair"] = "nowhere"
        self.assertEqual(self.refusal(model), "surface pair 'nowhere' is not in the model")


class ContactOnAPartList(unittest.TestCase):
    def test_the_system_has_the_contact_points_of_the_surface(self):
        """Contact on the list and on the surface of the same facets: the
        same interface, read from the systems (no run in the quick tier,
        since the flaps of this case meet only after 30 steps)."""
        on_list = build_system(fold(), device=DEVICE, **FEBIO_4_13)
        on_surface = build_system(read_feb(CASES / "inputs" / "vl_fold_truss_chords.feb"), device=DEVICE, **FEBIO_4_13)
        self.assertTrue(on_list.report.runnable)

        def contact(system):
            (term,) = [t for t in system.all_terms if getattr(t, "element_type", "") == "contact"]
            return term

        a, b = contact(on_list), contact(on_surface)
        self.assertEqual((a.surface_names, b.surface_names), (["skin"], ["leaflet"]))
        self.assertEqual(len(a.surface_facets), 1)
        for x, y in zip(a.surface_facets[0], b.surface_facets[0]):
            np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(a._point_facet, b._point_facet)
        self.assertGreater(len(a._point_facet), 54)

    @comprehensive_tier("contact on a part list against FEBio: 60 dynamic steps with self-contact, 7 s on CPU")
    def test_against_febio(self):
        """With FEBio's value in every area of choice; the contact area is
        that of the surface made from the list."""
        ref = json.loads((CASES / "febio" / "vl_fold_truss_chords.json").read_text())
        model = fold()
        results = run(build_system(model, device=DEVICE, **FEBIO_4_13))

        def record(name, k=0):
            found = [r for r in ref["records"] if name in r["data"]]
            return found[k]["items"], np.array(found[k]["values"])

        items, values = record("ux")
        mine = np.stack([s.displacement[model.mesh.node_index(items)] for s in results.states])
        np.testing.assert_allclose(mine, values, rtol=0, atol=1e-6 * abs(values).max())
        for k, part in enumerate(("Chords", "FlapChord")):
            _, values = record("sx", k)
            mine = np.stack([s.stress[part] for s in results.states])
            np.testing.assert_allclose(mine, values, rtol=0, atol=1e-6 * abs(values).max())
        _, area = record("contact area")
        self.assertGreater(area[-1].min(), 1.0)  # the flaps meet: the interface acts
        mine = np.array([s.surface["skin"]["contact area"] for s in results.states])
        np.testing.assert_allclose(mine, area[:, 0, 0], rtol=0, atol=1e-4 * area.max())


if __name__ == "__main__":
    unittest.main()
