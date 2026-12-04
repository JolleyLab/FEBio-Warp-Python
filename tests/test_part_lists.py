# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Part lists: <PartList> of the mesh, named as "@part_list:Name".

FEBio (our reading of FEBioXML/FEBioMeshSection4.cpp, FEBModel.cpp and
FEModelBuilder.cpp at e4df3f8, version 4.13.0)
    <PartList name="N">A,B</PartList> is cut at the commas, each name
    trimmed. FEBio makes of it an element set whose name is "@part_list:N",
    prefix included, holding the elements of the parts in the order of the
    list, with those parts as its domains. An `elem_set` attribute finds it
    by that full name; a node set attribute takes its nodes; a <SurfacePair>
    takes the boundary of its parts as a surface (tests/test_part_list_surfaces.py).

Every input here is generated from `vl_fold_truss_chords` of
references/small_problems (a folded leaflet with self-contact, pressure and
two truss parts, Chords and FlapChord, in a dynamic step), whose two mass
damping loads on the truss parts are replaced by one load on a part list.

Observed with the pinned build (FEBio 4.13.0 from source at e4df3f8, GCC
11.5, no MKL, skyline, one thread; November 30, 2026), on these same
generated inputs. No test relies on the observations but the first; the
others say what FEBio does. The code follows FEBio in all of them but the
three marked REFUSED, a name in a list that is not a part: FEBio's source
asserts on it (FEBModel::BuildPart) and a build without assertions goes on
in silence, with a load that misses a part or lands on every part
(docs/design/deviations.md, row 8g):

    the list "Chords,FlapChord"            FEBio's log is that of the stored
                                           input, digit for digit: so the
                                           stored reference serves the list
    the same with spaces, tabs, line ends  the same log
      and the parts in the other order
    "Chords,FlapChord," and                the same log
      "Chords,FlapChord,Chords"
    a list of Chords alone                 the log of elem_set="Chords"
    "Chords,FlapChords" (no such part)     FEBio RUNS, and gives the log of
                                           the list of Chords alone: the
                                           name is left out without a word.
                                           REFUSED here
    "Nope, Nada" (no part of the model)    FEBio runs, and gives the log of
                                           the same load without `elem_set`:
                                           the load is on every part.
                                           REFUSED here
    a sound load and a second list that    FEBio runs, the same log as the
      names a part the model lacks         first row. REFUSED here
    elem_set="@part_list:other", no list   FEBio stops: invalid value for
                                           attribute "elem_set"
    elem_set="both", the list's bare name  FEBio stops, the same message
    an empty list                          FEBio stops: unrecognized tag
    two lists of one name                  FEBio stops: "was already defined"

Tolerances. A list and its expansion give the same loads on the same parts,
so two runs agree to round-off: 1e-10 of the largest value (on CUDA the sums
of an assembly can be accumulated in another order). Against FEBio: 1e-6, the
tolerance of the case (tests/test_truss_chordae.py, which has its measure),
since two converged solutions agree to the Newton tolerance.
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
from febio_warp.io.xplt import plot_file_from_results
from febio_warp.loads import body_load, mass_damping
from febio_warp.model import Mesh
from febio_warp.output.logdata import log_records

wp.config.quiet = True

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
CASE = "vl_fold_truss_chords"

# The two loads of the stored input that a list replaces.
PER_PART = """		<body_load elem_set="Chords" type="mass damping">
			<C>3000</C>
		</body_load>
		<body_load elem_set="FlapChord" type="mass damping">
			<C>3000</C>
		</body_load>
"""
ONE_LOAD = """		<body_load elem_set="{elem_set}" type="mass damping">
			<C>3000</C>
		</body_load>
"""
PAIR = '\t\t<SurfacePair name="self">'  # part lists are written before it, as FEBio Studio does

BOTH = '<PartList name="both">Chords,FlapChord</PartList>'


def generated(lists="", elem_set="@part_list:both", output=""):
    """The stored input with one mass damping load on `elem_set` in place of
    its two loads on Chords and FlapChord, and the <PartList> lines given.
    `output` is added to its <logfile>. With `elem_set=None` the input is the
    stored one but for the lists."""
    text = (CASES / "inputs" / f"{CASE}.feb").read_text()
    assert PER_PART in text and PAIR in text
    if elem_set is not None:
        text = text.replace(PER_PART, ONE_LOAD.format(elem_set=elem_set))
    text = text.replace(PAIR, "".join(f"\t\t{line}\n" for line in lists.splitlines()) + PAIR)
    text = text.replace("\t\t</logfile>", output + "\t\t</logfile>")
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / "generated.feb"
        path.write_text(text)
        return read_feb(path)


def refusals(model):
    return [e for e in inspect_model(model).entries if e.status == "not yet supported"]


def damped(model):
    """{part: C} of the truss parts."""
    by_part = mass_damping.damping_by_part(model)
    return {name: by_part.get(name) for name in ("Chords", "FlapChord")}


class ReadingAPartList(unittest.TestCase):
    """What a list holds: FEBio's cut at commas, the order, the element set."""

    def test_names_as_written(self):
        mesh = generated(BOTH).mesh
        self.assertEqual(mesh.part_lists, {"both": ["Chords", "FlapChord"]})
        self.assertEqual([b.name for b in mesh.domain_list("both")], ["Chords", "FlapChord"])
        self.assertEqual(mesh.unknown_parts("both"), [])

    def test_whitespace_and_order(self):
        """Spaces, tabs and line ends around a name are dropped
        (XMLReader.cpp, listItem), and the order of the list is kept."""
        mesh = generated('<PartList name="both">\n\t FlapChord ,\n\tChords\t\n</PartList>').mesh
        self.assertEqual(mesh.part_lists["both"], ["FlapChord", "Chords"])
        chords, flap = mesh.block("Chords").ids, mesh.block("FlapChord").ids
        # FEElementSet::Create(FEDomainList&): part by part in the order of the list.
        np.testing.assert_array_equal(mesh.element_sets["@part_list:both"], np.concatenate([flap, chords]))

    def test_the_cut_at_commas(self):
        """Nothing follows a comma that ends the text; any other empty piece
        is a name, the empty one (XMLTag::value for a list of strings). A
        space inside a name is kept."""
        cut = Mesh.split_part_list
        self.assertEqual(cut("A,B,"), ["A", "B"])
        self.assertEqual(cut("A,,B"), ["A", "", "B"])
        self.assertEqual(cut("A,B, "), ["A", "B", ""])
        self.assertEqual(cut(" Part one ,Part2"), ["Part one", "Part2"])
        self.assertEqual(cut("A"), ["A"])
        self.assertEqual(cut(""), [])
        self.assertEqual(cut(None), [])

    def test_a_name_that_reads_as_a_number(self):
        mesh = generated('<PartList name="numbers">1, 2</PartList>', elem_set=None).mesh
        self.assertEqual(mesh.part_lists["numbers"], ["1", "2"])

    def test_a_part_named_twice_is_held_once(self):
        """FEDomainList::AddDomain leaves out a domain it already holds."""
        mesh = generated('<PartList name="both">Chords,FlapChord,Chords</PartList>').mesh
        self.assertEqual(mesh.part_lists["both"], ["Chords", "FlapChord", "Chords"])
        self.assertEqual([b.name for b in mesh.domain_list("both")], ["Chords", "FlapChord"])
        self.assertEqual(len(mesh.element_sets["@part_list:both"]), 4)

    def test_the_element_set_is_one_of_the_mesh(self):
        """FEBio's element set of a list has the prefix in its name and is
        found by plain lookup (FEMesh::FindElementSet): the list is not
        reached by its bare name, and a part or an <ElementSet> is not
        reached with the prefix. It comes after the sets of the input."""
        mesh = generated(BOTH, elem_set=None).mesh
        mesh.element_sets["some"] = np.array([3, 4], dtype=np.int32)
        self.assertEqual(list(mesh.element_sets)[0], "@part_list:both")
        np.testing.assert_array_equal(mesh.find_element_set("Chords"), mesh.block("Chords").ids)
        np.testing.assert_array_equal(mesh.find_element_set("some"), [3, 4])
        np.testing.assert_array_equal(
            mesh.find_element_set("@part_list:both"),
            np.concatenate([mesh.block("Chords").ids, mesh.block("FlapChord").ids]),
        )
        for name in ("both", "@part_list:Chords", "@part_list:some", "@part_list:"):
            with self.assertRaises(KeyError, msg=name):
                mesh.find_element_set(name)

    def test_added_in_code(self):
        """`add_part_list` is the reader's own route, with FEBio's two
        refusals as errors."""
        mesh = generated(elem_set=None).mesh
        mesh.add_part_list("chords", " FlapChord , Chords ")
        mesh.add_part_list("leaf", ["Leaflet"])
        self.assertEqual(mesh.part_lists, {"chords": ["FlapChord", "Chords"], "leaf": ["Leaflet"]})
        np.testing.assert_array_equal(mesh.element_sets["@part_list:leaf"], mesh.block("Leaflet").ids)
        with self.assertRaisesRegex(ValueError, "'leaf' was already defined"):
            mesh.add_part_list("leaf", "Chords")
        with self.assertRaisesRegex(ValueError, "'empty' names no part"):
            mesh.add_part_list("empty", "")
        with self.assertRaises(KeyError):
            mesh.domain_list("none")

    def test_nodes_of_a_list(self):
        """ "@part_list:Name" where a node set is expected: the nodes of the
        elements of the list, once each (FEModelBuilder::FindNodeSet)."""
        mesh = generated(BOTH + '\n<PartList name="one">FlapChord</PartList>').mesh
        chords, flap = mesh.block("Chords").connectivity, mesh.block("FlapChord").connectivity
        np.testing.assert_array_equal(
            mesh.node_set_indices("@part_list:both"), np.unique(np.concatenate([chords.ravel(), flap.ravel()]))
        )
        np.testing.assert_array_equal(mesh.node_set_indices("@part_list:one"), np.unique(flap))
        np.testing.assert_array_equal(
            mesh.node_set_indices("@part_list:one"), mesh.node_set_indices("@elem_set:FlapChord")
        )
        with self.assertRaises(KeyError):
            mesh.node_set_indices("@part_list:none")

    def test_nodes_of_a_named_element_set(self):
        """ "@elem_set:Name" for an <ElementSet> that is not a part."""
        mesh = generated(elem_set=None).mesh
        leaflet = mesh.block("Leaflet")
        mesh.element_sets["two"] = leaflet.ids[[0, 5]]
        np.testing.assert_array_equal(mesh.node_set_indices("@elem_set:two"), np.unique(leaflet.connectivity[[0, 5]]))
        mesh.element_sets["bad"] = np.array([10**6], dtype=np.int32)
        for name in ("@elem_set:bad", "@elem_set:none"):
            with self.assertRaises(KeyError, msg=name):
                mesh.node_set_indices(name)

    def test_written_back(self):
        """The list is written, not the element set made of it."""
        model = generated('<PartList name="both"> FlapChord , Chords </PartList>')
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "again.feb"
            write_feb(model, path)
            text = path.read_text()
            again = read_feb(path)
        self.assertIn('<PartList name="both">FlapChord,Chords</PartList>', text)
        self.assertNotIn("<ElementSet", text)
        self.assertLess(text.index("<PartList"), text.index("<SurfacePair"))
        self.assertTrue(model.equals(again))
        self.assertEqual(again.loads[-1].attrs["elem_set"], "@part_list:both")
        self.assertEqual(damped(again), {"Chords": 3000.0, "FlapChord": 3000.0})


class BodyLoadOnAPartList(unittest.TestCase):
    """The parts a body load on a list acts on, and the coverage report."""

    def load_entry(self, model):
        return [e for e in inspect_model(model).entries if e.febio_name == "mass damping"][-1]

    def test_the_parts_of_the_list(self):
        model = generated(BOTH)
        self.assertTrue(inspect_model(model).runnable)
        self.assertEqual(damped(model), {"Chords": 3000.0, "FlapChord": 3000.0})
        # The same parts as the stored input, with its two loads.
        self.assertEqual(mass_damping.damping_by_part(model), mass_damping.damping_by_part(generated(elem_set=None)))
        self.assertNotIn("part list", self.load_entry(model).note)

    def test_order_and_whitespace_do_not_matter(self):
        for text in (" FlapChord ,\tChords ", "Chords,FlapChord,", "Chords,FlapChord,Chords"):
            model = generated(f'<PartList name="both">{text}</PartList>')
            self.assertEqual(refusals(model), [], text)
            self.assertEqual(body_load.parts_of(model.loads[-1], model), ["Chords", "FlapChord"], text)

    def test_a_list_of_one_part_is_the_part(self):
        listed = generated('<PartList name="both">Chords</PartList>')
        named = generated(elem_set="Chords")
        self.assertEqual(damped(listed), {"Chords": 3000.0, "FlapChord": None})
        self.assertEqual(mass_damping.damping_loads(listed), mass_damping.damping_loads(named))
        self.assertEqual(body_load.element_set_note(listed.loads[-1], listed), "")

    def test_a_list_that_is_not_in_the_model(self):
        """FEBio stops: invalid value for attribute "elem_set"."""
        model = generated('<PartList name="other">Chords,FlapChord</PartList>')
        (entry,) = refusals(model)
        self.assertEqual((entry.category, entry.febio_name), ("load", "mass damping"))
        self.assertEqual(entry.note, "part list 'both' is not in the model")

    def test_a_list_is_not_reached_by_its_bare_name(self):
        """FEBio stops, with the same message."""
        (entry,) = refusals(generated(BOTH, elem_set="both"))
        self.assertIn("element set 'both' is not in the model", entry.note)
        self.assertIn('"@part_list:both"', entry.note)

    def unknown_part_entries(self, model):
        entries = refusals(model)
        self.assertEqual([(e.category, e.febio_name) for e in entries], [("mesh", "PartList")])
        return entries[0]

    def test_a_part_that_is_not_in_the_model(self):
        """FEBio leaves the name out without a message and runs with the
        load on Chords alone (head of this file). Refused here: the mesh
        holds what FEBio would, and the coverage report names the list and
        the part; the load's own note says what FEBio would have done."""
        model = generated('<PartList name="both">Chords,FlapChords</PartList>')
        entry = self.unknown_part_entries(model)
        self.assertEqual(entry.where, "part list both")
        self.assertIn("part list 'both' names 'FlapChords', not a part of the model", entry.note)
        self.assertIn("correct the list", entry.note)
        self.assertIn("in FEBio the load acts on the other parts only", self.load_entry(model).note)
        with self.assertRaises(RuntimeError) as raised:
            build_system(model, device=DEVICE)
        self.assertIn("FlapChords", str(raised.exception))
        # What FEBio makes of the list, which is why it must not run.
        self.assertEqual(model.mesh.unknown_parts("both"), ["FlapChords"])
        np.testing.assert_array_equal(model.mesh.element_sets["@part_list:both"], model.mesh.block("Chords").ids)
        self.assertEqual(damped(model), {"Chords": 3000.0, "FlapChord": None})

    def test_an_empty_name_is_left_out(self):
        """As FEBio leaves it out. It is no misspelt part, and a comma
        before the line break that ends a list gives one: FEBio's reader
        does not trim the text of a tag (XMLReader::ReadValue)."""
        for text in ("Chords,,FlapChord", "\n\tChords,\n\tFlapChord,\n"):
            model = generated(f'<PartList name="both">{text}</PartList>')
            self.assertEqual(refusals(model), [], text)
            self.assertEqual(model.mesh.unknown_parts("both"), [""], text)
            self.assertEqual(damped(model), {"Chords": 3000.0, "FlapChord": 3000.0}, text)
            self.assertNotIn("part list", self.load_entry(model).note)

    def test_a_list_of_empty_names_only(self):
        """No part is left, and in FEBio the load would be on every part."""
        model = generated('<PartList name="both">,\n</PartList>')
        self.assertIn("part list 'both' names no part of the model", self.unknown_part_entries(model).note)
        self.assertIn("in FEBio the load acts on every part", self.load_entry(model).note)

    def test_a_list_without_a_part_of_the_model(self):
        """In FEBio the element set then has no domain, and FEBodyLoad::Init
        takes every domain, as for a load without an element set. Seen in
        FEBio 4.13.0: the log for this input is that of the same load
        without `elem_set`. Refused here; `parts_of` gives FEBio's answer,
        and the load's note says it."""
        model = generated('<PartList name="both">Nope, Nada</PartList>')
        self.assertIn("names 'Nope', 'Nada', not a part of the model", self.unknown_part_entries(model).note)
        self.assertEqual(len(model.mesh.element_sets["@part_list:both"]), 0)
        self.assertEqual(body_load.parts_of(model.loads[-1], model), ["Leaflet", "Chords", "FlapChord"])
        self.assertIn("in FEBio the load acts on every part", self.load_entry(model).note)

    def test_a_list_with_an_unknown_part_that_nothing_uses(self):
        """FEBio runs it. Refused here all the same: the list is wrong
        whatever comes to use it, and FEBio's source asserts on it."""
        model = generated(BOTH + '\n<PartList name="spare">Leaflet, Nope</PartList>')
        self.assertEqual(self.unknown_part_entries(model).where, "part list spare")

    def test_an_empty_list(self):
        """FEBio stops reading: unrecognized tag."""
        entries = refusals(generated('<PartList name="both"></PartList>'))
        self.assertEqual((entries[0].category, entries[0].note), ("input", "part list 'both' names no part"))
        self.assertEqual(entries[1].note, "part list 'both' is not in the model")

    def test_a_list_defined_twice(self):
        """FEBio stops reading: "An part list with name "both" was already
        defined". The first definition is the one kept here."""
        model = generated(BOTH + '\n<PartList name="both">Chords</PartList>')
        (entry,) = refusals(model)
        self.assertEqual((entry.category, entry.note), ("input", "a part list with name 'both' was already defined"))
        self.assertEqual(model.mesh.part_lists["both"], ["Chords", "FlapChord"])

    def test_log_data_of_a_list(self):
        """`elem_set` of a log record: the elements of the list, part by
        part in its order."""
        line = '\t\t\t<element_data data="sx" delim="," elem_set="@part_list:{}"/>\n'
        model = generated(
            '<PartList name="both">FlapChord,Chords</PartList>', output=line.format("both") + line.format("none")
        )
        found, missing = log_records(model)[-2:]
        mesh = model.mesh
        np.testing.assert_array_equal(
            found.items, np.concatenate([mesh.block("FlapChord").ids, mesh.block("Chords").ids])
        )
        self.assertFalse(found.problem)
        self.assertIn("'@part_list:none' not found", missing.problem)


class ListAndExpansion(unittest.TestCase):
    """A load on a list and the same load on each of its parts give the same
    system, and so the same run."""

    STEPS = 8

    def histories(self, model, steps=None, **choices):
        if steps:
            model.steps[0].control.set("time_steps", steps)
        results = run(build_system(model, device=DEVICE, **choices))
        return (
            np.stack([s.displacement for s in results.states]),
            np.stack([s.stress["Chords"] for s in results.states]),
            np.stack([s.stress["FlapChord"] for s in results.states]),
        )

    def assert_same(self, a, b):
        for x, y in zip(a, b):
            np.testing.assert_allclose(x, y, rtol=0, atol=1e-10 * abs(y).max())

    def test_a_list_and_its_expansion(self):
        expansion = self.histories(generated(elem_set=None), self.STEPS)
        self.assert_same(self.histories(generated(BOTH), self.STEPS), expansion)
        other_order = generated('<PartList name="both">\n\tFlapChord ,\n\tChords,\n</PartList>')
        self.assert_same(self.histories(other_order, self.STEPS), expansion)

    def test_a_list_of_one_part_and_the_part(self):
        listed = self.histories(generated('<PartList name="both">Chords</PartList>'), self.STEPS)
        self.assert_same(listed, self.histories(generated(elem_set="Chords"), self.STEPS))
        # The check above can fail: the load on FlapChord, which this list
        # leaves out, moves the flap chord's stress in the fourth digit
        # within these steps.
        both = self.histories(generated(BOTH), self.STEPS)
        self.assertGreater(abs(listed[2] - both[2]).max(), 1e-4 * abs(both[2]).max())

    def test_the_element_set_of_the_plot_file(self):
        """FEBio writes the element set it makes of a part list to its plot
        file, after the parts and under the full name. Seen in the file of
        the pinned build for this input: Leaflet (54 elements), Chords (3),
        FlapChord (1), then "@part_list:both" (4)."""
        model = generated(BOTH)
        model.steps[0].control.set("time_steps", 1)
        plot = plot_file_from_results(model, run(build_system(model, device=DEVICE)))
        self.assertEqual(
            [(number, name, len(items)) for number, name, items in plot.element_sets],
            [(1, "Leaflet", 54), (2, "Chords", 3), (3, "FlapChord", 1), (4, "@part_list:both", 4)],
        )
        mesh = model.mesh
        np.testing.assert_array_equal(
            plot.element_sets[3][2], np.concatenate([mesh.block("Chords").ids, mesh.block("FlapChord").ids])
        )

    @comprehensive_tier("a load on a part list against FEBio: 60 dynamic steps with self-contact, 7 s on CPU")
    def test_against_febio(self):
        """FEBio's log for the generated input is that of the stored one
        (head of this file), so the stored reference is FEBio's result for
        the list. With FEBio's value in every area of choice."""
        ref = json.loads((CASES / "febio" / f"{CASE}.json").read_text())
        model = generated('<PartList name="both">\n\tFlapChord ,\n\tChords\n</PartList>')
        u, chords, flap = self.histories(model, **FEBIO_4_13)

        def record(name, k):
            found = [r for r in ref["records"] if name in r["data"]]
            return found[k]["items"], np.array(found[k]["values"])

        items, values = record("ux", 0)
        mine = u[:, model.mesh.node_index(items)]
        np.testing.assert_allclose(mine, values, rtol=0, atol=1e-6 * abs(values).max())
        for mine, k in ((chords, 0), (flap, 1)):
            _, values = record("sx", k)
            np.testing.assert_allclose(mine, values, rtol=0, atol=1e-6 * abs(values).max())


if __name__ == "__main__":
    unittest.main()
