"""The outputs the open mitral closure input asks for, against FEBio's own
plot file and log data on a small case.

TEMPLATE (output registry, November 2026). The case is `vo_fold_with_chords`
of references/small_problems: a folded strip of quad4 shells in contact with
itself under the contact potential, with three springs in two discrete sets,
and the Output section of P2Prolapse_Mitral.feb (FEBio model repository,
project 134). The reference is FEBio 4.13.0 (source build at e4df3f8, no
MKL): its plot file, its log records and the data files its log records
name. The run here uses FEBio's form of the contact potential
(`contact="febio-4.13"`), since the comparison is with FEBio facet by facet.

What is covered, each on the device of the run (CPU and CUDA)

    plot file   the mesh section as FEBio lays it out (a line2 domain per
                discrete set after the parts, the discrete materials among
                the parts, an element set per discrete set), and every
                requested variable read back from the written file against
                FEBio's file
    D2          `reaction forces` (nodal) and `discrete element force` (on
                the discrete domains only)
    D3          `relative volume` and `shell thickness` (per element and
                node; the input's thickness at time zero), and J of a tet4
                part against its closed form
    D4          `contact gap` and `contact pressure` of the contact
                potential, facet by facet, and FEBio's contact area against
                its log; the same two of a `sliding-elastic` interface on
                `se_patch_to_target`; and suite problem co62 (two hex8
                blocks) against values of FEBio's plot file

Tolerances. FEBio's plot file is single precision, and the two solutions
agree to the convergence tolerance of the Newton iterations, not to
round-off (nodal displacements differ by 6e-8 of 1.8). A plot value is
therefore compared at 1e-6 of the largest value of its variable; the
differences measured are 1e-10 or less of that, since both files round the
same numbers to single precision.
"""

import hashlib
import json
import os
import pathlib
import tempfile
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.coverage import IMPLEMENTED
from febio_warp.io import read_feb, read_xplt, write_xplt
from febio_warp.model import Record

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
CASE = "vo_fold_with_chords"
SUITE = os.environ.get("FEBIO_TEST_SUITE")
#: Plot values: single precision, and two solutions converged separately.
PLOT_RTOL = 1e-6


def assert_plot_values(test, ours, febio, name):
    """Our value of a plot variable against FEBio's, at PLOT_RTOL of the
    largest value FEBio wrote for it."""
    test.assertEqual(ours.shape, febio.shape, name)
    scale = float(np.abs(febio).max())
    test.assertGreater(scale, 0.0, f"{name}: FEBio's values are all zero, so the comparison shows nothing")
    np.testing.assert_allclose(ours, febio, rtol=0.0, atol=PLOT_RTOL * scale, err_msg=name)


class ValveOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = json.loads((CASES / "febio" / f"{CASE}.json").read_text())
        deck = CASES / cls.ref["input"]
        assert hashlib.sha256(deck.read_bytes()).hexdigest() == cls.ref["input_sha256"]
        cls.model = read_feb(deck)
        cls.system = build_system(cls.model, device=DEVICE, contact="febio-4.13")
        cls.results = run(cls.system)
        cls.febio = read_xplt(CASES / "febio" / f"{CASE}.xplt")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = pathlib.Path(cls.tmp.name) / f"{CASE}.xplt"
        write_xplt(cls.model, cls.results, cls.path)
        cls.ours = read_xplt(cls.path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_mesh_section_is_laid_out_as_febio_lays_it_out(self):
        # Integers and names: compared exactly.
        ours, febio = self.ours, self.febio
        self.assertEqual(len(ours.domains), len(febio.domains))
        for a, b in zip(ours.domains, febio.domains):
            self.assertEqual((a.elem_type, a.part_id, a.name), (b.elem_type, b.part_id, b.name))
            np.testing.assert_array_equal(a.elem_ids, b.elem_ids)
            np.testing.assert_array_equal(a.connectivity, b.connectivity)
        self.assertEqual(ours.parts, febio.parts)
        self.assertEqual([s[:2] for s in ours.element_sets], [s[:2] for s in febio.element_sets])
        for a, b in zip(ours.element_sets, febio.element_sets):
            np.testing.assert_array_equal(a[2], b[2])
        np.testing.assert_array_equal(ours.states[-1].element_state, febio.states[-1].element_state)
        np.testing.assert_allclose(ours.times, febio.times, rtol=1e-6)

    def test_dictionary_is_febio_dictionary(self):
        # Every variable the input requests is written, in FEBio's order.
        for category, items in self.febio.dictionary.items():
            self.assertEqual(
                [(i.name, i.type, i.fmt) for i in self.ours.dictionary[category]],
                [(i.name, i.type, i.fmt) for i in items],
            )
        rows = [e for e in inspect_model(self.model).entries if e.category == "plot variable"]
        self.assertTrue(rows)
        for e in rows:
            self.assertEqual(e.status, IMPLEMENTED, e.febio_name)

    def test_reaction_forces_against_febio(self):
        assert_plot_values(
            self, self.ours.variable("reaction forces"), self.febio.variable("reaction forces"), "reaction forces"
        )

    def test_discrete_element_force_against_febio(self):
        ours, febio = (f.variable("discrete element force") for f in (self.ours, self.febio))
        # On the two discrete domains and not on the shell part.
        self.assertEqual(len(ours), 2)
        for k, (a, b) in enumerate(zip(ours, febio)):
            assert_plot_values(self, a, b, f"discrete element force, discrete set {k}")
        item = next(k for k, i in enumerate(self.ours.dictionary["domain"]) if i.name == "discrete element force")
        self.assertEqual(sorted(self.ours.states[-1].data["domain"][item]), [2, 3])

    def test_other_spring_variables_against_febio(self):
        for name in (
            "discrete element stretch",
            "discrete element elongation",
            "discrete element percent elongation",
            "discrete element direction",
            "discrete element length",
            "discrete element signed force",
        ):
            ours, febio = (f.variable(name) for f in (self.ours, self.febio))
            self.assertEqual((len(ours), len(febio)), (2, 2), name)
            for k, (a, b) in enumerate(zip(ours, febio)):
                assert_plot_values(self, a, b, f"{name}, discrete set {k}")

    def test_right_stretch_against_febio(self):
        ours, febio = (f.variable("right stretch") for f in (self.ours, self.febio))
        # On the shell part only. U is near 1 on the diagonal, so the scale
        # is that of U - 1.
        self.assertEqual((len(ours), len(febio)), (1, 1))
        identity = np.array([1, 1, 1, 0, 0, 0], np.float32)
        assert_plot_values(self, ours[0] - identity, febio[0] - identity, "right stretch - 1")

    def test_contact_area_variable_against_febio(self):
        ours, febio = (f.variable("contact area") for f in (self.ours, self.febio))
        # One number per contact surface (FMT_REGION).
        self.assertEqual(sorted(ours), sorted(febio))
        for name, values in febio.items():
            self.assertEqual(values.shape[1:], (1, 1))
            assert_plot_values(self, ours[name], values, f"contact area, {name}")

    def test_nodal_velocity_is_zero_in_a_static_step_as_in_febio(self):
        # The values of a dynamic step are FEBio's by the log names vx, vy,
        # vz (test_log_data.py, bk_mass_damping), from the same array.
        ours, febio = (f.variable("nodal velocity") for f in (self.ours, self.febio))
        self.assertEqual(ours.shape, febio.shape)
        self.assertEqual(float(np.abs(febio).max()), 0.0)
        np.testing.assert_array_equal(ours, febio)

    def test_relative_volume_against_febio(self):
        ours, febio = (f.variable("relative volume") for f in (self.ours, self.febio))
        # On the shell part only: FEBio writes none for a discrete domain.
        self.assertEqual((len(ours), len(febio)), (1, 1))
        # J is near 1, so the scale is taken from J - 1, which is what the
        # variable shows (5.7e-4 at most in this case).
        self.assertEqual(ours[0].shape, febio[0].shape)
        scale = float(np.abs(febio[0] - 1.0).max())
        self.assertGreater(scale, 1e-4)
        # Single precision resolves J to 6e-8, which is 1e-4 of that scale.
        np.testing.assert_allclose(ours[0], febio[0], rtol=0.0, atol=2e-7)

    def test_shell_thickness_against_febio(self):
        ours, febio = (f.variable("shell thickness") for f in (self.ours, self.febio))
        self.assertEqual((len(ours), len(febio)), (1, 1))
        # One value per element and node (FMT_MULT): 54 elements of 4 nodes.
        self.assertEqual(ours[0].shape, (len(self.results.states), 54 * 4, 1))
        assert_plot_values(self, ours[0], febio[0], "shell thickness")
        # The thickness changes in the run, so the comparison is not of a
        # constant: by 4 percent at the fold.
        self.assertGreater(float(np.abs(febio[0][-1] - 0.396).max()), 0.01)
        # At time zero FEBio writes the thickness of the input, 0.396 at
        # every node, and not the length of the nodal director, which is
        # shorter on the fold.
        np.testing.assert_allclose(ours[0][0], 0.396, rtol=1e-7)

    def test_contact_gap_and_pressure_against_febio(self):
        # Facet by facet: the gap follows FEBio's rule for a contact
        # potential (contact/gap.py), which is not the smallest distance.
        for name in ("contact gap", "contact pressure"):
            ours, febio = (f.variable(name) for f in (self.ours, self.febio))
            self.assertEqual(list(ours), ["leaflet"])
            assert_plot_values(self, ours["leaflet"], febio["leaflet"], name)
        gap = self.febio.variable("contact gap")["leaflet"][-1, :, 0]
        # Six of the 54 facets have a gap at the end, the same six here, and
        # no facet value reaches R_out / 2 = 0.25: with FEBio's rule most
        # points of a facet in contact keep a gap of zero.
        mine = self.ours.variable("contact gap")["leaflet"][-1, :, 0]
        np.testing.assert_array_equal(gap > 0, mine > 0)
        self.assertEqual(int((gap > 0).sum()), 6)
        self.assertLess(float(gap.max()), 0.25)

    def test_contact_area_in_the_results_is_febio_contact_area(self):
        # FEBio's log, 12 digits. The area is a sum over the points whose
        # traction is not zero, so it moves in steps; the two runs have the
        # same points in contact, and the area agrees to the convergence
        # tolerance of the solution.
        rec = next(r for r in self.ref["records"] if r["data"] == ["contact area"])
        logged = np.array(rec["values"])[:, 0, 0]
        ours = np.array([s.surface["leaflet"]["contact area"] for s in self.results.states])
        self.assertGreater(logged[-1], 1.0)
        np.testing.assert_allclose(ours, logged, rtol=1e-6, atol=1e-9)

    def test_vtkhdf_holds_the_variables_of_the_plot_file(self):
        """D7: the VTKHDF writer takes its variables from the registry. Read
        back with VTK's vtkHDFReader and compared with the results, which
        the tests above compare with FEBio. Double precision: exact."""
        import vtk
        from vtk.util import numpy_support as ns

        from febio_warp.io import write_vtkhdf

        path = pathlib.Path(self.tmp.name) / "out.vtkhdf"
        write_vtkhdf(self.model, self.results, path)
        reader = vtk.vtkHDFReader()
        reader.SetFileName(str(path))
        reader.Update()
        self.assertEqual(reader.GetNumberOfSteps(), len(self.results.states))
        reader.SetStep(len(self.results.states) - 1)
        reader.Update()
        grid = reader.GetOutput()
        state = self.results.states[-1]
        # 54 shells, then the three springs as line cells, numbered as FEBio
        # numbers the elements of its discrete domains.
        self.assertEqual(grid.GetNumberOfCells(), 57)
        np.testing.assert_array_equal(ns.vtk_to_numpy(grid.GetCellData().GetArray("element_id")), np.arange(1, 58))
        self.assertEqual([grid.GetCellType(c) for c in (0, 54, 56)], [vtk.VTK_QUAD, vtk.VTK_LINE, vtk.VTK_LINE])
        point = lambda name: ns.vtk_to_numpy(grid.GetPointData().GetArray(name))
        cell = lambda name: ns.vtk_to_numpy(grid.GetCellData().GetArray(name))
        # Every plot variable the input requests is in the file, but the
        # one number per surface, which has no cell to be on.
        names = {grid.GetPointData().GetArrayName(k) for k in range(grid.GetPointData().GetNumberOfArrays())}
        names |= {grid.GetCellData().GetArrayName(k) for k in range(grid.GetCellData().GetNumberOfArrays())}
        self.assertLessEqual(set(self.model.plot_variables()) - {"contact area"}, names)
        self.assertNotIn("contact area", names)
        # Exact on purpose, here and below: the writer stores the float64
        # arrays of the results as they are, so reading them back is a
        # storage round trip with no arithmetic that rounds.
        np.testing.assert_array_equal(point("displacement"), state.displacement)
        np.testing.assert_array_equal(point("reaction forces"), state.reaction_force)
        np.testing.assert_array_equal(cell("stress")[:54], state.stress["Part1"])
        np.testing.assert_array_equal(cell("stress")[54:], 0.0)  # a spring has no stress
        np.testing.assert_array_equal(cell("Lagrange strain")[:54], state.lagrange_strain["Part1"])
        np.testing.assert_array_equal(cell("relative volume")[:54], state.relative_volume["Part1"])
        # Per element and node in the plot file; per cell, the mean here.
        np.testing.assert_allclose(
            cell("shell thickness")[:54], state.shell_thickness["Part1"].mean(axis=1), rtol=1e-12
        )
        force = cell("discrete element force")
        np.testing.assert_array_equal(force[:54], 0.0)
        np.testing.assert_array_equal(force[54:55], state.discrete["chord_a"]["discrete element force"])
        np.testing.assert_array_equal(force[55:], state.discrete["chord_b"]["discrete element force"])
        # A facet of the leaflet surface is a shell element: its values are
        # on that cell.
        np.testing.assert_array_equal(cell("contact gap")[:54], state.surface["leaflet"]["contact gap"])
        np.testing.assert_array_equal(cell("contact pressure")[:54], state.surface["leaflet"]["contact pressure"])
        self.assertGreater(float(cell("contact pressure").max()), 1.0)


class SlidingElasticSurfaceTests(unittest.TestCase):
    """`contact gap` and `contact pressure` of a sliding-elastic interface in
    the plot file: `se_patch_to_target`, whose FEBio reference logs both per
    facet of the primary surface."""

    def test_plot_file_holds_gap_and_pressure_of_both_surfaces(self):
        ref = json.loads((CASES / "febio" / "se_patch_to_target.json").read_text())
        model = read_feb(CASES / ref["input"])
        plot = model.output.child("plotfile")
        for name in ("contact gap", "contact pressure"):
            plot.children.append(Record("var", {"type": name}))
        results = run(build_system(model, device=DEVICE))
        with tempfile.TemporaryDirectory() as tmp:
            write_xplt(model, results, pathlib.Path(tmp) / "out.xplt")
            written = read_xplt(pathlib.Path(tmp) / "out.xplt")
        rec = next(r for r in ref["records"] if r["data"] == ["contact gap", "contact pressure"])
        logged = np.array(rec["values"])  # (states, facets, 2)
        for k, name in enumerate(("contact gap", "contact pressure")):
            values = written.variable(name)
            # The primary surface, and the secondary with zeros, as in a
            # FEBio 4.13.0 plot file of this input with the two names added.
            self.assertEqual(sorted(values), ["leaflet", "target"])
            self.assertEqual(float(np.abs(values["target"]).max()), 0.0)
            scale = float(np.abs(logged[..., k]).max())
            np.testing.assert_allclose(
                values["leaflet"][1:, :, 0], logged[1:, :, k], rtol=0.0, atol=PLOT_RTOL * scale, err_msg=name
            )


class SolidFacetCellTests(unittest.TestCase):
    """VTKHDF: a surface value on a facet of a solid is written on the
    element the facet is a face of (`bk_contact_potential_patch`, two hex8
    blocks under the contact potential)."""

    def test_contact_pressure_is_on_the_elements_under_the_facets(self):
        import vtk
        from vtk.util import numpy_support as ns

        from febio_warp.io import write_vtkhdf

        model = read_feb(CASES / "inputs" / "bk_contact_potential_patch.feb")
        model.output.child("plotfile").children.append(Record("var", {"type": "contact pressure"}))
        results = run(build_system(model, device=DEVICE, contact="febio-4.13"))
        state = results.states[-1]
        with tempfile.TemporaryDirectory() as tmp:
            write_vtkhdf(model, results, pathlib.Path(tmp) / "out.vtkhdf")
            reader = vtk.vtkHDFReader()
            reader.SetFileName(str(pathlib.Path(tmp) / "out.vtkhdf"))
            reader.Update()
            reader.SetStep(len(results.states) - 1)
            reader.Update()
            written = ns.vtk_to_numpy(reader.GetOutput().GetCellData().GetArray("contact pressure")).copy()
        ids = np.concatenate([b.ids for b in model.mesh.blocks])
        expected = np.zeros(len(ids))
        total = 0
        for name, kept in state.surface.items():
            surface = model.mesh.surfaces[name]
            for facet, value in zip(surface.facets, kept["contact pressure"]):
                # The one element that has all four nodes of the facet.
                owners = [
                    (b, k)
                    for b in model.mesh.blocks
                    for k, row in enumerate(b.connectivity)
                    if {int(n) for n in facet} <= {int(n) for n in row}
                ]
                self.assertEqual(len(owners), 1)
                block, k = owners[0]
                cell = int(np.flatnonzero(ids == block.ids[k])[0])
                expected[cell] += value
                total += 1
        self.assertGreater(total, 0)
        self.assertGreater(float(expected.max()), 0.0)
        # Each element has one facet of the interface here, so no mean.
        np.testing.assert_allclose(written, expected, rtol=1e-12)


@unittest.skipUnless(SUITE, "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite")
class SuiteContactOutputTests(unittest.TestCase):
    """Suite problem co62 (two hex8 blocks under the contact potential),
    which requests `relative volume`, `contact pressure` and `contact gap`.
    The values are those of the last state of the plot file FEBio 4.13.0
    (source build at e4df3f8, no MKL) wrote for the unmodified input, typed
    in here in single precision: the suite stores no plot file."""

    FEBIO = {
        "relative volume": {"Part1": 0.9042559266090393, "Part2": 0.7005499005317688},
        "contact pressure": {
            "ContactPotential1Secondary": 0.12720386683940887,
            "ContactPotential1Primary": 0.817936360836029,
        },
        # The gap is set on the primary surface only.
        "contact gap": {"ContactPotential1Secondary": 0.0, "ContactPotential1Primary": 0.02956881746649742},
    }

    def test_co62_against_febio_plot_file(self):
        model = read_feb(pathlib.Path(SUITE) / "Verify" / "co62.feb")
        results = run(build_system(model, device=DEVICE, contact="febio-4.13"))
        with tempfile.TemporaryDirectory() as tmp:
            write_xplt(model, results, pathlib.Path(tmp) / "out.xplt")
            written = read_xplt(pathlib.Path(tmp) / "out.xplt")
        volume = written.variable("relative volume")
        parts = [b.name for b in model.mesh.blocks]
        self.assertEqual(len(volume), len(parts))
        for values, febio in zip(volume, self.FEBIO["relative volume"].values()):
            # One element per block. 1e-6 relative: single precision.
            np.testing.assert_allclose(values[-1, 0, 0], febio, rtol=1e-6)
        for name in ("contact pressure", "contact gap"):
            values = written.variable(name)
            self.assertEqual(sorted(values), sorted(self.FEBIO[name]))
            for surface, febio in self.FEBIO[name].items():
                np.testing.assert_allclose(values[surface][-1, 0, 0], febio, rtol=2e-6, atol=1e-12, err_msg=name)


class TrussStretchTests(unittest.TestCase):
    """`truss stretch` of `ch_truss_chords` against FEBio's plot file."""

    def test_truss_stretch_against_febio(self):
        case = "ch_truss_chords"
        model = read_feb(CASES / "inputs" / f"{case}.feb")
        results = run(build_system(model, device=DEVICE))
        febio = read_xplt(CASES / "febio" / f"{case}.xplt")
        with tempfile.TemporaryDirectory() as tmp:
            write_xplt(model, results, pathlib.Path(tmp) / "out.xplt")
            ours = read_xplt(pathlib.Path(tmp) / "out.xplt")
        self.assertEqual(
            [(i.name, i.type, i.fmt) for i in ours.dictionary["domain"]],
            [(i.name, i.type, i.fmt) for i in febio.dictionary["domain"]],
        )
        a, b = (f.variable("truss stretch") for f in (ours, febio))
        # On the truss part and not on the block.
        self.assertEqual((len(a), len(b)), (1, 1))
        assert_plot_values(self, a[0] - 1.0, b[0] - 1.0, "truss stretch - 1")


class RelativeVolumeOfSolidsTests(unittest.TestCase):
    """`relative volume` of tet4 and hex8 parts against det F from the nodal
    displacements. For a tet4 the deformation gradient is one constant per
    element, so its J has a closed form."""

    def test_tet4_part_against_closed_form(self):
        model = read_feb(ROOT / "references" / "small_meshes" / "tet4_block.feb")
        results = run(build_system(model, device=DEVICE))
        block = model.mesh.blocks[0]
        self.assertEqual(block.febio_type, "tet4")
        state = results.states[-1]
        X = model.mesh.nodes[block.connectivity]  # (E, 4, 3)
        x = X + state.displacement[block.connectivity]
        edges = lambda p: np.stack([p[:, k] - p[:, 0] for k in (1, 2, 3)], axis=2)
        J = np.linalg.det(edges(x)) / np.linalg.det(edges(X))
        self.assertGreater(float(np.abs(J - 1.0).max()), 1e-3)
        # Round-off of a 3 x 3 determinant.
        np.testing.assert_allclose(state.relative_volume[block.name], J, rtol=1e-12)

    def test_hex8_part_is_the_mean_of_det_f(self):
        model = read_feb(ROOT / "references" / "small_meshes" / "hex_block.feb")
        results = run(build_system(model, device=DEVICE))
        block = model.mesh.blocks[0]
        state = results.states[-1]
        J = state.relative_volume[block.name]
        self.assertEqual(J.shape, (block.count,))
        # sqrt(det(1 + 2 E)) of the mean strain is not the mean of J, but
        # the two agree to second order in the variation of F within an
        # element; a loose check that the kernel returns det F and not
        # something else.
        E = state.lagrange_strain[block.name]
        C = np.zeros((block.count, 3, 3))
        for k, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))):
            C[:, i, j] = C[:, j, i] = 2.0 * E[:, k]
        C += np.eye(3)
        self.assertGreater(float(np.abs(J - 1.0).max()), 1e-4)
        np.testing.assert_allclose(J, np.sqrt(np.linalg.det(C)), rtol=1e-2 * float(np.abs(J - 1.0).max()))


if __name__ == "__main__":
    unittest.main()
