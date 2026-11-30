"""The axial force of trusses (the chord tension) in the written results.

FEBio has no output for the axial force of a truss: it writes "stress" and
"truss stretch". Three things are checked here, on the device of the run:

    the relation    N = s A lambda^(-2 v), by which the force follows from
                    what FEBio writes, against FEBio 4.13.0's own plot file
                    of `ch_truss_chords` (source build at e4df3f8, no MKL)
                    and, for a Poisson's ratio other than 0.5, against the
                    truss domain
    the files       the data file per truss part and the VTKHDF cell array
                    hold the forces of the results
    FEBio's file    the plot file written here has no variable of our own

Tolerances. FEBio's plot file is single precision and the two solutions are
converged separately, so a force from FEBio's file is compared at 1e-6 of
the largest force. A file written here is compared with the results at the
12 digits a data file holds; VTKHDF is double precision.
"""

import contextlib
import io
import pathlib
import tempfile
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from warp_febio.__main__ import main
from warp_febio.analysis.steps import build_system, run
from warp_febio.assembly.system import State
from warp_febio.elements.truss_domain import TrussDomain
from warp_febio.io import read_feb, read_xplt, write_vtkhdf, write_xplt
from warp_febio.output.logdata import read_data_file
from warp_febio.output.truss_force import AXIAL_FORCE, axial_force_from_febio, write_axial_force

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
CASE = "ch_truss_chords"


class AxialForceFromFebioTests(unittest.TestCase):
    def test_relation_holds_for_any_poisson_ratio(self):
        """N of the domain against s A lambda^(-2 v) of its own "stress" and
        "truss stretch", in tension and compression, v = 0.3."""
        rng = np.random.default_rng(3)
        E = 12
        X = rng.normal(size=(E, 2, 3))
        emap = np.arange(2 * E, dtype=np.int32).reshape(E, 2)
        area = rng.uniform(0.5, 2.0, E)
        term = TrussDomain("t", X, emap, area, [[150.0, 0.3]], 2 * E, DEVICE, poisson_ratio=0.3)
        state = State(0.0, wp.array(0.2 * rng.normal(size=(2 * E, 3)), dtype=wp.vec3d, device=DEVICE))
        self.assertEqual(term.update(state), 0)
        s = term.plot("stress")[:, 0]
        stress = np.stack([s[:, 0, 0], s[:, 1, 1], s[:, 2, 2], s[:, 0, 1], s[:, 1, 2], s[:, 0, 2]], axis=1)
        N = term.plot("axial force")
        self.assertGreater(N.max(), 0.0)
        self.assertLess(N.min(), 0.0)
        np.testing.assert_allclose(axial_force_from_febio(stress, term.plot("truss stretch"), area, 0.3), N, rtol=1e-12)
        # With the exponent of v = 0.5 the same data give another force.
        wrong = axial_force_from_febio(stress, term.plot("truss stretch"), area, 0.5)
        self.assertGreater(np.abs(wrong / N - 1.0).max(), 1e-3)

    def test_force_from_febio_plot_file(self):
        """The forces of this run against those that follow from FEBio's plot
        file, and FEBio's forces against the load they carry."""
        model = read_feb(CASES / "inputs" / f"{CASE}.feb")
        results = run(build_system(model, device=DEVICE))
        febio = read_xplt(CASES / "febio" / f"{CASE}.xplt")
        stress = febio.variable("stress")[-1]  # the truss part is the last domain
        (stretch,) = febio.variable("truss stretch")
        self.assertEqual(stress.shape[1], 4)
        N_febio = axial_force_from_febio(stress, stretch[..., 0], 1.0)  # cross_sectional_area 1, v 0.5
        N = np.stack([s.axial_force["Chords"] for s in results.states])
        self.assertEqual(N.shape, N_febio.shape)
        self.assertGreater(N[-1].min(), 1.0)
        np.testing.assert_allclose(N, N_febio, atol=1e-6 * N.max())
        # FEBio's forces balance the 4 x 2.5 N applied along z at the end.
        block = model.mesh.block("Chords")
        x = model.mesh.nodes + np.asarray(febio.variable("displacement")[-1], dtype=np.float64)
        axis = x[block.connectivity[:, 1]] - x[block.connectivity[:, 0]]
        axis /= np.linalg.norm(axis, axis=1)[:, None]
        np.testing.assert_allclose((N_febio[-1] * axis[:, 2]).sum(), 10.0, rtol=1e-5)


class WrittenAxialForceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = read_feb(CASES / "inputs" / f"{CASE}.feb")
        cls.results = run(build_system(cls.model, device=DEVICE))
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.folder = pathlib.Path(cls.tmp.name)

    def test_data_file_per_truss_part(self):
        (path,) = write_axial_force(self.model, self.results, self.folder / "run")
        self.assertEqual(path.name, "run_Chords_axial_force.dat")
        states = read_data_file(path)
        self.assertEqual(len(states), len(self.results.states))
        ids = self.model.mesh.block("Chords").ids
        for (step, time, title, items, values), state in zip(states, self.results.states):
            self.assertEqual((step, title), (state.time_step, AXIAL_FORCE))
            self.assertAlmostEqual(time, state.time, places=9)
            np.testing.assert_array_equal(items, ids)
            np.testing.assert_allclose(values[:, 0], state.axial_force["Chords"], rtol=1e-11, atol=1e-11)
        self.assertGreater(states[-1][4].min(), 1.0)

    def test_plot_file_has_no_variable_of_our_own(self):
        write_xplt(self.model, self.results, self.folder / "out.xplt")
        ours = read_xplt(self.folder / "out.xplt")
        febio = read_xplt(CASES / "febio" / f"{CASE}.xplt")
        for section in ("nodal", "domain", "surface"):
            self.assertEqual(
                [i.name for i in ours.dictionary.get(section, [])], [i.name for i in febio.dictionary.get(section, [])]
            )

    def test_vtkhdf_cell_array(self):
        try:
            import vtk
            from vtk.util import numpy_support as ns
        except ImportError:
            self.skipTest("VTK is not installed")
        # Without the request the file holds what the input asks for only.
        plain = self.folder / "plain.vtkhdf"
        write_vtkhdf(self.model, self.results, plain)
        reader = vtk.vtkHDFReader()
        reader.SetFileName(str(plain))
        reader.Update()
        self.assertIsNone(reader.GetOutput().GetCellData().GetArray(AXIAL_FORCE))
        path = self.folder / "out.vtkhdf"
        write_vtkhdf(self.model, self.results, path, axial_force=True)
        reader = vtk.vtkHDFReader()
        reader.SetFileName(str(path))
        reader.Update()
        last = len(self.results.states) - 1
        for step in (1, last):
            reader.SetStep(step)
            reader.Update()
            force = ns.vtk_to_numpy(reader.GetOutput().GetCellData().GetArray(AXIAL_FORCE)).copy()
            # One hex8 of the block, then the four trusses.
            self.assertEqual(force.shape[0], 5)
            self.assertEqual(force[0], 0.0)
            np.testing.assert_allclose(
                force[1:].ravel(), self.results.states[step].axial_force["Chords"], rtol=1e-12, atol=0.0
            )

    def test_command_line_switch(self):
        out = self.folder / "cli.xplt"
        argv = ["run", str(CASES / "inputs" / f"{CASE}.feb"), "-o", str(out), "--device", DEVICE]
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            self.assertEqual(main(argv), 0)
            self.assertFalse((self.folder / "cli_Chords_axial_force.dat").exists())
            self.assertEqual(main([*argv, "--axial-force"]), 0)
        self.assertIn("cli_Chords_axial_force.dat", said.getvalue())
        states = read_data_file(self.folder / "cli_Chords_axial_force.dat")
        np.testing.assert_allclose(states[-1][4][:, 0], self.results.states[-1].axial_force["Chords"], rtol=1e-9)


if __name__ == "__main__":
    unittest.main()
