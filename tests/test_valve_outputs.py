"""The outputs the open mitral closure input asks for, against FEBio's own
plot file and log data on a small case.

TEMPLATE (output registry, November 2026). The case is `vo_fold_with_chords`
of references/small_problems: a folded strip of quad4 shells in contact with
itself under the contact potential, with three springs in two discrete sets,
and the Output section of P2Prolapse_Mitral.feb (FEBio model repository,
project 134). The reference is FEBio 4.13.0 (source build at e4df3f8, no
MKL): its plot file, its log records and the data files its log records
name. The run here uses FEBio's form of the contact potential
(`contact="febio"`), since the comparison is with FEBio facet by facet.

What is covered, each on the device of the run (CPU and CUDA)

    plot file   the mesh section as FEBio lays it out (a line2 domain per
                discrete set after the parts, the discrete materials among
                the parts, an element set per discrete set), and every
                requested variable read back from the written file against
                FEBio's file
    D2          `reaction forces` (nodal) and `discrete element force` (on
                the discrete domains only)

Tolerances. FEBio's plot file is single precision, and the two solutions
agree to the convergence tolerance of the Newton iterations, not to
round-off (nodal displacements differ by 6e-8 of 1.8). A plot value is
therefore compared at 1e-6 of the largest value of its variable; the
differences measured are 1e-10 or less of that, since both files round the
same numbers to single precision.
"""

import hashlib
import json
import pathlib
import tempfile
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from warp_febio.analysis.steps import build_system, run
from warp_febio.io import read_feb, read_xplt, write_xplt

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
CASE = "vo_fold_with_chords"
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
        cls.system = build_system(cls.model, device=DEVICE, contact="febio")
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
