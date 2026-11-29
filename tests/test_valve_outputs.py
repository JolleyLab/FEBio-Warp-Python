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


if __name__ == "__main__":
    unittest.main()
