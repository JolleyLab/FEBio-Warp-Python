# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FEBio's beam, `linear-beam`, in a run, against FEBio.

`bm_cantilever_3d` of references/small_problems: two cantilevers, one of
line2 and one of line3 elements, bent and twisted out of their plane by tip
forces and moments until the tips have turned by about a radian. The
rotations are about axes that change along the beam and from iterate to
iterate, which the suite problems bt02 and bt03 (one plane; compared in
tests/test_febio_suite.py) do not have.

The reference is from FEBio 4.13.0 at commit e4df3f8 built with MKL: the
stiffness of the beam is not symmetric, and FEBio's skyline solver, which
the other references of this repository were made with, does not take such
a matrix. FEBio's plot file is stored with the reference.

The state of a beam depends on the iterates that led to it
(docs/design/beams.md), so the comparison is made with FEBio's Newton
strategy as the input asks for it, which here is full Newton: the same
number of iterations, 40, is part of the check.
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from warp_febio.analysis.steps import build_system, inspect_model, run
from warp_febio.coverage import NO_EFFECT
from warp_febio.elements import beam_domain
from warp_febio.io import read_feb, read_xplt
from warp_febio.io.xplt import plot_file_from_results
from warp_febio.sensitivity.adjoint import parameter_gradient

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
CASE = "bm_cantilever_3d"


def load():
    ref = json.loads((CASES / "febio" / f"{CASE}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


class CoverageTests(unittest.TestCase):
    def test_the_input_is_supported(self):
        _, model = load()
        report = inspect_model(model)
        self.assertTrue(report.runnable, msg=report.table())
        names = [e.febio_name for e in report.entries]
        for name in (
            "linear-beam, line2",
            "linear-beam, line3",
            "zero rotation",
            "nodal_load",
            *beam_domain.PLOT_VARIABLES,
        ):
            self.assertIn(name, names)
        density = next(e for e in report.entries if e.febio_name == "density")
        self.assertEqual(density.status, NO_EFFECT)

    def test_a_dynamic_step_with_a_beam_is_not_yet_supported(self):
        _, model = load()
        model.steps[0].control.set("analysis", "DYNAMIC")
        report = inspect_model(model)
        self.assertFalse(report.runnable)
        self.assertIn("the inertia of the beam", [e.note for e in report.missing()])

    def test_unknown_material_parameter_is_refused(self):
        _, model = load()
        model.materials[0].params.set("J", 1.0)
        report = inspect_model(model)
        self.assertFalse(report.runnable)
        self.assertIn("J", [e.febio_name for e in report.missing()])


class FebioAgreementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref, cls.model = load()
        cls.system = build_system(cls.model, device=DEVICE)
        cls.results, cls.states = run(cls.system, keep_states=True)

    def test_displacements_and_iterations(self):
        """Nodal displacements at every state against FEBio's log, to 1e-10
        of the largest (measured 3e-12; the log has 12 digits), in FEBio's
        40 iterations."""
        logged = np.array(self.ref["records"][0]["values"])
        mine = np.stack([s.displacement for s in self.results.states])
        self.assertEqual(mine.shape, logged.shape)
        self.assertGreater(abs(logged).max(), 1.0)
        np.testing.assert_allclose(mine, logged, rtol=0, atol=1e-10 * abs(logged).max())
        self.assertEqual(sum(s.iterations for s in self.results.states), 40)
        # The tips turn by most of a radian, about axes that are not one axis.
        tip = self.results.states[-1].rotation[4]
        self.assertGreater(np.linalg.norm(tip), 0.7)
        self.assertGreater(np.sort(abs(tip))[1], 0.1)

    def test_plot_variables(self):
        """The nodal rotation and the four beam variables of both parts at
        every state against FEBio's plot file, which is in single precision:
        to 2e-7 of the largest value of each variable."""
        febio = read_xplt(CASES / "febio" / f"{CASE}.xplt")
        mine = plot_file_from_results(self.model, self.results)
        for category in ("nodal", "domain"):
            names = [item.name for item in febio.dictionary[category]]
            self.assertEqual([item.name for item in mine.dictionary[category]], names)
            for k, name in enumerate(names):
                with self.subTest(variable=name):
                    largest = max(abs(np.asarray(v)).max() for s in febio.states for v in s.data[category][k].values())
                    self.assertGreater(largest, 1e-2)
                    for theirs, ours in zip(febio.states, mine.states):
                        self.assertEqual(sorted(ours.data[category][k]), sorted(theirs.data[category][k]))
                        for item, values in theirs.data[category][k].items():
                            np.testing.assert_allclose(
                                ours.data[category][k][item], values, rtol=0, atol=2e-7 * largest
                            )
        self.assertEqual({"rotation", *beam_domain.PLOT_VARIABLES} - set(names) - {"rotation"}, set())

    def test_no_gradient_through_a_beam_yet(self):
        """The term is not ready for the adjoint and says so."""
        self.assertEqual([key for key in self.system.parameters() if key.startswith(("Straight2.", "Straight3."))], [])
        with self.assertRaises(NotImplementedError):
            parameter_gradient(self.system, self.states[-1], np.zeros((self.system.n, 3)))


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
