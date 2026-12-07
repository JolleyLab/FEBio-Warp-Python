# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""What a beam starts a retried time step from, against FEBio.

`bm_retry_one_element` of references/small_problems
(generate_retries.py): one `linear-beam` element under a tip load with
`max_refs` 3 and FEBio's time stepper, so that every time step fails once
or twice and is tried again. No contact.

FEBio reads the model back from a dump after a failed time step, and the
beam's integration points are not in it (FEElasticBeamMaterialPoint has no
Serialize at e4df3f8, nor on develop at a2a2bdac): the nodes return to the
last converged state and the points keep the rotation and the curvature the
failed attempt left. That is the default here, `beam_retry="febio"`
(BeamDomain.retry_history), and `beam_retry="restored"` returns the points
to the last converged state too (docs/design/beams.md, "A failed time
step"). The reference is from FEBio 4.13.0 at e4df3f8 built with MKL, with
its plot file, as for bm_cantilever_3d (tests/test_beam_febio.py).
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, run
from febio_warp.assembly.system import SolveError
from febio_warp.io import read_feb, read_xplt
from febio_warp.io.xplt import plot_file_from_results

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
CASE = "bm_retry_one_element"
#: FEBio's log has 12 digits; measured 3e-12 of the largest displacement.
AGREE = 1e-10


def load():
    ref = json.loads((CASES / "febio" / f"{CASE}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


class AsFEBio(unittest.TestCase):
    """The default: the points keep what a failed attempt left."""

    @classmethod
    def setUpClass(cls):
        cls.ref, cls.model = load()
        cls.system = build_system(cls.model, device=DEVICE)
        cls.messages = []
        cls.results = run(cls.system, log=cls.messages.append)

    def test_it_is_the_default_and_has_no_row(self):
        self.assertEqual(self.system.choices["beam_retry"], "febio")
        self.assertFalse(any("beam_retry" in e.note for e in self.system.report.entries))

    def test_times_iterations_and_displacements(self):
        """FEBio's 6 time steps at FEBio's times, each in 3 iterations
        after its retries (6 in all), and the displacements of every state."""
        record = self.ref["records"][0]
        np.testing.assert_allclose([s.time for s in self.results.states], record["times"], rtol=0, atol=1e-9)
        self.assertEqual([s.iterations for s in self.results.states[1:]], [3] * 6)
        self.assertEqual(sum("retrying" in m for m in self.messages), 6)
        logged = np.array(record["values"])
        found = np.stack([s.displacement for s in self.results.states])
        self.assertLess(abs(found - logged).max() / abs(logged).max(), AGREE)

    def test_plot_variables(self):
        """The nodal rotation and the four beam variables at every state
        against FEBio's plot file (single precision): to 2e-7 of the largest
        value of each. The tip's nodal rotation is FEBio's, -0.0297 at
        t = 0.2, where the tip has turned by 0.615 (`Restored`)."""
        febio = read_xplt(CASES / "febio" / f"{CASE}.xplt")
        mine = plot_file_from_results(self.model, self.results)
        for category in ("nodal", "domain"):
            names = [item.name for item in febio.dictionary[category]]
            self.assertEqual([item.name for item in mine.dictionary[category]], names)
            for k, name in enumerate(names):
                with self.subTest(variable=name):
                    largest = max(abs(np.asarray(v)).max() for s in febio.states for v in s.data[category][k].values())
                    self.assertGreater(largest, 1e-3)
                    for theirs, ours in zip(febio.states, mine.states, strict=True):
                        for item, values in theirs.data[category][k].items():
                            np.testing.assert_allclose(
                                ours.data[category][k][item], values, rtol=0, atol=2e-7 * largest
                            )
        self.assertAlmostEqual(self.results.states[-1].rotation[1, 1], -0.0296940, places=6)


class Restored(unittest.TestCase):
    """`beam_retry="restored"`: the points return to the last converged
    state. Another path (8 time steps where FEBio takes 6), the same
    displacements, and a nodal rotation that is the tip's."""

    @classmethod
    def setUpClass(cls):
        cls.ref, cls.model = load()
        cls.system = build_system(cls.model, device=DEVICE, beam_retry="restored")
        cls.results = run(cls.system)

    def test_the_report_says_so(self):
        (note,) = [e.note for e in self.system.report.entries if "beam_retry" in e.note]
        self.assertIn('beam_retry="febio"', note)

    def test_the_same_displacement_by_another_path(self):
        self.assertEqual(len(self.results.states), 9)
        self.assertAlmostEqual(self.results.states[1].time, 0.0363636364, places=9)
        logged = np.array(self.ref["records"][0]["values"])[-1]
        self.assertEqual(self.results.states[-1].time, 0.2)
        # Measured 2.7e-12: the two runs converge to the same state at t = 0.2.
        np.testing.assert_allclose(self.results.states[-1].displacement, logged, rtol=0, atol=1e-9)

    def test_the_nodal_rotation_is_the_tips(self):
        """0.615 about y at t = 0.2, as a run without failures gives
        (`max_refs` raised, so that no time step fails); FEBio's nodal value
        after its retries is -0.0297 (`AsFEBio`)."""
        tip = self.results.states[-1].rotation[1]
        self.assertAlmostEqual(tip[1], 0.61512927, places=7)
        _, model = load()
        model.steps[0].control.child("solver").set("max_refs", 15)
        clean = run(build_system(model, device=DEVICE))
        self.assertEqual(len(clean.states), 5)  # four time steps of 0.05, none failed
        np.testing.assert_allclose(clean.states[-1].rotation[1], tip, rtol=0, atol=1e-9)


class EveryRetryFails(unittest.TestCase):
    """E7's beam alone (six elements; docs/notes/retry_state/retry_beam.feb,
    no stored reference since FEBio does not finish it either): the first
    attempt nearly converges, the retries start from what it left, and all
    ten fail, here as in FEBio. The error then names the other value, with
    which the run goes on."""

    DECK = pathlib.Path(__file__).resolve().parents[1] / "docs" / "notes" / "retry_state" / "retry_beam.feb"

    def test_the_error_names_the_choice(self):
        with self.assertRaises(SolveError) as caught:
            run(build_system(read_feb(self.DECK), device=DEVICE))
        self.assertIn('beam_retry="restored"', str(caught.exception))

    def test_restored_goes_on(self):
        results = run(build_system(read_feb(self.DECK), device=DEVICE, beam_retry="restored"))
        self.assertAlmostEqual(results.states[-1].time, 0.2, places=9)


if __name__ == "__main__":
    unittest.main()
