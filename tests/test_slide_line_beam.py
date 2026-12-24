# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A slide-line onto a line of beams, and a slide-line declared in a step.

What is covered:

    FEBio       `sl_beam_*`, `sl_two_steps_*` and `sl_al_two_steps` of references/small_problems
                (generate_slide_line_beam.py) against FEBio develop at
                a2a2bdac: the displacement of every node, those of the beams
                also relative to their own largest value (they move a
                hundredth of what the shell edge does), and the stress of the
                shells, at every state
    tangent     against central differences of the residual with the beam
                nodes free, on their displacement entries; nothing on their
                rotation entries, as FESlideLineConstraint has it
    steps       a slide-line of one step puts no force in the other
    coverage    both inputs are reported as runnable

The restart from the middle of `sl_beam_target` is in
tests/test_restart_standing.py.

Measured, CPU and CUDA: 5e-12 of the largest displacement in the dynamic and
the two-step cases (the beams 3e-10 of theirs), with FEBio's iterations to
within 2 over a run. `sl_beam_static` agrees to 4e-8 (the beams 2e-7): under a
symmetric solver FEBio keeps one triangle of the beam's stiffness, which is not
symmetric, converges linearly (55 iterations against 48 here) and stops at its
tolerance. The same input stored non-symmetric takes 48 in FEBio too and
agrees to 4e-12 (looked at once; not stored).

With invariant beams the static case, on 8 coarse beams, bends 24 % differently;
on 16, 32 and 64 beams the two forms are 6, 1.6 and 0.4 % apart (looked at once).
"""

import hashlib
import json
import unittest

import numpy as np
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)
from test_slide_line import CASES, dense, perturbed_state, record, slide_line, term_residual

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.constraints.slide_line import SlideLine
from febio_warp.io import read_feb


def load(case):
    ref = json.loads((CASES / "febio_dev" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


class FebioAgreementTests(unittest.TestCase):
    def compare(self, case, tolerance, on_beams=None):
        ref, model = load(case)
        results = run(build_system(model, device=DEVICE))
        items, logged, _ = record(ref, "ux")
        nodes = model.mesh.node_index(items)
        u = np.stack([s.displacement[nodes] for s in results.states])
        self.assertEqual(u.shape, logged.shape)
        self.assertLess(abs(u - logged).max() / abs(logged).max(), tolerance)
        if on_beams is not None:
            beams = np.isin(nodes, np.unique(model.mesh.edge("target_curve")))
            self.assertEqual(beams.sum(), 9)
            self.assertGreater(abs(logged[:, beams]).max(), 1e-3)
            self.assertLess(abs(u - logged)[:, beams].max() / abs(logged[:, beams]).max(), on_beams)
        _, logged, _ = record(ref, "sx")
        stress = np.stack([s.stress["Leaflet"] for s in results.states])
        logged = logged[:, : stress.shape[1]]
        self.assertLess(abs(stress - logged).max() / abs(logged).max(), tolerance)

    def test_free_beams_dynamic(self):
        self.compare("sl_beam_target", 1e-10, on_beams=1e-8)

    @comprehensive_tier("half the penalty")
    def test_soft(self):
        self.compare("sl_beam_target_soft", 1e-10, on_beams=1e-8)

    @comprehensive_tier("ten times the penalty")
    def test_stiff(self):
        self.compare("sl_beam_target_stiff", 1e-10, on_beams=1e-8)

    @comprehensive_tier("the storage of the matrix, which only FEBio's iterations depend on")
    def test_stored_non_symmetric(self):
        self.compare("sl_beam_target_nonsym", 1e-10, on_beams=1e-8)

    def test_held_beams_static(self):
        self.compare("sl_beam_static", 1e-6, on_beams=2e-6)

    def test_declared_in_step_2(self):
        self.compare("sl_two_steps_second", 1e-10)

    def test_augmented_in_step_2(self):
        self.compare("sl_al_two_steps", 1e-10)

    def test_declared_in_step_1(self):
        self.compare("sl_two_steps_first", 1e-10)


class TangentTests(unittest.TestCase):
    def test_tangent_on_the_beam_nodes(self):
        _, model = load("sl_beam_target")
        system = build_system(model, device=DEVICE)
        term = slide_line(system)
        state = perturbed_state(system, model)
        u = state.u.numpy()
        term.update(state)
        K = dense(term, exact=True)
        curve = np.unique(model.mesh.edge("target_curve"))
        moved = system.fields.entries_of("displacement", curve)
        turned = system.fields.entries_of("rotation", curve)
        self.assertEqual(len(turned), 9)
        rows = lambda entries: (3 * np.asarray(entries)[:, None] + np.arange(3)).ravel()
        self.assertGreater(abs(K[rows(moved)]).max(), 0.1 * abs(K).max())
        self.assertEqual(abs(K[rows(turned)]).max(), 0.0)
        self.assertEqual(abs(term_residual(system, term, u)[turned]).max(), 0.0)
        h, rng = 1e-6, np.random.default_rng(0)
        for _ in range(4):
            du = rng.standard_normal(u.shape)
            ends = [term_residual(system, term, u + s * h * du) for s in (1, -1)]
            fd = (ends[0] - ends[1]) / (2 * h)
            # K = -dR/du
            np.testing.assert_allclose(-(K @ du.ravel()), fd.ravel(), rtol=0, atol=2e-8 * abs(fd).max())
        np.testing.assert_allclose(K, K.T, rtol=0, atol=1e-13 * abs(K).max())


class StepTests(unittest.TestCase):
    def test_acts_in_its_step_only(self):
        for case, own in (("sl_two_steps_second", 1), ("sl_al_two_steps", 1), ("sl_two_steps_first", 0)):
            _, model = load(case)
            report = inspect_model(model)
            self.assertTrue(report.runnable, report.table())
            system = build_system(model, device=DEVICE)
            (term,) = [t for t in system.all_terms if isinstance(t, SlideLine)]
            self.assertEqual(tuple(term.steps), (own,))
            for step in (0, 1):
                system.set_step(step)
                self.assertEqual(any(t is term for t in system.terms), step == own, (case, step))


if __name__ == "__main__":
    unittest.main()
