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
import os
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, all_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.coverage import NO_EFFECT
from febio_warp.elements import beam_domain
from febio_warp.io import read_feb, read_feb_string, read_xplt
from febio_warp.io.xplt import plot_file_from_results
from febio_warp.sensitivity.adjoint import parameter_gradient

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
CASE = "bm_cantilever_3d"
# A checkout of https://github.com/febiosoftware/TestSuite; see test_febio_suite.py.
SUITE = os.environ.get("FEBIO_TEST_SUITE")


def load(case=CASE):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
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

    def test_a_dynamic_step_with_a_beam_is_supported(self):
        _, model = load()
        model.steps[0].control.set("analysis", "DYNAMIC")
        report = inspect_model(model)
        self.assertTrue(report.runnable, msg=report.table())
        density = next(e for e in report.entries if e.febio_name == "density")
        self.assertEqual(density.status, "implemented")

    def test_the_spun_arm_is_supported(self):
        _, model = load("bm_spun_arm")
        report = inspect_model(model)
        self.assertTrue(report.runnable, msg=report.table())
        names = [e.febio_name for e in report.entries]
        for name in ("prescribed rotation", "math", "nodal acceleration", "rotation"):
            self.assertIn(name, names)

    def test_mass_damping_on_a_beam(self):
        """FEBio 4.13.0 stops with a segmentation fault on mass damping on a
        beam part (docs/design/open_questions.md, question 38); here it runs
        as C M v on the translations, and the row names FEBio's fault. The
        damping holds the tips back in the swing of a dynamic step."""
        text = (CASES / "inputs" / f"{CASE}.feb").read_text(encoding="latin-1")
        text = text.replace("<analysis>STATIC</analysis>", "<analysis>DYNAMIC</analysis>")
        tips = []
        for C in (0.0, 5.0):
            damped = text.replace(
                "\t</Loads>",
                f'\t\t<body_load name="damp" elem_set="Straight2" type="mass damping"><C>{C:g}</C></body_load>\n\t</Loads>',
                1,
            )
            model = read_feb_string(damped)
            entry = next(e for e in inspect_model(model).entries if e.febio_name == "mass damping")
            self.assertIn("segmentation fault", entry.note)
            results = run(build_system(model, device=DEVICE))
            tips.append(np.linalg.norm(results.states[3].displacement[4]))
        self.assertLess(tips[1], 0.9 * tips[0])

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


def compare_plot_files(test, febio, mine, tolerance):
    """Every variable of FEBio's plot file at every state, to `tolerance`
    of the largest value of the variable."""
    for category in ("nodal", "domain"):
        names = [item.name for item in febio.dictionary[category]]
        test.assertEqual([item.name for item in mine.dictionary[category]], names)
        for k, name in enumerate(names):
            with test.subTest(variable=name):
                largest = max(abs(np.asarray(v)).max() for s in febio.states for v in s.data[category][k].values())
                test.assertGreater(largest, 1e-3)
                for theirs, ours in zip(febio.states, mine.states):
                    for item, values in theirs.data[category][k].items():
                        np.testing.assert_allclose(
                            ours.data[category][k][item], values, rtol=0, atol=tolerance * largest
                        )


class DynamicAgreementTests(unittest.TestCase):
    """`bm_spun_arm`: a flexible arm turned about its base by a prescribed
    rotation on a math controller, 2 radians in 200 dynamic steps, with a
    force out of the plane of the spin from time zero. FEBio 4.13.0 at
    e4df3f8 with MKL."""

    @classmethod
    def setUpClass(cls):
        cls.ref, cls.model = load("bm_spun_arm")
        cls.results = run(build_system(cls.model, device=DEVICE))

    def test_displacements_velocities_and_iterations(self):
        """Against FEBio's log at every one of the 201 states, to 1e-9 of
        the largest value (measured 2e-12), in FEBio's 587 iterations. The
        count is given an allowance of 2: it was equal on CPU and on a GPU,
        and a count over 200 time steps can move with round-off."""
        for record, values in zip(
            self.ref["records"],
            (
                np.stack([s.displacement for s in self.results.states]),
                np.stack([s.velocity for s in self.results.states]),
            ),
        ):
            logged = np.array(record["values"])
            self.assertEqual(values.shape, logged.shape)
            self.assertGreater(abs(logged).max(), 1.0)
            np.testing.assert_allclose(values, logged, rtol=0, atol=1e-9 * abs(logged).max())
        self.assertLessEqual(abs(sum(s.iterations for s in self.results.states) - 587), 2)
        # The base has turned by 0.5 t^2 = 2 radians about y, as prescribed,
        # and the arm has left the plane of the spin.
        np.testing.assert_allclose(self.results.states[-1].rotation[0], [0.0, 2.0, 0.0], atol=1e-14)
        self.assertGreater(abs(self.results.states[-1].displacement[-1, 1]), 1e-4)

    def test_plot_variables(self):
        """Velocity, acceleration, rotation and the four beam variables
        against FEBio's plot file (single precision), to 1e-6 of the largest
        value of each. The acceleration of the state at time zero is zero in
        FEBio's file, which is written before the initial accelerations are
        solved for; the output follows the file."""
        febio = read_xplt(CASES / "febio" / "bm_spun_arm.xplt")
        compare_plot_files(self, febio, plot_file_from_results(self.model, self.results), 1e-6)
        self.assertEqual(abs(self.results.states[0].acceleration).max(), 0.0)

    def test_the_motion_starts_with_febio_initial_accelerations(self):
        """The force acts from time zero, so the first time step starts
        from M a = F (FESolidSolver2::InitAccelerations), with the
        rotational inertia of the beam in M and the angular accelerations
        of the solve not kept. Without them the first states would differ;
        with them the first logged state agrees to 1e-9 of its largest
        value."""
        logged = np.array(self.ref["records"][0]["values"])[1]
        self.assertGreater(abs(logged).max(), 0.0)
        np.testing.assert_allclose(self.results.states[1].displacement, logged, rtol=0, atol=1e-9 * abs(logged).max())


@unittest.skipUnless(SUITE, "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite")
class SpunArmOfTheSuiteTests(unittest.TestCase):
    @all_tier("suite problem bt04, 3600 dynamic time steps; 26 s on CPU, 50 s on a P100 (on reslnjolleyweb01, warm)")
    def test_bt04_runs_its_3600_steps_near_febio_iteration_count(self):
        """Suite problem bt04: an arm of four line3 beams spun about its
        base through two steps, 3600 time steps in all.

        What is held: the run completes in FEBio's 3600 time steps, and its
        iteration count is within 2 percent of the suite's stored 10282
        (10237 here on CPU).

        What is not: the stored solution norm. The last third of this run
        amplifies round-off. Against a FEBio 4.13.0 run of the same input
        (e4df3f8, with MKL) the displacements here agree to 3e-12 of the
        largest through t = 12, to 7e-8 at t = 15, and no longer at t = 18,
        the end; that FEBio run itself takes 10383 iterations, not the
        10282 of the suite's file, so two FEBio builds do not reach one end
        state either. The stable part of this motion is held on
        `bm_spun_arm`, against a stored FEBio run (DynamicAgreementTests).
        """
        model = read_feb(pathlib.Path(SUITE) / "Verify" / "bt04.feb")
        self.assertTrue(inspect_model(model).runnable)
        results = run(build_system(model, device=DEVICE))
        self.assertEqual(len(results.states) - 1, 3600)
        iterations = sum(s.iterations for s in results.states)
        self.assertLess(abs(iterations - 10282), 0.02 * 10282)


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
