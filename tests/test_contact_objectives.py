# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Smooth measures of contact (contact/objectives.py): limits against FEBio's
contact area and against the reaction force of a FEBio case, and gradients
against central differences, also through a solve.

DRAFT (contact in a run, November 2026).

    bk_contact_potential_patch   two hex8 blocks pressed together.
    sh_self_contact_fold         a quad4 shell surface folded onto itself.
"""

import hashlib
import itertools
import json
import pathlib
import unittest
import warnings

import numpy as np
import warp as wp
from support import DEVICE, all_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, run
from febio_warp.contact.objectives import MEASURES, coaptation_measures
from febio_warp.io import read_feb

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"


def solved(case, tier, dtol=None):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    model = read_feb(deck)
    if dtol is not None:
        model.steps[0].control.child("solver").set("dtol", dtol)
    system = build_system(model, device=DEVICE, contact=tier)
    results, states = run(system, keep_states=True)
    return system, results, states[-1].u.numpy().copy()


def tractions(measures):
    potential = measures.term.potential
    return np.linalg.norm(potential.point_forces(), axis=1) / potential.points.weight


def output_of(measures, name):
    """measures.output(name) without its warning about the gradient with
    respect to kc, for the tests that do not ask for that gradient
    (gradients_through_the_solve checks that the warning is given)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return measures.output(name)


class ValueTests(unittest.TestCase):
    def test_energy_is_the_energy_of_the_run(self):
        for tier in ("smooth", "febio-dev"):
            with self.subTest(tier=tier):
                system, results, u = solved("sh_self_contact_fold", tier)
                measures = coaptation_measures(system, 1.0)
                kept = results.states[-1].contact[measures.term.name]
                values = measures.values(u)
                self.assertAlmostEqual(values["contact energy"], kept["energy"], delta=1e-12 * kept["energy"])
                self.assertEqual(values["reference contact area"], kept["reference contact area"])
                self.assertEqual(values["pairs"], kept["pairs"])

    def test_soft_area_tends_to_the_reference_contact_area(self):
        """The soft contact area is below the reference contact area (FEBio's
        rule for the contact area, with the reference areas of the points
        and over both surfaces), grows as the traction scale shrinks, and
        reaches it in the limit. With FEBio's form of the law."""
        for case in ("sh_self_contact_fold", "bk_contact_potential_patch"):
            with self.subTest(case=case):
                system, _, u = solved(case, "febio-dev")
                measures = coaptation_measures(system, 1.0)
                area = measures.values(u)["reference contact area"]
                self.assertGreater(area, 0.0)
                largest = tractions(measures).max()
                soft = []
                for factor in (1.0, 1e-1, 1e-3, 1e-6, 1e-9):
                    measures.traction_scale = factor * largest
                    soft.append(measures.values(u)["soft contact area"])
                self.assertTrue(all(b > a for a, b in itertools.pairwise(soft)))
                self.assertLess(soft[0], 0.6 * area)
                # At the smallest scale the soft area is the reference area to
                # round-off, from below: equal in the last digit on some
                # runs on a GPU, where the sums are rounded in another
                # order (2 of 6 runs on a Tesla P100, November 30, 2026).
                self.assertLessEqual(soft[-1], area * (1.0 + 1e-14))
                self.assertAlmostEqual(soft[-1], area, delta=1e-9 * area)

    def test_contact_force_against_the_reaction_of_the_pressed_blocks(self):
        """Two blocks pressed together: the resultant of the contact forces
        on one block is the reaction force at the supports (which agrees
        with FEBio, test_contact_in_run). The contact force measure counts
        pair by pair, without directions, so it is above the resultant; by a
        tenth here."""
        system, results, u = solved("bk_contact_potential_patch", "febio-dev")
        measures = coaptation_measures(system, 1.0)
        force = measures.values(u)["contact force"]
        potential = measures.term.potential
        resultant = potential.point_forces()[potential.points.body == 0].sum(axis=0)
        reaction = results.states[-1].reaction_force.sum(axis=0)
        np.testing.assert_allclose(resultant[2], reaction[2], rtol=1e-8)
        self.assertGreater(force, abs(resultant[2]))
        self.assertLess(force, 1.2 * abs(resultant[2]))

    def test_nothing_in_contact_gives_zero(self):
        system, _, u = solved("bk_contact_potential_patch", "smooth")
        measures = coaptation_measures(system, 1.0)
        values = measures.values(np.zeros_like(u))  # the blocks start apart
        self.assertEqual(values["pairs"], 0)
        for name in MEASURES:
            self.assertEqual(values[name], 0.0)
            value, gradient = output_of(measures, name)(np.zeros_like(u))
            self.assertEqual(value, 0.0)
            self.assertEqual(abs(gradient).max(), 0.0)

    def test_settings_are_checked(self):
        system, _, u = solved("sh_self_contact_fold", "febio-dev")
        with self.assertRaises(ValueError):
            coaptation_measures(system, 0.0)
        with self.assertRaises(ValueError):
            coaptation_measures(system, 1.0, interface="no such interface")
        measures = coaptation_measures(system, 1.0)
        with self.assertRaises(ValueError):
            measures.output("contact area")  # the step function is not offered as an objective
        # FEBio's form of the law: values, and no gradients.
        self.assertFalse(measures.differentiable)
        with self.assertRaises(ValueError) as caught:
            output_of(measures, "contact energy")(u)
        self.assertIn("smooth", str(caught.exception))


class GradientTests(unittest.TestCase):
    """With the smooth tier of the law."""

    def test_gradient_in_the_displacements(self):
        """dJ/du of each measure against central differences along random
        directions, at the converged states of both cases. The pair list is
        selected again at each perturbed state."""
        rng = np.random.default_rng(0)
        for case in ("sh_self_contact_fold", "bk_contact_potential_patch"):
            system, _, u = solved(case, "smooth")
            measures = coaptation_measures(system, 1.0)
            measures.values(u)
            t = tractions(measures)
            measures.traction_scale = float(np.median(t[t > 0]))  # where the soft area is most sensitive
            for name in MEASURES:
                with self.subTest(case=case, measure=name):
                    output = output_of(measures, name)
                    value, gradient = output(u)
                    self.assertGreater(value, 0.0)
                    for _ in range(3):
                        d = rng.normal(size=u.shape)
                        h = 1e-6
                        difference = (output(u + h * d)[0] - output(u - h * d)[0]) / (2 * h)
                        self.assertLess(abs((gradient * d).sum() - difference), 1e-6 * abs(difference))

    def gradients_through_the_solve(self, name, quick=False):
        from febio_warp.sensitivity.check import check_parameter_gradients

        system, _, u = solved("sh_self_contact_fold", "smooth", dtol=1e-11)
        measures = coaptation_measures(system, 1.0)
        measures.values(u)
        t = tractions(measures)
        measures.traction_scale = float(np.median(t[t > 0]))
        # Without kc of the interface: these measures read the contact
        # tractions, which depend on kc directly as well as through the
        # solution, and the direct part dJ/dp of an output is not wired in
        # the adjoint (sensitivity/adjoint.py, "Limits of this template").
        # The output warns of it and names the parameter.
        # kc through the solution: test_parameter_load_curves.py.
        with self.assertWarnsRegex(UserWarning, "lacks the direct part"):
            output = measures.output(name)
        self.assertEqual(len(output.direct_parameters), 1)
        self.assertIn(output.direct_parameters[0], system.parameters())
        names = [n for n in system.parameters() if n not in output.direct_parameters]
        # Quick: the first material parameter, two runs where all four take eight.
        rows = check_parameter_gradients(system, output, rel_step=1e-4, parameters=names, entries=1 if quick else None)
        self.assertEqual(len(rows), 1 if quick else 4)  # the four material parameters of the shell
        self.assertTrue(all(abs(r.finite_difference) > 0 for r in rows))
        return max(r.relative_error for r in rows)

    def test_soft_area_through_a_solve_with_self_contact(self):
        """The gradient of the soft contact area with respect to the material
        parameters of the shell, by the adjoint, against central differences
        of the whole run: what an optimization of coaptation would use. One
        parameter here; all four, and the other measures, in the all tier."""
        self.assertLess(self.gradients_through_the_solve("soft contact area", quick=True), 1e-6)

    @all_tier(
        "every material parameter, for the soft area, the contact energy and the contact force; 44 s on CPU, 30 s on a P100 (on reslnjolleyweb01, warm)"
    )
    def test_every_measure_through_a_solve_with_self_contact(self):
        for name in ("soft contact area", "contact energy", "contact force"):
            with self.subTest(measure=name):
                self.assertLess(self.gradients_through_the_solve(name), 1e-6)


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
