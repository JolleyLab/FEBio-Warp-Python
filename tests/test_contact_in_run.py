# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The contact potential in a run (contact/in_run.py), against FEBio.

DRAFT (contact in a run, November 2026).

    bk_contact_potential_patch   two hex8 blocks with surface meshes that do
                                 not match, pressed together (the setup of
                                 suite problem co62 on a small mesh).
    sh_self_contact_fold         a quad4 shell surface folded onto itself,
                                 with the contact settings of the open mitral
                                 input (kc 2, R_out 0.5, w_tol 0.6).

The FEBio results of both were stored before this code existed.
"""

import hashlib
import itertools
import json
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import FEBIO
from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.assembly.system import SolveError
from febio_warp.io import read_feb
from febio_warp.sensitivity import adjoint
from febio_warp.solvers.nonlinear.newton import NewtonSettings, solve_step

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def record(ref, name):
    rec = next(r for r in ref["records"] if name in r["data"])
    return rec["items"], np.array(rec["values"]), rec["data"]


def contact_terms(system):
    return [t for t in system.terms if getattr(t, "element_type", "") == "contact"]


class FebioAgreementTests(unittest.TestCase):
    def nodal(self, model, results, ref, name, field):
        items, logged, names = record(ref, name)
        nodes = model.mesh.node_index(items)
        column = "xyz".index(name[-1])
        mine = np.stack([getattr(s, field)[nodes, column] for s in results.states])
        return mine, logged[:, :, names.index(name)]

    def test_two_blocks_pressed_together(self):
        ref, model = load("bk_contact_potential_patch")
        system = build_system(model, device=DEVICE, contact="febio-4.13")
        results = run(system)
        mine, logged = self.nodal(model, results, ref, "Rz", "reaction_force")
        self.assertLess(abs(mine - logged).max() / abs(logged).max(), 1e-10)
        items, logged, _ = record(ref, "sx")
        stress = np.stack([np.concatenate([s.stress[b.name] for b in model.mesh.blocks]) for s in results.states])
        self.assertLess(abs(stress[:, np.array(items) - 1] - logged).max() / abs(logged).max(), 1e-10)
        # The blocks start apart: no pairs, and one iteration per step, until they meet.
        self.assertEqual(results.states[1].iterations, 1)
        (contact,) = contact_terms(system)
        self.assertGreater(contact.pairs, 0)
        # Contact outputs are kept per state under the interface's name: no
        # contact while the blocks are apart, then a contact area that
        # counts the points in contact on both faces and does not shrink as
        # the blocks are pressed together.
        area = [s.contact[contact.name]["reference contact area"] for s in results.states]
        self.assertEqual(area[1], 0.0)
        self.assertGreater(area[-1], 0.0)
        self.assertTrue(all(b >= a for a, b in itertools.pairwise(area)))
        self.assertEqual(results.states[-1].contact[contact.name]["pairs"], contact.pairs)
        self.assertGreater(float(abs(logged[-1]).max()), 0.0)

    def test_normal_test_per_element_pair(self):
        """`bk_contact_potential_w_tol`: the two blocks with `w_tol` 0.97,
        where most point pairs fail the normal test on their own while their
        element pair is active, so FEBio's rule (per element pair, since
        November 30, 2026; contact/search.py) and a test per point pair are
        two models. Reaction force and stress against FEBio (4.13.0 at
        e4df3f8) to 1e-10 of the largest value, as for the case without the
        test. With the test per point pair this input does not converge
        (time 0.35), which is how the difference was first seen."""
        ref, model = load("bk_contact_potential_w_tol")
        system = build_system(model, device=DEVICE, contact="febio-4.13")
        (contact,) = contact_terms(system)
        self.assertTrue(contact.element_pairs)
        results = run(system)
        mine, logged = self.nodal(model, results, ref, "Rz", "reaction_force")
        self.assertGreater(abs(logged).max(), 1e-3)
        self.assertLess(abs(mine - logged).max() / abs(logged).max(), 1e-10)
        items, logged, _ = record(ref, "sx")
        stress = np.stack([np.concatenate([s.stress[b.name] for b in model.mesh.blocks]) for s in results.states])
        self.assertLess(abs(stress[:, np.array(items) - 1] - logged).max() / abs(logged).max(), 1e-10)
        # Pairs are listed that are not summed: the list holds every point
        # pair in range, and the count is of those of active element pairs.
        self.assertGreater(contact.candidates, 0)
        self.assertLessEqual(contact.pairs, contact.candidates)

    def test_the_rule_is_not_used_without_the_tests(self):
        """`w_tol` 0 and `R0_min` 0 (suite co62, bk_contact_potential_patch):
        every element pair in range is active, and the path is the one it
        was. The smooth form of the law never uses the rule."""
        _, model = load("bk_contact_potential_patch")
        (contact,) = contact_terms(build_system(model, device=DEVICE, contact="febio-4.13"))
        self.assertFalse(contact.element_pairs)
        _, model = load("bk_contact_potential_w_tol")
        (contact,) = contact_terms(build_system(model, device=DEVICE, contact="smooth"))
        self.assertFalse(contact.element_pairs)

    def test_shell_folded_onto_itself(self):
        """Self-contact of one surface, with w_tol above zero, by FEBio's
        rule per element pair. (On this case a test per point pair gives
        the same pairs, so it does not tell the two apart;
        `bk_contact_potential_w_tol` and tests/test_contact_element_pairs.py
        do.)"""
        ref, model = load("sh_self_contact_fold")
        results = run(build_system(model, device=DEVICE, contact="febio-4.13"))
        mine, logged = self.nodal(model, results, ref, "Rz", "reaction_force")
        self.assertLess(abs(mine - logged).max() / abs(logged).max(), 1e-8)
        for name in ("ux", "uy"):
            mine, logged = self.nodal(model, results, ref, name, "displacement")
            self.assertLess(abs(mine - logged).max(), 1e-9)
        entry = next(e for e in inspect_model(model).entries if e.category == "contact")
        self.assertIn("w_tol", entry.note)


class SmoothTierTests(unittest.TestCase):
    """The smooth form of the law, for gradients (contact/in_run.py, TIERS;
    decisions K6 and K7): no normal test, exclusion by neighbors and by
    reference distance, reference weights. Not FEBio's model: FEBio's form
    is what a `contact potential` runs and what the comparisons with FEBio
    use. The smooth form is the type `smooth contact potential` of an
    input, or contact="smooth" of a run, which the preset of this code
    includes."""

    def at_the_end(self, case, tier):
        _, model = load(case)
        system = build_system(model, device=DEVICE, contact=tier)
        results, states = run(system, keep_states=True)
        (contact,) = contact_terms(system)
        return system, contact, results, states[-1]

    def contact_force_and_energy(self, system, contact, u):
        from febio_warp.assembly.system import State

        state = State(0.0, wp.array(u, dtype=wp.vec3d, device=DEVICE))
        contact.update(state)
        force = wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE)
        contact.residual(state, None, force)
        return force.numpy().copy(), contact.potential.energy_value()

    def test_settings(self):
        _, model = load("sh_self_contact_fold")
        smooth = build_system(model, device=DEVICE, contact="smooth")
        (contact,) = contact_terms(smooth)
        self.assertEqual(smooth.choices["contact"], "smooth")
        self.assertEqual(contact.tier, "smooth")
        # and the report of the system says that it is not FEBio's model, and how to get FEBio's
        (row,) = [e for e in smooth.report.entries if 'contact="smooth"' in e.note]
        self.assertNotIn("the default", row.note)
        self.assertIn('"smooth contact potential"', row.note)
        self.assertIn('contact="febio-dev"', row.note)
        self.assertEqual(contact.potential.weight_mode, "reference")
        self.assertEqual(contact.potential.params.r_self, 1.5 * 0.5)  # 1.5 R_out
        # A `contact potential` runs FEBio's law unless the run or the input says otherwise.
        # FEBio's law since its commit 95d1998a, with reference weights, is
        # the default and FEBio's value.
        for chosen in ({}, {"contact": "febio-dev"}):
            asked = build_system(model, device=DEVICE, **chosen)
            self.assertEqual(asked.choices["contact"], "febio-dev")
            (febio,) = contact_terms(asked)
            self.assertEqual((febio.tier, febio.potential.weight_mode), ("febio-dev", "reference"))
            self.assertFalse(any('contact="' in e.note for e in asked.report.entries))
        # The law of 4.13.0, by name, with the current weights, and a row in
        # the report that says how to get FEBio's.
        earlier = build_system(model, device=DEVICE, contact="febio-4.13")
        (febio,) = contact_terms(earlier)
        self.assertEqual((febio.tier, febio.potential.weight_mode), ("febio-4.13", "current"))
        (row,) = [e for e in earlier.report.entries if 'contact="febio-4.13"' in e.note]
        self.assertIn("4.13.0", row.note)
        self.assertNotIn("smooth contact potential", row.note)
        self.assertIn('build_system(model, contact="febio-dev")', row.note)
        with self.assertRaises(ValueError):
            build_system(model, device=DEVICE, contact="other")
        # The value of before December 3, 2026 is refused, with a message
        # that names the two laws, so that no call changes its law unseen.
        with self.assertRaises(ValueError) as caught:
            build_system(model, device=DEVICE, contact="febio")
        self.assertIn('"febio-dev"', str(caught.exception))
        self.assertIn('"febio-4.13"', str(caught.exception))

    def smooth_input(self, folder, w_tol=None):
        """The fold input with its interface named as the smooth type, as a
        file: the type string changed and `w_tol` taken out (or set)."""
        ref = json.loads((CASES / "febio" / "sh_self_contact_fold.json").read_text())
        text = (CASES / ref["input"]).read_text()
        self.assertEqual(text.count('type="contact potential"'), 1)
        text = text.replace('type="contact potential"', 'type="smooth contact potential"')
        start, end = text.index("<w_tol>"), text.index("</w_tol>") + len("</w_tol>")
        text = text[:start] + (f"<w_tol>{w_tol}</w_tol>" if w_tol is not None else "") + text[end:]
        path = pathlib.Path(folder) / "smooth.feb"
        path.write_text(text)
        return read_feb(path)

    def test_the_type_of_the_input_chooses_the_form(self):
        """An input that names `smooth contact potential` runs the smooth
        form with the defaults of a run, and is marked as not FEBio's; it is
        the run of the `contact potential` input built with
        contact="smooth"."""
        from febio_warp.contact.in_run import FEBIO_WARP_ONLY, SMOOTH_TYPE

        with tempfile.TemporaryDirectory() as folder:
            model = self.smooth_input(folder)
            refused = self.smooth_input(folder, w_tol=0.6)
        (rec,) = model.contact
        self.assertEqual(rec.type, SMOOTH_TYPE)
        (entry,) = [e for e in inspect_model(model).entries if e.category == "contact"]
        self.assertEqual((entry.febio_name, entry.status), (SMOOTH_TYPE, "implemented"))
        self.assertIn(FEBIO_WARP_ONLY, entry.note)
        system = build_system(model, device=DEVICE)
        self.assertEqual(system.choices["contact"], "febio-dev")  # as the input has them: it names the smooth form
        (contact,) = contact_terms(system)
        self.assertEqual((contact.tier, contact.potential.weight_mode), ("smooth", "reference"))
        self.assertTrue(contact.step_rule)
        self.assertFalse(any('contact="' in e.note for e in system.report.entries))
        results = run(system)
        _, plain = load("sh_self_contact_fold")
        by_argument = run(build_system(plain, device=DEVICE, contact="smooth"))
        self.assertEqual([s.iterations for s in results.states], [s.iterations for s in by_argument.states])
        np.testing.assert_allclose(
            results.states[-1].displacement, by_argument.states[-1].displacement, rtol=0, atol=1e-12
        )
        # The smooth form has no normal test: an input that sets one is refused.
        report = inspect_model(refused)
        self.assertFalse(report.runnable)
        (entry,) = [e for e in report.entries if e.category == "contact"]
        self.assertIn("w_tol", entry.note)

    def test_the_step_limit_is_off_for_febio_form(self):
        """No node farther than R_out in one iterate: a rule of this code.
        Off for FEBio's form, where the line search decides the step as in
        FEBio; on for the smooth form; on for all with
        contact_step_limit="R_out"."""
        _, model = load("sh_self_contact_fold")
        for chosen in ({}, FEBIO):
            (febio,) = contact_terms(build_system(model, device=DEVICE, **chosen))
            self.assertEqual((febio.tier, febio.step_rule, febio.max_move), ("febio-dev", False, None))
        (smooth,) = contact_terms(build_system(model, device=DEVICE, contact="smooth"))
        self.assertEqual((smooth.step_rule, smooth.max_move), (True, smooth.r_out))
        (limited,) = contact_terms(build_system(model, device=DEVICE, contact_step_limit="R_out"))
        self.assertEqual((limited.tier, limited.max_move), ("febio-dev", limited.r_out))

    def test_margin_of_the_pair_list_does_not_change_the_run(self):
        """The smooth tier keeps its pair list over iterates with a margin
        (in_run.SMOOTH_SKIN). A run without the margin takes the same
        iterations and ends at the same state."""
        from febio_warp.contact import in_run

        _, contact, with_margin, _ = self.at_the_end("sh_self_contact_fold", "smooth")
        self.assertGreater(contact.potential.search.skin, 0.0)
        self.assertGreater(contact.potential.search.reuses, 0)
        self.assertGreaterEqual(contact.candidates, contact.pairs)
        kept = in_run.SMOOTH_SKIN
        in_run.SMOOTH_SKIN = 0.0
        try:
            _, plain, without, _ = self.at_the_end("sh_self_contact_fold", "smooth")
        finally:
            in_run.SMOOTH_SKIN = kept
        self.assertEqual(plain.potential.search.skin, 0.0)
        self.assertEqual(plain.pairs, contact.pairs)
        self.assertEqual([s.iterations for s in without.states], [s.iterations for s in with_margin.states])
        u, v = without.states[-1].displacement, with_margin.states[-1].displacement
        self.assertLess(abs(u - v).max(), 1e-10 * abs(u).max())

    def test_close_to_febio_form_on_the_small_cases(self):
        """A different model, so not equal: within a few percent here, with
        the same active pairs."""
        for case in ("sh_self_contact_fold", "bk_contact_potential_patch"):
            with self.subTest(case=case):
                _, febio, a, _ = self.at_the_end(case, "febio-dev")
                _, smooth, b, _ = self.at_the_end(case, "smooth")
                self.assertEqual(smooth.pairs, febio.pairs)
                u, v = a.states[-1].displacement, b.states[-1].displacement
                self.assertLess(abs(u - v).max() / abs(u).max(), 0.05)
                r, q = a.states[-1].reaction_force, b.states[-1].reaction_force
                self.assertLess(abs(r - q).max() / abs(r).max(), 0.1)

    def test_force_is_the_gradient_of_an_energy_and_the_tangent_its_derivative(self):
        """What the adjoint through closure needs. With the smooth form the
        contact force is minus the gradient of the contact energy, and the
        contact tangent is minus the derivative of the force, both checked by
        central differences along random directions at a state with contact.
        So also with FEBio's form since its commit 95d1998a ("febio-dev",
        reference weights), for the pairs of the state. With FEBio's form
        through 4.13.0 the weights follow the current configuration and are
        not differentiated, so the tangent is not that derivative."""
        rng = np.random.default_rng(0)
        errors = {}
        for tier in ("smooth", "febio-dev", "febio-4.13"):
            system, contact, _, state = self.at_the_end("sh_self_contact_fold", tier)
            u = state.u.numpy().copy()
            self.assertGreater(contact.pairs, 0)
            from febio_warp.solvers.linear.warp_linear import dense

            contact.update(state)
            free = wp.array(np.ones((system.n, 3)), dtype=wp.vec3d, device=DEVICE)
            K = dense(contact.contact_matrix(free))
            f0, _ = self.contact_force_and_energy(system, contact, u)
            loaded = np.flatnonzero(np.linalg.norm(f0, axis=1) > 0)
            h, worst_energy, worst_tangent = 1e-5, 0.0, 0.0
            for _ in range(4):
                d = np.zeros_like(u)
                d[loaded] = rng.normal(size=(len(loaded), 3))
                fp, Ep = self.contact_force_and_energy(system, contact, u + h * d)
                fm, Em = self.contact_force_and_energy(system, contact, u - h * d)
                dE = (Ep - Em) / (2 * h)
                worst_energy = max(worst_energy, abs(dE + (f0 * d).sum()) / abs(dE))
                dF = (fp - fm).reshape(-1) / (2 * h)
                worst_tangent = max(worst_tangent, abs(dF + K @ d.reshape(-1)).max() / abs(dF).max())
            errors[tier] = (worst_energy, worst_tangent)
        self.assertLess(errors["smooth"][0], 1e-6)
        self.assertLess(errors["smooth"][1], 1e-6)
        # FEBio's form since its commit 95d1998a: weights of the reference
        # surface, so for the pairs held the force is the gradient of the
        # energy and the tangent its derivative.
        self.assertLess(errors["febio-dev"][0], 1e-6)
        self.assertLess(errors["febio-dev"][1], 1e-6)
        # FEBio's form through 4.13.0: off by far more than the difference
        # quotient's error.
        self.assertGreater(errors["febio-4.13"][1], 100 * errors["smooth"][1])


class GradientThroughContactTests(unittest.TestCase):
    """Adjoint gradients through a solve with self-contact
    (sh_self_contact_fold), against central differences of the whole run.

    The adjoint solve uses the transpose of the system matrix at the
    converged state, contact tangent included, with the pairs as they are
    there. With the smooth tier that is exact: the contact tangent is the
    derivative of the contact force, and a pair enters or leaves at zero
    force and zero stiffness, so holding the pairs fixed loses nothing. With
    FEBio's form the tangent is not that derivative, and the gradient is off
    by several percent."""

    def gradients(self, tier, quick=False):
        from febio_warp.sensitivity.check import check_parameter_gradients

        _, model = load("sh_self_contact_fold")
        model.steps[0].control.child("solver").set("dtol", 1e-11)
        system = build_system(model, device=DEVICE, contact=tier)
        _, states = run(system, keep_states=True)
        (contact,) = contact_terms(system)
        self.assertGreater(contact.pairs, 0)
        u = states[-1].u.numpy()
        k = np.unravel_index(np.argmax(abs(u) * system.fields.free), u.shape)

        def output(u, k=k):
            dJ = np.zeros_like(u)
            dJ[k] = 1.0
            return float(u[k]), dJ

        # Quick: the first material parameter of the shell and kc of the
        # interface, four runs where all five scalars take ten.
        rows = check_parameter_gradients(system, output, rel_step=1e-4, entries=1 if quick else None)
        # The four material parameters of the shell, and kc of the interface.
        self.assertEqual(len(rows), 2 if quick else 5)
        self.assertEqual(len({r.parameter for r in rows}), 2)
        self.assertTrue(all(abs(r.finite_difference) > 0 for r in rows))
        return max(r.relative_error for r in rows)

    def test_smooth_tier_gradient_matches_central_differences(self):
        """One material parameter and kc; every parameter in the comprehensive tier."""
        self.assertLess(self.gradients("smooth", quick=True), 1e-6)

    @comprehensive_tier("the same check for every parameter of the system; about 9 s on CPU")
    def test_smooth_tier_gradient_for_every_parameter(self):
        self.assertLess(self.gradients("smooth"), 1e-6)  # 7e-9 when this was written

    @comprehensive_tier(
        "the same gradient check with FEBio's form of the law, which fails it by design; about 20 s on CPU"
    )
    def test_febio_form_gradient_does_not(self):
        """Not a defect of FEBio, which has no adjoint: its contact tangent
        is a Newton tangent. The point is that this code's adjoint must not
        be built on it (decision K7)."""
        with self.assertRaisesRegex(NotImplementedError, "febio-dev"):
            self.gradients("febio-4.13", quick=True)
        with mock.patch.object(adjoint, "refuse_current_weights", lambda system: None):
            self.assertGreater(self.gradients("febio-4.13"), 1e-2)  # 7e-2 when this was written


class OneSurfaceUnderTwoNamesTests(unittest.TestCase):
    """Self-contact written as two surfaces over the same facets, as some
    inputs have it (the public FINESSE inputs). It is the same problem as
    one surface against itself and must give the same run, in both tiers:
    FEBio excludes neighbors and applies R0_min whichever surface an
    element is listed under."""

    def run_fold(self, tier, two_names):
        import copy

        _, model = load("sh_self_contact_fold")
        if two_names:
            pair = next(r for r in model.mesh.other if r.tag == "SurfacePair")
            name = str(pair.get("secondary"))
            twin = copy.deepcopy(model.mesh.surfaces[name])
            twin.name = name + "_again"
            model.mesh.surfaces[twin.name] = twin
            pair.set("secondary", twin.name)
        system = build_system(model, device=DEVICE, contact=tier)
        (contact,) = contact_terms(system)
        return contact, run(system)

    def test_same_run_as_one_surface_against_itself(self):
        for tier in ("febio-dev", "smooth"):
            with self.subTest(tier=tier):
                one, a = self.run_fold(tier, two_names=False)
                two, b = self.run_fold(tier, two_names=True)
                self.assertTrue(two.surfaces_share_nodes)
                self.assertEqual(two.pairs, 2 * one.pairs)  # each pair from both sides
                self.assertEqual([s.iterations for s in a.states], [s.iterations for s in b.states])
                u, v = a.states[-1].displacement, b.states[-1].displacement
                self.assertLess(abs(u - v).max(), 1e-9 * abs(u).max())
                # and nothing acts in the undeformed state
                self.assertEqual(two.pairs_in_reference_state(), 0)

    def test_pairs_that_act_in_the_undeformed_state_are_reported(self):
        """The look `build_system` takes at the reference state. Without the
        exclusion of neighbors and with no normal test, points within one
        flat piece of the fold are within R_out of each other from the
        start; the report of the system says how many."""
        _, model = load("sh_self_contact_fold")
        for form in ("febio-dev", "febio-4.13", "smooth"):
            clean = build_system(model, device=DEVICE, contact=form)
            self.assertFalse(any("undeformed configuration" in e.note for e in clean.report.entries))
        record = model.contact[0]
        record.set("exclude_neighbors", 0)
        record.set("w_tol", 0.0)
        loose = build_system(model, device=DEVICE, contact="febio-4.13")
        (row,) = [e for e in loose.report.entries if "undeformed configuration" in e.note]
        self.assertIn("point pairs are within R_out", row.note)


class StepRuleTests(unittest.TestCase):
    def test_a_move_beyond_r_out_rejects_the_step(self):
        """No node may move farther than R_out in one iterate, where the
        rule is on (the smooth form, or contact_step_limit="R_out"). Taking
        the whole approach of the two blocks in one step breaks the rule."""
        _, model = load("bk_contact_potential_patch")
        system = build_system(model, device=DEVICE, contact="febio-4.13", contact_step_limit="R_out")
        (contact,) = contact_terms(system)
        self.assertEqual(contact.max_move, 0.5)
        contact.r_out = 0.01  # far below the driven displacement of one step
        settings = NewtonSettings.from_record(model.steps[0].control.child("solver"))
        with self.assertRaises(SolveError) as caught:
            solve_step(system, system.state(), 1.0, settings)
        self.assertIn("R_out", str(caught.exception))


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
