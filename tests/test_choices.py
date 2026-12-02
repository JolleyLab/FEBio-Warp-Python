# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The choices of a run by area (analysis/choices.py): one argument of
`build_system` per area, with FEBio's behavior as one of its values."""

import copy
import inspect
import json
import pathlib
import unittest

import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import CHOICES, DEFAULTS, FEBIO, FEBIO_WARP, PRESETS, describe, summary
from febio_warp.analysis.steps import build_system, inspect_model
from febio_warp.io import read_feb

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"


def default_row(entry) -> bool:
    """A report row that says a default is not FEBio's, in an area other
    than the nonlinear strategy, which has a test of its own below (its row
    is on every model whose input asks for quasi-Newton updates, and FEBio's
    default does)."""
    return "the default" in entry.note and entry.where != "Newton strategy"


def smooth_row(entry) -> bool:
    """A report row that says an interface runs the smooth form by the
    choice of the run."""
    return 'contact="smooth"' in entry.note


def model_of(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    return read_feb(CASES / ref["input"])


class ChoiceTests(unittest.TestCase):
    def test_every_area_is_an_argument_of_build_system_with_its_default(self):
        signature = inspect.signature(build_system)
        for c in CHOICES:
            with self.subTest(area=c.area):
                self.assertEqual(signature.parameters[c.argument].default, c.default)
                self.assertIn(c.default, c.values)
                self.assertIn(c.febio, c.values)

    def test_where_the_defaults_are_not_febio(self):
        """The mass damping tangent and the slide-line tangent: the input is
        silent on both, the converged solution is the same, and each was
        measured, written down (docs/design/deviations.md) and agreed with
        Steve Maas (issue 70). Anything added here needs the same. In every
        other area an input is run as FEBio runs it."""
        differing = {c.argument for c in CHOICES if c.default != c.febio}
        self.assertEqual(differing, {"damping_tangent", "slide_line_tangent"})

    def test_the_preset_of_this_code(self):
        """FEBIO_WARP, `--preset febio_warp` of the runner: the settings
        that suit this code where they are not FEBio's. The smooth contact
        potential, which is another model, and the exact material tangent
        in place of a `tangent_scale`. A run asks for it; an input does
        not carry it (issue 70)."""
        self.assertEqual(set(PRESETS), {"febio", "febio_warp"})
        self.assertEqual({a for a in FEBIO_WARP if FEBIO_WARP[a] != DEFAULTS[a]}, {"contact", "material_tangent"})
        self.assertEqual((FEBIO_WARP["contact"], FEBIO_WARP["material_tangent"]), ("smooth", "exact"))
        system = build_system(model_of("sh_self_contact_fold"), device=DEVICE, **FEBIO_WARP)
        self.assertEqual(system.choices, FEBIO_WARP)
        (contact,) = [t for t in system.terms if getattr(t, "element_type", "") == "contact"]
        self.assertEqual(contact.tier, "smooth")

    def test_a_run_says_which_settings_it_uses(self):
        """The summary a run prints: the set in use by name, what is not
        FEBio's, and first of all whether the model is changed."""
        text = summary()
        self.assertEqual(text.splitlines()[0], "Settings of this run: the defaults.")
        self.assertIn("Not FEBio's value in 2 of", text)
        self.assertNotIn("NOT FEBIO'S MODEL", text)
        self.assertIn("FEBio's value in every area.", summary(FEBIO))
        self.assertEqual(summary(FEBIO).splitlines()[0], "Settings of this run: preset febio.")
        text = summary(FEBIO_WARP)
        self.assertEqual(text.splitlines()[0], "Settings of this run: preset febio_warp.")
        self.assertIn('NOT FEBIO\'S MODEL: contact potential, contact="smooth"', text)
        self.assertIn('For FEBio\'s: contact="febio"', text)
        # A single setting over a named set is said with it.
        first = summary({**FEBIO_WARP, "nonlinear": "newton"}, "febio_warp").splitlines()[0]
        self.assertEqual(first, 'Settings of this run: preset febio_warp, with nonlinear="newton".')
        first = summary({"nonlinear": "newton"}).splitlines()[0]
        self.assertEqual(first, 'Settings of this run: the defaults, with nonlinear="newton".')
        # The areas whose value changes the model come first in the list.
        listed = describe({"trusses": "tension-only"}).splitlines()
        self.assertTrue(listed[0].startswith("trusses in compression:"))
        self.assertIn("CHANGES THE MODEL", listed[0])

    def test_febio_in_every_area(self):
        system = build_system(model_of("sh_self_contact_fold"), device=DEVICE, **FEBIO)
        self.assertEqual(system.choices, FEBIO)
        self.assertEqual(system.damping_tangent, "febio")
        (contact,) = [t for t in system.terms if getattr(t, "element_type", "") == "contact"]
        self.assertEqual(contact.tier, "febio")
        self.assertFalse(any("the default" in e.note for e in system.report.entries))

    def test_defaults_and_what_the_report_says(self):
        system = build_system(model_of("sh_self_contact_fold"), device=DEVICE)
        self.assertEqual(system.choices, DEFAULTS)
        # Contact as the input has it, and no mass damping: nothing to say.
        self.assertFalse(any(default_row(e) for e in system.report.entries))
        # A model with mass damping in a dynamic step: the tangent is said too.
        damped = build_system(model_of("bk_mass_damping"), device=DEVICE)
        notes = [e.note for e in damped.report.entries if default_row(e)]
        self.assertEqual(len(notes), 1)
        self.assertIn('damping_tangent="febio"', notes[0])
        # The contact argument is about the contact potential only: with a
        # sliding-elastic interface beside a potential, a run built with the
        # smooth form has one row, on the potential.
        both = model_of("se_patch_to_target")
        potential = copy.deepcopy(model_of("sh_self_contact_fold").contact[0])
        potential.attrs["name"] = "self"
        potential.attrs["surface_pair"] = both.contact[0].attrs["surface_pair"]
        both.contact.append(potential)
        rows = [e for e in build_system(both, device=DEVICE, contact="smooth").report.entries if smooth_row(e)]
        self.assertEqual([(e.febio_name, e.where) for e in rows], [("contact potential", "self")])
        # A potential declared inside the only step acts in the run, and the
        # report says the same of it.
        in_step = model_of("sh_self_contact_fold")
        in_step.steps[0].contact, in_step.contact = in_step.contact, []
        notes = [e.note for e in build_system(in_step, device=DEVICE, contact="smooth").report.entries if smooth_row(e)]
        self.assertEqual(len(notes), 1)
        self.assertIn('build_system(model, contact="febio")', notes[0])
        self.assertFalse(any(default_row(e) for e in build_system(in_step, device=DEVICE).report.entries))
        # A model with neither has nothing to say.
        plain = build_system(model_of("ch_spring_chords"), device=DEVICE)
        self.assertFalse(any(default_row(e) for e in plain.report.entries))

    def test_slide_line_tangent(self):
        """The argument sets SlideLine.tangent, and the report says when the
        tangent in use is not FEBio's."""
        default = build_system(model_of("sl_fixed_curve"), device=DEVICE)
        (line,) = [t for t in default.terms if type(t).__name__ == "SlideLine"]
        self.assertEqual(line.tangent, "exact")
        (note,) = [e.note for e in default.report.entries if "slide_line_tangent" in e.note]
        self.assertIn("the default", note)
        self.assertIn('slide_line_tangent="febio"', note)
        febio = build_system(model_of("sl_fixed_curve"), device=DEVICE, **FEBIO)
        (line,) = [t for t in febio.terms if type(t).__name__ == "SlideLine"]
        self.assertEqual(line.tangent, "febio")
        self.assertFalse(any("slide_line_tangent" in e.note for e in febio.report.entries))

    def test_nonlinear_strategy(self):
        """The run follows the input's strategy unless it is built with
        another, and the report says when a run is full Newton where the input
        asks for updates between reformations."""
        from febio_warp.analysis.steps import newton_strategy
        from febio_warp.solvers.nonlinear.newton import BFGS, FullNewton, NewtonSettings

        model = model_of("sh_self_contact_fold")
        solver_record = model.steps[0].control.child("solver")
        # The stored input asks for full Newton (max_ups 0): the default run
        # is what the input asks, and the report has nothing to say.
        self.assertEqual(NewtonSettings.from_record(solver_record).max_ups, 0)
        asked = build_system(model, device=DEVICE)
        self.assertEqual([e for e in asked.report.entries if e.where == "Newton strategy"], [])
        # FEBio's default, ten updates between reformations: the default run
        # follows it, as does one that asks for the input's strategy by name.
        solver_record.child("qn_method").set("max_ups", 10)
        settings = NewtonSettings.from_record(solver_record)
        for febio in (build_system(model, device=DEVICE), build_system(model, device=DEVICE, nonlinear="input")):
            self.assertEqual(febio.nonlinear, "input")
            strategy, solver = newton_strategy(febio, settings, "sparse")
            self.assertIsInstance(strategy, BFGS)
            self.assertEqual(strategy.max_ups, settings.max_ups)
            self.assertEqual((strategy.linear_solver, solver), ("sparse", "sparse"))
            self.assertFalse(any(e.where == "Newton strategy" for e in febio.report.entries))
        # Full Newton whatever the input asks, by name: the report says so.
        newton = build_system(model, device=DEVICE, nonlinear="newton")
        strategy, solver = newton_strategy(newton, settings, "sparse")
        self.assertIsInstance(strategy, FullNewton)
        self.assertEqual((strategy.linear_solver, solver), ("sparse", "sparse"))
        (row,) = [e for e in newton.report.entries if e.where == "Newton strategy"]
        self.assertIn('nonlinear="newton": full Newton', row.note)
        self.assertNotIn("(the default)", row.note)
        self.assertIn("BFGS with max_ups 10", row.note)
        self.assertIn('nonlinear="input"', row.note)
        # "reuse" is full Newton with the linear solver that reuses factors.
        reuse = build_system(model, device=DEVICE, nonlinear="reuse")
        strategy, solver = newton_strategy(reuse, settings, "sparse")
        self.assertIsInstance(strategy, FullNewton)
        self.assertEqual((strategy.linear_solver, solver), ("cudss-reuse", "cudss-reuse"))
        # A method that is not built is refused, with the way to run the input
        # with full Newton; a run built as full Newton does not follow it.
        solver_record.child("qn_method").attrs["type"] = "JFNK"
        for asked in ({}, {"nonlinear": "input"}):
            with self.assertRaisesRegex(NotImplementedError, 'nonlinear="newton"'):
                build_system(model, device=DEVICE, **asked)
        build_system(model, device=DEVICE, nonlinear="newton")

    def test_the_report_lists_the_quasi_newton_settings(self):
        """Every built qn_method and the settings of FEBio's loop are listed
        as implemented, with the choice that follows them; a method that is
        not built is listed as having no effect, and the model still runs
        as full Newton, nonlinear="newton"."""
        from febio_warp.coverage import QN_METHODS

        for method in (*QN_METHODS, "JFNK"):
            with self.subTest(qn_method=method):
                model = model_of("sh_self_contact_fold")
                record = model.steps[0].control.child("solver")
                record.child("qn_method").attrs["type"] = method
                for tag, value in (("reform_each_time_step", 0), ("diverge_reform", 0), ("max_residual", 1e10)):
                    record.set(tag, value)
                report = inspect_model(model)
                self.assertTrue(report.runnable)
                rows = {e.febio_name: e for e in report.entries if e.category == "solver setting"}
                for tag in ("reform_each_time_step", "diverge_reform", "max_residual"):
                    self.assertEqual(rows[tag].status, "implemented")
                    self.assertIn('nonlinear="input"', rows[tag].note)
                if method in QN_METHODS:
                    self.assertEqual(rows["qn_method"].status, "implemented")
                    self.assertIn(method, rows["qn_method"].note)
                else:
                    self.assertEqual(rows["qn_method"].status, "no effect here")
                    self.assertIn(f'"{method}" is not built', rows["qn_method"].note)

    def test_a_value_that_does_not_exist_is_refused_with_the_list(self):
        with self.assertRaises(ValueError) as caught:
            build_system(model_of("sh_self_contact_fold"), device=DEVICE, contact="kamensky")
        self.assertIn('"febio", "smooth"', str(caught.exception))

    def test_describe(self):
        text = describe()
        self.assertIn('contact potential: contact="febio" (FEBio\'s)', text)
        self.assertIn(
            'contact potential: contact="smooth" (CHANGES THE MODEL, not FEBio\'s; for FEBio\'s: contact="febio")',
            describe(FEBIO_WARP),
        )
        self.assertIn('tension-only springs: springs="febio" (FEBio\'s)', text)
        self.assertEqual(len(text.splitlines()), len(CHOICES))
        self.assertNotIn("not FEBio's", describe(FEBIO))


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
