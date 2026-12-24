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

from febio_warp.analysis.choices import CHOICES, DEFAULTS, FEBIO, FEBIO_4_13, FEBIO_WARP, PRESETS, describe, summary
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
        """Nowhere: in every area an input is run as FEBio runs it. The two
        defaults that were not FEBio's value, the exact tangents of mass
        damping and of the slide-line, are FEBio's since its commits 95263fa
        and e71ed38 (Steve Maas, issue 70; confirmed with a build at e71ed38,
        docs/design/deviations.md, rows 1 and 8a). A default that moves away
        from FEBio's value needs a measurement, a row there and agreement."""
        self.assertEqual(DEFAULTS, FEBIO)

    def test_febio_4_13_where_febio_has_changed_since(self):
        """FEBIO_4_13, `--preset febio_4_13`: the contact potential and the
        stiffness of mass damping and of the slide-line as FEBio 4.13.0 has
        them, which the stored references and their iteration counts were
        made with. FEBio's value in every other area."""
        differing = {a for a in FEBIO if FEBIO_4_13[a] != FEBIO[a]}
        self.assertEqual(differing, {"contact", "damping_tangent", "slide_line_tangent"})
        self.assertEqual({FEBIO_4_13[a] for a in differing}, {"febio-4.13"})
        for c in CHOICES:
            if c.febio_4_13 is not None:
                self.assertIn(c.febio_4_13, c.values)
        text = summary(FEBIO_4_13)
        self.assertEqual(text.splitlines()[0], "Settings of this run: preset febio_4_13.")
        self.assertIn("FEBio's value through 4.13.0, changed in FEBio since, in 3 of", text)
        self.assertNotIn("Not FEBio's value", text)
        self.assertIn('for FEBio\'s: damping_tangent="febio"', text)

    def test_the_preset_of_this_code(self):
        """FEBIO_WARP, `--preset febio_warp` of the runner: the settings
        that suit this code where they are not FEBio's. The smooth contact
        potential, which is another model, the exact material tangent in
        place of a `tangent_scale`, the invariant beam with its cap on the
        rotation of an iterate, the closest-point form of the edge-to-surface
        sliding contact with its rounded rim and the bracketing line search
        (docs/design/beams.md, 'Robustness'). A run asks for it; an input does
        not carry it (issue 70)."""
        self.assertEqual(set(PRESETS), {"febio", "febio_4_13", "febio_warp"})
        self.assertEqual(
            {a for a in FEBIO_WARP if FEBIO_WARP[a] != DEFAULTS[a]},
            {"contact", "damping_tangent", "material_tangent", "beams", "edge_contact", "line_search"},
        )
        self.assertEqual(FEBIO_WARP["damping_tangent"], "exact")
        self.assertEqual(
            (FEBIO_WARP["contact"], FEBIO_WARP["material_tangent"], FEBIO_WARP["beams"]),
            ("smooth", "exact", "invariant"),
        )
        # MJ, December 7, 2026: the three defaults of the preset for a beam
        # frame; FEBio's under `--preset febio` and by default.
        # The bracket only where the model has an edge contact (MJ, December 7, 2026).
        self.assertEqual((FEBIO_WARP["edge_contact"], FEBIO_WARP["line_search"]), ("closest", "edge-contact"))
        self.assertEqual((FEBIO["edge_contact"], FEBIO["line_search"]), ("febio", "febio"))
        beam = model_of("es_e3_beam_on_tri3_plate")
        self.assertEqual(build_system(beam, device=DEVICE, **FEBIO_WARP).line_search, "bracket")
        self.assertEqual(build_system(beam, device=DEVICE, **FEBIO).line_search, "febio")
        caps = lambda **choices: [
            getattr(t, "rotation_cap", None) for t in build_system(beam, device=DEVICE, **choices).terms
        ]
        self.assertIn(1.0, caps(**FEBIO_WARP))
        self.assertFalse(any(caps(**FEBIO)))
        system = build_system(model_of("sh_self_contact_fold"), device=DEVICE, **FEBIO_WARP)
        self.assertEqual(system.choices, FEBIO_WARP)
        (contact,) = [t for t in system.terms if getattr(t, "element_type", "") == "contact"]
        self.assertEqual(contact.tier, "smooth")

    def test_a_run_says_which_settings_it_uses(self):
        """The summary a run prints: the set in use by name, what is not
        FEBio's, and first of all whether the model is changed."""
        text = summary()
        self.assertEqual(text.splitlines()[0], "Settings of this run: the defaults.")
        self.assertIn("FEBio's value in every area.", text)
        self.assertNotIn("NOT FEBIO'S MODEL", text)
        # The defaults are FEBio's value in every area, so the two are one
        # set; a run that asked for the preset is told so by its name.
        self.assertEqual(summary(FEBIO), text)
        self.assertEqual(summary(FEBIO, "febio").splitlines()[0], "Settings of this run: preset febio.")
        text = summary(FEBIO_WARP)
        self.assertEqual(text.splitlines()[0], "Settings of this run: preset febio_warp.")
        # The preset of this code differs from FEBio in its own values only,
        # now that the exact tangents are FEBio's.
        self.assertIn(
            "Not FEBio's value in 6 of 14 areas: contact potential, mass damping tangent, material tangent, beam element, edge-to-surface sliding contact, line search.",
            text,
        )
        self.assertIn('NOT FEBIO\'S MODEL: contact potential, contact="smooth"', text)
        self.assertIn('For FEBio\'s: contact="febio-dev"', text)
        # A model with no contact potential is not changed by it: no such
        # line, though the value is still listed as not FEBio's.
        self.assertIn('NOT FEBIO\'S MODEL: beam element, beams="invariant"', text)
        text = summary(FEBIO_WARP, unused=("contact", "beams", "edge_contact"))
        self.assertNotIn("NOT FEBIO'S MODEL", text)
        self.assertIn(
            "Not FEBio's value in 6 of 14 areas: contact potential, mass damping tangent, material tangent, beam element, edge-to-surface sliding contact, line search.",
            text,
        )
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
        self.assertEqual(
            build_system(model_of("bk_mass_damping"), device=DEVICE, **FEBIO_4_13).damping_tangent, "febio-4.13"
        )
        (contact,) = [t for t in system.terms if getattr(t, "element_type", "") == "contact"]
        self.assertEqual(contact.tier, "febio-dev")
        self.assertFalse(any("the default" in e.note for e in system.report.entries))

    def test_defaults_and_what_the_report_says(self):
        system = build_system(model_of("sh_self_contact_fold"), device=DEVICE)
        self.assertEqual(system.choices, DEFAULTS)
        # Contact as the input has it, and no mass damping: nothing to say.
        self.assertFalse(any(default_row(e) for e in system.report.entries))
        # A model with mass damping in a dynamic step: the default tangent
        # is FEBio's, so nothing to say; the stiffness of 4.13.0 is said.
        damped = build_system(model_of("bk_mass_damping"), device=DEVICE)
        self.assertFalse(any("damping_tangent" in e.note for e in damped.report.entries))
        earlier = build_system(model_of("bk_mass_damping"), device=DEVICE, **FEBIO_4_13)
        (note,) = [e.note for e in earlier.report.entries if "damping_tangent" in e.note]
        self.assertIn("FEBio through 4.13.0", note)
        self.assertIn('damping_tangent="febio"', note)
        # With a static step FEBio adds the stiffness of the load there too;
        # the default does, the derivative does not: said for "exact".
        self.assertFalse(
            any(
                e.where == "Newton tangent, static step"
                for e in build_system(model_of("sh_two_step_pressure"), device=DEVICE).report.entries
            )
        )
        two_step = build_system(model_of("sh_two_step_pressure"), device=DEVICE, damping_tangent="exact")
        (row,) = [e for e in two_step.report.entries if e.where == "Newton tangent, static step"]
        self.assertIn("iteration counts of a static step can differ", row.note)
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
        self.assertIn('build_system(model, contact="febio-dev")', notes[0])
        self.assertFalse(any(default_row(e) for e in build_system(in_step, device=DEVICE).report.entries))
        # A model with neither has nothing to say.
        plain = build_system(model_of("ch_spring_chords"), device=DEVICE)
        self.assertFalse(any(default_row(e) for e in plain.report.entries))

    def test_slide_line_tangent(self):
        """The argument sets SlideLine.tangent, and the report says when the
        tangent in use is not FEBio's: the stiffness of FEBio 4.13.0."""
        for chosen in ({}, FEBIO):
            default = build_system(model_of("sl_fixed_curve"), device=DEVICE, **chosen)
            (line,) = [t for t in default.terms if type(t).__name__ == "SlideLine"]
            self.assertEqual(line.tangent, "exact")
            self.assertFalse(any("slide_line_tangent" in e.note for e in default.report.entries))
        earlier = build_system(model_of("sl_fixed_curve"), device=DEVICE, **FEBIO_4_13)
        (line,) = [t for t in earlier.terms if type(t).__name__ == "SlideLine"]
        self.assertEqual(line.tangent, "febio-4.13")
        (note,) = [e.note for e in earlier.report.entries if "slide_line_tangent" in e.note]
        self.assertIn("FEBio through 4.13.0", note)
        self.assertIn('slide_line_tangent="exact"', note)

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

    def test_the_report_names_an_unknown_setting_of_qn_method(self):
        """FEBio does not read an input with one ("unrecognized tag"). The
        four of its BFGS and Broyden classes are in the row of qn_method."""
        model = model_of("sh_self_contact_fold")
        qn = model.steps[0].control.child("solver").child("qn_method")
        for name in ("max_ups", "max_buffer_size", "cycle_buffer", "cmax"):
            qn.set(name, 1)
        self.assertTrue(inspect_model(model).runnable)
        qn.set("max_upz", 3)
        report = inspect_model(model)
        self.assertFalse(report.runnable)
        rows = {e.febio_name: e.status for e in report.entries if e.febio_name.startswith("qn_method ")}
        self.assertEqual(rows, {"qn_method max_upz": "not yet supported"})
        # With another type the four do nothing, and the report says so.
        for method in ("full Newton", "modified Newton"):
            model = model_of("sh_self_contact_fold")
            qn = model.steps[0].control.child("solver").child("qn_method")
            qn.attrs["type"] = method
            qn.set("max_ups", 5)
            report = inspect_model(model)
            self.assertTrue(report.runnable)
            rows = {e.febio_name: e.status for e in report.entries if e.febio_name.startswith("qn_method ")}
            self.assertEqual(rows["qn_method max_ups"], "no effect here")
        # Without a type it is BFGS, which has them.
        del qn.attrs["type"]
        report = inspect_model(model)
        rows = {e.febio_name: e.status for e in report.entries if e.febio_name.startswith("qn_method")}
        self.assertEqual(rows, {"qn_method": "implemented"})
        # jfnk_eps belongs to JFNK, which is run as full Newton on request.
        model = model_of("sh_self_contact_fold")
        qn = model.steps[0].control.child("solver").child("qn_method")
        qn.attrs["type"] = "JFNK"
        qn.set("jfnk_eps", 1e-6)
        self.assertTrue(inspect_model(model).runnable)

    def test_a_value_that_does_not_exist_is_refused_with_the_list(self):
        with self.assertRaises(ValueError) as caught:
            build_system(model_of("sh_self_contact_fold"), device=DEVICE, contact="kamensky")
        self.assertIn('"febio-dev", "febio-4.13", "smooth"', str(caught.exception))

    def test_describe(self):
        text = describe()
        self.assertIn('contact potential: contact="febio-dev" (FEBio\'s)', text)
        self.assertIn(
            'contact potential: contact="smooth" (CHANGES THE MODEL, not FEBio\'s; for FEBio\'s: contact="febio-dev")',
            describe(FEBIO_WARP),
        )
        self.assertIn('tension-only springs: springs="febio" (FEBio\'s)', text)
        self.assertEqual(len(text.splitlines()), len(CHOICES))
        self.assertNotIn("not FEBio's", describe(FEBIO))


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
