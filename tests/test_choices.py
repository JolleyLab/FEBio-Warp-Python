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

from warp_febio.analysis.choices import CHOICES, DEFAULTS, FEBIO, describe
from warp_febio.analysis.steps import build_system
from warp_febio.io import read_feb

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"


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
        """Contact and the mass damping tangent, each measured and written
        down (docs/design/deviations.md). Anything added here needs the same."""
        differing = {c.argument for c in CHOICES if c.default != c.febio}
        self.assertEqual(differing, {"contact", "damping_tangent", "slide_line_tangent"})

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
        notes = [e.note for e in system.report.entries if "the default" in e.note]
        self.assertEqual(len(notes), 1)  # contact; this model has no mass damping
        self.assertIn('build_system(model, contact="febio")', notes[0])
        # A model with mass damping in a dynamic step: the tangent is said too.
        damped = build_system(model_of("bk_mass_damping"), device=DEVICE)
        notes = [e.note for e in damped.report.entries if "the default" in e.note]
        self.assertEqual(len(notes), 1)
        self.assertIn('damping_tangent="febio"', notes[0])
        # The contact argument is about the contact potential only: with a
        # sliding-elastic interface beside a potential, one row, on the
        # potential.
        both = model_of("se_patch_to_target")
        potential = copy.deepcopy(model_of("sh_self_contact_fold").contact[0])
        potential.attrs["name"] = "self"
        potential.attrs["surface_pair"] = both.contact[0].attrs["surface_pair"]
        both.contact.append(potential)
        rows = [e for e in build_system(both, device=DEVICE).report.entries if "the default" in e.note]
        self.assertEqual([(e.febio_name, e.where) for e in rows], [("contact potential", "self")])
        # A potential declared inside the only step acts in the run, and the
        # report says the same of it.
        in_step = model_of("sh_self_contact_fold")
        in_step.steps[0].contact, in_step.contact = in_step.contact, []
        notes = [e.note for e in build_system(in_step, device=DEVICE).report.entries if "the default" in e.note]
        self.assertEqual(len(notes), 1)
        self.assertIn('build_system(model, contact="febio")', notes[0])
        # A model with neither has nothing to say.
        plain = build_system(model_of("ch_spring_chords"), device=DEVICE)
        self.assertFalse(any("the default" in e.note for e in plain.report.entries))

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

    def test_a_value_that_does_not_exist_is_refused_with_the_list(self):
        with self.assertRaises(ValueError) as caught:
            build_system(model_of("sh_self_contact_fold"), device=DEVICE, contact="kamensky")
        self.assertIn('"smooth", "febio"', str(caught.exception))

    def test_describe(self):
        text = describe()
        self.assertIn('contact potential: contact="smooth" (not FEBio\'s; for FEBio\'s: contact="febio")', text)
        self.assertIn('tension-only springs: springs="febio" (FEBio\'s)', text)
        self.assertEqual(len(text.splitlines()), len(CHOICES))
        self.assertNotIn("not FEBio's", describe(FEBIO))


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
