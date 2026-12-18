# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Tables keyed by a name, where two things can have that name (Handoff BH,
part BH5; finding R7 of docs/design/restart.md was the first of these).

Each test makes the smallest input that gives two things one name, from
inputs of references/small_problems, and checks the table that went wrong:

    two parts of one name       refused, as FEBio refuses them; before, the
                                first part reported the second's stress and
                                a mass damping load on the name acted on one
    two materials of one name   refused, as FEBio refuses them
    a part named "rigid bodies" the mass damping load on it acts on the part,
                                not on the rigid bodies, whose term has that
                                name too
    two revolute joints         `equilibrate` keeps the history of each
                                under its own key
    two contact interfaces of   each has its results and its surfaces'
    one name                    outputs, and parameter names of its own

The inputs with no repeated name are left as they were: the keys are the
names there (System.restart_keys), which the other tests of each area hold.
"""

import re
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)
from test_retry_path import CASES, two_joints

from febio_warp.analysis.restart import equilibrate
from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.coverage import CoverageError
from febio_warp.io import read_feb_string

wp.config.quiet = True


def two_parts_of_one_name() -> str:
    """`bk_mass_damping` with a second hex8 stacked on the first, in a
    second part also named "Part1", and the pressure moved to its top."""
    text = (CASES / "bk_mass_damping.feb").read_text()
    text = text.replace(
        '<node id="8">1,1,1</node>',
        '<node id="8">1,1,1</node>\n\t\t\t<node id="9">0,0,2</node><node id="10">1,0,2</node>'
        '<node id="11">0,1,2</node><node id="12">1,1,2</node>',
    )
    text = text.replace(
        "</Elements>",
        '</Elements>\n\t\t<Elements type="hex8" name="Part1">\n\t\t\t<elem id="2">5,6,8,7,9,10,12,11</elem>'
        "\n\t\t</Elements>",
        1,
    )
    text = text.replace('<quad4 id="1">5,6,8,7</quad4>', '<quad4 id="1">9,10,12,11</quad4>')
    text = text.replace('<NodeSet name="x0">1,3,5,7</NodeSet>', '<NodeSet name="x0">1,3,5,7,9,11</NodeSet>')
    return text.replace('<NodeSet name="y0">1,2,5,6</NodeSet>', '<NodeSet name="y0">1,2,5,6,9,10</NodeSet>')


class RepeatedNames(unittest.TestCase):
    """Names FEBio refuses to see twice are refused here too: everything kept
    per part (or per rigid material) is keyed by the name."""

    def test_two_parts_of_one_name_are_refused(self):
        # Before: the run went through, element 1 reported the stress of
        # element 2 (both under "Part1" in the results), and the mass damping
        # load on "Part1" acted on the second element only. FEBio stops with
        # "Duplicate part name found" (FEBioMeshSection4.cpp).
        model = read_feb_string(two_parts_of_one_name())
        self.assertIn("part name used more than once", [i.message for i in model.issues])
        self.assertFalse(inspect_model(model).runnable)
        with self.assertRaises(CoverageError):
            build_system(model, device=DEVICE)

    def test_two_materials_of_one_name_are_refused(self):
        # FEBio refuses the second (FEBioMaterialSection.cpp, InvalidAttributeValue
        # "name"); here every lookup by name would find the first.
        text = (CASES / "bk_mass_damping.feb").read_text()
        material = re.search(r'\s*<material id="1".*?</material>', text, flags=re.DOTALL).group(0)
        text = text.replace(material, material + material.replace('id="1"', 'id="2"').replace("<E>1</E>", "<E>2</E>"))
        model = read_feb_string(text)
        self.assertIn("material name used more than once", [i.message for i in model.issues])
        self.assertFalse(inspect_model(model).runnable)

    def test_unique_names_are_not_refused(self):
        model = read_feb_string((CASES / "bk_mass_damping.feb").read_text())
        self.assertEqual(model.issues, [])


class MassDampingByKey(unittest.TestCase):
    """The mass damping load finds its part's blocks by the part's key, not
    by the name, which the rigid bodies' term shares when a part is named
    "rigid bodies"."""

    def coefficient(self, part):
        text = (CASES / "bk_rigid_lid_target_dynamic.feb").read_text().replace('name="Part1"', f'name="{part}"')
        load = f'<body_load elem_set="{part}" type="mass damping"><C>2</C></body_load>'
        assert "<Loads>" not in text
        text = text.replace("</Boundary>", f"</Boundary><Loads>{load}</Loads>", 1)
        system = build_system(read_feb_string(text), device=DEVICE)
        (damping,) = system.all_damping_loads
        return system, damping.coefficient.numpy()

    def test_a_part_named_rigid_bodies(self):
        system, named = self.coefficient("rigid bodies")
        _, plain = self.coefficient("Part1")
        self.assertEqual([t.name for t in system.all_terms][-1], "rigid bodies")  # the rigid bodies' own term
        # Before: one block damped, the rigid body's, and none of the part's.
        self.assertEqual(int((named != 0.0).sum()), system.all_terms[0].block_count)
        np.testing.assert_array_equal(named, plain)


class EquilibrateKeys(unittest.TestCase):
    """`equilibrate` gives its result the restart record by the keys a
    continued run reads (System.restart_keys), as `run` does."""

    def test_two_joints_keep_their_own_history(self):
        system = two_joints()()
        _, states = run(system, keep_states=True)
        end = states[-1]
        new, _ = equilibrate(system, end)
        # Before: one key, "rigid revolute joint", with the second joint's
        # multipliers, so a run continued from `new` gave the first joint
        # the second's and the second none.
        self.assertEqual(sorted(new.restart.terms), sorted(end.restart.terms))
        self.assertIn("rigid revolute joint #2", new.restart.terms)
        # The two joints' multipliers differ (the moment is the first's), so
        # a mix-up would show; `end` is at equilibrium, so `equilibrate`
        # changes the history only by the rounding of its Newton solve.
        first, second = end.restart.terms["rigid revolute joint"], end.restart.terms["rigid revolute joint #2"]
        self.assertFalse(all(np.array_equal(np.asarray(first[k]), np.asarray(second[k])) for k in first))
        for key, data in end.restart.terms.items():
            for name, value in data.items():
                np.testing.assert_allclose(
                    np.asarray(new.restart.terms[key][name]), np.asarray(value), rtol=1e-10, atol=1e-12
                )


def two_interfaces(second: str) -> str:
    """`bk_contact_potential_patch` with a second contact potential, named
    `second`, between copies of the two surfaces (a surface pair of its
    own)."""
    text = (CASES / "bk_contact_potential_patch.feb").read_text()
    primary = re.search(r'<Surface name="primary">.*?</Surface>', text, flags=re.DOTALL).group(0)
    secondary = re.search(r'<Surface name="secondary">.*?</Surface>', text, flags=re.DOTALL).group(0)
    copies = (
        primary.replace('"primary"', '"primary2"')
        + secondary.replace('"secondary"', '"secondary2"')
        + '<SurfacePair name="pair2"><primary>primary2</primary><secondary>secondary2</secondary></SurfacePair>'
    )
    text = text.replace("<SurfacePair", copies + "<SurfacePair", 1)
    contact = re.search(r'<contact name="potential".*?</contact>', text, flags=re.DOTALL).group(0)
    other = contact.replace('name="potential"', f'name="{second}"').replace('"pair"', '"pair2"')
    return text.replace(contact, contact + other)


class TwoInterfacesOfOneName(unittest.TestCase):
    """Two contact interfaces of one name on surface pairs of their own (an
    input FEBio reads: it does not check the names of interfaces). The
    results must be those of the same input with two names."""

    @classmethod
    def setUpClass(cls):
        cls.same = build_system(read_feb_string(two_interfaces("potential")), device=DEVICE, contact="febio-4.13")
        cls.named = build_system(read_feb_string(two_interfaces("potential 2")), device=DEVICE, contact="febio-4.13")

    def test_parameters_are_named_by_key(self):
        # Before: refused ("two parameter arrays are named 'potential.kc'"),
        # as on the mini clips with several interfaces "ContactPotential4".
        same = self.same.parameters()
        self.assertIn("potential #2.kc", same)
        self.assertEqual(
            sorted(same), sorted(k.replace("potential 2.", "potential #2.") for k in self.named.parameters())
        )

    def test_each_interface_has_its_outputs(self):
        same, named = run(self.same).states[-1], run(self.named).states[-1]
        # Before: one entry in `contact` (the second wrote over the first),
        # and no values on primary2 and secondary2, given to the first
        # interface, which has none there.
        self.assertEqual(sorted(same.contact), ["potential", "potential #2"])
        self.assertGreater(same.contact["potential #2"]["pairs"], 0)
        self.assertEqual(sorted(same.surface), sorted(named.surface))
        self.assertEqual(sorted(same.surface), ["primary", "primary2", "secondary", "secondary2"])
        # The same values as with two names: to the last bit on the CPU; on a
        # GPU two runs differ by round-off (sums whose order is not fixed).
        close = lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-14)
        for surface, values in named.surface.items():
            for name, value in values.items():
                close(same.surface[surface][name], value)
        for key, values in named.contact.items():
            for name, value in values.items():
                close(same.contact[key.replace("potential 2", "potential #2")][name], value)


if __name__ == "__main__":
    unittest.main()
