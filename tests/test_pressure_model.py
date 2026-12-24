# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""`pressure_model` of an uncoupled material, read from the input
(materials/febio.py, `_with_pressure_model`; Handoff AD1).

FEBio counterpart: FEUncoupledMaterial's enum parameter `pressure_model`,
"default", "NIKE3D", "Abaqus" and "Abaqus (GOH)" (0 to 3; the input may give
the index, FEFileSection::parseEnumParam). The constructor sets 0, and
FEHolzapfelGasserOgden's sets 3; the input's value replaces it. The TPVR
inputs of model repository project 152 set "default" on uncoupled HGO.

Here: every uncoupled model, the uncoupled mixture and the uncoupled
prestrain wrapper take the four names and the indices, and refuse anything
else; a model with another value has a name of its own, since the domains
keep their kernels by name. Against FEBio (4.13.0 at e4df3f8) on one hex8 of
the vessel's material pulled 30 percent with free sides, with "default" and
with the option left out.
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.io import read_feb
from febio_warp.materials.febio import NOT_SUPPORTED, bind_material
from febio_warp.model.model import Record

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
VESSEL = {"k": 1500.0, "c": 200.0, "k1": 13480.0, "k2": 1.06, "kappa": 0.333, "gamma": 18.85}


def hgo(**options):
    children = [Record(k, value=v) for k, v in VESSEL.items()]
    children += [Record(k, value=v) for k, v in options.items()]
    return Record("material", attrs={"type": "Holzapfel-Gasser-Ogden"}, children=children)


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


class ReadingTests(unittest.TestCase):
    def test_the_four_names_and_their_indices(self):
        for index, name in enumerate(("default", "NIKE3D", "Abaqus", "Abaqus (GOH)")):
            for given in (name, str(index)):
                with self.subTest(given=given):
                    bound, issues = bind_material(hgo(pressure_model=given), uncoupled=True)
                    self.assertIsNotNone(bound, issues)
                    self.assertEqual(dict(bound.model.options)["pressure_model"], name)

    def test_left_out_is_the_classes_own(self):
        """FEHolzapfelGasserOgden's constructor sets 3; the model is the
        registered one, under its own name."""
        bound, _ = bind_material(hgo(), uncoupled=True)
        self.assertEqual(dict(bound.model.options)["pressure_model"], "Abaqus (GOH)")
        same, _ = bind_material(hgo(pressure_model="Abaqus (GOH)"), uncoupled=True)
        self.assertIs(same.model, bound.model)

    def test_another_value_is_a_model_of_its_own(self):
        names = {bind_material(hgo(pressure_model=str(i)), uncoupled=True)[0].model.name for i in range(4)}
        self.assertEqual(len(names), 4)

    def test_what_is_refused(self):
        for given in ("Abaqus (exact)", "4", "-1", ""):
            with self.subTest(given=given):
                bound, issues = bind_material(hgo(pressure_model=given), uncoupled=True)
                self.assertIsNone(bound)
                self.assertIn(
                    "Holzapfel-Gasser-Ogden.pressure_model",
                    {i.febio_name for i in issues if i.status == NOT_SUPPORTED},
                )

    def test_every_uncoupled_model_and_the_prestrain_wrapper(self):
        mr = Record(
            "material", attrs={"type": "Mooney-Rivlin"}, children=[Record("c1", value=1.0), Record("k", value=50.0)]
        )
        mr.children.append(Record("c2", value=0.0))
        mr.children.append(Record("pressure_model", value="Abaqus"))
        bound, issues = bind_material(mr, uncoupled=True)
        self.assertEqual(dict(bound.model.options)["pressure_model"], "Abaqus", issues)
        wrapper = Record(
            "material",
            attrs={"type": "uncoupled prestrain elastic"},
            children=[
                Record("k", value=50.0),
                Record("pressure_model", value="NIKE3D"),
                Record(
                    "elastic",
                    attrs={"type": "Mooney-Rivlin"},
                    children=[Record("c1", value=1.0), Record("c2", value=0.0), Record("k", value=0.0)],
                ),
                Record(
                    "prestrain",
                    attrs={"type": "prestrain gradient"},
                    children=[Record("ramp", value=1.0), Record("F0", value=np.eye(3).ravel())],
                ),
            ],
        )
        bound, issues = bind_material(wrapper, uncoupled=True)
        self.assertIsNotNone(bound, [(i.febio_name, i.note) for i in issues])
        self.assertEqual(dict(bound.model.options)["pressure_model"], "NIKE3D")

    def test_the_project_152_material_is_read(self):
        """The vessel of the TPVR inputs: no row about the option."""
        _, model = load("bk_hgo_vessel_pressure_default")
        report = inspect_model(model)
        self.assertTrue(report.runnable, report.missing())


class FebioAgreementTests(unittest.TestCase):
    def check(self, case, iterations):
        ref, model = load(case)
        results = run(build_system(model, device=DEVICE))
        records = {r["data"][0]: np.array(r["values"]) for r in ref["records"]}
        nodal = records["ux"]
        u = np.stack([s.displacement for s in results.states])
        R = np.stack([s.reaction_force for s in results.states])[..., 0]
        stress = np.stack([s.stress["Part1"] for s in results.states])
        J = np.stack([s.relative_volume["Part1"] for s in results.states])
        for name, mine, logged in (
            ("u", u, nodal[..., :3]),
            ("R", R, nodal[..., 3]),
            ("stress", stress, records["sx"][..., :6]),
            ("J", J, records["sx"][..., 6]),
        ):
            with self.subTest(name):
                np.testing.assert_allclose(mine, logged, rtol=0, atol=1e-9 * abs(logged).max())
        self.assertEqual([s.iterations for s in results.states[1:]], iterations)
        return records["sx"][-1, 0, 6]

    def test_default(self):
        """ "default", U = k/2 (ln J)^2: displacement, reaction force,
        stress and J at every state to 1e-9 of the largest value (measured
        2e-13, 3e-12, 8e-13 and 5e-12 on CPU), and FEBio's iterations in
        each of the ten time steps."""
        J = self.check("bk_hgo_vessel_pressure_default", [4] * 10)
        self.assertAlmostEqual(J, 1.17826559224, places=10)

    def test_left_out(self):
        """The option left out, FEBio's 3 ("Abaqus (GOH)"): the same, and J
        at the end 1.1617 where "default" gives 1.1783, so the two
        references tell the models apart."""
        J = self.check("bk_hgo_vessel_pressure_omitted", [3, 3, 4, 4, 4, 4, 4, 4, 4, 4])
        self.assertAlmostEqual(J, 1.16173152729, places=10)


if __name__ == "__main__":
    unittest.main()
