# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Body loads on an element set that is not a whole part.

DRAFT (loads, November 2026).

FEBio keeps the domains of the element set of a body load, not its elements
(FEBodyLoad::SetDomainList), and every domain integrates the load over all
its elements. So `mass damping` or a body force on a set that holds some
elements of a part acts on the whole part. loads/body_load.py has the source.

Against FEBio: references/small_problems, case bk_element_set_loads (FEBio
4.13.0 at e4df3f8, the source build without MKL; the reference names its
build and the hash of its input): two hex8 as one part, mass damping on a set
holding the lower element and a `const` body force on one holding the upper.
FEBio's log for it is the same, digit for digit, as for the same loads on
Part1 (observed when the reference was made; no test relies on it). Compared
here to 1e-10 of the largest value of each record, with FEBio's iteration
count to within a small allowance.
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.io import read_feb
from febio_warp.loads import body_force, body_load, mass_damping

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def histories(results):
    return (
        np.stack([s.displacement[:, 2] for s in results.states]),
        np.stack([s.velocity[:, 2] for s in results.states]),
        np.stack([s.stress["Part1"] for s in results.states]),
    )


class ElementSetLoads(unittest.TestCase):
    def test_loads_on_half_a_part_against_febio(self):
        ref, model = load("bk_element_set_loads")
        system = build_system(model, device=DEVICE, damping_tangent="febio-4.13")
        results = run(system)
        # FEBio 4.13.0 at e4df3f8 takes 280 iterations, and so did this code
        # in every run so far (20 on cuda:0, November 29, 2026). The count is
        # the sum of the convergence decisions of every step, so it may move
        # by one or two with round-off or another FEBio build: an allowance
        # of 3. The solution below is the check that matters.
        self.assertLessEqual(abs(sum(s.iterations for s in results.states[1:]) - 280), 3)
        uz, vz, stress = histories(results)
        nodal = np.array(ref["records"][0]["values"])  # (state, node, [uz, vz])
        np.testing.assert_allclose(uz, nodal[:, :, 0], rtol=0, atol=1e-10 * abs(nodal[:, :, 0]).max())
        np.testing.assert_allclose(vz, nodal[:, :, 1], rtol=0, atol=1e-10 * abs(nodal[:, :, 1]).max())
        logged = np.array(ref["records"][1]["values"])
        np.testing.assert_allclose(stress, logged, rtol=0, atol=1e-10 * abs(logged).max())

    def test_same_as_the_loads_on_the_whole_part(self):
        """The same system is built, so the two runs agree to round-off: on
        CUDA the sums of an assembly are accumulated in an order that can
        differ between runs, so the comparison is to 1e-10 of the largest
        value and not bit for bit. A load on the named element alone would
        differ in the first digit."""
        _, model = load("bk_element_set_loads")
        on_sets = histories(run(build_system(model, device=DEVICE)))
        for record in model.loads:
            if "elem_set" in record.attrs:
                record.attrs["elem_set"] = "Part1"
        on_part = histories(run(build_system(model, device=DEVICE)))
        for a, b in zip(on_sets, on_part):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-10 * abs(b).max())

    def test_the_coverage_report_says_so(self):
        _, model = load("bk_element_set_loads")
        report = inspect_model(model)
        self.assertTrue(report.runnable)
        for load_type in (mass_damping.TYPE, body_force.TYPE):
            entry = next(e for e in report.entries if e.febio_name == load_type)
            self.assertIn("1 of the 2 elements of part Part1", entry.note)
            self.assertIn("the whole part, as in FEBio", entry.note)


class PartsOfAnElementSet(unittest.TestCase):
    def model(self):
        """Two parts: PartLower (elements 1 to 9) and PartUpper (10 to 13)."""
        return read_feb(CASES / "inputs" / "bk_contact_potential_patch.feb")

    def record(self, model, name):
        _, other = load("bk_element_set_loads")
        record = next(r for r in other.loads if r.type == mass_damping.TYPE)
        if name is None:
            del record.attrs["elem_set"]
        else:
            record.attrs["elem_set"] = name
        return record

    def test_parts_a_set_touches(self):
        model = self.model()
        model.mesh.element_sets["some of each"] = np.array([2, 3, 11], dtype=np.int32)
        model.mesh.element_sets["one part"] = np.array([10, 11, 12, 13], dtype=np.int32)
        both = ["PartLower", "PartUpper"]
        self.assertEqual(body_load.parts_of(self.record(model, None), model), both)
        self.assertEqual(body_load.parts_of(self.record(model, "PartUpper"), model), ["PartUpper"])
        self.assertEqual(body_load.parts_of(self.record(model, "some of each"), model), both)
        self.assertEqual(body_load.parts_of(self.record(model, "one part"), model), ["PartUpper"])
        self.assertIsNone(body_load.parts_of(self.record(model, "no such set"), model))
        # The note is for a set that holds part of a part, and only then.
        note = body_load.element_set_note(self.record(model, "some of each"), model)
        self.assertIn("2 of the 9 elements of part PartLower", note)
        self.assertIn("1 of the 4 elements of part PartUpper", note)
        self.assertEqual(body_load.element_set_note(self.record(model, "one part"), model), "")
        self.assertEqual(body_load.element_set_note(self.record(model, "PartUpper"), model), "")
        self.assertEqual(body_load.element_set_note(self.record(model, None), model), "")

    def test_damping_by_part_follows(self):
        model = self.model()
        model.mesh.element_sets["some of each"] = np.array([2, 3, 11], dtype=np.int32)
        model.loads = [self.record(model, "some of each")]
        self.assertEqual(mass_damping.damping_by_part(model), {"PartLower": 2.0, "PartUpper": 2.0})
        self.assertEqual(mass_damping.inspect_load(model.loads[0], model)[0], "implemented")
        model.loads[0].attrs["elem_set"] = "no such set"
        status, note = mass_damping.inspect_load(model.loads[0], model)
        self.assertEqual(status, "not yet supported")
        self.assertIn("not in the model", note)


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
