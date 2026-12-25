# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FEBio's contact potential and edge-to-surface contact potential as on
FEBio develop since its commits 95d1998a (December 2, 2026) and a2a2bdac
(December 3): weights of the reference configuration (contact="febio-dev",
the default), against FEBio develop at a2a2bdac, which has both.

The references are in references/small_problems/febio_dev/, made with
`make_references.py --out febio_dev` by FEBio develop at a2a2bdac (MKL
Pardiso, 8 threads; each file names its build; those of the surface inputs
agree with the ones of 95d1998a to 5e-12), beside those of FEBio 4.13.0
in febio/, which the other tests compare with contact="febio-4.13". The runs
here have FEBio's value in every area (`**FEBIO`), since FEBio develop also
has the stiffness of mass damping and of the slide-line of its commits
95263fa and e71ed38.

Measured when this was written (CPU): the four block inputs agree to 7e-13
(reaction) and 3e-12 (stress) of the largest value, with FEBio's iterations
in every step; the fold to 4e-12; the two valve folds to 1e-8 or better in
every logged variable, contact gap, pressure and area included. On the three
fold inputs this code takes a few more iterations than FEBio in the steps
with contact (the fold: 106 against 101; vl_fold_truss_chords: 260 against
253, the same in every step to step 43), as it did with the law of 4.13.0
(the fold: 110 against FEBio 4.13.0's 104). The counts are kept here, not
gated beyond that. The edge-to-surface inputs agree to 2e-12 with FEBio's
iterations in every step: `bk_edge_on_plate` (R0_min 0), and its copy with
R0_min 0.65, where FEBio develop compares the distance with R0_min per
element pair (4.13.0 compared its square). `bk_contact_potential_r0_min` and
`sh_self_contact_fold_r0_min` (self-contact, with w_tol) are of FEBio develop at 32f11dd1: since its commit f1a2b86 a contact potential between
surfaces leaves out each point pair closer than R0_min in the reference
configuration, not only element pairs; the other references are the same in
that build. `bk_contact_potential_higher_order` and its `_tri3` copy, of the
same commit, are `integration_rule` 1 with `contact gap` logged, which depends
on the order of the points of a facet (contact/gap.py). No input of the FEBio test suite has an edge-to-surface contact potential.
"""

import json
import os
import pathlib
import tempfile
import unittest

import numpy as np
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import FEBIO
from febio_warp.analysis.steps import build_system, run
from febio_warp.assembly.system import SolveError
from febio_warp.contact.in_run import FEBIO_POINT_ORDER
from febio_warp.contact.points import quad_facet_points, tri_facet_points
from febio_warp.io import read_feb
from febio_warp.output.logdata import log_records, record_values

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"

#: case: (tolerance relative to the largest value of each logged record,
#: FEBio develop's iterations per step, or None where this code's differ
#: (module notes), with FEBio's total).
DEV = {
    "bk_contact_potential_patch": (1e-10, [1, 1, 1, 1, 4, 4, 4, 4] + [3] * 12, 56),
    "bk_contact_potential_w_tol": (1e-10, None, 32),
    "bk_contact_potential_ramped_kc": (1e-10, None, 55),
    "bk_two_step_contact": (1e-10, None, 45),
    "sh_self_contact_fold": (1e-9, None, 101),
    "vl_fold_truss_chords": (1e-8, None, 253),
    "vo_fold_with_chords": (1e-7, None, 101),
    "bk_edge_on_plate": (1e-10, None, 35),
    "bk_edge_on_plate_r0_min": (1e-10, None, 36),
    "bk_contact_potential_r0_min": (1e-10, None, 39),
    "sh_self_contact_fold_r0_min": (1e-9, None, 77),
    # FEBio types the 16 points and weights of FEQuad4G16 with six digits.
    "bk_contact_potential_higher_order": (1e-6, None, 57),
    "bk_contact_potential_higher_order_tri3": (1e-10, None, 57),
}
#: The commit of the build of a reference, where it is not a2a2bdac.
BUILDS = {"bk_contact_potential_r0_min": "32f11dd1", "sh_self_contact_fold_r0_min": "32f11dd1",
          "bk_contact_potential_higher_order": "32f11dd1", "bk_contact_potential_higher_order_tri3": "32f11dd1"}  # fmt: skip
#: The block inputs and the fold with R0_min, whose iterations equal FEBio develop's in every step.
SAME_ITERATIONS = ("bk_contact_potential_patch", "bk_contact_potential_w_tol", "bk_contact_potential_ramped_kc",
                   "bk_two_step_contact", "bk_edge_on_plate", "bk_edge_on_plate_r0_min",
                   "bk_contact_potential_r0_min", "sh_self_contact_fold_r0_min",
                   "bk_contact_potential_higher_order", "bk_contact_potential_higher_order_tri3")  # fmt: skip
QUICK = ("bk_contact_potential_patch", "bk_contact_potential_w_tol", "vo_fold_with_chords", "bk_edge_on_plate_r0_min",
         "bk_contact_potential_r0_min", "bk_contact_potential_higher_order",
         "bk_contact_potential_higher_order_tri3")  # fmt: skip


def compare(test, case):
    """Run `case` with FEBio's value in every area and compare every record
    of FEBio develop's log, at every time. Returns the results."""
    ref = json.loads((CASES / "febio_dev" / f"{case}.json").read_text())
    test.assertIn(BUILDS.get(case, "a2a2bdac"), ref["febio"]["build"])
    model = read_feb(CASES / ref["input"])
    system = build_system(model, device=DEVICE, **FEBIO)
    test.assertEqual(system.choices["contact"], "febio-dev")
    results = run(system)
    times = np.array([s.time for s in results.states])
    records = [r for r in log_records(model) if r.file is None and not getattr(r, "problem", None)]
    test.assertEqual(len(records), len(ref["records"]))
    tolerance = DEV[case][0]
    for r, theirs in zip(records, ref["records"]):
        test.assertEqual(r.names, theirs["data"])
        at = [int(np.argmin(abs(times - t))) for t in theirs["times"]]
        np.testing.assert_allclose(times[at], theirs["times"], rtol=0, atol=1e-12)
        mine = np.array([record_values(model, r, results.states[k]) for k in at])
        logged = np.array(theirs["values"])
        scale = abs(logged).max()
        with test.subTest(case=case, record=";".join(r.names)):
            test.assertLessEqual(abs(mine - logged).max(), tolerance * max(scale, 1e-300))
    iterations = [s.iterations for s in results.states[1:]]
    if case in SAME_ITERATIONS:
        test.assertEqual(sum(iterations), DEV[case][2])
    return results


class FebioDevAgreementTests(unittest.TestCase):
    def test_small_cases(self):
        for case in QUICK:
            with self.subTest(case=case):
                compare(self, case)

    @comprehensive_tier("the other small contact cases against FEBio develop; about 10 s on CPU")
    def test_other_small_cases(self):
        for case in DEV:
            if case not in QUICK:
                with self.subTest(case=case):
                    compare(self, case)

    def test_the_counts_of_the_patch_step_by_step(self):
        """Full Newton: FEBio develop's iterations in each of the 20 steps."""
        results = compare(self, "bk_contact_potential_patch")
        self.assertEqual([s.iterations for s in results.states[1:]], DEV["bk_contact_potential_patch"][1])


def febio_rules():
    """The points (r, s) of FEBio's four rules, in its order, as typed in
    FECore/FEElementTraits.cpp at 32f11dd1."""
    g, a, b = 1 / np.sqrt(3.0), 0.339981, 0.861136
    c, d = 0.797426985353087, 0.101286507323456
    e, f = 0.470142064105115, 0.059715871789770
    line = (-b, -a, a, b)
    return {
        ("quad4", 4): [(-g, -g), (g, -g), (g, g), (-g, g)],  # FEQuad4G4
        ("quad4", 16): [(r, s) for s in line for r in line],  # FEQuad4G16
        ("tri3", 3): [(1 / 6, 1 / 6), (2 / 3, 1 / 6), (1 / 6, 2 / 3)],  # FETri3G3
        ("tri3", 7): [(1 / 3, 1 / 3), (c, d), (d, c), (d, d), (e, e), (e, f), (f, e)],  # FETri3G7
    }


class PointOrderTests(unittest.TestCase):
    def test_the_points_of_a_facet_in_febios_order(self):
        """FEBIO_POINT_ORDER against FEBio's rules, point by point: on the
        parent facet the position of a point is its (r, s). The agreement
        cases do not tell each order from its inverse."""
        quad = np.array([[-1.0, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]])
        tri = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
        rules = febio_rules()
        self.assertEqual(set(rules), set(FEBIO_POINT_ORDER))
        for (kind, count), rule in rules.items():
            if kind == "quad4":
                ours = quad_facet_points([[0, 1, 2, 3]], quad, 0, n_per_edge=round(count**0.5)).positions(quad)
            else:
                ours = tri_facet_points([[0, 1, 2]], tri, 0, order=str(count)).positions(tri)
            with self.subTest(kind=kind, count=count):
                place = FEBIO_POINT_ORDER[kind, count]
                np.testing.assert_allclose(ours[:, :2], np.array(rule)[place], rtol=0, atol=1e-6)


SUITE = os.environ.get("FEBIO_TEST_SUITE")
#: co62 of the FEBio test suite in FEBio develop at 95d1998a and at a2a2bdac
#: (MKL Pardiso), the same in both:
#: 17 steps converge and step 18 (time 0.9) fails after max_refs 15
#: reformations ("Max nr of reformations reached"); FEBio 4.13.0 completes
#: the 20 steps. Its iterations in the 17 steps:
CO62_DEV_ITERATIONS = [3, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4]


@unittest.skipUnless(SUITE, "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite")
class SuiteCo62Tests(unittest.TestCase):
    def test_co62_follows_febio_develop(self):
        """The 17 steps FEBio develop completes, with its iterations in each,
        and the failure at time 0.9 as there. (Displacements agree with its
        single-precision plot file to 6e-8 of the largest; measured once.)"""
        text = (pathlib.Path(SUITE) / "Verify" / "co62.feb").read_text()
        self.assertEqual(text.count("<time_steps>20</time_steps>"), 1)
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "co62_17.feb"
            path.write_text(text.replace("<time_steps>20</time_steps>", "<time_steps>17</time_steps>"))
            results = run(build_system(read_feb(path), device=DEVICE, **FEBIO))
        self.assertEqual([s.iterations for s in results.states[1:]], CO62_DEV_ITERATIONS)
        with self.assertRaises(SolveError) as caught:
            run(build_system(read_feb(pathlib.Path(SUITE) / "Verify" / "co62.feb"), device=DEVICE, **FEBIO))
        self.assertIn("0.9", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
