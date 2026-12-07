# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Sliding-elastic with tri3 facets between two surfaces that move (Handoff AG, piece 4c), against FEBio develop.

contact/sliding_pair.py with tri3 facets on the primary surface, the
secondary surface or both, and with surfaces of tri3 and quad4 facets. A tri3
facet has FEBio's three integration points (FE_TRI3G3) and is met by a ray
as FEBio's IntersectTri meets it. Inputs of references/small_problems
(generate_sliding_tri3.py): the blocks of tests/test_sliding_pair.py with
the hex8 of one or both blocks cut into penta6 wedges, in stages:

    st_wedges_press           two wedges (two tri3 primary facets) pressed
                              onto one hex8 (a quad4 secondary facet) and slid
    st_blocks_tri3_primary    tri3 primary facets on quad4 secondary facets,
                              one pass; points come into contact, leave it in
                              tension and pass from facet to facet
    st_blocks_tri3_secondary  quad4 primary facets on tri3 secondary facets
    st_blocks_two_pass        tri3 on both, two passes, a solver that asks for
                              a symmetric stiffness (FEBio keeps the lower
                              triangle of the interface's stiffness)
    st_blocks_mixed           tri3 and quad4 facets on both surfaces, two passes
    st_blocks_tension         tri3 primary facets, `tension` 1 and an `offset`

Each is run with FEBio's value in every area and compared with FEBio
develop a2a2bdac with MKL Pardiso (`febio_dev/`): FEBio's total of
equilibrium iterations exactly (the facet of a point is chosen in the update
after an iterate, so this needs FEBio's iterates), and the logged
displacement of every node and stress of every element within 1e-10 of the
largest logged value. Measured December 6, 2026, on CPU and a Quadro RTX
8000: FEBio's iterations in every time step of every case; the displacement
within 2.5e-12 and the stress within 3.6e-12 of the largest value.

Refused, with the reason: friction or `knmult` 1 with tri3 facets
(contact/sliding_friction.py has the quad4 rule only), and `auto_penalty`
on the penta6 under a tri3 facet.
"""

import copy
import json
import pathlib
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"

#: FEBio develop's total of equilibrium iterations, and the tolerance on the
#: logged values, as a fraction of the largest value of a record.
FEBIO = {
    "st_wedges_press": (40, 1e-10),
    "st_blocks_tri3_primary": (102, 1e-10),
    "st_blocks_tri3_secondary": (97, 1e-10),
    "st_blocks_two_pass": (131, 1e-10),
    "st_blocks_mixed": (134, 1e-10),
    "st_blocks_tension": (111, 1e-10),
}

try:
    import warp as wp

    wp.config.quiet = True
    HAVE_WARP = True
except ImportError:
    HAVE_WARP = False


def model_of(case):
    from febio_warp.io import read_feb

    ref = json.loads((CASES / "febio_dev" / f"{case}.json").read_text())
    return read_feb(CASES / ref["input"]), ref


class Coverage(unittest.TestCase):
    def test_runnable(self):
        from febio_warp.analysis.steps import inspect_model

        for case in FEBIO:
            with self.subTest(case=case):
                self.assertTrue(inspect_model(model_of(case)[0]).runnable)

    def test_what_is_refused(self):
        from febio_warp.analysis.steps import inspect_model

        model, _ = model_of("st_blocks_tri3_primary")

        def refused(change, reason):
            changed = copy.deepcopy(model)
            change(changed)
            report = inspect_model(changed)
            self.assertFalse(report.runnable, reason)
            row = next(e for e in report.entries if e.febio_name == "sliding-elastic")
            self.assertIn(reason, row.note)

        def setting(tag, value):
            return lambda m: setattr(m.contact[0].child(tag), "value", value)

        refused(setting("fric_coeff", 0.3), "fric_coeff or knmult 1 with tri3 facets")
        refused(setting("knmult", 1), "fric_coeff or knmult 1 with tri3 facets")
        refused(setting("auto_penalty", 1), "auto_penalty on penta6 elements")


@unittest.skipUnless(HAVE_WARP, "Warp is not installed (pip install 'febio_warp[warp]')")
class AgainstFEBio(unittest.TestCase):
    def compare(self, case):
        from febio_warp.analysis.choices import FEBIO as FEBIO_CHOICES
        from febio_warp.analysis.steps import build_system, run
        from febio_warp.output.logdata import log_records, record_values

        model, ref = model_of(case)
        results = run(build_system(model, device=DEVICE, **FEBIO_CHOICES))
        iterations, tolerance = FEBIO[case]
        self.assertEqual(sum(s.iterations for s in results.states[1:]), iterations)
        times = np.array([s.time for s in results.states])
        records = [r for r in log_records(model) if r.file is None and not r.problem]
        for r, theirs in zip(records, ref["records"], strict=True):
            with self.subTest(record=";".join(r.names)):
                at = [int(np.argmin(abs(times - t))) for t in theirs["times"]]
                np.testing.assert_allclose(times[at], theirs["times"], rtol=0, atol=1e-9)
                mine = np.array([record_values(model, r, results.states[k]) for k in at])
                logged = np.array(theirs["values"])
                self.assertLessEqual(abs(mine - logged).max(), tolerance * abs(logged).max())

    def test_wedges_press(self):
        self.compare("st_wedges_press")

    def test_tri3_primary(self):
        self.compare("st_blocks_tri3_primary")

    def test_tri3_secondary(self):
        self.compare("st_blocks_tri3_secondary")

    def test_two_pass(self):
        self.compare("st_blocks_two_pass")

    def test_mixed(self):
        self.compare("st_blocks_mixed")

    def test_tension(self):
        self.compare("st_blocks_tension")


if __name__ == "__main__":
    unittest.main()
