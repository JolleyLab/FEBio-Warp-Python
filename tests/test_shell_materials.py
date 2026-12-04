# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Materials on shells, tri3 and quad4 (step X4 of the patch work).

Inputs written by references/small_problems/generate_shell_materials.py,
references from FEBio 4.13.0 at e4df3f8 (the pinned build).

Uncoupled materials (docs/design/elements.md, section 5, "Uncoupled
materials on shells"). FEBio runs them on `elastic-shell` with the
material's own pointwise pressure, and by default puts them on
`three-field-shell` for quad4 and on `elastic-shell` for tri3. The
pointwise form locks as the bulk modulus grows. Not built here: the
refusal stays, and the tests hold it and hold the stored references to
what the note says they show (decision E7 of the note).
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import inspect_model
from febio_warp.io import read_feb

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"

UNCOUPLED = ("mooney_rivlin", "ogden_uncoupled", "veronda_westmann", "hgo_uncoupled", "trans_iso_mooney_rivlin",
             "fung_orthotropic")  # fmt: skip


def reference(case):
    """FEBio's reference of a case, checked against the hash of its input."""
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    assert hashlib.sha256((CASES / ref["input"]).read_bytes()).hexdigest() == ref["input_sha256"], case
    return ref


def final(case):
    """Displacement (nodes x 3) and element stress (elements x 6) of the last state."""
    records = reference(case)["records"]
    return np.array(records[0]["values"][-1]), np.array(records[1]["values"][-1])


def free_deflection(case):
    u, _ = final(case)
    moved = np.abs(u).max(axis=1) > 0
    return u[moved, 2]


class UncoupledOnShellsTests(unittest.TestCase):
    def test_refused_on_tri3_and_quad4(self):
        """The coverage report refuses every uncoupled material on both
        shapes, with or without the domain's type."""
        cases = [f"sm_{shape}_{m}" for shape in ("tri3", "quad4") for m in UNCOUPLED]
        cases += ["sm_tri3_mooney_rivlin_default", "sm_quad4_mooney_rivlin_default"]
        for case in cases:
            with self.subTest(case):
                report = inspect_model(read_feb(CASES / "inputs" / f"{case}.feb"))
                self.assertFalse(report.runnable)
                notes = [e.note for e in report.missing()]
                self.assertIn("uncoupled; needs a multi-field element", notes, msg=report.table())

    def test_febio_default_domain_by_shape(self):
        """Without a type FEBio runs tri3 on `elastic-shell` (the reference
        is that of the explicit type) and quad4 on `three-field-shell` (it
        is not)."""
        for got, want in zip(final("sm_tri3_mooney_rivlin_default"), final("sm_tri3_mooney_rivlin")):
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-12 * abs(want).max())
        u3, s3 = final("sm_quad4_mooney_rivlin_default")
        u1, s1 = final("sm_quad4_mooney_rivlin")
        self.assertGreater(abs(u1 - u3).max(), 0.1)
        self.assertGreater(s1[0, 2], 5 * s3[0, 2])  # through-thickness stress

    def test_pointwise_form_locks_and_three_field_does_not(self):
        """The bending series: on `elastic-shell` the deflection falls as k
        grows, on `three-field-shell` it moves by less than three percent
        (from k / mu of 1 to 1600)."""
        for shape, keep in (("tri3", 0.9), ("quad4", 0.25)):
            with self.subTest(shape):
                soft = free_deflection(f"sm_{shape}_bend_three_k310")
                for k in (5000, 500000):
                    np.testing.assert_allclose(free_deflection(f"sm_{shape}_bend_three_k{k}"), soft, rtol=0.03)
                pointwise = free_deflection(f"sm_{shape}_bend_elastic_k500000") / soft
                self.assertTrue(np.all(pointwise < keep), msg=f"{pointwise}")
                np.testing.assert_allclose(free_deflection(f"sm_{shape}_bend_elastic_k310"), soft, rtol=0.01)


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
