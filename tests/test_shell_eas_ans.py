# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FEBio's EAS and ANS shells on the closed-form grid: the references and their table.

FEBio counterpart: FEElasticEASShellDomain (`elastic-shell-eas`) and
FEElasticANSShellDomain (`elastic-shell-ans`) at e4df3f8, on FEShellQuad4G8.
Neither is built in FEBio-Warp (decision E1 of docs/design/elements.md); this
module holds what FEBio gives on them, so that the decision rests on stored
runs, and that FEBio-Warp refuses them by name until one is built.

The inputs are the quad4 cases of references/small_problems/
generate_shell_closed_forms.py (biaxial stretch, cantilever strip, clamped
plate, plate pinned on the midsurface, Hencky's membrane pinned on the
midsurface; thickness 0.1, 0.3, 1.0 mm; mesh edge 1.0, 0.5 mm) with the
domain type changed, sh_cf_<problem>_quad4_<eas|ans>_<t>_<h>. The references
come from FEBio 4.13.0 at e4df3f8 (the pinned build).

TABLE holds the ratio of FEBio's result to the closed form for each case on
the three quad4 domains, to four decimals (docs/design/elements.md, section 5,
"EAS and ANS shells", gives the reading): the quantity of shell_closed_forms.json
at the last time step (the mean sigma_xx of the elements for the biaxial
stretch; -uz at the tip or the centre otherwise). The test recomputes each
ratio from the stored reference and holds it to the table. One case has no
reference: FEBio stops sh_cf_hencky_mid_quad4_eas_t01_h10 at its first step
with a negative Jacobian (FAILED).
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import inspect_model
from febio_warp.io import read_feb

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
FORMS = json.loads((CASES / "shell_closed_forms.json").read_text())

DOMAINS = {"": "elastic-shell", "eas_": "elastic-shell-eas", "ans_": "elastic-shell-ans"}
PROBLEMS = ("biaxial", "cantilever", "clamped", "simple", "hencky_mid")
THICKNESSES = ("t01", "t03", "t10")
EDGES = ("h10", "h05")

#: The cases FEBio does not finish (the module docstring).
FAILED = ("sh_cf_hencky_mid_quad4_eas_t01_h10",)

#: Ratio to the closed form, [problem][thickness][domain] = (h 1.0, h 0.5).
TABLE = {
    "biaxial": {
        "t01": {"": (1.0000, 1.0000), "eas_": (1.0000, 1.0000), "ans_": (1.0000, 1.0000)},
        "t03": {"": (1.0000, 1.0000), "eas_": (1.0000, 1.0000), "ans_": (1.0000, 1.0000)},
        "t10": {"": (1.0000, 1.0000), "eas_": (1.0000, 1.0000), "ans_": (1.0000, 1.0000)},
    },
    "cantilever": {
        "t01": {"": (0.0276, 0.1003), "eas_": (0.9976, 0.9994), "ans_": (0.8144, 0.8159)},
        "t03": {"": (0.1957, 0.4555), "eas_": (0.9982, 1.0000), "ans_": (0.8149, 0.8165)},
        "t10": {"": (0.6407, 0.7689), "eas_": (1.0050, 1.0071), "ans_": (0.8217, 0.8235)},
    },
    "clamped": {
        "t01": {"": (0.0363, 0.1276), "eas_": (1.0027, 1.0041), "ans_": (0.8187, 0.8198)},
        "t03": {"": (0.2423, 0.5136), "eas_": (1.0060, 1.0074), "ans_": (0.8220, 0.8231)},
        "t10": {"": (0.7107, 0.8174), "eas_": (1.0432, 1.0447), "ans_": (0.8592, 0.8604)},
    },
    "simple": {
        "t01": {"": (0.0539, 0.1801), "eas_": (0.9995, 1.0005), "ans_": (0.8160, 0.8167)},
        "t03": {"": (0.3186, 0.5895), "eas_": (1.0034, 1.0066), "ans_": (0.8189, 0.8211)},
        "t10": {"": (0.7396, 0.8206), "eas_": (1.0372, 1.0453), "ans_": (0.8445, 0.8499)},
    },
    "hencky_mid": {
        "t01": {"": (1.0161, 1.0118), "eas_": (None, 1.0091), "ans_": (1.0091, 1.0091)},
        "t03": {"": (1.0169, 1.0133), "eas_": (1.0106, 1.0107), "ans_": (1.0110, 1.0111)},
        "t10": {"": (1.0053, 1.0053), "eas_": (1.0094, 1.0094), "ans_": (1.0049, 1.0049)},
    },
}


def case_name(problem, domain, thickness, edge):
    return f"sh_cf_{problem}_quad4_{domain}{thickness}_{edge}"


def reference(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref


def ratio(case):
    """FEBio's quantity at the last time step over the closed form."""
    form, records = FORMS[case], reference(case)["records"]
    if case.startswith("sh_cf_biaxial"):
        (rec,) = [r for r in records if r["data"][0] == "sx"]
        return float(np.mean(np.array(rec["values"][-1])[:, 0])) / form["value"]
    (rec,) = [r for r in records if r["data"][0] == "ux"]
    rows = [rec["items"].index(n) for n in form["nodes"]]
    deflection = -float(np.mean(np.array(rec["values"][-1])[rows, 2]))
    return deflection / (form["value"] if form["value"] is not None else form["membrane_value"])


class References(unittest.TestCase):
    def test_every_case_has_its_input_and_reference(self):
        """Each EAS and ANS case has its input, its closed form and a reference of
        FEBio 4.13.0 for that input (by hash), but the one FEBio does not finish."""
        count = 0
        for problem in PROBLEMS:
            for domain in ("eas_", "ans_"):
                for thickness in THICKNESSES:
                    for edge in EDGES:
                        case = case_name(problem, domain, thickness, edge)
                        with self.subTest(case):
                            self.assertEqual(FORMS[case]["domain"], DOMAINS[domain])
                            deck = (CASES / "inputs" / f"{case}.feb").read_text()
                            self.assertIn(f'type="{DOMAINS[domain]}"', deck)
                            path = CASES / "febio" / f"{case}.json"
                            self.assertEqual(path.exists(), case not in FAILED)
                            if case not in FAILED:
                                self.assertEqual(reference(case)["febio"]["version"], "4.13.0")
                                count += 1
        self.assertEqual(count, 59)

    def test_the_inputs_differ_from_elastic_shell_in_the_domain_only(self):
        """Same mesh, loads and edges: the input less its comment and domain type is
        the `elastic-shell` input's."""

        def body(case, kind):
            text = (CASES / "inputs" / f"{case}.feb").read_text()
            return text[text.index("<febio_spec") :].replace(f'type="{kind}"', 'type="?"')

        for problem in PROBLEMS:
            base = case_name(problem, "", "t03", "h10")
            for domain in ("eas_", "ans_"):
                with self.subTest(problem=problem, domain=domain):
                    self.assertEqual(
                        body(case_name(problem, domain, "t03", "h10"), DOMAINS[domain]), body(base, "elastic-shell")
                    )


class Table(unittest.TestCase):
    def test_the_table_is_what_the_references_give(self):
        for problem, rows in TABLE.items():
            for thickness, row in rows.items():
                for domain, values in row.items():
                    for edge, value in zip(EDGES, values, strict=True):
                        case = case_name(problem, domain, thickness, edge)
                        with self.subTest(case):
                            if value is None:
                                self.assertIn(case, FAILED)
                                continue
                            np.testing.assert_allclose(ratio(case), value, rtol=0, atol=5e-5)

    def test_readings(self):
        """What docs/design/elements.md reads from the table, held on the data.

        - The biaxial stretch is exact on all three domains (the membrane patch).
        - In bending (cantilever, clamped plate, midsurface-pinned plate) at
          t = 0.1 and 0.3, `elastic-shell-eas` is within 1 percent of
          Kirchhoff on both meshes; `elastic-shell-ans` is within 1 percent of
          (1 - 2 v) / (1 - v)^2 = 0.816 of it, the factor of the two-face
          kinematics; `elastic-shell` is below 0.6.
        - Hencky's membrane at t = 0.1 and 0.3 is within 2 percent on all three.
        """
        nu = 0.3
        two_face = (1 - 2 * nu) / (1 - nu) ** 2
        for t in THICKNESSES:
            for domain in DOMAINS:
                for value in TABLE["biaxial"][t][domain]:
                    np.testing.assert_allclose(value, 1.0, atol=1e-4)
        for problem in ("cantilever", "clamped", "simple"):
            for t in ("t01", "t03"):
                with self.subTest(problem=problem, t=t):
                    row = TABLE[problem][t]
                    for value in row["eas_"]:
                        self.assertLess(abs(value - 1), 0.01)
                    for value in row["ans_"]:
                        self.assertLess(abs(value / two_face - 1), 0.01)
                    for value in row[""]:
                        self.assertLess(value, 0.6)
        for t in ("t01", "t03"):
            for domain in DOMAINS:
                for value in TABLE["hencky_mid"][t][domain]:
                    if value is not None:
                        self.assertLess(abs(value - 1), 0.02)


class Refused(unittest.TestCase):
    def test_febio_warp_refuses_both_domains_by_name(self):
        """Not built (decision E1): the coverage report names the domain."""
        for domain in ("eas_", "ans_"):
            model = read_feb(CASES / "inputs" / f"{case_name('cantilever', domain, 't03', 'h10')}.feb")
            report = inspect_model(model)
            (row,) = [e for e in report.entries if e.category == "domain"]
            self.assertEqual(row.febio_name, f"ShellDomain {DOMAINS[domain]}, quad4")
            self.assertEqual(row.status, "not yet supported")


if __name__ == "__main__":
    unittest.main()
