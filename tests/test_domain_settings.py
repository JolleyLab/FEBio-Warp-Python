# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Settings of a domain in MeshDomains, as the coverage report reads them.

`secant_stress` and `secant_tangent` (FEElasticShellDomain,
FEElasticSolidDomain) choose the material's secant forms. Both are 0 by
default in FEBio, and FEBio Studio writes them out, as in the open mitral
dilation input (FEBio model repository, project 134). With 0 FEBio takes
the stress and the tangent of the material, which is what is computed here,
so the setting is read. With 1 it is refused: the secant forms are not
built. No device is involved.
"""

import copy
import pathlib
import unittest

from warp_febio.analysis.steps import inspect_model
from warp_febio.io import read_feb
from warp_febio.model import Record

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems" / "inputs"


class SecantSettingsTests(unittest.TestCase):
    def test_zero_is_read_and_one_is_refused(self):
        for case in ("sh_lee_sacks_pressure", "bk_two_step_fix"):  # a shell domain, a solid domain
            model = read_feb(CASES / f"{case}.feb")
            self.assertTrue(inspect_model(model).runnable)
            for value, runnable in ((0, True), (1, False)):
                changed = copy.deepcopy(model)
                params = changed.domains[0].params
                params.children.extend([Record("secant_stress", {}, value), Record("secant_tangent", {}, value)])
                report = inspect_model(changed)
                self.assertEqual(report.runnable, runnable, report.table())
                rows = [e for e in report.entries if e.febio_name in ("secant_stress", "secant_tangent")]
                self.assertEqual(len(rows), 2)
                if runnable:
                    self.assertTrue(all("FEBio's default" in e.note for e in rows))


if __name__ == "__main__":
    unittest.main()
