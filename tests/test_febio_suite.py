# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Problems of the FEBio test suite, against the values the suite stores.

DRAFT (verification, November 2026).

The suite (https://github.com/febiosoftware/TestSuite) runs FEBio with
-task=test and stores, for each problem, the number of time steps, the number
of equilibrium iterations and the L2 norm of the solution vector at the free
degrees of freedom after the last step (code/linuxGoldStandards.py). The
values are read from the checkout that FEBIO_TEST_SUITE points to, so nothing
of the suite is copied here; the tests are skipped without it.

Of the 549 inputs of the suite at commit 986005f, 374 are of the solid module
and the coverage report accepts 33 of those. They fall into three groups.

EXACT: FEBio ran these with full Newton (max_ups 0), or its quasi-Newton path
happened to take the same iterations. This code takes FEBio's steps and
iterations exactly and reproduces the norm. Two of them, sh56 and sh58, do so
only with FEBio's line search (solvers/nonlinear/newton.py): without it sh58
left FEBio's path at step 15, where FEBio's line search first shortens a step,
and ended 2 percent away.

NORM: FEBio ran these with BFGS (max_ups 10), so iteration counts and
automatic step sizes differ. The solution norm at the end still agrees, to
FEBio's convergence tolerance. Two of them, di03 and sh06, need the line
search to run at all: without it they stop on a negative Jacobian.

Not here, with the reason:
    bt01, di01, di02   in test_truss_and_spring_elements.py (bt01 needs an iterative
                       solve: its first tangent is singular)
    dy07, dy16         in test_dynamics.py
    sh52, mi16         the solution at the end is zero, so the stored norm is
                       what the iteration leaves at its tolerance and not a
                       value to compare. In mi16 a pressure follows a load
                       curve that returns to zero: FEBio's stored norm is
                       4.9e-4 (its final displacement is 7e-5 of the peak
                       during the run, inside its dtol of 1e-3) and this code
                       ends near zero. At the first step, with the load on,
                       the two agree to 5e-7 of the peak (checked once
                       against FEBio 4.13.0).
"""

import ast
import os
import pathlib
import re
import unittest

import numpy as np
import warp as wp
from support import DEVICE, full_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from warp_febio.analysis.steps import build_system, inspect_model, run
from warp_febio.discretization.fields import FREE
from warp_febio.io import read_feb

SUITE = os.environ.get("FEBIO_TEST_SUITE")

# problem: tolerance on the solution norm, and what it exercises.
EXACT = {
    "co62": (1e-6, "contact potential between two blocks; the reference input for bk_contact_potential_patch"),
    "mi06": (1e-9, "hex8, static"),
    "mi24": (1e-9, "hex8, static"),
    "sh54": (1e-9, "quad4 shells, static"),
    "sh56": (1e-9, "quad4 shells, static; FEBio's line search acts"),
    "sh58": (5e-5, "quad4 shells, dynamic, automatic time stepping; FEBio's line search acts from step 15"),
    "dy01": (1e-9, "one hex8, dynamic, free, under a constant body force (`const`)"),
    "sh32": (1e-9, "one quad4 shell, dynamic, free, under a constant body force"),
    "sh34": (1e-9, "40 quad4 shells, dynamic, 200 steps, under a constant body force"),
}
# sh58: 105 dynamic steps with FEBio's line search deciding at a threshold in
# most of them. On CPU the count is FEBio's 435 exactly; on CUDA, where sums
# are rounded in another order, it was 432 when this was written. The order
# also varies from one CUDA run to the next (sums accumulated by many threads),
# so the path does too: the norm is within 3e-7 of FEBio's on CPU, and on a
# Quadro RTX 8000 it was 1.1e-5 to 1.2e-5 away in about one run in five and
# closer in the others (ten runs, November 28, 2026). Hence the limit 5e-5 for
# this problem, where the others of the group have 1e-9.
# sh34 (596 iterations over 200 steps, no line search acting) is compared
# exactly: 15 runs on cuda:0 gave 596 every time and norms within 6e-13 of
# each other (November 29, 2026). If its count is ever seen to move, it gets
# an allowance here like sh58.
ITERATION_SLACK = {"sh58": 5}
NORM = {
    "mi02": (1e-5, "FEBio: BFGS"),
    "mi25": (1e-5, "FEBio: BFGS"),
    "mi31": (1e-5, "FEBio: BFGS, 61 steps there and 15 here"),
    "sh02": (1e-5, "quad4 shells; FEBio: BFGS"),
    "sh03": (1e-5, "quad4 shells; FEBio: BFGS"),
    "sh04": (1e-5, "quad4 shells; FEBio: BFGS"),
    "sh05": (1e-5, "quad4 shells; FEBio: BFGS"),
    "sh11": (1e-5, "quad4 shells; FEBio: BFGS"),
    "di03": (1e-6, "springs between two cantilever boards; FEBio: BFGS. Needs the line search"),
    "sh06": (1e-5, "quad4 shells; FEBio: BFGS. Needs the line search"),
    "sh10": (1e-5, "quad4 shells, static, under a constant body force; FEBio: BFGS, 11 steps there and 10 here"),
    "dy17": (1e-5, "trusses, dynamic, 1000 steps, constant `body force` and mass damping; FEBio: BFGS"),
    "dy02": (5e-3, "hex8 beam swinging under a constant body force, 168 dynamic steps; FEBio: BFGS. See below"),
}
# dy02: an undamped beam followed over 168 steps at dtol 1e-3, so what each
# step leaves at its tolerance stays in the motion, and FEBio's BFGS path and
# the Newton path here end 1.5e-3 apart in the norm. With both run by full
# Newton at dtol 1e-9 (max_ups 0), the nodal displacements at the end agree
# to 2e-11 of the largest (checked once against FEBio 4.13.0 at e4df3f8,
# November 28, 2026). Hence 5e-3 for this problem.


def stored_values():
    """{problem: (steps, iterations, norm)} from the suite's own file."""
    text = (pathlib.Path(SUITE) / "code" / "linuxGoldStandards.py").read_text()
    out = {}
    for match in re.finditer(r"'(\w+)':\s*(\[[^\]]*\])", text):
        row = ast.literal_eval(match.group(2))
        try:
            out[match.group(1)] = (int(row[1]), int(row[2]), float(row[6]))
        except (ValueError, IndexError):
            continue  # entries of another shape (other modules of the suite)
    return out


@unittest.skipUnless(SUITE, "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite")
class SuiteProblems(unittest.TestCase):
    def solve(self, name):
        model = read_feb(pathlib.Path(SUITE) / "Verify" / f"{name}.feb")
        self.assertTrue(inspect_model(model).runnable)
        # FEBio's contact potential, since the comparison is with FEBio (the
        # default of a run is the smooth form; analysis/choices.py).
        system = build_system(model, device=DEVICE, contact="febio")
        results, states = run(system, keep_states=True)
        norm = float(np.linalg.norm(states[-1].u.numpy()[system.fields.bc == FREE]))
        return len(results.states) - 1, sum(s.iterations for s in results.states[1:]), norm

    def test_steps_iterations_and_norm(self):
        stored = stored_values()
        for name, (tolerance, _) in EXACT.items():
            with self.subTest(problem=name):
                steps, iterations, norm = stored[name]
                mine = self.solve(name)
                self.assertEqual(mine[0], steps)
                # Exact, except where a long run with the line search active
                # is sensitive to round-off (ITERATION_SLACK).
                self.assertLessEqual(abs(mine[1] - iterations), ITERATION_SLACK.get(name, 0))
                self.assertLess(abs(mine[2] - norm) / norm, tolerance)

    @full_tier("thirteen more suite problems compared on the solution norm; about 35 s on CPU")
    def test_norm_where_febio_takes_another_path(self):
        stored = stored_values()
        for name, (tolerance, _) in NORM.items():
            with self.subTest(problem=name):
                _, _, norm = stored[name]
                self.assertLess(abs(self.solve(name)[2] - norm) / norm, tolerance)


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
