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
and the coverage report accepts 70 of those (December 2, 2026). Of these, 60
are compared with FEBio: the 24 of the two groups below here with full Newton, five in
other test modules, dy02 with FEBio's strategy only, the four with two
analysis steps (ms01, ms02, ms03, ms05) in tests/test_steps.py, the four
of the Ogden and Fung orthotropic materials (ma01, ma02, ma12, ma48) and the
seven of Mooney-Rivlin (mi03, mi09, mi26, mi27, mi30, tu01, tu02), the
three of trans iso Mooney-Rivlin (fi02, fi04, fi08), the four of prestrain
(ps01 to ps04) and the two of the viscoelastic material (ma05, ma06), with
FEBio's strategy only, and co26 (tied contact, node on facet), and co07, co41, sh28, co34 and co47 (sliding-elastic between two surfaces that move, co34 with knmult 1 and co47 with friction), likewise. Three more that the new materials
make runnable, oi01, oi03 and oi04, are tests of FEBio's output with no
stored norm. The 18 of the first groups that FEBio ran with BFGS
are run with FEBio's strategy as well (analysis/choices.py, `nonlinear`).

EXACT: FEBio ran these with full Newton (max_ups 0), or its quasi-Newton path
happened to take the same iterations. This code takes FEBio's steps and
iterations (observed equal) and reproduces the norm, with full Newton
(nonlinear="newton") and with FEBio's strategy (sh58 within the allowances
of ITERATION_SLACK and NORM_TOLERANCE_ON_CUDA below, where the reason is
given). Two of them, sh56 and sh58, do so only with FEBio's line search
(solvers/nonlinear/newton.py): without it sh58
left FEBio's path at step 15, where FEBio's line search first shortens a step,
and ended 2 percent away.

NORM: FEBio ran these with BFGS (max_ups 10). With nonlinear="newton",
full Newton, iteration counts and automatic step sizes differ, and the
solution norm at the end agrees to FEBio's convergence tolerance. Two of
them, di03 and sh06, need the line search to run at all: without it they
stop on a negative Jacobian.

FEBIO_STRATEGY: 44 problems FEBio ran with BFGS or, co47, Broyden (the 18 described here,
the four of the Ogden and Fung orthotropic materials, the seven of
Mooney-Rivlin, the three of trans iso Mooney-Rivlin, the four of
prestrain, the two of the viscoelastic material, co26, and co07, co41, sh28, co34 and co47), with the value of FEBio 4.13.0 in every area (`**FEBIO_4_13`:
its strategy, and its tangents, which dy17 needs for its mass damping; FEBio
at e71ed38, with the corrected damping stiffness, takes 2,526 iterations on
dy17, as the default here): the twelve of NORM, dy02, and the five that the default
strategy has in other modules (bt01, di01, di02, dy07, dy16). On CPU 16 take
FEBio's steps and iterations (observed equal), and the norm then agrees to
1e-10 (sh06: 1e-7), not only to the convergence tolerance. The other two,
mi31 and di03, are sensitive to round-off in a way FEBio itself shows: see
ROUND_OFF below.

Not in EXACT or NORM, with the reason:
    bt01, di01, di02   with full Newton in test_truss_and_spring_elements.py (bt01
                       needs an iterative solve: its first tangent is singular)
    dy07, dy16         with full Newton in test_dynamics.py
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
from support import (  # noqa: F401  (device for the module)
    DEVICE,
    all_tier,
    comprehensive_tier,
    setUpModule,
    tearDownModule,
)

from febio_warp.analysis.choices import FEBIO_4_13
from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.discretization.fields import FREE
from febio_warp.io import read_feb

SUITE = os.environ.get("FEBIO_TEST_SUITE")

# problem: tolerance on the solution norm, and what it exercises.
EXACT = {
    "co62": (1e-6, "contact potential between two blocks; the reference input for bk_contact_potential_patch"),
    "mi06": (1e-9, "hex8, static"),
    "mi24": (1e-9, "hex8, static"),
    "sh54": (1e-9, "quad4 shells, static"),
    "sh56": (1e-9, "quad4 shells, static; FEBio's line search acts"),
    # sh58: 5e-5 on CPU, where the others have 1e-9; on CUDA see NORM_TOLERANCE_ON_CUDA.
    "sh58": (5e-5, "quad4 shells, dynamic, automatic time stepping; FEBio's line search acts from step 15"),
    "dy01": (1e-9, "one hex8, dynamic, free, under a constant body force (`const`)"),
    "sh32": (1e-9, "one quad4 shell, dynamic, free, under a constant body force"),
    "sh34": (1e-9, "40 quad4 shells, dynamic, 200 steps, under a constant body force"),
    "bt02": (1e-9, "five line2 beams rolled up twice by an end moment, static"),
    "bt03": (1e-9, "two line3 beams rolled up once by an end moment, static"),
    "bt05": (1e-9, "four line3 beams under a transverse end load, dynamic, 100 steps"),
}

# The quick tier's sample of EXACT: one problem of each kind, each well under a
# second (contact potential, a static solid, static shells, a dynamic solid
# and a dynamic shell under a body force).
QUICK_EXACT = ("co62", "mi06", "sh54", "dy01", "sh32", "bt03")
# sh58: 105 dynamic steps of thin shells at dtol 1e-3, with FEBio's line
# search acting in many of them. FEBio's stored count is 435. On CPU this code
# takes 434 or 435, depending on the machine (434 on an Intel Core i9-9940X,
# the same in every run, with the norm 1.5e-6 from FEBio's).
#
# On CUDA the residual is summed by many threads (`wp.atomic_add`) in an order
# that varies from run to run. The run amplifies the last digits: by step 88
# the first residual norm of a step differs between two runs in its second or
# third digit, with the displacement equal to four. Whether a step then needs
# one iteration more or fewer, and whether the line search shortens an
# increment, falls either way, so the runs take different paths, each
# converged to FEBio's tolerances. Measured on December 1, 2026, on a Quadro
# RTX 8000: 400 runs (200 with each strategy, which do not differ in this),
# all in 105 steps, 400 different norms, in three groups by where the path
# first leaves the one of 435 iterations:
#
#   not before step 104   58 percent   434 or 435 (433 where step 104 takes 4)   norm within 4.0e-6
#   at step 102           40 percent   429 to 434                                2.9e-6 to 1.25e-5
#   at step 88 or 92       3 percent   436 to 447 (11 runs)                      5.6e-5 to 1.16e-4
#
# The third group is what failed in a full-tier run that day (7.4e-5 against
# the limit of 5e-5 that stood here, set from 30 runs that did not meet it)
# and, with FEBio's strategy, in pull request 56 (a count 12 from FEBio's
# against an allowance of 10). Its third iteration of step 88 or 92 lands
# farther from equilibrium, the step takes a fourth and a fifth, and most of
# the steps after it take one or two more as well. What each step leaves
# inside its tolerance is carried on by the dynamics, and the end is 1e-4
# from FEBio's where the first group is 1e-6. FEBio's own test of a step is
# dtol 1e-3 on the increment, so the three groups are the same result as far
# as the input asks for it, and the limit is set to hold all of them.
#
# With Warp's deterministic mode, which sums in a fixed order, the same
# device took 435 iterations in each of 20 runs, with one norm, 7.1e-7 from
# FEBio's (docs/design/linear_solve.md, "Repeatability"). That shows the
# cause; the mode is set before any kernel is compiled, so it is not
# something one test of a module can turn on.
#
# Hence, for this problem alone and on CUDA alone: an allowance of 24
# iterations (twice the largest departure seen, 12) and a limit of 2.5e-4 on
# the norm (twice the largest seen, and a quarter of dtol). On CPU, where a
# machine repeats its run: 2 iterations, and 5e-5 as in EXACT.
#
# sh34 (596 iterations over 200 steps, no line search acting) is compared
# exactly: 15 runs on cuda:0 gave 596 every time and norms within 6e-13 of
# each other (November 29, 2026). If its count is ever seen to move, it gets
# an allowance here like sh58.
# problem: (iterations allowed on CPU, on CUDA).
ITERATION_SLACK = {"sh58": (2, 24)}
# problem: tolerance on the solution norm on CUDA, in place of that of EXACT.
NORM_TOLERANCE_ON_CUDA = {"sh58": 2.5e-4}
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
}
# With the value of FEBio 4.13.0 in every area (`**FEBIO_4_13`): problem: (linear solver,
# tolerance on the solution norm). The norm within its tolerance is the check
# of the result; the counts are the evidence that the path is FEBio's. These
# runs are 20 to 160 iterations, the same in every run on one machine, and on
# CPU they were observed equal to FEBio's on an Intel Core i9-9940X, except
# for the two of ROUND_OFF. On another machine a count can be one off with the
# norm still inside its tolerance: a decision at a threshold moved by
# round-off, as sh58 shows between machines with full Newton. That happened
# on a GitHub runner on November 29, 2026 (sh06: one iteration), so the
# allowance first given to CUDA holds on every device
# (ITERATION_SLACK_WITH_UPDATES).
FEBIO_STRATEGY = {
    "mi02": ("direct", 1e-10),
    "sh03": ("direct", 1e-10),
    "mi25": ("direct", 1e-10),
    "sh02": ("direct", 1e-10),
    "sh04": ("direct", 1e-10),
    "sh05": ("direct", 1e-10),
    "sh06": ("direct", 1e-7),
    "sh11": ("direct", 1e-10),
    "di01": ("direct", 1e-10),
    "di02": ("direct", 1e-10),
    "bt01": ("cg", 1e-10),  # its first tangent is singular; CG solves it
    "dy07": ("direct", 1e-10),
    "dy16": ("direct", 1e-10),
    "mi31": ("direct", 1e-5),
    "di03": ("direct", 1e-10),
    "sh10": ("direct", 1e-10),
    "dy17": ("direct", 1e-10),
    "dy02": ("direct", 1e-10),
    # Added December 1, 2026 with the materials: a block of 128 or 150 hex8.
    # FEBio's counts on CPU, and the norm to 4e-13 (ma01), 4e-13, 3e-13, 6e-13.
    "ma01": ("direct", 1e-10),  # Ogden (uncoupled), on the three-field solid
    "ma02": ("direct", 1e-10),  # Ogden unconstrained
    "ma12": ("direct", 1e-10),  # Fung orthotropic (uncoupled), on the three-field solid
    "ma48": ("direct", 1e-10),  # Fung-ortho-compressible
    # Added December 2, 2026 with Mooney-Rivlin (uncoupled), all on the
    # three-field solid: FEBio's counts on CPU, and the norm to 3e-12 or
    # better. mi03 has max_ups 1; tu02 moves a rigid body by the input.
    "mi03": ("direct", 1e-10),
    "mi09": ("direct", 1e-10),
    "mi26": ("direct", 1e-10),
    "mi27": ("direct", 1e-10),
    "mi30": ("direct", 1e-10),
    "tu01": ("direct", 1e-10),
    "tu02": ("direct", 1e-10),
    # Prestrain around coupled trans-iso Mooney-Rivlin with a fiber per
    # element: the in-situ stretch generator (ps01) and a prestrain gradient
    # as a map (ps03). One step each; FEBio's 5 and 4 iterations.
    "ps01": ("direct", 1e-10),
    "ps03": ("direct", 1e-10),
    # The same two with a constraint that corrects the prestrain after the
    # step has converged and iterates it again: the in-situ stretch
    # constraint (ps02) and the prestrain constraint (ps04). FEBio's 15
    # iterations each. ps04 ends back where it started: its norm is 1.6e-7,
    # of which FEBio prints 12 digits, and it agrees to 6e-10 of that.
    "ps02": ("direct", 1e-10),
    "ps04": ("direct", 1e-8),
    # trans iso Mooney-Rivlin (uncoupled) on the three-field solid, the
    # fiber a vector (fi02, fi08) or per element (fi04): FEBio's counts.
    "fi02": ("direct", 1e-10),
    "fi04": ("direct", 1e-10),
    "fi08": ("direct", 1e-10),
    # Added with history at the integration points (materials/history.py):
    # "viscoelastic" around neo-Hookean. ma05 is one hex8 under a force that
    # is put on and held, followed over 25 time steps chosen by the time
    # stepper; ma06 a block of 300 hex8 under a pressure. FEBio's steps and
    # iterations on CPU (25 and 30; 14 and 19), the norm to 5e-14 and 5e-12.
    "ma05": ("direct", 1e-10),
    "ma06": ("direct", 1e-10),
    # Added December 2, 2026 with tied contact, node on facet: two blocks of
    # hex8 tied at matching faces. FEBio's counts on CPU and on a Tesla P100,
    # and the norm to 2.6e-13. Also in tests/test_tied.py, in the quick tier.
    "co26": ("direct", 1e-10),
    # Added December 2, 2026 with sliding-elastic between two deformable
    # bodies (contact/sliding_pair.py): FEBio's counts on CPU and on a Tesla
    # P100, and the norm to 2e-12 and 3e-13. co07 asks for a symmetric
    # stiffness, of which FEBio stores one triangle; a minute on CPU.
    "co41": ("direct", 1e-10),
    "co07": ("direct", 1e-10),
    "sh28": ("direct", 1e-10),  # quad4 shells against a rigid body the input moves, two passes; a minute on CPU
    # With friction (contact/sliding_friction.py): Broyden with max_ups 10
    # and a non-symmetric matrix; half a minute on CPU.
    "co47": ("direct", 1e-10),
    "co34": ("direct", 1e-10),  # knmult 1 without friction, two passes, auto_penalty
}
# dy02 is here only: an undamped beam swinging under a constant body force,
# followed over 168 dynamic steps at dtol 1e-3, so what each step leaves at
# its tolerance stays in the motion. On FEBio's path it takes FEBio's 168
# steps and 491 iterations and ends within 3e-12 of FEBio's norm; with full
# Newton it ends 1.5e-3 away, which says nothing either way and is no longer
# compared. dy17 (1000 steps, 3,208 iterations) and dy02 were observed equal
# to FEBio's counts on CPU and in three runs on a Quadro RTX 8000 (November
# 29, 2026).
QUICK = ("mi02", "sh03", "dy16")  # the quick tier's share of FEBIO_STRATEGY
# On CUDA, sums are rounded in another order, which can move a threshold
# decision of the line search or of the strategy by an iteration (sh05: 126
# against 125 on a Quadro RTX 8000) and the norm with it, within FEBio's
# convergence tolerance.
ITERATION_SLACK_WITH_UPDATES = 2  # on every device, since a CPU of another make was seen to differ too
OTHER_PATH_NORM_TOLERANCE = 1e-6  # on CUDA, and wherever the count is not FEBio's
# Two problems whose path depends on round-off, in FEBio as here. Both make
# nine BFGS updates in a row on a poorly conditioned first step, and whatever
# differs in the last digits is amplified to the fourth digit within one or
# two iterations; from there the paths part. Measured on November 28, 2026,
# with FEBio 4.13.0 (commit e4df3f8) and the same input:
#
#   di03   suite's stored value 252 iterations; FEBio with its skyline solver
#          218, with MKL Pardiso 213; here 215 on CPU and 213 on CUDA. All
#          agree to seven digits through iteration 8 of step 1, and from
#          step 3 on take the same iterations per step. 50 steps in all.
#   mi31   stored 61 steps and 748 iterations; FEBio with MKL Pardiso 61 and
#          730; here 62 and 745 on CPU, 62 and 744 on CUDA. FEBio with
#          Pardiso and this code agree to seven digits through iteration 7
#          of step 1; FEBio's two solvers differ from each other at
#          iteration 1 in the sixth digit.
#
# On a GitHub runner (November 29, 2026) the counts moved again: di03 was 61
# iterations from the stored value and mi31 26, where this machine gives 37
# and 3. With a spread of that size between FEBio's builds and between
# machines, the iteration count of these two says nothing, so it is not
# asserted (None). The steps and the norm are, and the norm is the check.
#
# problem: (slack on steps, slack on iterations, or None for no check).
ROUND_OFF = {"di03": (0, None), "mi31": (1, None)}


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
    def solve(self, name, nonlinear="newton", linear_solver="direct"):
        model = read_feb(pathlib.Path(SUITE) / "Verify" / f"{name}.feb")
        self.assertTrue(inspect_model(model).runnable)
        # With full Newton: FEBio's contact potential, since the
        # comparison is with FEBio (the default of a run is the smooth form),
        # and the default in the other areas. With FEBio's strategy: FEBio's
        # value in every area, so that the path can be FEBio's
        # (analysis/choices.py).
        chosen = dict(FEBIO_4_13) if nonlinear == "input" else dict(contact="febio")
        system = build_system(model, device=DEVICE, **chosen)
        results, states = run(system, keep_states=True, linear_solver=linear_solver)
        # FEBio's norm is that of its total solution vector, in which the
        # rotation of a beam node is the composed total (State.rotation_total).
        last = states[-1]
        total = last.u if last.rotation_total is None else last.rotation_total
        norm = float(np.linalg.norm(total.numpy()[system.fields.bc == FREE]))
        return len(results.states) - 1, sum(s.iterations for s in results.states[1:]), norm

    def exact(self, nonlinear, names=None):
        stored = stored_values()
        for name, (tolerance, _) in EXACT.items():
            if names is not None and name not in names:
                continue
            with self.subTest(problem=name, nonlinear=nonlinear):
                steps, iterations, norm = stored[name]
                mine = self.solve(name, nonlinear)
                self.assertEqual(mine[0], steps)
                # Exact, except where a long run with the line search active
                # is sensitive to round-off (ITERATION_SLACK, and on CUDA
                # NORM_TOLERANCE_ON_CUDA).
                cuda = DEVICE.startswith("cuda")
                slack = ITERATION_SLACK.get(name, (0, 0))[cuda]
                limit = NORM_TOLERANCE_ON_CUDA.get(name, tolerance) if cuda else tolerance
                self.assertLessEqual(abs(mine[1] - iterations), slack)
                self.assertLess(abs(mine[2] - norm) / norm, limit)

    def test_steps_iterations_and_norm(self):
        """One problem of each kind (QUICK_EXACT); all of EXACT in the comprehensive tier."""
        self.assertTrue(set(QUICK_EXACT) <= set(EXACT))
        self.exact("newton", QUICK_EXACT)

    @comprehensive_tier("every problem of EXACT with full Newton; about 9 s on CPU")
    def test_steps_iterations_and_norm_on_every_problem(self):
        self.exact("newton")

    @comprehensive_tier("the problems of EXACT again with FEBio's loop; about 9 s on CPU")
    def test_steps_iterations_and_norm_with_febio_strategy(self):
        """max_ups 0 in the input, or steps so short that no update is
        made: FEBio's loop takes the same path as full Newton."""
        self.exact("input")

    @comprehensive_tier("twelve more suite problems compared on the solution norm; about 20 s on CPU")
    def test_norm_where_febio_takes_another_path(self):
        stored = stored_values()
        for name, (tolerance, _) in NORM.items():
            with self.subTest(problem=name):
                _, _, norm = stored[name]
                self.assertLess(abs(self.solve(name)[2] - norm) / norm, tolerance)

    def febio_strategy(self, names):
        stored = stored_values()
        cuda = DEVICE.startswith("cuda")
        for name in names:
            linear_solver, tolerance = FEBIO_STRATEGY[name]
            with self.subTest(problem=name):
                steps, iterations, norm = stored[name]
                mine = self.solve(name, "input", linear_solver)
                step_slack, iteration_slack = ROUND_OFF.get(name, (0, ITERATION_SLACK_WITH_UPDATES))
                self.assertLessEqual(abs(mine[0] - steps), step_slack)
                if iteration_slack is not None:
                    self.assertLessEqual(abs(mine[1] - iterations), iteration_slack)
                # The tight tolerance where the path is FEBio's (the same count
                # on CPU). Where the count moved, or on CUDA, the norm agrees
                # to FEBio's convergence tolerance and no further.
                same_path = mine[1] == iterations and not cuda
                self.assertLess(
                    abs(mine[2] - norm) / norm, tolerance if same_path else max(tolerance, OTHER_PATH_NORM_TOLERANCE)
                )

    def test_febio_strategy_steps_iterations_and_norm(self):
        """Three of the problems FEBio ran with BFGS, with FEBio's strategy:
        its steps and iterations, and the norm far inside the convergence
        tolerance, since the path is the same."""
        self.febio_strategy(QUICK)

    @all_tier(
        "the other 41 problems FEBio ran with BFGS or Broyden, with FEBio's strategy; 207 s on CPU, 173 s on a P100 (on reslnjolleyweb01, warm)"
    )
    def test_febio_strategy_on_every_bfgs_problem(self):
        self.febio_strategy([name for name in FEBIO_STRATEGY if name not in QUICK])


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
