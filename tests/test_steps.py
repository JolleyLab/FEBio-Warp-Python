# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Several analysis steps in a run (docs/design/steps.md).

DRAFT (several steps, November 2026).

    FEBio test suite, ms01, ms02, ms03, ms05 (commit 986005f)
        Step 1 static, with a load or a condition declared in the step;
        step 2 dynamic, with it gone. Compared with the suite's stored
        values. FEBio ran them with BFGS (max_ups 10), so with FEBio's
        strategy (nonlinear="input") the time steps and the iteration counts
        are FEBio's and the solution norm agrees far inside the convergence
        tolerance; with full Newton, the default, the time steps are FEBio's
        and the norm agrees to that tolerance (dtol 1e-3, over a free
        vibration that keeps what each time step leaves).
    One step split into two
        No FEBio reference is needed: the result must equal the one-step
        run.
"""

import copy
import hashlib
import json
import os
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, full_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from warp_febio.analysis.steps import build_system, collect, inspect_model, run
from warp_febio.discretization.fields import FREE
from warp_febio.io import read_feb
from warp_febio.model import Record
from warp_febio.solvers.linear.warp_linear import dense

SUITE = os.environ.get("FEBIO_TEST_SUITE")
CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"

# Suite problem: tolerance on the solution norm with full Newton, where FEBio
# took the BFGS path at dtol 1e-3. ms01 and ms02 are 40 hex8 in free
# vibration over 50 time steps and end 1.2e-3 and 1.5e-3 from FEBio's norm;
# ms03 (one hex8) 2e-5 and ms05 7e-5 (measured November 28, 2026, the same on
# CPU and on a Quadro RTX 8000).
TWO_STEP = {"ms03": 1e-4, "ms05": 5e-4, "ms01": 5e-3, "ms02": 5e-3}

# Tolerances and allowances. The aim: a test fails on a real regression and
# not on round-off. Parallel execution can add sums in another order from
# run to run (advice of the FEBio team, November 2026), so no two runs are
# compared bitwise. Where the arithmetic is deterministic the check stays
# sharp; an allowance is given only where movement is expected, sized from
# what was measured (November 28 and 29, 2026, WS02: CPU, and a Quadro RTX
# 8000 where sums over elements are accumulated atomically).
CUDA = DEVICE.startswith("cuda")
# Against FEBio on a generated input, relative to the largest value
# compared. FEBio's log has 12 digits. Observed 1e-12 to 2e-11 on CPU, and
# on CUDA the same for the two block inputs and up to 1e-8 on the shell
# patch (345 iterations of accumulated sums). 1e-9 leaves a factor of 50 on
# the CPU numbers; the shell patch on CUDA gets the convergence tolerance of
# the input, dtol 1e-7. To relax the 1e-9: a FEBio reference from a build
# that takes another iteration path.
AGAINST_FEBIO = 1e-9
SHELL_AGAINST_FEBIO = 1e-7 if CUDA else AGAINST_FEBIO
# Two runs that do the same operations (a load in the model or in a step;
# step 1 of two models that differ in step 2): identical on CPU, 1e-15 on
# CUDA. Not asserted bitwise; 1e-11 of the largest displacement loses
# nothing.
SAME_ARITHMETIC = 1e-11
# One step against the same step split in two: the same arithmetic in
# another grouping (times are sums of other step sizes), on runs converged
# to dtol 1e-11. Observed 1e-13.
REGROUPED = 1e-10
# Two iteration paths to the same state (two tangents): the convergence
# tolerance of the input, dtol 1e-7.
OTHER_PATH = 1e-7
# Solution norm of a suite problem on FEBio's path (nonlinear="input"),
# relative; the suite's dtol is 1e-3. Observed 7e-13 on both devices when
# the iteration counts are FEBio's. On CUDA a count can move (below), and
# the norm with it.
FEBIO_PATH_NORM = 1e-6 if CUDA else 1e-10
# Times of states: sums of step sizes on the host.
TIME = 1e-9
# Iteration counts are compared with FEBio as evidence that the path is
# FEBio's. A count is a decision at a threshold, so:
#   a short run on CPU (a few iterations per time step, serial arithmetic)
#     is asserted exactly, as observed. To relax: a count seen to differ on
#     another machine or FEBio build.
#   on CUDA the same runs get 1: the order of sums varies there (sh58 of
#     tests/test_febio_suite.py has moved by one between runs).
#   a run of hundreds of iterations gets 2 on every device: the suite's
#     stored counts come from another machine and FEBio build, and FEBio's
#     own counts move between its builds.
SHORT_RUN_COUNT = 1 if CUDA else 0
LONG_RUN_COUNT = 2


def stored_values():
    """{problem: (steps, iterations, norm)} from the suite's own file."""
    import ast
    import re

    text = (pathlib.Path(SUITE) / "code" / "linuxGoldStandards.py").read_text()
    out = {}
    for match in re.finditer(r"'(\w+)':\s*(\[[^\]]*\])", text):
        row = ast.literal_eval(match.group(2))
        try:
            out[match.group(1)] = (int(row[1]), int(row[2]), float(row[6]))
        except (ValueError, IndexError):
            continue
    return out


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    if hashlib.sha256(deck.read_bytes()).hexdigest() != ref["input_sha256"]:
        raise ValueError(f"{deck.name} is not the input its FEBio reference was made from")
    return ref, read_feb(deck)


def record(ref, name):
    rec = next(r for r in ref["records"] if name in r["data"])
    return rec["items"], np.array(rec["values"]), rec["data"]


def split_in_two(model, first: int):
    """The one step of `model` as two steps of `first` and the remaining
    time steps, with the same settings. The features of the step move to the
    top level, so they act in both."""
    step = model.steps[0]
    total = int(step.control.get("time_steps"))
    model.boundary += step.boundary
    model.loads += step.loads
    model.contact += step.contact
    step.boundary, step.loads, step.contact = [], [], []
    second = copy.deepcopy(step)
    second.id, second.name = step.id + 1, "second"
    step.control.set("time_steps", first)
    second.control.set("time_steps", total - first)
    model.steps = [step, second]
    return model


def patch(steps=6, dynamic=True):
    _, model = load("sh_lee_sacks_pressure")
    control = model.steps[0].control
    control.set("time_steps", steps)
    control.child("solver").set("dtol", 1e-11)
    control.set("analysis", "DYNAMIC" if dynamic else "STATIC")
    return model


@unittest.skipUnless(SUITE, "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite")
class SuiteTwoStepProblems(unittest.TestCase):
    def solve(self, name, nonlinear):
        model = read_feb(pathlib.Path(SUITE) / "Verify" / f"{name}.feb")
        self.assertTrue(inspect_model(model).runnable)
        system = build_system(model, device=DEVICE, contact="febio", nonlinear=nonlinear)
        results, states = run(system, keep_states=True)
        self.assertEqual([s.step for s in states][0], 0)
        self.assertEqual(states[-1].step, 1)
        # FEBio's norm is over its equations, which in step 2 are the free
        # components of step 2, the released ones among them.
        norm = float(np.linalg.norm(states[-1].u.numpy()[system.fields.bc == FREE]))
        return len(results.states) - 1, sum(s.iterations for s in results.states[1:]), norm

    def has_time_stepper(self, name):
        model = read_feb(pathlib.Path(SUITE) / "Verify" / f"{name}.feb")
        return any(step.control.child("time_stepper") is not None for step in model.steps)

    def febio_path(self, names):
        stored = stored_values()
        for name in names:
            with self.subTest(problem=name):
                steps, iterations, norm = stored[name]
                mine = self.solve(name, "input")
                self.assertLess(abs(mine[2] - norm) / norm, FEBIO_PATH_NORM)
                # The number of time steps is set by the input, except with
                # a time stepper (ms05), whose step size follows the
                # iteration counts.
                self.assertLessEqual(abs(mine[0] - steps), 1 if self.has_time_stepper(name) else 0)
                self.assertLessEqual(abs(mine[1] - iterations), LONG_RUN_COUNT)

    def test_febio_steps_iterations_and_norm(self):
        """ms03: a prescribed displacement of step 1 released in a dynamic
        step 2. FEBio's 60 time steps and 130 iterations."""
        self.febio_path(["ms03"])

    @full_tier("the other three two-step suite problems with FEBio's strategy; about 10 s on CPU")
    def test_febio_steps_iterations_and_norm_on_every_problem(self):
        """ms02 (as ms03, 40 hex8), ms05 (a fixed set of step 1 released,
        time steppers in both steps), ms01 (a nodal force that ends with
        step 1): FEBio's time steps and its 244, 214 and 243 iterations."""
        self.febio_path(["ms02", "ms05", "ms01"])

    @full_tier("the four two-step suite problems with full Newton; about 10 s on CPU")
    def test_steps_and_norm_with_full_newton(self):
        stored = stored_values()
        for name, tolerance in TWO_STEP.items():
            with self.subTest(problem=name):
                steps, _, norm = stored[name]
                mine = self.solve(name, "newton")
                self.assertLessEqual(abs(mine[0] - steps), 1 if self.has_time_stepper(name) else 0)
                self.assertLess(abs(mine[2] - norm) / norm, tolerance)


class TheSystemPerStep(unittest.TestCase):
    def test_a_term_that_does_not_act_holds_zeros_in_the_pattern(self):
        """One matrix pattern for the whole run: that of all terms. A load
        with a stiffness that acts in step 2 only has its blocks in the
        pattern of step 1, as zeros."""
        _, model = load("sh_lee_sacks_pressure")
        model.steps[0].control.set("analysis", "STATIC")
        model.steps[0].control.set("time_steps", 2)
        model = split_in_two(model, first=1)
        pressure = next(r for r in model.loads if r.type == "pressure")
        model.loads.remove(pressure)
        model.steps[1].loads.append(pressure)
        system = build_system(model, device=DEVICE)
        term = next(t for t in system.all_terms if t.steps == (1,))
        self.assertGreater(term.block_count, 0)
        state = system.state()
        system.update(state)
        system.tangent(state)
        self.assertEqual(float(abs(term.vals.numpy()).max()), 0.0)
        pattern = system.constrained_matrix().nnz
        system.set_step(1)
        state.time = 0.004
        system.update(state)
        system.tangent(state)
        self.assertGreater(float(abs(term.vals.numpy()).max()), 0.0)
        self.assertEqual(system.constrained_matrix().nnz, pattern)
        # And in a run: nothing moves in step 1, the patch inflates in step 2.
        results = run(build_system(model, device=DEVICE))
        inflated = float(abs(results.states[2].displacement).max())
        self.assertGreater(inflated, 1e-3)
        # A true zero: no load acts, the residual of the zero state is
        # zero and Newton has nothing to do. Asserted to 1e-12 of step 2.
        self.assertLess(float(abs(results.states[1].displacement).max()), 1e-12 * inflated)

    def test_a_term_that_does_not_act_adds_nothing(self):
        """Residual, tangent and reaction forces in step 1 of a model whose
        pressure load is declared in step 2 are those of the same model
        without the load."""
        _, model = load("sh_lee_sacks_pressure")
        model.steps[0].control.set("analysis", "STATIC")
        model.steps[0].control.set("time_steps", 2)
        model = split_in_two(model, first=1)
        pressure = next(r for r in model.loads if r.type == "pressure")
        model.loads.remove(pressure)
        without = copy.deepcopy(model)
        model.steps[1].loads.append(pressure)
        late, none = build_system(model, device=DEVICE), build_system(without, device=DEVICE)
        self.assertEqual(len(late.all_terms), len(none.all_terms) + 1)
        self.assertEqual(len(late.terms), len(none.terms))
        rng = np.random.default_rng(0)
        u = 1e-3 * rng.standard_normal((late.n, 3)) * late.fields.free
        out = []
        for system in (late, none):
            state = system.state()
            state.u.assign(u)
            state.time = 0.0002
            system.update(state)
            residual = system.residual(state).numpy().copy()
            system.tangent(state)
            matrix = dense(system.constrained_matrix())
            out.append((residual, matrix, collect(system, state).reaction_force))
        self.assertGreater(abs(out[0][0]).max(), 0.0)
        # What the term adds is a true zero, and that is asserted exactly:
        # its blocks hold zeros, and it is not among the terms the residual
        # and the reaction forces are summed over.
        term = next(t for t in late.all_terms if t.steps == (1,))
        self.assertNotIn(term, late.terms)
        self.assertEqual(float(abs(term.vals.numpy()).max()), 0.0)
        # The two systems then agree. Residual and reaction forces are the
        # same sums in the same order: exact on CPU, where the arithmetic
        # is serial; on CUDA the sums over elements are accumulated in an
        # order that changes from run to run (observed 4e-14 relative).
        # The tangent is not a bitwise match on either device: the zero
        # blocks of the load are in the pattern, which changes the order in
        # which the blocks of the other terms are summed (observed 1e-15 of
        # the largest entry). The load itself is at 1e-4 of the residual
        # and above 1e-8 of the tangent (the last lines).
        for mine, reference in ((out[0][0], out[1][0]), (out[0][2], out[1][2])):
            if CUDA:
                np.testing.assert_allclose(mine, reference, rtol=0.0, atol=1e-12 * abs(reference).max())
            else:
                np.testing.assert_array_equal(mine, reference)
        np.testing.assert_allclose(out[0][1], out[1][1], rtol=0.0, atol=1e-12 * abs(out[1][1]).max())
        scale = abs(out[1][1]).max()
        # In its own step it does act: residual and tangent change.
        late.set_step(1)
        state = late.state()
        state.u.assign(u)
        state.time = 0.0004
        late.update(state)
        self.assertGreater(abs(late.residual(state).numpy() - out[0][0]).max(), 1e-4 * abs(out[0][0]).max())
        late.tangent(state)
        self.assertGreater(abs(dense(late.constrained_matrix()) - out[0][1]).max(), 1e-8 * scale)

    def test_each_step_runs_with_its_own_control(self):
        """Time steps, step size, time stepper and Newton settings are read
        from the Control of each step (FEBio: one FEAnalysis and one solver
        per step)."""
        model = split_in_two(patch(steps=4, dynamic=False), first=2)
        dt = float(model.steps[0].control.get("step_size"))
        tight = run(build_system(copy.deepcopy(model), device=DEVICE))
        np.testing.assert_allclose([s.time for s in tight.states], dt * np.arange(5), rtol=TIME)
        # Convergence tolerances for step 2 only: its time steps take fewer
        # iterations (3 against 6 observed; asserted with a margin of one),
        # and step 1 is the run above: the same operations, so the same
        # counts on CPU.
        same = dict(rtol=0.0, atol=SAME_ARITHMETIC * abs(tight.states[2].displacement).max())
        model.steps[1].control.child("solver").set("dtol", 1e-1)
        model.steps[1].control.child("solver").set("etol", 1.0)
        loose = run(build_system(copy.deepcopy(model), device=DEVICE))
        for a, b in zip(loose.states[:3], tight.states[:3]):
            self.assertLessEqual(abs(a.iterations - b.iterations), SHORT_RUN_COUNT)
        np.testing.assert_allclose(loose.states[2].displacement, tight.states[2].displacement, **same)
        for k in (3, 4):
            self.assertLess(loose.states[k].iterations, tight.states[k].iterations - 1)
        # A time stepper in step 2 only, which forces twice the step size:
        # step 1 keeps its two time steps and step 2 is done in one.
        stepper = Record("time_stepper", {"type": "default"})
        stepper.set("dtforce", 1)
        stepper.set("dtmax", 2 * dt)
        model.steps[1].control.children.append(stepper)
        forced = run(build_system(model, device=DEVICE))
        np.testing.assert_allclose([s.time for s in forced.states], dt * np.array([0, 1, 2, 4]), rtol=TIME)
        for a, b in zip(forced.states[:3], tight.states[:3]):
            np.testing.assert_allclose(a.displacement, b.displacement, **same)
        # Another step size and number of time steps in step 2.
        model = split_in_two(patch(steps=4, dynamic=False), first=2)
        model.steps[1].control.set("step_size", dt / 2)
        model.steps[1].control.set("time_steps", 3)
        times = [s.time for s in run(build_system(model, device=DEVICE)).states]
        np.testing.assert_allclose(times, dt * np.array([0, 1, 2, 2.5, 3, 3.5]), rtol=TIME)

    def test_the_strategy_of_the_input_is_checked_for_every_step(self):
        model = split_in_two(patch(steps=4, dynamic=False), first=2)
        method = model.steps[1].control.child("solver").child("qn_method")
        if method is None:
            method = Record("qn_method")
            model.steps[1].control.child("solver").children.append(method)
        method.attrs["type"] = "no such method"
        build_system(model, device=DEVICE)  # full Newton does not read it
        with self.assertRaises(NotImplementedError):
            build_system(model, device=DEVICE, nonlinear="input")

    def test_mass_damping_declared_in_a_step_acts_in_that_step(self):
        """Mass damping is not a term: the system applies it through the
        mass blocks, and holds one load per record with the steps it acts
        in. Declared in step 2 of two dynamic steps, it leaves step 1
        undamped and damps step 2."""
        _, model = load("bk_mass_damping")
        model.steps[0].control.set("time_steps", 20)
        model = split_in_two(model, first=10)
        damping = next(r for r in model.loads if r.type == "mass damping")
        model.loads.remove(damping)
        undamped = copy.deepcopy(model)
        model.steps[1].loads.append(damping)
        system = build_system(model, device=DEVICE)
        self.assertEqual([d.steps for d in system.all_damping_loads], [(1,)])
        self.assertEqual(system.damping_loads, [])
        system.set_step(1)
        self.assertEqual(len(system.damping_loads), 1)
        system.set_step(0)
        self.assertIn("mass damping.C", system.parameters())
        mine = run(system)
        free = run(build_system(undamped, device=DEVICE))
        top = lambda results, k: abs(results.states[k].displacement).max()
        # Step 1 is the undamped run: the same operations (SAME_ARITHMETIC).
        # The damping of step 2 changes the motion by more than 1e-3.
        scale = max(top(free, k) for k in range(11))
        for k in range(11):
            np.testing.assert_allclose(
                mine.states[k].displacement, free.states[k].displacement, rtol=0.0, atol=SAME_ARITHMETIC * scale
            )
        self.assertGreater(abs(top(mine, 20) - top(free, 20)), 1e-3)


class OneStepSplitInTwo(unittest.TestCase):
    """One step must remain the special case of several."""

    def both(self, dynamic):
        one = patch(dynamic=dynamic)
        two = split_in_two(patch(dynamic=dynamic), first=2)
        return build_system(one, device=DEVICE), build_system(two, device=DEVICE)

    def compare(self, dynamic):
        one, two = self.both(dynamic)
        _, states_one = run(one, keep_states=True)
        _, states_two = run(two, keep_states=True)
        self.assertEqual(len(states_one), len(states_two))
        self.assertEqual([s.step for s in states_two], [0, 0, 0, 1, 1, 1, 1])
        # The two runs do the same arithmetic in another grouping (the
        # time of a state is a sum of step sizes taken from two Controls),
        # and both converge to dtol 1e-11: equal to REGROUPED of the largest
        # displacement. Observed 1e-13.
        scale = abs(states_one[-1].u.numpy()).max()
        for a, b in zip(states_one, states_two):
            self.assertAlmostEqual(a.time, b.time, delta=1e-9 * states_one[-1].time)
            np.testing.assert_allclose(b.u.numpy(), a.u.numpy(), rtol=0.0, atol=REGROUPED * scale)

    def test_static_steps(self):
        self.compare(dynamic=False)

    def test_dynamic_steps(self):
        # Step 2 is dynamic and starts where a dynamic step ended, so it
        # takes that step's velocity and acceleration: the same run.
        self.compare(dynamic=True)


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
