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
        tolerance; with full Newton (nonlinear="newton") the time steps are FEBio's
        and the norm agrees to that tolerance (dtol 1e-3, over a free
        vibration that keeps what each time step leaves).
    Three generated inputs, against FEBio 4.13.0 (commit e4df3f8, built on
    WS02 without MKL; references/small_problems, with the hash of each input)
        sh_two_step_pressure  a Lee-Sacks shell patch: an edge released and a
                              nodal force declared in step 2
        bk_two_step_fix       one hex8: conditions that overlap, and a fixed
                              condition that starts in step 2 and returns
                              its face to zero
        bk_two_step_contact   a contact potential declared in step 2
        FEBio writes its log with 12 digits; where a comparison is to FEBio's
        convergence tolerance and not to round-off, the test says so.
    One step split into two
        No FEBio reference is needed: the result must equal the one-step
        run, and the gradient the one-step gradient.
    Gradients across a step boundary, against central differences.
"""

import copy
import hashlib
import json
import os
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, collect, enter_step, inspect_model, run
from febio_warp.contact.objectives import coaptation_measures
from febio_warp.coverage import NO_EFFECT
from febio_warp.discretization.fields import FIXED, FREE
from febio_warp.io import read_feb
from febio_warp.model import Record
from febio_warp.sensitivity.check import check_parameter_gradients
from febio_warp.solvers.linear.warp_linear import dense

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
        system = build_system(model, device=DEVICE, contact="febio-4.13", nonlinear=nonlinear)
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

    @comprehensive_tier("the other three two-step suite problems with FEBio's strategy; about 10 s on CPU")
    def test_febio_steps_iterations_and_norm_on_every_problem(self):
        """ms02 (as ms03, 40 hex8), ms05 (a fixed set of step 1 released,
        time steppers in both steps), ms01 (a nodal force that ends with
        step 1): FEBio's time steps and its 244, 214 and 243 iterations."""
        self.febio_path(["ms02", "ms05", "ms01"])

    @comprehensive_tier("the four two-step suite problems with full Newton; about 10 s on CPU")
    def test_steps_and_norm_with_full_newton(self):
        stored = stored_values()
        for name, tolerance in TWO_STEP.items():
            with self.subTest(problem=name):
                steps, _, norm = stored[name]
                mine = self.solve(name, "newton")
                self.assertLessEqual(abs(mine[0] - steps), 1 if self.has_time_stepper(name) else 0)
                self.assertLess(abs(mine[2] - norm) / norm, tolerance)


class AgainstFebio(unittest.TestCase):
    """The generated two-step inputs against their FEBio references."""

    def test_overlapping_conditions_and_a_fixed_condition_from_step_2(self):
        """bk_two_step_fix. Three of FEBio's rules in one input, each seen
        in the reference: the prescribed condition of step 1 overrides the
        top-level fixed one and leaves the top face open when it ends; the
        dynamic step starts from rest; the face a fixed condition of step 2
        takes returns to zero in the first time step, and its velocity,
        which FEBio goes on updating at a fixed component, alternates."""
        ref, model = load("bk_two_step_fix")
        system = build_system(model, device=DEVICE)
        results = run(system)
        items, logged, names = record(ref, "ux")
        node = model.mesh.node_index(items)[0]
        self.assertEqual(len(results.states), len(logged))
        zero = np.zeros(3)
        mine = np.array(
            [
                [
                    s.displacement[node, 0],
                    s.displacement[node, 2],
                    (zero if s.velocity is None else s.velocity[node])[0],
                    (zero if s.velocity is None else s.velocity[node])[2],
                ]
                for s in results.states
            ]
        )
        logged = logged[:, 0, :]
        self.assertEqual(names, ["ux", "uz", "vx", "vz"])
        # What the stored reference shows (times 0, 0.2 ... 1, then 1.1 ...
        # 3). These read numbers stored in the repository (FEBio's log: a
        # prescribed value, a value FEBio sets, a velocity); nothing here is
        # computed, so they are sharp.
        self.assertAlmostEqual(logged[5, 1], 0.2, places=12)  # pulled, though also fixed at the top level
        self.assertLess(logged[5, 0], -0.05)  # the side face has drawn in
        self.assertEqual(logged[6, 0], 0.0)  # and is at zero one time step into step 2
        self.assertLess(logged[6, 1], 0.2)  # the top face is free and moves
        self.assertAlmostEqual(logged[6, 2], -logged[7, 2], places=10)  # vx alternates
        # The primary check: displacement, velocity and stress against
        # FEBio, each relative to its largest logged value.
        scale = abs(logged).max(axis=0)
        np.testing.assert_allclose(mine / scale, logged / scale, rtol=0.0, atol=AGAINST_FEBIO)
        _, logged, _ = record(ref, "sx")
        stress = np.stack([s.stress["Part1"] for s in results.states])
        # (Stress on CUDA: observed up to 1e-9, so one decade more there.)
        self.assertLess(abs(stress - logged).max() / abs(logged).max(), 10 * AGAINST_FEBIO if CUDA else AGAINST_FEBIO)
        # FEBio takes 15 + 41 iterations, and this run the same in every
        # time step but one: the first of step 2, which returns the face to
        # zero, takes 2 where FEBio takes 3. FEBio sets the value when the
        # step is activated and the nodes move at the first update, so its
        # first iteration is solved before the move and without it; here
        # the move is a prescribed increment of the first iteration, with
        # its part of the tangent on the right-hand side. Not round-off: the
        # same on CPU and on CUDA. The converged state is FEBio's (above).
        # A short run, about 3 iterations per time step: exact on CPU
        # (SHORT_RUN_COUNT).
        iterations = [s.iterations for s in results.states[1:]]
        self.assertLessEqual(abs(sum(iterations[:5]) - 15), SHORT_RUN_COUNT)
        self.assertLessEqual(abs(iterations[5] - 2), SHORT_RUN_COUNT)
        self.assertLessEqual(abs(sum(iterations[6:]) - (41 - 3)), SHORT_RUN_COUNT)

    def test_shell_patch_with_release_and_a_load_from_step_2(self):
        """sh_two_step_pressure, with FEBio's damping stiffness. FEBio's
        iterations in every time step, 48 in the static step and 318 in the
        dynamic one, so the path is FEBio's and the agreement is far inside
        the convergence tolerance of the input (dtol 1e-7).

        The static step is where the count is sensitive: FEBio adds the
        stiffness of the mass damping load to its tangent in a static step
        too, where the damping force is zero (System.tangent). Without that
        the static step takes 33 iterations, here and in FEBio 4.13.0 when
        the damping is declared in step 2 only (checked once; not a stored
        reference)."""
        ref, model = load("sh_two_step_pressure")
        system = build_system(model, device=DEVICE, damping_tangent="febio-4.13")
        results, states = run(system, keep_states=True)
        self.assertEqual([s.step for s in states], [0] * 6 + [1] * 20)
        self.assertIsNone(states[5].v)  # the static step has no velocity
        self.assertIsNotNone(states[6].v)
        items, logged, _ = record(ref, "uz")
        nodes = model.mesh.node_index(items)
        u = np.stack([s.displacement[nodes] for s in results.states])
        self.assertEqual(len(u), len(logged))
        # The second logged node is on the edge held in step 1 only.
        self.assertEqual(float(abs(logged[:6, 1]).max()), 0.0)  # a stored number: a fixed component in FEBio's log
        self.assertGreater(float(abs(logged[-1, 1]).max()), 0.1)
        self.assertLess(abs(u - logged).max() / abs(logged).max(), SHELL_AGAINST_FEBIO)
        _, logged, _ = record(ref, "sx")
        stress = np.stack([s.stress["Part1"] for s in results.states])
        self.assertLess(abs(stress - logged).max() / abs(logged).max(), SHELL_AGAINST_FEBIO)
        # The static step, 5 time steps: exact on CPU, and this count is
        # what shows the damping stiffness (48 with it, 33 without). The
        # dynamic step, 318 iterations over 20 time steps: a long run.
        iterations = [s.iterations for s in results.states[1:]]
        self.assertLessEqual(abs(sum(iterations[:5]) - 48), 2 * SHORT_RUN_COUNT)
        self.assertLessEqual(abs(sum(iterations[5:]) - 318), LONG_RUN_COUNT)
        # The default, FEBio develop's stiffness ("febio"), adds
        # C gamma / (beta dt) in the static step: FEBio at a2a2bda takes
        # 17, 12, 9, 8, 8 there and 157 in the dynamic step (run once; not a
        # stored reference), and so does this code.
        febio = run(build_system(model, device=DEVICE))
        counts = [s.iterations for s in febio.states[1:]]
        self.assertLessEqual(abs(sum(counts[:5]) - 54), 2 * SHORT_RUN_COUNT)
        self.assertLessEqual(abs(sum(counts[5:]) - 157), LONG_RUN_COUNT)
        # The derivative ("exact") has none of it in the static step, and
        # takes fewer iterations to the same state.
        default = run(build_system(model, device=DEVICE, damping_tangent="exact"))
        # (33 against 48 observed: far outside the allowance on a count.)
        self.assertLess(sum(s.iterations for s in default.states[1:6]), 48 - 10)
        # Two iteration paths to the same state: within the convergence
        # tolerance, dtol 1e-7, of the largest displacement.
        scale = abs(results.states[5].displacement).max()
        np.testing.assert_allclose(
            default.states[5].displacement, results.states[5].displacement, rtol=0.0, atol=OTHER_PATH * scale
        )

    def test_contact_potential_declared_in_step_2(self):
        """bk_two_step_contact: no force between the blocks through step 1,
        though they come within R_out; the interface acts from the first
        time step of step 2. FEBio's 80 iterations."""
        ref, model = load("bk_two_step_contact")
        system = build_system(model, device=DEVICE, contact="febio-4.13")
        self.assertEqual([t.steps for t in system.all_terms if t.steps is not None], [(1,)])
        results = run(system)
        items, logged, names = record(ref, "Rz")
        nodes = model.mesh.node_index(items)
        rz = np.stack([s.reaction_force[nodes, 2] for s in results.states])
        logged = logged[:, :, names.index("Rz")]
        self.assertEqual(len(rz), len(logged))
        # No force through step 1. In FEBio's log, a stored number, sharp.
        # Here the reaction is a sum of internal forces of a block that
        # moves rigidly, zero to round-off (observed below 1e-13 of the
        # force once the interface acts).
        force = abs(logged).max()
        self.assertGreater(abs(logged[9]).max(), 1e-3)
        self.assertLess(abs(logged[:9]).max(), 1e-15)
        self.assertLess(abs(rz[:9]).max(), 1e-10 * force)
        self.assertLess(abs(rz - logged).max() / force, AGAINST_FEBIO)
        _, logged, _ = record(ref, "sx")
        stress = np.stack([s.stress["PartUpper"] for s in results.states])
        self.assertLess(abs(stress - logged).max() / abs(logged).max(), AGAINST_FEBIO)
        # 80 iterations over 20 time steps: a short run.
        self.assertLessEqual(abs(sum(s.iterations for s in results.states[1:]) - 80), SHORT_RUN_COUNT)
        # In step 1 the results carry no entry for the interface.
        self.assertEqual(results.states[8].contact, {})
        self.assertEqual(len(results.states[9].contact), 1)

    def test_measures_of_an_interface_declared_in_step_2(self):
        """The contact measures find an interface whatever step the system
        is at: it is a term of the system from the start, though it acts in
        step 2 only (contact/objectives.py, coaptation_measures)."""
        _, model = load("bk_two_step_contact")
        system = build_system(model, device=DEVICE)
        self.assertEqual(system.step, 0)
        self.assertFalse(any(getattr(t, "element_type", "") == "contact" for t in system.terms))
        measures = coaptation_measures(system, traction_scale=1.0)
        self.assertEqual(measures.term.steps, (1,))
        system.set_step(1)
        self.assertIs(coaptation_measures(system, traction_scale=1.0).term, measures.term)


class TheSystemPerStep(unittest.TestCase):
    def test_set_step_switches_mask_terms_and_time_integration(self):
        _, model = load("sh_two_step_pressure")
        system = build_system(model, device=DEVICE)
        self.assertEqual(system.step, 0)
        names = lambda: [t.name for t in system.terms]
        every = [t.name for t in system.all_terms]
        self.assertEqual(len(every), len(names()) + 1)  # the nodal force of step 2
        self.assertIsNone(system.time_integration)  # step 1 is static
        self.assertEqual(system.damping_loads, system.all_damping_loads)
        free_first = system.free.numpy().copy()
        np.testing.assert_array_equal(free_first, system.fields.steps[0].bc == FREE)
        system.set_step(1)
        self.assertEqual(names(), every)
        self.assertIsNotNone(system.time_integration)
        free_second = system.free.numpy()
        np.testing.assert_array_equal(free_second, system.fields.steps[1].bc == FREE)
        # The fourth edge: the displacement of its 5 inner nodes.
        self.assertEqual(int(free_second.sum() - free_first.sum()), 5 * 3)
        # The parameters are those of every term, whatever the step.
        self.assertEqual(sum(key.startswith("poke.") for key in system.parameters()), 1)
        system.set_step(0)
        self.assertEqual(sum(key.startswith("poke.") for key in system.parameters()), 1)
        np.testing.assert_array_equal(system.free.numpy(), free_first)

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

    def test_a_fixed_condition_from_step_2_is_prescribed_to_zero_for_one_time_step(self):
        _, model = load("bk_two_step_fix")
        system = build_system(model, device=DEVICE)
        fields = system.fields
        taken = fields.steps[1].zeroed
        self.assertEqual(int(taken.sum()), 4)
        self.assertTrue((fields.steps[1].bc[taken] == FIXED).all())
        self.assertIsNotNone(fields.steps[1].first)
        system.set_step(1, first_time_step=True)
        self.assertFalse((fields.bc[taken] == FIXED).any())
        self.assertFalse(fields.prescribed_values(model, 1.1)[taken].any())
        free = system.free.numpy().copy()
        system.set_step(1)
        np.testing.assert_array_equal(system.free.numpy(), free)  # the same unknowns either way
        self.assertTrue((fields.bc[taken] == FIXED).all())
        # The report says which components move.
        row = next(e for e in system.report.entries if e.febio_name == "fixed from a later step")
        self.assertIn("4 components of clamp", row.note)
        overlap = next(e for e in system.report.entries if e.febio_name == "overlapping conditions")
        self.assertEqual(overlap.where, "step 2")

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
        build_system(model, device=DEVICE, nonlinear="newton")  # full Newton does not read it
        for asked in ({}, {"nonlinear": "input"}):
            with self.assertRaises(NotImplementedError):
                build_system(model, device=DEVICE, **asked)

    def test_the_state_handed_to_a_step(self):
        """enter_step: a dynamic step after a static one starts from rest
        (decision ST4), on the displacement the static step ended with; a
        State that has a velocity is handed on as it is."""
        _, model = load("sh_two_step_pressure")
        system = build_system(model, device=DEVICE)
        static = system.state()
        static.time, static.step = 0.005, 0
        static.u.assign(1e-3 * np.ones((system.n, 3)))
        self.assertIsNone(static.v)
        self.assertIs(enter_step(system, static), static)  # still in the static step
        system.set_step(1)
        entered = enter_step(system, static)
        self.assertIsNone(static.v)  # the last State of step 1 is not changed
        self.assertIs(entered.u, static.u)
        self.assertEqual(entered.time, static.time)
        for array in (entered.v, entered.a, entered.a_mass):
            self.assertEqual(float(abs(array.numpy()).max()), 0.0)
        self.assertIs(enter_step(system, entered), entered)

    def test_damping_stiffness_without_a_dynamic_step_is_said_in_the_report(self):
        """A model whose steps are all static has no mass here, so FEBio's
        mass damping stiffness of a static step is not in its tangent. The
        report says so when FEBio's damping tangent is asked for."""
        _, model = load("bk_mass_damping")
        model.steps[0].control.set("analysis", "STATIC")
        model.steps[0].control.set("time_steps", 2)
        row = lambda system: [
            e for e in system.report.entries if e.where == "Newton tangent" and "without a dynamic step" in e.note
        ]
        system = build_system(model, device=DEVICE, damping_tangent="febio-4.13")
        self.assertEqual([e.status for e in row(system)], [NO_EFFECT])
        self.assertIsNone(system.mass)
        self.assertEqual(row(build_system(model, device=DEVICE)), [])
        # With a dynamic step the system has the mass, and no such row.
        _, model = load("sh_two_step_pressure")
        self.assertEqual(row(build_system(model, device=DEVICE, damping_tangent="febio-4.13")), [])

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

    def test_gradient_across_the_step_boundary(self):
        one, two = self.both(dynamic=True)
        _, states = run(two, keep_states=True)
        u = states[-1].u.numpy()
        k = np.unravel_index(np.argmax(abs(u) * two.fields.free), u.shape)

        def output(u, k=k):
            dJ = np.zeros_like(u)
            dJ[k] = 1.0
            return float(u[k]), dJ

        rows_two = check_parameter_gradients(two, output, rel_step=1e-4)
        rows_one = check_parameter_gradients(one, output, rel_step=1e-4)
        self.assertEqual(len(rows_one), len(rows_two))
        for a, b in zip(rows_one, rows_two):
            # Against central differences of the two-step run, and equal to
            # the gradient of the one-step run.
            self.assertLess(b.relative_error, 1e-6, msg=f"{b.parameter} {b.index}")
            # The same sweep in another grouping, on runs converged to dtol
            # 1e-11, through linear solves: observed 1e-10 or better.
            np.testing.assert_allclose(b.adjoint, a.adjoint, rtol=1e-8)


class GradientsAcrossAStepBoundary(unittest.TestCase):
    """The reverse sweep with the mask, the terms and the time integration
    of the step each state belongs to (sensitivity/over_steps.py), against
    central differences of the whole run."""

    def check(self, system, tolerance=1e-6):
        _, states = run(system, keep_states=True)
        u = states[-1].u.numpy()
        k = np.unravel_index(np.argmax(abs(u) * system.fields.free), u.shape)

        def output(u, k=k):
            dJ = np.zeros_like(u)
            dJ[k] = 1.0
            return float(u[k]), dJ

        rows = check_parameter_gradients(system, output, rel_step=1e-4)
        self.assertGreater(max(abs(r.finite_difference) for r in rows), 0.0)
        for r in rows:
            scale = max(abs(x.finite_difference) for x in rows if x.parameter == r.parameter)
            self.assertLess(abs(r.adjoint - r.finite_difference), tolerance * scale, msg=f"{r.parameter} {r.index}")
        return rows

    def test_static_then_dynamic_with_overlap_and_a_late_fixed_condition(self):
        """bk_two_step_fix: the output is a displacement at the end of the
        dynamic step, and the material acts through the static step, the
        release, the face returned to zero and every time step after."""
        _, model = load("bk_two_step_fix")
        for step in model.steps:
            step.control.child("solver").set("dtol", 1e-11)
        model.steps[1].control.set("time_steps", 6)
        rows = self.check(build_system(model, device=DEVICE))
        self.assertEqual({r.parameter for r in rows}, {"Part1.material"})

    def test_static_then_static_with_contact_from_step_2(self):
        """bk_two_step_contact with the smooth contact law: both steps are
        static, and the interface, which acts in step 2 only, has parameters
        that are differentiated through that step."""
        _, model = load("bk_two_step_contact")
        for step in model.steps:
            step.control.child("solver").set("dtol", 1e-11)
        system = build_system(model, device=DEVICE, contact="smooth")
        self.assertEqual({step.control.get("analysis") for step in model.steps}, {"STATIC"})
        rows = self.check(system)
        contact = [r for r in rows if r.parameter.startswith("potential.")]
        self.assertGreater(max(abs(r.finite_difference) for r in contact), 0.0)

    @comprehensive_tier("a shell patch, static then dynamic, twice per parameter; about 10 s on CPU")
    def test_shell_patch_static_then_dynamic(self):
        """sh_two_step_pressure, shortened: an edge released and a load that
        acts in step 2 only. The parameters of that load are differentiated
        through the steps it acts in."""
        _, model = load("sh_two_step_pressure")
        for step in model.steps:
            step.control.child("solver").set("dtol", 1e-11)
        model.steps[0].control.set("time_steps", 3)
        model.steps[0].control.set("step_size", 0.005 / 3)
        model.steps[1].control.set("time_steps", 6)
        rows = self.check(build_system(model, device=DEVICE))
        self.assertTrue({"Part1.material", "p.pressure"} <= {r.parameter for r in rows})


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
