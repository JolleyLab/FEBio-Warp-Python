# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A retried time step starts from the last converged state, whatever failed
(docs/design/restart.md, section 10; docs/design/run_path.md).

A time step attempt is made to fail on request (solvers/nonlinear/newton.py,
`Fault`), set on the system and not by editing a term, and the run then
retries it and runs to the end:

    run A   the attempt fails before it touches anything: no term has begun
            the time step or been updated in it (at its first iterate, for
            a term that counts the attempts: `COUNTS_ATTEMPTS`)
    run B   the same attempt fails after two iterations, and late (in the
            last iteration the attempt made in a run without the fault), by
            each kind of error in turn: the reformation limit (`max_refs`),
            the step limit of a contact potential (`R_out`), a residual that
            is not finite, and `max_residual`

On the CPU, A and B agree to the last bit: the same time steps, the same
iterations, the same displacements and the same history of every term at
every converged state that follows. A comparison of a term's
`restart_data()` around the failure would not do: it returns the committed
copy, whatever the working state holds.

On a GPU the runs follow the GPU rule of docs/design/restart.md, section 13:
in a process of their own (`Runs`), with Warp's and cuDSS's deterministic
modes, and each drops its cuDSS solvers where the attempt fails, so that the
retry of B does not start on an analysis its failed attempt made and A did
not. A and B then have the same time steps and iterations, and
displacements that agree to round-off.

One input per term with history, and per prestrain constraint (not a
term: System.augmentations), from references/small_problems where one has
the term, and from the generators of the term's own tests where none
does. A step without a time stepper gets one (five retries), so that a
failure is retried. The attempt that fails is the first after the first
time step that takes at least four iterations in a run without a fault (or
three, or the most there are; the first, in an input of one time step). In the quick tier each term has run A and
run B late by a non-finite residual (the four slowest terms in the
comprehensive tier); the comprehensive tier adds every kind, after two
iterations and late (the slide line's in the all tier). On a GPU the quick
tier has only `QUICK_ON_GPU` and sticky contact retried at the same time:
with the deterministic modes, and an analysis made again in every run, the
rest takes minutes there.

Where FEBio's dump, which it reads back after a failed time step, leaves a
value out, this code follows FEBio, and A and B differ (`FebioRetry`): the
points of a `linear-beam` part with beam_retry="febio" (docs/design/
deviations.md, 8l), and the penalties a rigid lock's auto_penalty raised in
the failed attempt. The cases of the rigid lock and the revolute joint
above run with auto_penalty off for that reason, and those of beams with
beam_retry="restored".

Also here: D1 and D4 of Handoff BG (`FailedRun`, `SameTimeRetry`,
`RestartBetweenActiveSteps`).
"""

import concurrent.futures
import copy
import multiprocessing
import os
import pathlib
import re
import unittest
from unittest import mock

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
from febio_warp.analysis.steps import build_system, run
from febio_warp.assembly.system import SolveError
from febio_warp.io import read_feb, read_feb_string
from febio_warp.model import Record
from febio_warp.solvers.linear.warp_linear import drop_cudss_solvers
from febio_warp.solvers.nonlinear.newton import FAULT_KINDS, Fault

wp.config.quiet = True

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems" / "inputs"
CUDA = DEVICE.startswith("cuda")
#: On a GPU, relative to the largest displacement (the GPU rule).
SAME = 1e-12


def comprehensive_on_gpu(reason):
    """`comprehensive_tier` on a GPU; the quick tier on the CPU."""
    return comprehensive_tier(reason) if CUDA else lambda test: test


def with_time_stepper(model, same_time=False):
    """A time stepper with five retries on every step that has none. With
    `same_time`, every step's stepper retries with the same step size
    (aggressiveness 1, cutback 1): the retry is at the time the failed
    attempt was at."""
    for step in model.steps:
        stepper = step.control.child("time_stepper")
        if stepper is None:
            dt = float(step.control.get("step_size", 0.1))
            stepper = Record("time_stepper", {"type": "default"})
            stepper.set("max_retries", 5)
            stepper.set("opt_iter", 10)
            stepper.set("dtmin", dt / 100)
            stepper.set("dtmax", dt)
            step.control.children.append(stepper)
        if same_time:
            stepper.set("aggressiveness", 1)
            stepper.set("cutback", 1.0)
    return model


def from_file(case, same_time=False, **choices):
    model = with_time_stepper(read_feb(CASES / f"{case}.feb"), same_time)
    return lambda: build_system(copy.deepcopy(model), device=DEVICE, **choices)


def without_auto_penalty(case, penalty=None):
    """The input with auto_penalty off (`FebioRetry` has it on). `penalty`:
    the force and moment penalties in place of the input's, where those need
    auto_penalty to converge in a few augmentations."""
    text = (
        (CASES / f"{case}.feb").read_text().replace("<auto_penalty>1</auto_penalty>", "<auto_penalty>0</auto_penalty>")
    )
    if penalty is not None:
        text = re.sub(r"<(force|moment)_penalty>[^<]*<", rf"<\1_penalty>{penalty!r}<", text)
    model = with_time_stepper(read_feb_string(text))
    return lambda: build_system(copy.deepcopy(model), device=DEVICE)


def two_joints():
    """`bk_rigid_lid_joint` (auto_penalty off, as `without_auto_penalty`)
    with a second revolute joint between the same two bodies about the same
    axis, its origin moved along the axis and its rotation free: two terms
    of one class, whose names are the same (the class's), and whose
    multipliers differ (the moment is the first joint's)."""
    text = (
        (CASES / "bk_rigid_lid_joint.feb")
        .read_text()
        .replace("<auto_penalty>1</auto_penalty>", "<auto_penalty>0</auto_penalty>")
    )
    hinge = re.search(r'\s*<rigid_connector name="hinge".*?</rigid_connector>', text, flags=re.DOTALL).group(0)
    second = (
        hinge.replace('name="hinge"', 'name="hinge 2"')
        .replace("<joint_origin>0.6,0.5,1.3</joint_origin>", "<joint_origin>0.2,0.5,1.3</joint_origin>")
        .replace("<prescribed_rotation>1</prescribed_rotation>", "<prescribed_rotation>0</prescribed_rotation>")
    )
    assert second != hinge
    model = with_time_stepper(read_feb_string(text.replace(hinge, hinge + second, 1)))
    return lambda: build_system(copy.deepcopy(model), device=DEVICE)


def from_text(text, **choices):
    model = with_time_stepper(read_feb_string(text))
    return lambda: build_system(copy.deepcopy(model), device=DEVICE, **{**FEBIO_4_13, **choices})


def truss_with_history():
    from test_truss_history import wire

    return from_text(wire())


def fiber_beam():
    from test_fiber_beam import cantilever

    return from_text(cantilever(1.6, steps=10), beam_retry="restored")


def invariant_beam_with_fibers():
    from test_invariant_beam_fibers import UP_AND_BACK, cantilever, turned

    return from_text(cantilever(turned(1.6), UP_AND_BACK, steps=10))


def rigid_cylinder():
    from test_rigid_cylinder import pressed_wire

    return from_text(pressed_wire(0.6), beam_retry="restored")


#: The term with history: what makes a fresh system that has it.
TERMS = {
    "viscoelastic solid": lambda: from_file("ve_block_creep"),
    "three-field solid, augmented": lambda: from_file("bk_hgo_three_field"),
    "truss with a law with history": truss_with_history,
    "invariant beam with fibers": invariant_beam_with_fibers,
    "fiber beam section": fiber_beam,
    "linear-beam, restored": lambda: from_file("bm_retry_one_element", beam_retry="restored"),
    "rigid system": lambda: from_file("bk_rigid_lid_released"),
    "rigid lock, augmented": lambda: without_auto_penalty("rl_lock_auglag", 1e4),
    "revolute joint": lambda: without_auto_penalty("bk_rigid_lid_joint"),
    "two revolute joints": two_joints,
    "linear constraint set, augmented": lambda: from_file("bk_linear_constraint_set"),
    "node distance, augmented": lambda: from_file("bk_node_distance"),
    "slide line, augmented": lambda: from_file("sl_al_moving_curve"),
    "sliding-elastic": lambda: from_file("se_patch_to_target"),
    "sliding-elastic, augmented": lambda: from_file("se_al_dome_gaptol"),
    "sliding pair with friction": lambda: from_file("sd_blocks_friction"),
    "sticky": lambda: from_file("st_block_on_slab"),
    "sticky, augmented": lambda: from_file("sa_block_on_slab"),
    "tied-elastic": lambda: from_file("te_blocks"),
    # Not terms: the prestrain constraints of System.augmentations.
    "prestrain constraint": lambda: from_file("ps_gpa_block"),
    "in-situ stretch constraint": lambda: from_file("ps_in_situ_constraint_block"),
    # A linear-beam wire on a plate: the beam restored, as above.
    "edge-to-surface sliding contact": lambda: from_file("es_af2_tip_off_flat_plate", beam_retry="restored"),
    "rigid cylinder": rigid_cylinder,
}


def attempts(lines):
    """The Newton iterations of every time step attempt of a run, from its
    log, in order: None for an attempt that failed."""
    out = []
    for line in lines:
        if line.startswith("converged at time"):
            out.append(int(re.search(r"in (\d+) iterations", line).group(1)))
        elif line.startswith("step to time") and "failed" in line:
            out.append(None)
    return out


def outcome(make, fault=None):
    """Run a fresh system with `fault`; (Results, kept States, log lines).
    The cuDSS solvers of its size are dropped before the run, which an
    earlier run may have left, and where an attempt fails."""
    system = make()
    system.fault = fault
    lines = []
    drop_cudss_solvers(system.device, system.n)

    def log(line):
        lines.append(line)
        # Said after the terms are rolled back and before the retry.
        if line.startswith("step to time") and "failed" in line:
            drop_cudss_solvers(system.device, system.n)

    results, states = run(system, log=log, keep_states=True)
    return results, states, lines


def differences(a, b):
    """Where runs `a` and `b` differ: a list of what differs, empty when
    they agree. On the CPU to the last bit; on a GPU the same iterations,
    and times and displacements to round-off."""
    (ra, sa, _), (rb, sb, _) = a, b
    if ra.iterations != rb.iterations:
        return [f"the iterations: {ra.iterations} and {rb.iterations}"]
    if CUDA:
        scale = max(*(float(np.abs(s.u.numpy()).max()) for s in sa), 1e-300)
        for k, (x, y) in enumerate(zip(sa, sb, strict=True)):
            if abs(x.time - y.time) > 1e-12 * max(abs(y.time), 1.0):
                return [f"state {k}: the time, {x.time:g} and {y.time:g}"]
            off = np.abs(x.u.numpy() - y.u.numpy()).max() / scale
            if not off <= SAME:
                return [f"state {k} at time {x.time:g}: u, by {off:.2g} of the largest"]
        return []
    if [s.time for s in sa] != [s.time for s in sb]:
        return ["the times of the converged states"]
    out = []
    for k, (x, y) in enumerate(zip(sa, sb, strict=True)):
        where = f"state {k} at time {x.time:g}"
        if not np.array_equal(x.u.numpy(), y.u.numpy()):
            out.append(f"{where}: u")
        if sorted(x.restart.terms) != sorted(y.restart.terms):
            out.append(f"{where}: the terms of the restart record")
            continue
        for name, data in x.restart.terms.items():
            for key, value in data.items():
                if not np.array_equal(value, y.restart.terms[name][key]):
                    out.append(f"{where}: {name} {key}")
        if x.restart.controller != y.restart.controller:
            out.append(f"{where}: the time step controller")
    return out


def faulted(make, kinds, iterations, leave_out=(), begun=False):
    """Run A and the runs B of the system made by `make`; yields (label,
    what differs between A and B, whether B is the late one) for each kind of `kinds` and each of
    `iterations` ("two", "late"), less the pairs (kind, iteration) of `leave_out`.
    With `begun`, run A fails at the first iterate instead (`COUNTS_ATTEMPTS`)."""
    clean = attempts(outcome(make)[2])
    later = [(k, n) for k, n in enumerate(clean) if k > 0 and n is not None]
    # An input of one time step: its first attempt.
    later = later or [(k, n) for k, n in enumerate(clean) if n is not None]
    k = next((k for k, n in later if n >= 4), next((k for k, n in later if n >= 3), None))
    k = max(later, key=lambda kn: kn[1])[0] if k is None else k
    attempt, last = k + 1, clean[k] - 1
    a = outcome(make, Fault(attempt, 0, "non-finite") if begun else Fault(attempt))
    assert None in attempts(a[2]), "run A: no attempt failed"
    chosen = sorted({{"two": min(2, last), "late": last}[i] for i in iterations})
    left_out = {(kind, {"two": min(2, last), "late": last}[i]) for kind, i in leave_out}
    for kind in kinds:
        for first in chosen:
            if (kind, first) in left_out:
                continue
            iteration = first
            fault = Fault(attempt, iteration, kind)
            b = outcome(make, fault)
            while not fault.fired and iteration > 0:
                # max_residual is tested at an iterate that has not
                # converged only: the one before.
                iteration -= 1
                fault = Fault(attempt, iteration, kind)
                b = outcome(make, fault)
            if not fault.fired and kind == "max_residual":
                # Every iterate of the attempt converged (the truss with a
                # law with history takes one iteration a time step): the
                # place of max_residual is not reached.
                continue
            assert fault.fired, f"{kind} at iteration {iteration} of attempt {attempt}"
            yield f"attempt {attempt}, {kind} after {iteration} iterations", differences(a, b), first == last


#: The systems of `Runs` that are not of `TERMS`, by a name.
OTHERS = {
    "sticky, retried at the same time": lambda: from_file("st_block_on_slab", same_time=True),
    "linear-beam, beam_retry febio": lambda: from_file("bm_retry_one_element"),
    "rigid lock, auto_penalty": lambda: from_file("rl_lock_auglag"),
}


#: Terms whose retry depends, by design, on how many attempts at the time step
#: they have begun: the rigid cylinder does not hold its nodes in the first
#: retry (constraints/rigid_cylinder.py, "Opening"). An attempt that fails
#: before any term has begun it, run A of the others, is not counted, so
#: their run A fails at the first iterate. What the attempt did after that
#: must leave nothing, as for every term. The count itself, and the release of
#: the held nodes, are tested in tests/test_rigid_cylinder.py, OpeningTests.
COUNTS_ATTEMPTS = ("rigid cylinder",)


def compared(name, kinds, iterations, leave_out=()):
    """`faulted` for the system `name`, as a list a process can return."""
    return list(faulted({**TERMS, **OTHERS}[name](), kinds, iterations, leave_out, name in COUNTS_ATTEMPTS))


def _deterministic():
    """The start of the process of `Runs`: Warp's mode came with
    FEBIO_WARP_TEST_DETERMINISTIC when it imported support.py; cuDSS's."""
    from febio_warp.solvers.linear import cudss

    assert wp.config.deterministic == wp.DeterministicMode.RUN_TO_RUN
    cudss.DETERMINISTIC = True
    wp.set_device(DEVICE)


class Runs(unittest.TestCase):
    """The runs of the tests below: in this process on the CPU; on a GPU in
    one process per class with both deterministic modes, because Warp takes a
    module's options when the module is first created, and this process has
    compiled the package without them."""

    @classmethod
    def setUpClass(cls):
        cls.process = None
        if CUDA:
            cls.process = concurrent.futures.ProcessPoolExecutor(
                1, mp_context=multiprocessing.get_context("spawn"), initializer=_deterministic
            )
            cls.addClassCleanup(cls.process.shutdown)

    def compared(self, *args):
        if self.process is None:
            return compared(*args)
        # The process starts at the first call, with the environment of then.
        with mock.patch.dict(os.environ, FEBIO_WARP_TEST_DETERMINISTIC="1"):
            return self.process.submit(compared, *args).result()


class RetryPath(Runs):
    """Run A and run B late by a non-finite residual, for every term."""

    kinds, iterations, leave_out = ("non-finite",), ("late",), ()

    def check(self, name):
        for label, found, late in self.compared(name, self.kinds, self.iterations, self.leave_out):
            with self.subTest(term=name, fault=label):
                if name in HELD and late:
                    # D2, held: the multipliers the failed attempt's
                    # augmentations made are kept. (After two iterations
                    # none has been made, and A and B agree.)
                    self.assertNotEqual(found, [], msg=f"{name}: {label}")
                else:
                    self.assertEqual(found, [], msg=f"{name}: {label}")


@comprehensive_tier(
    "every kind of failure, after two iterations and late: 50 s on the CPU; on a busy GPU this module took 23 minutes"
)
class RetryPathEveryKind(RetryPath):
    kinds, iterations = FAULT_KINDS, ("two", "late")
    # A non-finite residual late is RetryPath's own run B, the same fault at the
    # same place of the same input, and RetryPath runs every term in this
    # tier or a lower one whenever this class does: not made twice.
    leave_out = (("non-finite", "late"),)


#: Terms whose runs take over 5 s together in the quick tier's check: in
#: the comprehensive tier only. The slide line's run of every kind (seven
#: runs B, about 22 s on a GPU) is in the all tier.
SLOW = ("slide line, augmented", "sticky, augmented", "invariant beam with fibers", "sliding pair with friction")


#: D2 of Handoff BG, held for a decision of MJ: the rigid lock and the
#: revolute joint go on from the failed attempt's multipliers, so A and B
#: differ, and the test holds that they do (as `FebioRetry`). Returning
#: them to the last converged state, as FEBio's dump does, changes three
#: stored runs of this code on the preset (tests/test_rigid_revolute.py:
#: OnThePreset, MiniClipWithChords, ValveSizedClip).
HELD = ("rigid lock, augmented", "revolute joint", "two revolute joints")


#: What stays in the quick tier on a GPU, beside `SameTimeRetry.test_sticky`.
QUICK_ON_GPU = ("in-situ stretch constraint",)


def _add_tests():
    """One test per term, in each of the two classes."""
    for name in TERMS:
        slug = re.sub(r"\W+", "_", name).strip("_")
        quick = lambda self, name=name: self.check(name)
        every = lambda self, name=name: self.check(name)
        if name in SLOW:
            quick = comprehensive_tier("5 to 30 s: the runs of this term")(quick)
        elif name not in QUICK_ON_GPU:
            quick = comprehensive_on_gpu("the runs of this term with the deterministic modes")(quick)
        if name == "slide line, augmented":
            every = all_tier("seven runs B of the slide line; about 22 s on a GPU, the CPU not timed")(every)
        setattr(RetryPath, f"test_{slug}", quick)
        setattr(RetryPathEveryKind, f"test_{slug}", every)


_add_tests()


@comprehensive_on_gpu("six runs of the sliding pair")
class FailedRun(unittest.TestCase):
    """D1 of Handoff BG: a time step that fails for good leaves every term
    at the last converged state, whatever failed. Before, only a failure on
    max_refs rolled the terms back; after the others, the terms held what
    the failed attempt left: here the facets of the sliding pair."""

    def test_every_kind_of_failure_rolls_the_terms_back(self):
        model = read_feb(CASES / "sd_blocks_friction.feb")  # no time stepper: a failure ends the run
        for kind in FAULT_KINDS:
            with self.subTest(kind=kind):
                system = build_system(copy.deepcopy(model), device=DEVICE)
                # The fifth time step: seven iterations in a run without a fault.
                system.fault = Fault(5, 4 if kind != "max_residual" else 3, kind)
                with self.assertRaises(SolveError):
                    run(system)
                self.assertTrue(system.fault.fired)
                (pair,) = [t for t in system.terms if t.restart_data() is not None]
                for each in pair.passes:
                    np.testing.assert_array_equal(each.hit.numpy(), each.kept[0].numpy())
                    np.testing.assert_array_equal(each.where.numpy(), each.kept[1].numpy())


class SameTimeRetry(Runs):
    """A retry at the time the failed attempt was at (cutback 1). The
    sliding pair and the anchored term return to the last converged state
    at a new time on their own; at the same time they rely on the rollback
    after the failure (D1). Without it, sticky contact's run B differed for
    every kind but max_refs (D3 of Handoff BG is this case, and needs no
    change of its own)."""

    def check(self, kinds):
        for label, found, _ in self.compared("sticky, retried at the same time", kinds, ("two",)):
            with self.subTest(fault=label):
                self.assertEqual(found, [], msg=label)

    def test_sticky(self):
        self.check(("non-finite",))

    @comprehensive_tier("every kind of failure: about 5 s")
    def test_sticky_every_kind(self):
        self.check(FAULT_KINDS)


@comprehensive_on_gpu("two runs of an input")
class RestartBetweenActiveSteps(unittest.TestCase):
    """D4 of Handoff BG: a term with history that acts in steps 1 and 3, a
    run continued from a State inside step 2. The record of a State held
    only the terms acting in its step, so the continued run lost the
    history and was 2.4e-6 off in step 3. No input gives a term such steps
    (a term acts in every step or in the one that declares it): they are set
    here on the built system."""

    def test_the_history_is_kept_over_the_step_between(self):
        system = build_system(read_feb(CASES / "bk_constraints_in_step.feb"), device=DEVICE)
        moved = [t for t in system.all_terms if t.steps is not None]
        self.assertEqual(sorted(t.name for t in moved), ["drawn", "level"])
        for term in moved:
            term.steps = (0, 2)
        full, states = run(system, keep_states=True)
        k = next(i for i, s in enumerate(states) if s.step == 1 and s.restart.completed == 2)
        self.assertEqual(sorted(states[k].restart.terms), ["drawn", "level"])
        continued = run(system, start=states[k])
        expected = full.states[k + 1 :]
        self.assertEqual(len(continued.states), len(expected))
        scale = max(float(np.abs(s.displacement).max()) for s in full.states)
        for a, b in zip(continued.states, expected, strict=True):
            if CUDA:
                np.testing.assert_allclose(a.displacement, b.displacement, rtol=0, atol=SAME * scale)
            else:
                np.testing.assert_array_equal(a.displacement, b.displacement, err_msg=f"time {b.time:g}")


@comprehensive_on_gpu("the runs with the deterministic modes")
class FebioRetry(Runs):
    """Where FEBio's dump leaves a value out, a retry here starts from what
    the failed attempt left, as FEBio's does, and A and B differ."""

    def test_linear_beam_points_with_beam_retry_febio(self):
        for label, found, _ in self.compared("linear-beam, beam_retry febio", ("non-finite",), ("late",)):
            self.assertNotEqual(found, [], msg=label)

    def test_rigid_lock_penalties_raised_by_auto_penalty(self):
        for label, found, _ in self.compared("rigid lock, auto_penalty", ("non-finite",), ("late",)):
            self.assertNotEqual(found, [], msg=label)


if __name__ == "__main__":
    unittest.main()
