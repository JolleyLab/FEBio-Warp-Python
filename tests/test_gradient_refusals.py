# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Gradients that would be wrong and are refused (docs/design/sensitivity.md, section 3).

Without its refusal each case here returns numbers and no message, though a
path of the derivative is missing from them:

    solve_on_tape       after a run whose last step is dynamic: the static
                        gradient of a state in motion.
    parameter_gradient  at a State of a dynamic step: the tangent is that of
                        the time step, with the mass.
    both sweeps         with pairs in contact by the law of FEBio 4.13.0:
                        its current weights are not differentiated.
    the forward sweep   with a `relative` or a `rigid` condition a later
                        step declares (the path through the state the step
                        starts from is missing), and with a three-field
                        solid with `laugon` 1 (multipliers held).

Beside them, uses that are right and stay open: a static run, the step before
such a condition, 4.13.0's law without a pair in contact, and a `relative` condition on components that were never free.
"""

import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, run
from febio_warp.assembly.system import State
from febio_warp.io import read_feb
from febio_warp.sensitivity.adjoint import parameter_gradient, solve_on_tape
from febio_warp.sensitivity.forward import parameter_sensitivity, run_sensitivity

INPUTS = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems" / "inputs"


def system_of(case, analysis=None, steps=None, **choices):
    model = read_feb(INPUTS / f"{case}.feb")
    for step in model.steps:
        if analysis is not None:
            step.control.set("analysis", analysis)
        if steps is not None:
            step.control.set("time_steps", steps)
    return build_system(model, device=DEVICE, **choices)


def one(system, key):
    """The direction of the first scalar of one parameter."""
    direction = np.zeros_like(system.parameters()[key].numpy())
    direction.flat[0] = 1.0
    return [{key: direction}]


def at_rest(system):
    return State(0.0, wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE), step=system.step)


class SolveOnTape(unittest.TestCase):
    def test_a_dynamic_end_state_is_refused(self):
        system = system_of("sh_lee_sacks_pressure", "DYNAMIC", 2)
        with self.assertRaisesRegex(NotImplementedError, "run_gradient.*equilibrium_gradient"):
            solve_on_tape(system, wp.Tape())

    def test_damping_in_a_static_step_after_a_dynamic_one_is_refused(self):
        """The load reads the velocity the dynamic step left. Its refusal is
        the adjoint's own, which needs that velocity on the State."""
        system = system_of("bk_three_field_dynamic_then_static")
        tape = wp.Tape()
        state = solve_on_tape(system, tape)
        seed = wp.ones(system.n, dtype=wp.vec3d, device=DEVICE)
        with self.assertRaisesRegex(NotImplementedError, "static step that follows a dynamic one"):
            tape.backward(grads={state.u: seed})

    def test_a_static_one_is_not(self):
        system = system_of("sh_lee_sacks_pressure", "STATIC", 2)
        tape = wp.Tape()
        state = solve_on_tape(system, tape)
        tape.backward(grads={state.u: wp.ones(system.n, dtype=wp.vec3d, device=DEVICE)})
        self.assertGreater(abs(system.parameters()["p.pressure"].grad.numpy()[0]), 0.0)
        tape.zero()


class ParameterGradient(unittest.TestCase):
    def test_a_state_of_a_dynamic_step_is_refused(self):
        """Also with the system left in the static step that follows it."""
        system = system_of("bk_three_field_dynamic_then_static")
        _, states = run(system, keep_states=True)
        last_dynamic = [state for state in states if state.step == 0][-1]
        self.assertEqual(system.step, 1)
        with self.assertRaisesRegex(NotImplementedError, "run_gradient.*equilibrium_gradient"):
            parameter_gradient(system, last_dynamic, np.ones((system.n, 3)))

    def test_a_static_state_before_a_dynamic_step_is_not(self):
        """The run leaves the system in the dynamic step, whose tangent has
        the mass; the gradient is that of the State's own step."""
        model = read_feb(INPUTS / "sh_two_step_pressure.feb")
        for step, analysis in zip(model.steps, ("STATIC", "DYNAMIC"), strict=True):
            step.control.set("analysis", analysis)
        system = build_system(model, device=DEVICE)
        _, states = run(system, keep_states=True)
        static = [state for state in states if state.step == 0][-1]
        self.assertEqual(system.step, 1)
        seed = np.ones((system.n, 3))
        got, _ = parameter_gradient(system, static, seed)
        system.set_step(0)
        want, _ = parameter_gradient(system, static, seed)
        for key, values in want.items():
            np.testing.assert_allclose(got[key], values, rtol=1e-9, atol=1e-12, err_msg=key)

    def test_a_state_made_by_hand_in_a_dynamic_step_is_refused(self):
        """Without a velocity, but with the time step the mass goes by."""
        system = system_of("sh_lee_sacks_pressure", "DYNAMIC", 2)
        _, states = run(system, keep_states=True)
        state = State(states[-1].time, states[-1].u, dt=states[-1].dt)
        with self.assertRaisesRegex(NotImplementedError, "run_gradient"):
            parameter_gradient(system, state, np.ones((system.n, 3)))
        key = next(k for k in system.parameters() if k.endswith(".material"))
        with self.assertRaisesRegex(ValueError, "run_sensitivity"):
            parameter_sensitivity(system, state, one(system, key))


class CurrentWeights(unittest.TestCase):
    """The contact potential of FEBio 4.13.0 (contact_in_run.md, K7)."""

    def test_pairs_in_contact_are_refused_by_both_sweeps(self):
        system = system_of("sh_self_contact_fold", contact="febio-4.13")
        _, states = run(system, keep_states=True)
        key = next(k for k in system.parameters() if k.endswith(".material"))
        with self.assertRaisesRegex(NotImplementedError, "febio-dev"):
            parameter_gradient(system, states[-1], np.ones((system.n, 3)))
        with self.assertRaisesRegex(NotImplementedError, "febio-dev"):
            parameter_sensitivity(system, states[-1], one(system, key))

    def test_no_pair_in_contact_is_not_refused(self):
        system = system_of("sh_self_contact_fold", contact="febio-4.13")
        (contact,) = [term for term in system.terms if getattr(term, "tier", None) == "febio-4.13"]
        parameter_gradient(system, at_rest(system), np.ones((system.n, 3)))
        self.assertEqual(contact.pairs, 0)


class ForwardSweep(unittest.TestCase):
    def refused(self, system, step, message, key="Part1.material"):
        """Both forward functions, with the system in analysis step `step`."""
        system.set_step(step)
        with self.assertRaisesRegex(NotImplementedError, message):
            parameter_sensitivity(system, at_rest(system), one(system, key))
        # The sweep checks the step of each State, before it linearizes there.
        zero = lambda: wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE)
        first = State(0.0, zero(), v=zero(), a=zero(), step=step)
        with self.assertRaisesRegex(NotImplementedError, message):
            run_sensitivity(system, [first], one(system, key))

    def test_three_field_with_laugon(self):
        self.refused(system_of("bk_hgo_three_field"), 0, "augmented Lagrangian")

    def test_rigid_condition_of_a_later_step(self):
        self.refused(system_of("rn_grab_moved"), 1, "rigid.*later step")

    def test_relative_condition_of_a_later_step(self):
        system = system_of("sh_relative_hold_ring_static")
        key = next(k for k in system.parameters() if k.endswith(".material"))
        self.refused(system, 1, "relative = 1.*run_gradient", key)

    def test_the_step_before_such_a_condition_is_not_refused(self):
        system = system_of("rn_grab_moved")
        _, states = run(system, keep_states=True)
        last = [s for s in states if s.step == 0][-1]
        system.set_step(0)
        columns = parameter_sensitivity(system, last, one(system, "Part1.material"))
        self.assertGreater(np.abs(columns).max(), 0.0)

    def test_a_relative_condition_on_components_never_free_is_not_refused(self):
        """The outer surface of the tube is prescribed in both steps, so the
        offset of the second is the input's: the column is right. Against
        central differences of the run in the second material parameter (the
        first scales the stress alone and moves nothing)."""
        model = read_feb(INPUTS / "bk_normal_displacement_tube.feb")
        for step in model.steps:
            step.control.child("solver").set("dtol", 1e-10)
        system = build_system(model, device=DEVICE)
        _, states = run(system, keep_states=True)
        key = next(k for k in system.parameters() if k.endswith(".material"))
        array = system.parameters()[key]
        base = array.numpy().copy()
        direction = np.zeros_like(base)
        direction.flat[1] = 1.0
        column = parameter_sensitivity(system, states[-1], [{key: direction}])[0]
        h = 1e-4 * abs(base.flat[1])
        ends = []
        for sign in (1.0, -1.0):
            array.assign(base + sign * h * direction)
            ends.append(run(system, keep_states=True)[1][-1].u.numpy())
        array.assign(base)
        difference = (ends[0] - ends[1]) / (2.0 * h)
        scale = np.abs(difference).max()
        self.assertGreater(scale, 0.0)
        np.testing.assert_allclose(column, difference, rtol=0, atol=1e-6 * scale)


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
