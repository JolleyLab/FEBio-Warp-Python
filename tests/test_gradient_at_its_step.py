# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The derivatives at one State, for a State of an earlier analysis step
(docs/design/sensitivity.md, section 2).

A run leaves the system at its last analysis step. The entries that
differentiate at one State must use the mask, the terms and the loads of the
step the State was solved in (`State.step`), whatever step the system is
set to, and leave the system as the caller had it.

Reference: central differences of whole runs, read at the same State. dtol
1e-12, relative step 1e-4; 1e-3 agrees with it to 2e-6. Observed with the
system set to the step of the State: 3e-8 at most.

    constraints    rn_release_moved: a face tied to a moved body in step 0
                   and free in step 1; du/dv of its material
    loads          two_material_pressure with its pressure declared in the
                   first of two steps; du/dp of the pressure
"""

import copy
import pathlib
import unittest

import numpy as np
import support
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, run
from febio_warp.io import read_feb
from febio_warp.sensitivity.adjoint import (
    accumulate_parameter_gradients,
    adjoint_solve,
    equilibrium_gradient,
    parameter_gradient,
    solve_on_tape,
)
from febio_warp.sensitivity.forward import displacement_jacobian, output_jacobian, parameter_sensitivity

REFERENCES = pathlib.Path(support.__file__).resolve().parents[1] / "references"
GRADIENT = 1e-6


def constraints():
    return read_feb(REFERENCES / "small_problems" / "inputs" / "rn_release_moved.feb"), "Part1.material", 1


def loads():
    model = read_feb(REFERENCES / "small_meshes" / "two_material_pressure.feb")
    model.steps[0].loads, model.loads = model.loads, []
    second = copy.deepcopy(model.steps[0])
    second.id, second.loads = model.steps[0].id + 1, []
    model.steps.append(second)
    return model, "TopPressure.pressure", 0


class AtAStateOfAnEarlierStep(unittest.TestCase):
    def solve(self, case):
        model, self.key, self.index = case()
        for step in model.steps:
            step.control.child("solver").set("dtol", 1e-12)
        self.system = build_system(model, device=DEVICE)
        self.states = run(self.system, keep_states=True)[1]
        self.last = self.system.step
        self.at = max(k for k, s in enumerate(self.states) if s.step == 0)
        self.weights = np.sin(1.0 + np.arange(3 * self.system.n)).reshape(-1, 3)
        direction = np.zeros_like(self.system.parameters()[self.key].numpy())
        direction.flat[self.index] = 1.0
        self.directions = [{self.key: direction}]

    def difference(self, output=lambda state: state.u.numpy().copy()):
        """d output/dp at the State, by whole runs; the output is read with
        the system in the step of the State."""
        array = self.system.parameters()[self.key]
        base = array.numpy().copy()
        h = 1e-4 * abs(base.flat[self.index])
        ends = []
        for sign in (1.0, -1.0):
            moved = base.copy()
            moved.flat[self.index] += sign * h
            array.assign(moved)
            state = run(self.system, keep_states=True)[1][self.at]
            self.system.set_step(state.step)
            ends.append(output(state))
        array.assign(base)
        self.system.set_step(self.last)
        return (ends[0] - ends[1]) / (2 * h)

    def close(self, got, want):
        self.assertLess(np.abs(got - want).max(), GRADIENT * np.abs(want).max())

    def forward(self, case):
        self.solve(case)
        want = self.difference()
        system, states, at = self.system, self.states, self.at
        calls = {
            "displacement_jacobian": lambda: displacement_jacobian(system, states, self.directions, at=at),
            "output_jacobian": lambda: output_jacobian(system, states, self.directions, lambda s: s.u, at=at),
            "parameter_sensitivity": lambda: parameter_sensitivity(system, states[at], self.directions),
        }
        for name, call in calls.items():
            self.close(call().reshape(-1, 3), want)
            self.assertEqual(system.step, self.last, name)

    def reverse(self, case):
        self.solve(case)
        want = np.array([(self.weights * self.difference()).sum()])
        for entry in (parameter_gradient, equilibrium_gradient):
            gradients, _ = entry(self.system, self.states[self.at], self.weights)
            self.close(gradients[self.key].flat[self.index], want)
            self.assertEqual(self.system.step, self.last, entry.__name__)

    def test_forward_where_the_constraints_differ(self):
        self.forward(constraints)

    def test_forward_where_the_loads_differ(self):
        self.forward(loads)

    def test_reverse_where_the_constraints_differ(self):
        self.reverse(constraints)

    def test_reverse_where_the_loads_differ(self):
        self.reverse(loads)

    def test_a_system_the_caller_set_to_another_step(self):
        """The last State, with the system set to step 0 by the caller: the
        gradient is that of the last step, and the system stays at step 0."""
        self.solve(constraints)
        last = self.states[-1]
        self.system.set_step(self.last)
        want, _ = parameter_gradient(self.system, last, self.weights)
        self.system.set_step(0)
        got, _ = parameter_gradient(self.system, last, self.weights)
        self.assertEqual(self.system.step, 0)
        self.close(got[self.key], want[self.key])

    def test_the_two_halves_of_the_adjoint(self):
        """`adjoint_solve` and `accumulate_parameter_gradients` called by
        themselves, as a caller with a tape of its own does."""
        self.solve(constraints)
        want = np.array([(self.weights * self.difference()).sum()])
        array = self.system.parameters()[self.key]
        array.grad.zero_()
        lam = adjoint_solve(self.system, self.states[self.at], self.weights)
        accumulate_parameter_gradients(self.system, self.states[self.at], lam, self.weights)
        self.close(array.grad.numpy().flat[self.index], want)
        self.assertEqual(self.system.step, self.last)

    def test_the_state_of_solve_on_tape(self):
        """It carries its step, so the reverse pass is right with the system
        moved to another step in between."""
        self.solve(constraints)
        want, _ = parameter_gradient(self.system, self.states[-1], self.weights)
        tape = wp.Tape()
        state = solve_on_tape(self.system, tape)
        self.assertEqual(state.step, self.last)
        array = self.system.parameters()[self.key]
        array.grad.zero_()
        self.system.set_step(0)
        tape.backward(grads={state.u: wp.array(self.weights, dtype=wp.vec3d, device=DEVICE)})
        self.close(array.grad.numpy(), want[self.key])

    def test_an_output_that_reads_the_system(self):
        """`output_jacobian` evaluates the output in the step of the State:
        here the residual, which holds the load of step 0 and, on the held
        components, the reactions."""
        self.solve(loads)
        system = self.system

        def residual(state):
            system.update(state)
            return system.residual(state).numpy()

        want = self.difference(residual)
        got = output_jacobian(system, self.states, self.directions, residual, at=self.at)
        self.close(got.reshape(-1, 3), want)

    def test_with_the_step_set_by_the_caller(self):
        """The control: with the step of the State set by hand all is right."""
        self.solve(constraints)
        want = self.difference()
        self.system.set_step(0)
        got = displacement_jacobian(self.system, self.states, self.directions, at=self.at)
        self.close(got.reshape(-1, 3), want)


if __name__ == "__main__":
    unittest.main()
