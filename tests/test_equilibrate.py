# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Solving again from a converged state after a parameter change
(`equilibrate`; docs/design/restart.md, sections 4 to 6).

DRAFT (restart, November 2026).

Not a FEBio feature (row A15 of docs/design/beyond_febio.md), so there is no
FEBio reference. The reference is this code's own run from the start with
the changed parameter, whose agreement with FEBio the tests of each case
hold. Generated inputs of references/small_problems:

    ch_truss_rest_length   a network of three trusses under a nodal load
    vo_fold_with_chords    a folded shell with spring chords and self-contact
    bk_mass_damping        one hex8 in a dynamic step that comes to rest
    st_block_released      sticky contact with release: the case in which
                           the two ways differ, kept so the caveat stays true

Where the changed model has one equilibrium the two agree to the
convergence of Newton, far inside the convergence tolerances of the inputs.
"""

import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.restart import equilibrate, rest_measures
from febio_warp.analysis.steps import build_system, run
from febio_warp.io import read_feb
from febio_warp.sensitivity.adjoint import (
    accumulate_parameter_gradients,
    adjoint_solve,
    equilibrium_gradient,
    parameter_gradient,
)
from febio_warp.sensitivity.check import check_equilibrium_gradients
from febio_warp.sensitivity.over_steps import run_gradient
from febio_warp.solvers.nonlinear.newton import STATS, reset_stats

wp.config.quiet = True

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems" / "inputs"

# `equilibrate` against a run from the start with the changed parameter,
# relative to the largest displacement. Both are converged by Newton to
# round-off on these cases (measured November 30, 2026, CPU: 3e-15 to
# 3e-14 on the truss network, 5e-15 to 3e-14 on the fold); the tolerance
# leaves room for a device.
UNIQUE = 1e-9


def system_of(case, tight=True):
    model = read_feb(CASES / f"{case}.feb")
    if tight:
        for step in model.steps:
            step.control.child("solver").set("dtol", 1e-11)
    return build_system(model, device=DEVICE)


def changed(system, key, factor):
    """Scale one parameter array; returns a function that puts it back."""
    array = system.parameters()[key]
    base = array.numpy().copy()
    array.assign(base * factor)
    return lambda: array.assign(base)


def iterations(results):
    return sum(s.iterations for s in results.states)


class OneEquilibrium(unittest.TestCase):
    def compare(self, case, changes, fewer):
        """After each change: `equilibrate` from the end state of the first
        run, against a run from the start."""
        system = system_of(case)
        first, states = run(system, keep_states=True)
        for key, factor in changes:
            with self.subTest(parameter=key):
                restore = changed(system, key, factor)
                state, info = equilibrate(system, states[-1])
                full = run(system)
                restore()
                expected = full.states[-1].displacement
                moved = np.abs(expected - first.states[-1].displacement).max()
                scale = np.abs(expected).max()
                # The change is not small: the comparison means something.
                self.assertGreater(moved, 1e-6 * scale)
                self.assertEqual(info["method"], "static")
                self.assertGreater(info["before"]["imbalance"], 1e-6)
                self.assertLess(info["after"]["imbalance"], 1e-8)
                mine = state.u.numpy()[system.fields.entries_of("displacement")]
                np.testing.assert_allclose(mine, expected, atol=UNIQUE * scale, rtol=0.0)
                # Not a timing: Newton iterations, against those of the run
                # from the start.
                self.assertLess(info["iterations"] * fewer, iterations(full))
                self.assertEqual((state.time, state.step), (states[-1].time, states[-1].step))
        return system, states

    def test_a_truss_network(self):
        system, states = self.compare(
            "ch_truss_rest_length",
            [("Chords.rest_length", 1.03), ("Chords.area", 1.2), ("pull_z.scale", 1.1)],
            fewer=5,
        )
        # Nothing changed: the state is returned as it is, with no iteration.
        state, info = equilibrate(system, states[-1])
        self.assertEqual(info["iterations"], 0)
        np.testing.assert_array_equal(state.u.numpy(), states[-1].u.numpy())
        self.assertIsNot(state.u, states[-1].u)

    def test_a_shell_with_chords_and_contact(self):
        self.compare("vo_fold_with_chords", [("chord_b.rest_length", 1.02), ("self.kc", 1.2)], fewer=10)

    def test_a_run_continues_from_the_new_state(self):
        # A rest length changed half way: the equilibrium of the changed
        # network at that time, then the rest of the run. With one
        # equilibrium the end is that of a run from the start.
        system = system_of("ch_truss_rest_length")
        _, states = run(system, keep_states=True)
        restore = changed(system, "Chords.rest_length", 1.03)
        state, _ = equilibrate(system, states[5])
        self.assertEqual(state.restart.completed, 5)
        continued = run(system, start=state)
        full = run(system)
        restore()
        self.assertEqual(len(continued.states), 5)
        for a, b in zip(continued.states, full.states[6:]):
            np.testing.assert_allclose(
                a.displacement, b.displacement, atol=UNIQUE * np.abs(b.displacement).max(), rtol=0.0
            )


class DynamicStep(unittest.TestCase):
    def test_at_rest_static_and_dynamic(self):
        system = system_of("bk_mass_damping", tight=False)
        first, states = run(system, keep_states=True)
        end = states[-1]
        # The run comes to rest under its mass damping; early on it moves.
        self.assertLess(rest_measures(system, end)["motion"], 1e-6)
        self.assertGreater(rest_measures(system, states[5])["motion"], 1e-2)
        restore = changed(system, "pull.pressure", 1.05)
        at_rest, info = equilibrate(system, end)
        self.assertEqual(info["method"], "static")
        self.assertLess(info["before"]["motion"], 1e-6)  # the motion, not the change
        self.assertGreater(info["before"]["imbalance"], 1e-2)  # the change
        self.assertEqual(float(np.abs(at_rest.v.numpy()).max()), 0.0)
        moving, moving_info = equilibrate(system, end, method="dynamic", rest_tol=1e-3)
        self.assertGreater(moving_info["time_steps"], 1)
        self.assertGreater(moving.time, end.time)
        _, early = equilibrate(system, states[5], max_time_steps=600)
        self.assertEqual(early["method"], "dynamic")
        full = run(system)
        restore()
        entries = system.fields.entries_of("displacement")
        expected = full.states[-1].displacement
        scale = np.abs(expected).max()
        self.assertGreater(np.abs(expected - first.states[-1].displacement).max(), 1e-2 * scale)
        # The full run ends at rest to about 1e-8 of its forces and is
        # converged to the dtol of the input (1e-3) per time step; measured
        # 2e-9 of the largest displacement.
        np.testing.assert_allclose(at_rest.u.numpy()[entries], expected, atol=1e-6 * scale, rtol=0.0)
        # Stopped when the unbalanced force of the change had fallen by
        # rest_tol 1e-3: measured 4e-5 of the largest displacement, in 69
        # time steps and 185 iterations against 200 and 419.
        np.testing.assert_allclose(moving.u.numpy()[entries], expected, atol=1e-3 * scale, rtol=0.0)
        self.assertLess(moving_info["after"]["imbalance"], 1e-3 * moving_info["before"]["imbalance"])
        self.assertLess(info["iterations"] * 20, iterations(full))
        self.assertLess(moving_info["iterations"], iterations(full))

    def test_the_strategy_of_the_input_without_a_reformation_each_time_step(self):
        # The dynamic method takes many small time steps near one state, so
        # BFGS with `reform_each_time_step` 0 goes several time steps on one
        # factorization (docs/design/restart.md, RS3). The state reached is
        # the same within the tolerances.
        def settle(reform):
            model = read_feb(CASES / "bk_mass_damping.feb")
            solver = model.steps[0].control.child("solver")
            solver.child("qn_method").set("max_ups", 10)  # the input has 0: full Newton
            system = build_system(model, device=DEVICE, nonlinear="input")
            _, states = run(system, keep_states=True)
            solver.set("reform_each_time_step", reform)  # read when a solve starts
            changed(system, "pull.pressure", 1.05)
            reset_stats()
            state, info = equilibrate(system, states[-1], method="dynamic")
            return state.u.numpy(), info, STATS["reformations"]

        each, info_each, reformations_each = settle(1)
        kept, info_kept, reformations_kept = settle(0)
        self.assertEqual(reformations_each, info_each["time_steps"])
        # Measured: 12 reformations in 69 time steps.
        self.assertLess(reformations_kept * 2, info_kept["time_steps"])
        np.testing.assert_allclose(kept, each, atol=1e-3 * np.abs(each).max(), rtol=0.0)


class PathDependence(unittest.TestCase):
    def test_sticky_contact_with_release(self):
        # A block pulled off a slab it sticks to; a node comes off when its
        # traction passes max_traction. With half the penalty the nodes come
        # off in another order, and the run from the start ends held by
        # another node than the first run did. `equilibrate` keeps the
        # attachments of the state it starts from. Both are converged
        # equilibria of the changed model, and they are not the same state
        # (measured: apart by 0.30 where the largest displacement is 0.34).
        system = system_of("st_block_released")
        (sticky,) = [t for t in system.all_terms if type(t).__name__ == "Sticky"]
        _, states = run(system, keep_states=True)
        attached = lambda state: state.restart.terms[sticky.name]["facet"]
        restore = changed(system, "hold.penalty", 0.5)
        state, info = equilibrate(system, states[-1])
        _, again = run(system, keep_states=True)
        measure = rest_measures(system, again[-1])
        restore()
        self.assertLess(info["after"]["imbalance"], 1e-8)
        self.assertLess(measure["imbalance"], 1e-8)
        np.testing.assert_array_equal(attached(state), attached(states[-1]))
        self.assertFalse(np.array_equal(attached(again[-1]), attached(states[-1])))
        u, v = state.u.numpy(), again[-1].u.numpy()
        self.assertGreater(np.abs(u - v).max(), 0.1 * np.abs(v).max())


class Gradient(unittest.TestCase):
    def test_static_adjoint_at_a_re_equilibrated_state(self):
        # The adjoint needs a converged state, not the path to it. Central
        # differences are taken through `equilibrate` from the same state.
        system = system_of("ch_truss_rest_length")
        _, states = run(system, keep_states=True)
        array = system.parameters()["Chords.rest_length"]
        base = array.numpy().copy()
        node = int(system.model.mesh.node_index([4])[0])
        entry = int(system.fields.entries_of("displacement", [node])[0])
        dJ = np.zeros((system.n, 3))
        dJ[entry, 2] = 1.0

        def output(values):
            array.assign(values)
            state, _ = equilibrate(system, states[-1])
            return state

        design = base * np.array([1.02, 0.99, 1.01])
        state = output(design)
        gradients, _ = parameter_gradient(system, state, dJ)
        adjoint = gradients["Chords.rest_length"]
        difference = np.zeros_like(base)
        for i in range(len(base)):
            h = 1e-6 * base[i]
            values = []
            for sign in (1.0, -1.0):
                trial = design.copy()
                trial[i] += sign * h
                values.append(output(trial).u.numpy()[entry, 2])
            difference[i] = (values[0] - values[1]) / (2 * h)
        array.assign(base)
        self.assertGreater(np.abs(adjoint).max(), 0.0)
        np.testing.assert_allclose(adjoint, difference, atol=1e-6 * np.abs(difference).max(), rtol=0.0)

    def test_one_adjoint_solve_at_a_settled_dynamic_end_state(self):
        # A dynamic run that has come to rest: the gradient of its end state
        # as that of the static equilibrium there, against the reverse sweep
        # over the 200 time steps and against central differences of whole
        # runs. The adjoint with the tangent of the time step (the mass in
        # it), taken at the last state alone, is not that gradient.
        system = system_of("bk_mass_damping", tight=False)
        _, states = run(system, keep_states=True)
        end = states[-1]
        self.assertLess(rest_measures(system, end)["motion"], 1e-6)
        u = end.u.numpy()
        entry = np.unravel_index(np.abs(u).argmax(), u.shape)
        dJ = np.zeros_like(u)
        dJ[entry] = 1.0
        static, _ = equilibrium_gradient(system, end, dJ)
        sweep = run_gradient(system, states, {-1: dJ})
        with self.assertRaisesRegex(NotImplementedError, "equilibrium_gradient"):
            parameter_gradient(system, end, dJ)
        lam = adjoint_solve(system, end, dJ)
        accumulate_parameter_gradients(system, end, lam, dJ)
        of_the_step = {key: array.grad.numpy().copy() for key, array in system.parameters().items()}
        for array in system.parameters().values():
            array.grad.zero_()
        for key in ("pull.pressure", "Part1.material"):
            array = system.parameters()[key]
            base = array.numpy().copy()
            difference = np.zeros(base.size)
            for i in range(base.size):
                h = 1e-4 * abs(base.flat[i])
                values = []
                for sign in (1.0, -1.0):
                    trial = base.copy()
                    trial.flat[i] += sign * h
                    array.assign(trial)
                    values.append(run(system, keep_states=True)[1][-1].u.numpy()[entry])
                difference[i] = (values[0] - values[1]) / (2 * h)
            array.assign(base)
            scale = np.abs(difference).max()
            self.assertGreater(scale, 0.0)
            # Measured (CPU): 1e-8 of the largest entry against both.
            for name, other in (("central differences", difference), ("the reverse sweep", sweep[key].ravel())):
                np.testing.assert_allclose(
                    static[key].ravel(), other, atol=1e-5 * scale, rtol=0.0, err_msg=f"{key}: {name}"
                )
            # Measured: 0.006 of the norm for the pressure.
            self.assertLess(np.linalg.norm(of_the_step[key]), 0.2 * np.linalg.norm(difference), msg=key)
        # Damping has no gradient at an equilibrium; over the run it has
        # what is left of the motion (measured 8e-10).
        self.assertEqual(float(np.abs(static["mass damping.C"]).max()), 0.0)
        self.assertLess(float(np.abs(sweep["mass damping.C"]).max()), 1e-6)

    def test_the_check_at_a_settled_dynamic_state(self):
        # `check_equilibrium_gradients` differences the static equilibrium,
        # so its adjoint must be that of the equilibrium too, and not of the
        # time step that led to the State (the mass and damping in its tangent).
        system = system_of("bk_mass_damping")
        _, states = run(system, keep_states=True)
        end = states[-1]
        u = end.u.numpy()
        entry = np.unravel_index(np.abs(u).argmax(), u.shape)

        def output(u):
            dJ = np.zeros_like(u)
            dJ[entry] = 1.0
            return float(u[entry]), dJ

        keys = ["pull.pressure", "Part1.material"]
        rows = check_equilibrium_gradients(system, end, output, rel_step=1e-3, parameters=keys)
        self.assertEqual({r.parameter for r in rows}, set(keys))
        for key in keys:
            of_key = [r for r in rows if r.parameter == key]
            difference = np.array([r.finite_difference for r in of_key])
            scale = np.abs(difference).max()
            self.assertGreater(scale, 0.0)
            # Measured (CPU): 1e-6 of the largest entry. With the tangent of
            # the time step the pressure's gradient is 0.006 of the difference.
            np.testing.assert_allclose(
                [r.adjoint for r in of_key], difference, atol=1e-5 * scale, rtol=0.0, err_msg=key
            )


class Refused(unittest.TestCase):
    def test_arguments(self):
        system = system_of("ch_truss_rest_length")
        _, states = run(system, keep_states=True)
        with self.assertRaisesRegex(ValueError, "static step"):
            equilibrate(system, states[-1], method="dynamic")
        with self.assertRaisesRegex(ValueError, "one of"):
            equilibrate(system, states[-1], method="relax")


if __name__ == "__main__":
    unittest.main()
