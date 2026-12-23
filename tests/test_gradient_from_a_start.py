# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Where the States of a sweep begin (sensitivity/over_steps.py,
`check_beginning`): the reverse and the forward sweep over a dynamic run
continued from a saved State, against central differences with that State
held fixed, and over runs from time zero, against differences of whole runs.

FEBio has no derivative of a solution, so the reference is this code run
twice per parameter, with fixed time steps.

    bk_mass_damping         a hex8 block with mass damping and a pressure that
                            acts at time zero: material, pressure, damping.
    ch_truss_rest_length    three trusses to a free junction, dynamic, with a
                            density that makes the inertia count: the area,
                            which the mass follows.
    bk_two_step_fix         a block, a static step and then a dynamic one.

Tolerance: 1e-6 of the difference, for each parameter. Without the change a
sweep over [start, *states] was off by 58 % for the pressure and 24 % for the
area (the accelerations of the start taken for M a_0 = F), and one over the
continued run's own list by 58 to 78 % for all four (a time step lost)."""

import dataclasses
import json
import pathlib
import re
import tempfile
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)
from test_relative_gradient import _block as relative_block

from febio_warp.analysis.restart import equilibrate
from febio_warp.analysis.steps import build_system, run
from febio_warp.io import read_feb_string
from febio_warp.io.state_file import read_state, write_state
from febio_warp.sensitivity.chord_tension import chord_tension, chord_tension_gradient
from febio_warp.sensitivity.forward import displacement_jacobian, run_sensitivity, unit_directions
from febio_warp.sensitivity.over_steps import run_gradient, start_matters

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
STEPS, CUT = 5, 3
TOLERANCE = 1e-6


def system_of(case, steps=STEPS, edit=None, dynamic=False, density=None):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    text = (CASES / ref["input"]).read_text(encoding="latin-1")
    model = read_feb_string(edit(text) if edit else text)
    for step in model.steps:
        step.control.set("time_steps", steps)
        step.control.child("solver").set("dtol", 1e-11)
        if dynamic:
            step.control.set("analysis", "DYNAMIC")
    if density is not None:
        model.material("chord").params.set("density", density)
    return build_system(model, device=DEVICE, contact="febio-4.13")


def block(**options):
    return system_of("bk_mass_damping", **options)


def trusses():
    return system_of("ch_truss_rest_length", dynamic=True, density=0.02)


def states_of(system, start=None):
    return run(system, linear_solver="direct", keep_states=True, start=start)[1]


class Sweeps(unittest.TestCase):
    def differences(self, system, key, index, output, start=None, step=1e-4):
        array = system.parameters()[key]
        base = array.numpy().copy()
        h = step * (abs(base[index]) or 1e-2)
        values = []
        for sign in (1.0, -1.0):
            moved = base.copy()
            moved[index] += sign * h
            array.assign(moved)
            values.append(output(states_of(system, start)[-1]))
        array.assign(base)
        return (values[0] - values[1]) / (2.0 * h)

    def check(self, system, states, wanted, start=None, **options):
        """Both sweeps over `states` for each (key, index) of `wanted`,
        against differences of runs from `start` (None: whole runs)."""
        weights = np.random.default_rng(0).standard_normal((system.n, 3))
        output = lambda state: float((weights * state.u.numpy()).sum())
        gradients = run_gradient(system, states, {-1: weights}, "direct", **options)
        directions, labels = unit_directions(system, sorted({key for key, _ in wanted}))
        columns = run_sensitivity(system, states, directions, "direct", **options)[-1]
        for key, index in wanted:
            expected = self.differences(system, key, index, output, start)
            self.assertGreater(abs(expected), 0.0)
            forward = float((weights * columns[labels.index((key, index))]).sum())
            for sweep, found in (("run_gradient", gradients[key][index]), ("run_sensitivity", forward)):
                with self.subTest(sweep=sweep, parameter=key, index=index):
                    np.testing.assert_allclose(found, expected, rtol=TOLERANCE, atol=0.0)


class FromASavedState(Sweeps):
    def from_a_start(self, build, wanted):
        """From a State kept in memory, and from a State file read onto a
        system that has not run."""
        system = build()
        start = states_of(system)[CUT]
        self.assertGreater(abs(start.a.numpy()).max(), 0.0)
        with self.subTest(start="kept in memory"):
            self.check(system, [start, *states_of(system, start)], wanted, start, start_fixed=True)
        with self.subTest(start="from a file"), tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "state.npz"
            write_state(path, start, system)
            fresh = build()
            read = read_state(path, fresh)
            self.check(fresh, [read, *states_of(fresh, read)], wanted, read, start_fixed=True)

    def test_material_pressure_and_damping(self):
        self.from_a_start(block, [("Part1.material", (0, 0)), ("pull.pressure", (0,)), ("mass damping.C", (0,))])

    def test_truss_area(self):
        self.from_a_start(trusses, [("Chords.area", (1,))])

    def test_from_the_end_of_a_static_step(self):
        """The start is static and every time step after it dynamic."""
        system = system_of("bk_two_step_fix", steps=3)
        start = states_of(system)[3]
        self.assertIsNone(start.v)
        states = [start, *states_of(system, start)]
        self.assertTrue(all(s.v is not None for s in states[1:]))
        self.check(system, states, [("Part1.material", (0, 1))], start, start_fixed=True)

    def test_from_inside_a_static_step(self):
        """The next State is the root of its own equations, whatever the
        start, so the derivative is that of the whole run and nothing is
        asked: with a dynamic step after it, and with a relative condition."""
        system = system_of("bk_two_step_fix", steps=3)
        start = states_of(system)[1]
        self.assertFalse(start_matters(system, start))
        self.check(system, [start, *states_of(system, start)], [("Part1.material", (0, 1))])
        # An output that reads the start itself depends on what was before it.
        with self.assertRaisesRegex(ValueError, "start_fixed=True"):
            run_gradient(system, [start, *states_of(system, start)], {0: np.ones((system.n, 3))}, "direct")

        system = build_system(read_feb_string(relative_block("STATIC")), device=DEVICE, contact="febio-4.13")
        whole = states_of(system)
        weights = np.random.default_rng(0).standard_normal((system.n, 3))
        want = run_gradient(system, whole, {-1: weights}, "direct")
        found = run_gradient(system, [whole[2], *states_of(system, whole[2])], {-1: weights}, "direct")
        for key, value in want.items():
            np.testing.assert_allclose(found[key], value, rtol=1e-8, atol=1e-12, err_msg=key)
        # From the end of the first step the offsets are read at the start.
        self.assertTrue(start_matters(system, whole[5]))
        with self.assertRaisesRegex(ValueError, "start_fixed=True"):
            run_gradient(system, [whole[5], *states_of(system, whole[5])], {-1: weights}, "direct")

    def test_chord_tension(self):
        """The callers hand `start_fixed` on."""
        system = trusses()
        start = states_of(system)[CUT]
        states = [start, *states_of(system, start)]
        weights = {"Chords": np.array([1.0, -0.5, 2.0])}
        with self.assertRaisesRegex(ValueError, "start_fixed=True"):
            chord_tension_gradient(system, states, weights, "direct")
        _, gradients = chord_tension_gradient(system, states, weights, "direct", start_fixed=True)
        output = lambda state: chord_tension(system, state, weights)
        expected = self.differences(system, "Chords.area", (1,), output, start)
        np.testing.assert_allclose(gradients["Chords.area"][1], expected, rtol=TOLERANCE)
        directions, _ = unit_directions(system, ["Chords.area"])
        jacobian = displacement_jacobian(system, states, directions, linear_solver="direct", start_fixed=True)
        self.assertEqual(jacobian.shape, (3 * system.n, 3))

    def test_a_single_state_leaves_the_direct_part(self):
        """What the message and the docstrings say of it: nothing of the run
        is left, only what the tension reads of the area at fixed nodes."""
        system = trusses()
        last = states_of(system)[-1]
        weights = {"Chords": np.array([1.0, -0.5, 2.0])}
        with self.assertRaisesRegex(ValueError, "not the gradient of the whole run(.|\n)*only the direct part"):
            chord_tension_gradient(system, [last], weights, "direct")
        _, gradients = chord_tension_gradient(system, [last], weights, "direct", start_fixed=True)
        area = system.parameters()["Chords.area"]
        base, ends = area.numpy().copy(), []
        for factor in (1.0 + 1e-4, 1.0 - 1e-4):
            area.assign(base * np.array([1.0, factor, 1.0]))
            ends.append(chord_tension(system, last, weights))
        area.assign(base)
        np.testing.assert_allclose(gradients["Chords.area"][1], (ends[0] - ends[1]) / (2e-4 * base[1]), rtol=TOLERANCE)
        alone = run_gradient(system, [last], {-1: np.ones((system.n, 3))}, "direct", start_fixed=True)
        self.assertEqual(max(abs(g).max() for g in alone.values()), 0.0)


class WhatIsRefused(unittest.TestCase):
    def refused(self, system, states, message, **options):
        directions, _ = unit_directions(system, ["pull.pressure"])
        for name, sweep in (
            ("run_gradient", lambda: run_gradient(system, states, {-1: np.ones((system.n, 3))}, "direct", **options)),
            ("run_sensitivity", lambda: run_sensitivity(system, states, directions, "direct", **options)),
        ):
            with self.subTest(sweep=name), self.assertRaisesRegex(ValueError, f"{name}: {message}"):
                sweep()

    def test_a_list_without_its_start(self):
        system = block()
        whole = states_of(system)
        start = whole[1]
        continued = states_of(system, start)
        for options in ({}, {"start_fixed": True}):
            self.refused(system, continued, r"(.|\n)*\[start, \*states\]", **options)
            self.refused(system, continued[:1], r"(.|\n)*\[start, \*states\]", **options)
        # With the start, but nothing said of what the parameter did before it.
        self.refused(system, [start, *continued], "(.|\n)*leaves out what the parameter did(.|\n)*start_fixed=True")
        # The first State of a continued run is itself a start.
        again = [continued[0], *states_of(system, continued[0])]
        self.refused(system, again, "(.|\n)*start_fixed=True")
        run_gradient(system, again, {-1: np.ones((system.n, 3))}, "direct", start_fixed=True)
        # The whole run, joined at the start, is one run from time zero.
        seed = {-1: np.ones((system.n, 3))}
        joined = run_gradient(system, [*whole[:2], *continued], seed, "direct")
        for key, value in run_gradient(system, whole, seed, "direct").items():
            np.testing.assert_allclose(joined[key], value, rtol=1e-8, atol=1e-12, err_msg=key)

    def test_a_state_equilibrated_at_time_zero(self):
        """Its displacement is a solution that follows the parameters, not
        the state at rest a run begins with; a file keeps that."""
        system = block()
        start, _ = equilibrate(system, states_of(system)[0], method="static", linear_solver="direct")
        self.assertEqual((start.step, start.time), (0, 0.0))
        self.assertGreater(abs(start.u.numpy()).max(), 0.0)
        self.refused(system, [start, *states_of(system, start)], "(.|\n)*start_fixed=True")
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "state.npz"
            write_state(path, start, system)
            read = read_state(path, system)
        self.refused(system, [read, *states_of(system, read)], "(.|\n)*start_fixed=True")

    def test_a_start_with_the_time_of_the_right_one(self):
        """States computed from another State than the one before them in the
        list, with the same step and time: solved again by `equilibrate`."""
        system = block()
        whole = states_of(system)
        again = lambda k: equilibrate(system, whole[k], method="static", linear_solver="direct")[0]
        continued = states_of(system, again(2))
        self.refused(system, [whole[2], *continued], "(.|\n)*was not computed from", start_fixed=True)
        self.refused(system, [*whole[:3], *continued], "(.|\n)*was not computed from")
        self.refused(system, [whole[0], *states_of(system, again(0))], "(.|\n)*was not computed from")

    def test_another_start_of_a_relative_condition(self):
        """A static step reads the State it starts from in its offsets only."""
        system = build_system(read_feb_string(relative_block("STATIC")), device=DEVICE, contact="febio-4.13")
        whole = states_of(system)
        scale = system.parameters()["pull.scale"]
        base = scale.numpy().copy()
        scale.assign(1.1 * base)
        other, _ = equilibrate(system, whole[5], method="static", linear_solver="direct")
        scale.assign(base)
        states = [*whole[:6], *states_of(system, other)]
        with self.assertRaisesRegex(ValueError, "was not computed from"):
            run_gradient(system, states, {-1: np.ones((system.n, 3))}, "direct")

    def test_times_that_do_not_increase(self):
        system = system_of("bk_two_step_fix", steps=3)
        start = states_of(system)[3]
        states = [start, start, *states_of(system, start)]
        for name, sweep in (
            (
                "run_gradient",
                lambda: run_gradient(system, states, {-1: np.ones((system.n, 3))}, "direct", start_fixed=True),
            ),
            (
                "run_sensitivity",
                lambda: run_sensitivity(system, states, unit_directions(system)[0], "direct", start_fixed=True),
            ),
        ):
            with self.subTest(sweep=name), self.assertRaisesRegex(ValueError, "do not increase"):
                sweep()

    def test_a_moved_state_at_time_zero(self):
        """At step 0 and time zero without a record that says it is saved:
        from a State file without the entry, and made by hand."""
        system = block()
        whole = states_of(system)
        solved, _ = equilibrate(system, whole[0], method="static", linear_solver="direct")
        unmarked = dataclasses.replace(solved, restart=dataclasses.replace(solved.restart, equilibrated=False))
        moved = dataclasses.replace(whole[2], time=0.0)
        for name, start in (("an older file", unmarked), ("by hand", moved)):
            with self.subTest(name):
                self.refused(system, [start, *states_of(system, start)], "(.|\n)*start_fixed=True")


class FromTimeZero(Sweeps):
    def test_prescribed_displacements_at_time_zero(self):
        """A run begins with a displacement of zero also where a condition is
        not zero at time zero: its first time step takes it there."""

        def stretched(text):
            condition = (
                '<bc name="stretch" node_set="x1" type="prescribed displacement"><dof>x</dof>'
                '<value lc="1">0.02</value><relative>0</relative></bc>\n\t</Boundary>'
            )
            text = text.replace("</Boundary>", condition)
            return text.replace('<NodeSet name="y0">', '<NodeSet name="x1">2,4,6,8</NodeSet><NodeSet name="y0">')

        system = block(edit=stretched)
        states = states_of(system)
        self.assertEqual(abs(states[0].u.numpy()).max(), 0.0)
        self.assertGreater(abs(states[1].u.numpy()).max(), 0.019)
        self.check(system, states, [("pull.pressure", (0,)), ("Part1.material", (0, 0))])

    def test_the_state_at_time_zero_held_or_not(self):
        """The same list with the initial accelerations M a_0 = F(0, p) in the
        derivative, and with the State at time zero held."""
        system = block()
        first = states_of(system)[0]
        states = [first, *states_of(system, first)]
        self.check(system, states, [("pull.pressure", (0,))])
        self.check(system, states, [("pull.pressure", (0,))], first, start_fixed=True)

    def test_a_load_of_value_zero_at_time_zero(self):
        """F(0, p) = 0, so the run has no initial acceleration, but it would
        with the load moved: 15 % of the gradient."""

        def no_pressure(text):
            text, count = re.subn(r"(<pressure lc=\"1\">)[^<]*", r"\g<1>0", text)
            self.assertEqual(count, 1)
            return text

        system = block(edit=no_pressure)
        states = states_of(system)
        self.assertEqual(abs(states[0].a.numpy()).max(), 0.0)
        self.check(system, states, [("pull.pressure", (0,))])

    def test_a_sticky_interface_that_attaches_in_the_first_time_step(self):
        """Nothing is attached at time zero, so the initial accelerations do
        not depend on the penalty: with the anchors of the State after it
        the gradient was -0.079, in place of 0.0068. The States hold the
        anchors, so the reference is the sweep with the state at time zero
        held, which has no such term."""
        text = (CASES / "inputs" / "st_grasp_quad4.feb").read_text(encoding="latin-1")
        text, count = re.subn(r"<penalty lc=\"\d+\">", "<penalty>", text)
        self.assertEqual(count, 1)
        model = read_feb_string(text)
        control = model.steps[0].control
        for key, value in (("analysis", "DYNAMIC"), ("time_steps", 2), ("step_size", 1.0)):
            control.set(key, value)
        control.child("solver").set("dtol", 1e-10)
        system = build_system(model, device=DEVICE)
        states = states_of(system)
        facets = [state.restart.terms["grasp"]["facet"] for state in states]
        self.assertTrue((facets[0] < 0).all() and (facets[1] >= 0).any())
        seed = {-1: np.random.default_rng(0).standard_normal((system.n, 3))}
        found = run_gradient(system, states, seed, "direct")
        for key, value in run_gradient(system, states, seed, "direct", start_fixed=True).items():
            self.assertGreater(abs(value).max(), 0.0)
            np.testing.assert_allclose(found[key], value, rtol=1e-9, atol=1e-12 * abs(value).max(), err_msg=key)

    def test_a_dynamic_step_after_a_static_one(self):
        """FEBio solves for no initial accelerations there
        (FESolidSolver2::Init): the dynamic step starts at rest."""
        system = system_of("bk_two_step_fix", steps=3)
        states = states_of(system)
        self.assertEqual([s.v is None for s in states], [True] * 4 + [False] * 3)
        self.check(system, states, [("Part1.material", (0, 0)), ("Part1.material", (0, 1))])


if __name__ == "__main__":
    unittest.main()
