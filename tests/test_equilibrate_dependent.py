# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""`equilibrate` and `rest_measures` where nodes follow others: a rigid body
with unknowns, a linear constraint (docs/design/restart.md, section 4).

What acts on a node that follows a body counts at the body, and a body keeps
its velocities and its spin in the restart record, not in the State alone.
Also `rest_measures` with linear beams, and both with mass damping in a static
step after a dynamic one.

No FEBio reference (row A15 of docs/design/beyond_febio.md). The references
are the balance of forces, a State at rest in equilibrium that must stay
where it is, and a static run of the changed model from the start. Generated
inputs of references/small_problems, edited here:

    rb_lid_static_dynamic   a rigid lid on an elastic block: a static, then
                            two dynamic steps; or one step with the lid free
                            in x, z and about y (`free_lid`)
    rb_lid_dynamic_static   the lid in a dynamic, then a static step
    rb_spin_initial         a rigid body given an angular velocity
    rl_lock_auglag          two bodies joined by a lock, augmented
    sh_two_step_suture_ring_linear   linear constraints, no body
    bm_static_after_dynamic          linear beams, no body
    ch_truss_dynamic_static_dynamic, oe_three_field_dynamic_static
                            mass damping, no body
"""

import dataclasses
import pathlib
import re
import unittest
import warnings

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.restart import equilibrate, rest_measures
from febio_warp.analysis.steps import build_system, run
from febio_warp.assembly.system import State
from febio_warp.io import read_feb_string
from febio_warp.sensitivity.adjoint import equilibrium_gradient, parameter_gradient
from febio_warp.sensitivity.chord_tension import chord_tension, chord_tension_gradient
from febio_warp.sensitivity.forward import parameter_sensitivity

wp.config.quiet = True

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems" / "inputs"

# `imbalance` at equilibrium: 6e-11 to 9e-9 (CPU), Newton's convergence.
BALANCED = 1e-6
# Against the static run of the changed model, of the largest displacement:
# 4e-9 (static) and 8e-6 (dynamic, whose stop rule is a factor of 1e-3).
CLOSE = 1e-4
# How far a State at rest moves in a continued run: 8e-10 of the largest
# displacement.
STILL = 1e-7

FREE = """<rigid_bc name="f" type="rigid_fixed"><rb>lid</rb><Rx_dof>0</Rx_dof><Ry_dof>1</Ry_dof><Rz_dof>0</Rz_dof>
<Ru_dof>1</Ru_dof><Rv_dof>0</Rv_dof><Rw_dof>1</Rw_dof></rigid_bc>"""
ON_NODES = '<nodal_load name="n" type="nodal_force" node_set="top"><value lc="1">0.001,0,0.0005</value></nodal_load>'
ON_BODY = """<rigid_load name="x" type="rigid_force"><rb>lid</rb><dof>Rx</dof><value lc="1">0.009</value>
<load_type>LOAD</load_type><relative>0</relative></rigid_load>"""
DAMPING = '<body_load name="d" type="mass damping" elem_set="soft"><C>8</C></body_load>'


def text_of(case, *edits):
    text = (CASES / f"{case}.feb").read_text(encoding="latin-1")
    for old, new in edits:
        assert old in text, old
        text = text.replace(old, new)
    return text


def built(text):
    return build_system(read_feb_string(text), device=DEVICE)


def free_lid(on_nodes, dynamic=False):
    """The lid free under forces on its nodes or a rigid force, in one static
    step, or in a damped dynamic one that comes to rest."""
    text = text_of("rb_lid_static_dynamic")
    control = text[text.index("<Control>") : text.index("</Control>") + len("</Control>")]
    loads, rigid = (ON_NODES, FREE) if on_nodes else ("", FREE + ON_BODY)
    if dynamic:
        loads += DAMPING
        for old, new in (
            ("STATIC", "DYNAMIC"),
            ("<time_steps>5<", "<time_steps>60<"),
            ("<step_size>0.2<", "<step_size>0.5<"),
            ("<dtol>1e-7<", "<dtol>1e-9<"),
        ):
            control = control.replace(old, new)
        text = text.replace("<density>1<", "<density>0.1<")
    head, tail = text[: text.index("<Step>")], text[text.index("</Step>") + len("</Step>") :]
    head = head.replace("</NodeSet>", '</NodeSet><NodeSet name="top">28,29,30,31,32,33,34,35,36</NodeSet>', 1)
    loads = f"<Loads>{loads}</Loads>" if loads else ""
    return built(f"{head}{control}{loads}<Rigid>{rigid}</Rigid>{tail}")


def without_damping(text):
    text, removed = re.subn(r'<body_load[^>]*type="mass damping">.*?</body_load>', "", text, flags=re.S)
    assert removed
    return text


def states_of(system, **settings):
    return run(system, keep_states=True, **settings)[1]


def stiffen(system, factor=1.2, part="Part1"):
    array = system.parameters()[f"{part}.material"]
    values = array.numpy().copy()
    values.flat[0] *= factor
    array.assign(values)


def body_record(system, state):
    return state.restart.terms[system.restart_keys()[id(system.rigid)]]


class Imbalance(unittest.TestCase):
    """`rest_measures` is the static balance at the State it is given."""

    def test_a_free_body_in_equilibrium(self):
        system = free_lid(on_nodes=False)
        self.assertLess(rest_measures(system, states_of(system)[-1])["imbalance"], BALANCED)

    def test_a_linear_constraint_in_equilibrium(self):
        system = built(text_of("sh_two_step_suture_ring_linear"))
        self.assertLess(rest_measures(system, states_of(system)[-1])["imbalance"], BALANCED)

    def moves(self, system, states):
        """At a converged State of a dynamic step the forces of the motion are
        the static imbalance, which depends on the displacements alone."""
        for state in states:
            with self.subTest(time=state.time):
                measure = rest_measures(system, state)
                self.assertGreater(measure["motion"], 1e-2)
                np.testing.assert_allclose(measure["imbalance"], measure["motion"], rtol=1e-4)
                still = rest_measures(system, State(state.time, state.u, step=state.step))
                for name in ("imbalance", "internal_force"):
                    np.testing.assert_allclose(measure[name], still[name], rtol=1e-10, err_msg=name)

    def test_a_moving_body(self):
        # The earlier State too, after the system has run on from it.
        system = built(text_of("rb_spin_initial"))
        states = states_of(system)
        self.moves(system, [states[3], states[-1]])

    def test_a_moving_linear_beam(self):
        # Its sections have an inertia of their own, no internal force.
        system = built(text_of("bm_static_after_dynamic"))
        self.moves(system, states_of(system)[-1:])

    def test_a_lock_at_an_earlier_state(self):
        # The multipliers and rotations are those of the State asked for.
        system = built(text_of("rl_lock_auglag"))
        self.assertLess(rest_measures(system, states_of(system)[10])["imbalance"], BALANCED)


class ChangedParameter(unittest.TestCase):
    """`equilibrate` reaches the equilibrium of the changed model."""

    def reaches(self, on_nodes, dynamic, **settings):
        reference = free_lid(on_nodes)
        stiffen(reference)
        expected = states_of(reference)[-1].u.numpy()
        system = free_lid(on_nodes, dynamic)
        state = states_of(system)[-1]
        stiffen(system)
        new, info = equilibrate(system, state, **settings)
        largest = np.abs(expected).max()
        self.assertGreater(np.abs(state.u.numpy() - expected).max(), 0.1 * largest)  # the change is not small
        np.testing.assert_allclose(new.u.numpy(), expected, rtol=0, atol=CLOSE * largest)
        return info

    def test_static_with_forces_on_the_nodes_of_a_body(self):
        # The nodes inside the block stay in balance: only the body tells.
        self.assertGreater(self.reaches(True, False, method="static")["iterations"], 0)

    def test_dynamic_comes_to_an_end(self):
        self.reaches(False, True, method="dynamic", max_time_steps=60)


class BodyState(unittest.TestCase):
    """What `equilibrate` leaves of the velocities of a body."""

    def test_at_rest_from_a_dynamic_state(self):
        # Step 3 with no force added: `relative` keeps the reaction of the
        # State it starts from, so a State at rest in equilibrium stays.
        system = built(text_of("rb_lid_static_dynamic", ("<value>0.005</value>", "<value>0</value>")))
        end = [s for s in states_of(system) if s.step == 1][-1]
        self.assertGreater(np.abs(body_record(system, end)["w"]).max(), 0.1)  # it spins
        state, _ = equilibrate(system, end, method="static")
        record = body_record(system, state)
        for name in ("v", "a", "w", "al", "h", "dh"):
            self.assertEqual(np.abs(record[name]).max(), 0.0, name)
        after = states_of(system, start=state)
        self.assertGreater(len(after), 1)
        u = state.u.numpy()
        moved = max(np.abs(s.u.numpy() - u).max() for s in after)
        self.assertLess(moved, STILL * np.abs(u).max())

    def test_a_static_state_moves_the_center_and_keeps_the_rates(self):
        # Steps 1 and 2 static, a dynamic step after them, which starts from
        # the rates the body has.
        text = text_of("rb_lid_static_dynamic", (">0.1<", ">0.01<"), (">0.15<", ">0.015<"), (">-0.01<", ">-0.001<"))
        head, second, tail = text.partition('<step id="2"')
        system = built(head + second + tail.replace("DYNAMIC", "STATIC", 1))
        source = [s for s in states_of(system) if s.step == 1][2]
        stiffen(system, 1.05)
        state, info = equilibrate(system, source, method="static")
        self.assertGreater(info["iterations"], 0)
        record, before = body_record(system, state), body_record(system, source)
        np.testing.assert_allclose(record["r"][0], state.u.numpy()[system.rigid.first], rtol=0, atol=1e-14)
        for name in ("v", "a", "w", "al", "h", "dh"):
            np.testing.assert_array_equal(record[name], before[name], name)

    def test_the_given_state_is_not_changed(self):
        # A State of a static step that follows a dynamic one has velocities.
        system = built(text_of("rb_lid_dynamic_static"))
        state = [s for s in states_of(system) if s.step == 1][2]
        v, a = state.v.numpy().copy(), state.a.numpy().copy()
        self.assertGreater(np.abs(v).max(), 0.0)
        equilibrate(system, state, method="static")
        np.testing.assert_array_equal(state.v.numpy(), v)
        np.testing.assert_array_equal(state.a.numpy(), a)


class StaticAfterDynamic(unittest.TestCase):
    """A static step after a dynamic one: `mass damping` acts in it on the
    velocity the dynamic step left, a load of that step (docs/design/steps.md,
    section 13), here on a block (`State.v_material`) and on trusses
    (`State.v`)."""

    def warned(self, system, state):
        """(state, info) of `equilibrate`, and the texts of its warnings."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = equilibrate(system, state)
        return *out, [str(w.message) for w in caught if w.category is RuntimeWarning]

    def test_the_static_step_again(self):
        system = built(text_of("ch_truss_dynamic_static_dynamic"))
        states = states_of(system)
        before = [s for s in states if s.step == 0][-1]
        # The third static time step: the nodal velocity has changed sign, and
        # the one the block keeps has not.
        end = [s for s in states if s.step == 1][2]
        close = {"rtol": 0, "atol": 1e-5 * np.abs(end.u.numpy()).max()}  # 4e-7, Newton's convergence
        # Nothing changed: the State stays, and so does a run from it.
        same, info, said = self.warned(system, end)
        self.assertEqual(len(said), 1)  # what was changed, if anything, is not known
        self.assertLess(info["before"]["imbalance"], BALANCED)
        # The load is what is out of balance without the velocities.
        still = rest_measures(system, dataclasses.replace(end, v=None, a=None, v_material=None, a_material=None))
        self.assertGreater(info["damping_load"], 0.01)
        np.testing.assert_allclose(info["damping_load"], still["imbalance"], rtol=1e-4)
        np.testing.assert_allclose(same.u.numpy(), end.u.numpy(), **close)
        continued = states_of(system, start=same)[-1]
        np.testing.assert_allclose(continued.u.numpy(), states[-1].u.numpy(), **close)
        # A stiffer block: the static step again from the same dynamic State.
        stiffen(system, part="Block")
        new, info, said = self.warned(system, end)
        self.assertGreater(info["damping_load"], 0.01)
        self.assertEqual(len(said), 1)
        self.assertRegex(
            said[0],
            "(?s)if a changed parameter also acts.*partial answer.*mass damping.*run again from the start of the dynamic step",
        )
        expected = states_of(system, start=before)[2].u.numpy()
        self.assertGreater(np.abs(expected - end.u.numpy()).max(), 1e-2 * np.abs(expected).max())
        np.testing.assert_allclose(new.u.numpy(), expected, **close)

    def test_a_large_change_warns_too(self):
        # At the displacements given, the internal forces of a shell with twice
        # the c0 are nearly three times those at the end, where the load is 1.04e-3.
        system = built(text_of("sh_two_step_dynamic_static"))
        state = states_of(system)[-1]
        stiffen(system, 2.0)
        _, info, said = self.warned(system, state)
        self.assertLess(info["damping_load"] * info["after"]["internal_force"] / info["before"]["internal_force"], 5e-4)
        self.assertGreater(info["damping_load"], 1e-3)
        self.assertEqual(len(said), 1)

    def test_its_gradient_is_refused(self):
        # The velocity depends on the parameters through the dynamic step.
        system = built(text_of("oe_three_field_dynamic_static"))
        end = states_of(system)[-1]
        with self.assertRaisesRegex(NotImplementedError, "mass damping"):
            equilibrium_gradient(system, end, np.ones((system.n, 3)))
        direction = {"Part1.material": np.ones_like(system.parameters()["Part1.material"].numpy())}
        with self.assertRaisesRegex(NotImplementedError, "mass damping"):
            parameter_sensitivity(system, end, direction)

    def test_the_gradients_without_damping(self):
        # Such a State reads none before it, though it keeps velocities: its
        # displacements and chord tension have the gradients of a static State.
        system = built(without_damping(text_of("ch_truss_dynamic_static_dynamic")))
        end = [s for s in states_of(system) if s.step == 1][-1]
        weights, h, key = {"Chords": 1.0}, 1e-4, "Block.material"
        array = system.parameters()[key]
        values = array.numpy().copy()
        tensions, moved = [], []
        for factor in (1.0 + h, 1.0 - h, 1.0):
            array.assign(values)
            stiffen(system, factor, part="Block")
            state, info, said = self.warned(system, end)
            self.assertEqual((info["damping_load"], said), (0.0, []))
            tensions.append(chord_tension(system, state, weights))
            moved.append(state.u.numpy().copy())
        difference = lambda x: (x[0] - x[1]) / (2.0 * h * values.flat[0])
        direction = np.zeros_like(values)
        direction.flat[0] = 1.0
        seed = np.random.default_rng(0).normal(size=(system.n, 3))
        self.assertIsNotNone(state.v)
        for one in (state, end):
            gradient = chord_tension_gradient(system, [one], weights)[1][key].flat[0]
            np.testing.assert_allclose(gradient, difference(tensions), rtol=1e-4)
            column = parameter_sensitivity(system, one, {key: direction})[0]
            np.testing.assert_allclose(column, difference(moved), rtol=0, atol=1e-4 * np.abs(column).max())
            reverse = parameter_gradient(system, one, seed)[0][key].flat[0]
            np.testing.assert_allclose((column * seed).sum(), reverse, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
