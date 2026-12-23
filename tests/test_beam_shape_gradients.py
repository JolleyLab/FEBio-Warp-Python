# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The undeformed nodes of the `invariant-beam` as a parameter: a shape
gradient (assembly/node_positions.py; docs/design/sensitivity.md, section 9).

FEBio counterpart: none for the element or its gradients. Every difference is
of inputs with the nodes moved, each built anew: writing the array of a built
system would test the array against itself. Central, tolerances at round-off.

    the kernel      X, L0 and Q are those of `element_frames`
    the residual    dR/dX at a strongly rotated state that is no equilibrium
    a cantilever    closed forms, also with nodes unevenly spaced; these
                    cannot see the frame Q, the next ones do
    two struts      an angle, large rotations, equal and unequal sections,
                    one part or two
    a rotation      of all nodes about the axis of the load changes nothing
    a crown, a ring crown height and radius
    refused         what reads the nodes and does not follow them
"""

import re
import unittest
from unittest import mock

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)
from test_ring_in_tube import ring_in_tube

from febio_warp.analysis.restart import equilibrate
from febio_warp.analysis.steps import build_system, run
from febio_warp.assembly.node_positions import KEY
from febio_warp.assembly.system import State
from febio_warp.elements.beam_domain import element_frames
from febio_warp.elements.invariant_beam_domain import TYPE
from febio_warp.io import read_feb_string
from febio_warp.materials.models.nitinol import round_wire
from febio_warp.sensitivity.adjoint import (
    accumulate_parameter_gradients,
    equilibrium_gradient,
    parameter_gradient,
    solve_on_tape,
)
from febio_warp.sensitivity.check import check_parameter_gradients
from febio_warp.sensitivity.forward import output_jacobian, parameter_sensitivity, run_sensitivity
from febio_warp.sensitivity.over_steps import run_gradient

E, G, A1, A2, I1, I2 = 1000.0, 400.0, 0.8, 0.9, 0.01, 0.02
UNEQUAL = dict(E=E, G=G, A=1.0, A1=A1, A2=A2, I1=I1, I2=I2)
EQUAL = UNEQUAL | dict(A2=A1, I2=I1)
RTOL = 1e-5


def frame(X, load, section=UNEQUAL, split=None, extra="", loads="", analysis="STATIC", guided=False):
    """A chain of beams through the nodes X, clamped at the first; `load`,
    a force on the last. `split`: the elements from there on are a second
    part. `guided`: the last node keeps its rotation."""
    count = len(X)
    split = count - 1 if split is None else split
    parts = {"Wire": range(split), "Rest": range(split, count - 1)}
    parts = {name: r for name, r in parts.items() if len(r)}
    nodes = "".join(
        f'<node id="{i + 1}">{float(x)!r},{float(y)!r},{float(z)!r}</node>' for i, (x, y, z) in enumerate(X)
    )
    elements = "".join(
        f'<Elements type="line2" name="{p}">'
        + "".join(f'<elem id="{i + 1}">{i + 1},{i + 2}</elem>' for i in r)
        + "</Elements>"
        for p, r in parts.items()
    )
    force = "".join(
        f'<nodal_load name="f{d}" node_set="tip" type="nodal_load"><relative>0</relative><dof>{d}</dof>'
        f"<scale>{float(f)!r}</scale></nodal_load>"
        for d, f in zip("xyz", load, strict=True)
        if f
    )
    turn = "<u_dof>1</u_dof><v_dof>1</v_dof><w_dof>1</w_dof>"
    guide = f'<bc name="g" node_set="tip" type="zero rotation">{turn}</bc>' if guided else ""
    material = "".join(f"<{n}>{v!r}</{n}>" for n, v in section.items())
    return f"""<?xml version="1.0"?>
<febio_spec version="4.0"><Module type="solid"/>
<Control><analysis>{analysis}</analysis><time_steps>1</time_steps><step_size>1</step_size>
<solver type="solid"><symmetric_stiffness>non-symmetric</symmetric_stiffness><max_refs>40</max_refs>
<dtol>1e-11</dtol><etol>1e-18</etol><rtol>0</rtol><lstol>0.9</lstol>
<qn_method type="BFGS"><max_ups>0</max_ups></qn_method></solver></Control>
<Material><material id="1" name="wire" type="linear-beam"><density>1</density>{material}</material></Material>
<Mesh><Nodes name="N">{nodes}</Nodes>{elements}
<NodeSet name="held">1</NodeSet><NodeSet name="tip">{count}</NodeSet></Mesh>
<MeshDomains>{"".join(f'<BeamDomain name="{p}" mat="wire" type="{TYPE}"/>' for p in parts)}</MeshDomains>
<Boundary><bc name="u" node_set="held" type="zero displacement"><x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof></bc>
<bc name="r" node_set="held" type="zero rotation">{turn}</bc>{guide}{extra}</Boundary>
<Loads>{force}{loads}</Loads></febio_spec>"""


def in_two_steps(text, second):
    """The input with its Control in each of two steps; `second`: what the
    second adds."""
    control = re.search("<Control>.*?</Control>", text, flags=re.S).group()
    steps = "".join(f'<step id="{i}">{control}{more}</step>' for i, more in ((1, ""), (2, second)))
    return text.replace(control, "").replace("</febio_spec>", f"<Step>{steps}</Step></febio_spec>")


def built(text):
    return build_system(read_feb_string(text), device=DEVICE)


def solved(text):
    system = built(text)
    return system, run(system, keep_states=True)[1]


def tip_seed(system, axis):
    seed = np.zeros((system.n, 3))
    seed[system.fields.entries_of("displacement")[-1], axis] = 1.0
    return seed


def straight(x):
    return np.stack([np.asarray(x, dtype=float), np.zeros(len(x)), np.zeros(len(x))], axis=1)


#: Two struts that lie along no global axis, clear of the 60 degrees.
BENT = np.array([[0.0, 0.0, 0.0], [3.0, 1.0, 2.0], [4.0, 3.5, -0.5]])


class TheKernelAndTheResidual(unittest.TestCase):
    def test_the_kernel_is_the_host_rule(self):
        """On both sides of 60 degrees from x, and with no strain in a
        structure whose nodes are elsewhere and not displaced."""
        X = np.cumsum([[0, 0, 0], [0.51, 0.3, 0.8], [0.49, 0.8, -0.3], [-0.6, 0.1, 0.9], [0, 0, 1], [1, 0, 0]], axis=0)
        system = built(frame(X, (0, 0, 0)))
        positions = system.follow_node_positions()
        (part,) = positions.terms
        moved = X + 1e-3 * np.random.default_rng(1).normal(size=X.shape)
        positions.array.assign(moved)
        state = system.state()
        system.update(state)
        L0, Q = element_frames(np.stack([moved[:-1], moved[1:]], axis=1))
        np.testing.assert_allclose(part.L0.numpy(), L0, rtol=1e-14)
        np.testing.assert_allclose(part.Q.numpy(), Q, atol=1e-14)
        np.testing.assert_allclose(system.residual(state).numpy(), 0.0, atol=1e-11)

    def test_the_residual_far_from_equilibrium(self):
        """w . dR/dX of the tape, for a random w on every row, those of the
        clamp included, against residuals of systems built anew."""
        rng = np.random.default_rng(2)
        X = np.vstack([BENT, [[6.0, 3.0, 1.0]]])
        text = lambda P: frame(P, (0.1, 0.2, -0.1), split=2)
        system = built(text(X))
        system.follow_node_positions()
        u = 0.4 * rng.normal(size=(system.n, 3))
        turned = system.fields.entries_of("rotation")
        u[turned] += [1.1, -0.7, 0.9]
        w = rng.normal(size=(system.n, 3))
        at = lambda s: State(1.0, wp.array(u, dtype=wp.vec3d, device=DEVICE), step=0)

        def residual(P):
            other = built(text(P))
            other.update(at(other))
            return float((w * other.residual(at(other)).numpy()).sum())

        accumulate_parameter_gradients(system, at(system), wp.array(w, dtype=wp.vec3d, device=DEVICE))
        gradient = system.parameters()[KEY].grad.numpy()
        h = 1e-5
        expected = np.zeros_like(X)
        for index in np.ndindex(X.shape):
            step = np.zeros_like(X)
            step[index] = h
            expected[index] = (residual(X + step) - residual(X - step)) / (2.0 * h)
        np.testing.assert_allclose(gradient, expected, atol=1e-7 * np.abs(expected).max())


class Shapes(unittest.TestCase):
    def gradients(self, text, X, axis, directions):
        """d(tip displacement)/d(shape), (reverse, forward) per direction."""
        system, states = solved(text(X))
        positions = system.follow_node_positions()
        np.testing.assert_array_equal(positions.nodes, np.arange(len(X)))
        seed = tip_seed(system, axis)
        reverse = parameter_gradient(system, states[-1], seed, dJ_dX=0.0)[0][KEY]
        columns = parameter_sensitivity(system, states[-1], [{KEY: V} for V in directions])
        return reverse, [(float((reverse * V).sum()), float((c * seed).sum())) for V, c in zip(directions, columns)]

    def compare(self, text, X, axis, directions, h=1e-4):
        def tip(P):
            system, states = solved(text(P))
            return float((states[-1].u.numpy() * tip_seed(system, axis)).sum())

        _, pairs = self.gradients(text, X, axis, directions)
        expected = np.array([(tip(X + h * V) - tip(X - h * V)) / (2.0 * h) for V in directions])
        scale = np.abs(expected).max()
        self.assertGreater(scale, 1e-3)
        for k, name in enumerate(("reverse", "forward")):
            np.testing.assert_allclose([p[k] for p in pairs], expected, atol=RTOL * scale, rtol=0, err_msg=name)

    def test_cantilevers_in_closed_form(self):
        """n one-point elements under a small end force F: the deflection is
        F L^3 (1 - 1/(4 n^2)) / (3 E I) + F L / (G A), and the gradient to a
        node on uneven ones follows from the exact nodal rotations
        theta(x) = F (L x - x^2 / 2) / (E I). A force along E1 (global y)
        bends about E2, one along E2 (z) about E1."""
        F, L = 1e-6, 10.0  # what linear theory leaves out goes with F^2, below the tolerance here
        for axis, area, inertia in ((1, A1, I2), (2, A2, I1)):
            load = F * np.eye(3)[axis]
            for x in (np.array([0.0, L]), np.linspace(0.0, L, 5), np.array([0.0, 1.0, 4.0, 6.5, L])):
                with self.subTest(axis=axis, x=x.tolist()):
                    X, n = straight(x), len(x) - 1
                    theta = F * (L * x - 0.5 * x**2) / (E * inertia)
                    expected = np.zeros_like(X)
                    inner = slice(1, n)
                    expected[inner, 0] = (theta[:-2] - theta[2:]) / 2.0
                    expected[inner, 0] += (x[2:] - x[:-2]) * F * (L - x[inner]) / (2.0 * E * inertia)
                    stretch = straight(x)
                    gradient, ((reverse, forward),) = self.gradients(lambda P: frame(P, load), X, axis, [stretch / L])
                    size = F * L**2 / (E * inertia)
                    np.testing.assert_allclose(gradient[1:n], expected[1:n], atol=RTOL * size)
                    if np.allclose(np.diff(x), L / n):
                        closed = size * (1.0 - 0.25 / n**2) + F / (G * area)
                        np.testing.assert_allclose([reverse, forward], closed, rtol=RTOL)

    def test_two_struts_in_large_rotation(self):
        """Every coordinate of the three nodes, the clamp included."""
        directions = np.eye(9).reshape(9, 3, 3)
        for section, split in ((UNEQUAL, None), (EQUAL, None), (UNEQUAL, 1)):
            with self.subTest(equal=section is EQUAL, parts=1 if split is None else 2):
                text = lambda P, s=section, k=split: frame(P, (0.3, -0.4, 0.8), s, k)
                self.compare(text, BENT, 2, directions)

    def test_a_turn_about_the_axis_of_the_load(self):
        """With equal sections the displacement along the load does not
        change, also where the axes of the section do: the first strut is at
        60 degrees from x to 1e-5."""
        first = np.array([0.5 + 1e-5, 0.6, 0.0])
        first[2] = np.sqrt(1.0 - (first**2).sum())
        X = np.array([np.zeros(3), 3.0 * first, 3.0 * first + [1.0, 2.0, -1.5]])
        turn = np.cross([0.0, 0.0, 1.0], X)
        _, ((reverse, forward), (other, _)) = self.gradients(
            lambda P: frame(P, (0, 0, 0.5), EQUAL), X, 2, [turn, np.roll(X, 1, axis=1)]
        )
        self.assertGreater(abs(other), 1e-2)
        np.testing.assert_allclose([reverse, forward], 0.0, atol=1e-7)

    def test_the_direct_part_of_a_current_radius(self):
        load = (0.3, -0.4, 0.8)

        def radius(system, state):
            x = np.asarray(system.model.mesh.nodes)[-1] + state.u.numpy()[system.fields.entries_of("displacement")[-1]]
            return np.hypot(x[0], x[1]), np.array([x[0], x[1], 0.0]) / np.hypot(x[0], x[1])

        system, states = solved(frame(BENT, load))
        system.follow_node_positions()
        _, slope = radius(system, states[-1])
        dJ_du, dJ_dX = np.zeros((system.n, 3)), np.zeros_like(BENT)
        dJ_du[system.fields.entries_of("displacement")[-1]] = dJ_dX[-1] = slope
        gradient = parameter_gradient(system, states[-1], dJ_du, dJ_dX=dJ_dX)[0][KEY]
        V, h = np.random.default_rng(3).normal(size=BENT.shape), 1e-4
        ends = [solved(frame(BENT + s * h * V, load)) for s in (1, -1)]
        up, down = (radius(system, states[-1])[0] for system, states in ends)
        forward = (parameter_sensitivity(system, states[-1], [{KEY: V}])[0] * dJ_du).sum() + (dJ_dX * V).sum()
        np.testing.assert_allclose([(gradient * V).sum(), forward], (up - down) / (2.0 * h), rtol=RTOL)

    def test_where_the_axes_change_against_inputs_built_anew(self):
        """Equal sections, the first strut at 60 degrees from x to 1e-7: the
        inputs of the difference are on both sides of the change."""
        first = np.array([0.5 + 1e-7, 0.6, 0.0])
        first[2] = np.sqrt(1.0 - (first**2).sum())
        X = np.array([np.zeros(3), 3.0 * first, 3.0 * first + [1.0, 2.0, -1.5]])
        directions = np.random.default_rng(7).normal(size=(3, 3, 3))
        self.compare(lambda P: frame(P, (0.3, -0.4, 0.8), EQUAL), X, 2, directions)

    def test_the_height_of_a_crown(self):
        """Two struts of four elements on a cylinder, one foot clamped, the
        other pressed toward it and kept from turning."""
        turn = np.linspace(-0.3, 0.3, 9)
        X = np.stack([11.0 * np.cos(turn), 11.0 * np.sin(turn), 4.0 * (1.0 - np.abs(turn) / 0.3)], axis=1)
        height = X * [0.0, 0.0, 1.0]
        self.compare(lambda P: frame(P, (0, -0.05, 0.02), guided=True), X, 1, [height, X * [1.0, 1.0, 0.0]])

    def test_with_a_curve_a_round_wire_and_a_second_step(self):
        """The forms of the section `update` makes, and a condition that only
        the second step has: at the end of each step, by both methods."""
        V, h = np.random.default_rng(5).normal(size=BENT.shape), 1e-4
        curve = (
            '<LoadData><load_controller id="1" type="loadcurve"><interpolate>LINEAR</interpolate>'
            "<points><pt>0,0.4</pt><pt>2,1.7</pt></points></load_controller></LoadData></febio_spec>"
        )
        second = (
            '<Boundary><bc name="later" node_set="tip" type="prescribed displacement"><dof>x</dof><value>0.4</value>'
            "<relative>0</relative></bc></Boundary>"
        )

        def at_steps(P):
            text = in_two_steps(frame(P, (0.3, -0.4, 0.8)), second)
            system = built(text.replace("<E>", '<E lc="1">').replace("</febio_spec>", curve))
            round_wire(system, "Wire", 0.4)
            return system, run(system, keep_states=True)[1]

        system, states = at_steps(BENT)
        system.follow_node_positions()
        seed = tip_seed(system, 2)
        up, down = (at_steps(BENT + s * h * V)[1] for s in (1, -1))
        for k in (1, 2):
            expected = ((up[k].u.numpy() - down[k].u.numpy()) * seed).sum() / (2.0 * h)
            reverse = (parameter_gradient(system, states[k], seed, dJ_dX=0.0)[0][KEY] * V).sum()
            forward = (parameter_sensitivity(system, states[k], [{KEY: V}])[0] * seed).sum()
            np.testing.assert_allclose([reverse, forward], expected, rtol=RTOL, err_msg=f"step {k}")

    def test_a_round_wire_at_60_degrees_with_its_section(self):
        """A direction that moves the nodes and I1 together: both sides of
        the difference keep the axes of the input."""
        first = np.array([0.5 + 1e-6, 0.6, 0.0])
        first[2] = np.sqrt(1.0 - (first**2).sum())
        X = np.array([np.zeros(3), 3.0 * first, 3.0 * first + [1.0, 2.0, -1.5]])
        system, states = solved(frame(X, (0.3, -0.4, 0.8), EQUAL))
        system.follow_node_positions()
        V, inertia = {KEY: np.roll(X, 1, axis=1)}, {"Wire.section": np.eye(8)[6]}
        both, node, section = parameter_sensitivity(system, states[-1], [V | inertia, V, inertia])
        np.testing.assert_allclose(both, node + section, atol=1e-5 * np.abs(node + section).max())

    def test_a_pass_before_the_array_leaves_nothing_in_it(self):
        gradients = []
        for before in (False, True):
            system, states = solved(frame(BENT, (0.3, -0.4, 0.8)))
            lam = wp.ones(system.n, dtype=wp.vec3d, device=DEVICE)
            if before:
                accumulate_parameter_gradients(system, states[-1], lam)
            system.follow_node_positions()
            accumulate_parameter_gradients(system, states[-1], lam)
            gradients.append(system.parameters()[KEY].grad.numpy())
        np.testing.assert_allclose(gradients[1], gradients[0], rtol=1e-12)


class ARing(unittest.TestCase):
    @comprehensive_tier("a ring of 48 elements, five runs")
    def test_its_height_and_its_radius(self):
        """The mean radius of the pressed ring. The forces of the input are
        radial and of one size, so neither change turns or scales them."""
        size = dict(height=4.0, ring_radius=11.0)

        def pressed(**changes):
            text, count = ring_in_tube(vessel=False, crimp=0.2, steps=3, **(size | changes))
            system, states = solved(text)
            (state,) = [s for s in states if abs(s.time - 1.0) < 1e-9]
            entry = system.fields.entries_of("displacement")[:count]
            X = np.asarray(system.model.mesh.nodes)[:count]
            x = X + state.u.numpy()[entry]
            r = np.hypot(x[:, 0], x[:, 1])
            slope = np.stack([x[:, 0] / r, x[:, 1] / r, 0.0 * r], axis=1) / count
            return r.mean(), system, state, entry, X, slope

        value, system, state, entry, X, slope = pressed()
        self.assertGreater(11.0 - value, 0.05)
        system.follow_node_positions()
        dJ_du = np.zeros((system.n, 3))
        dJ_du[entry] = slope
        gradient = parameter_gradient(system, state, dJ_du, dJ_dX=slope)[0][KEY]
        for name, V in (("height", X * [0, 0, 1] / 4.0), ("ring_radius", X * [1, 1, 0] / 11.0)):
            h = 1e-3 * size[name]
            up, down = (pressed(**{name: size[name] + s * h})[0] for s in (1, -1))
            np.testing.assert_allclose((gradient * V).sum(), (up - down) / (2.0 * h), rtol=RTOL, err_msg=name)


class Refusals(unittest.TestCase):
    def refused(self, text, message):
        with self.assertRaisesRegex(NotImplementedError, message):
            built(text).follow_node_positions()

    def test_what_reads_the_nodes_and_does_not_follow(self):
        plain = lambda **more: frame(BENT, (0, 0, 0.1), **more)
        self.refused(plain(analysis="DYNAMIC"), "dynamic step")
        self.refused(plain(loads='<body_load name="weight" type="const"><z>0.1</z></body_load>'), "weight.*BodyForce")
        deformation = (
            '<bc name="d" node_set="tip" type="prescribed deformation"><scale>1</scale><F>1,0,0,0,1,0,0,0,1</F></bc>'
        )
        self.refused(plain(extra=deformation), "prescribed deformation")
        self.refused(plain().replace(f'type="{TYPE}"', 'type="linear-beam"'), "Wire.*BeamDomain")
        self.refused(ring_in_tube(vessel=False, superelastic=True)[0], "law")
        self.refused(ring_in_tube(vessel=False, crimp_to=8.0)[0], "crimper|rigid cylinder")
        self.refused(ring_in_tube()[0], "Vessel")

    def test_what_was_added_after_the_array(self):
        system, states = solved(frame(BENT, (0.3, -0.4, 0.8)))
        system.follow_node_positions()
        with mock.patch.object(system, "reduction", object()):
            with self.assertRaisesRegex(NotImplementedError, "linear constraint"):
                parameter_gradient(system, states[-1], tip_seed(system, 2), dJ_dX=0.0)

    def test_an_unequal_section_where_its_axes_change(self):
        X = straight([0.0, 1.0]) + [[0, 0, 0], [-0.5, np.sqrt(0.75), 0]]
        self.refused(frame(X, (0, 0, 0.1)), "60 degrees")
        built(frame(X, (0, 0, 0.1), EQUAL)).follow_node_positions()

    def test_the_functions_that_do_not_have_it(self):
        system, states = solved(frame(BENT, (0, 0, 0.1)))
        seed = tip_seed(system, 2)
        self.assertIn("Wire.reference_position", system.parameters())
        with self.assertRaisesRegex(ValueError, "follow_node_positions"):
            parameter_gradient(system, states[-1], seed, dJ_dX=0.0)
        positions = system.follow_node_positions()
        self.assertIs(system.follow_node_positions(), positions)
        self.assertNotIn("Wire.reference_position", system.parameters())
        with self.assertRaisesRegex(ValueError, "dJ_dX.*must be given"):
            parameter_gradient(system, states[-1], seed)
        for wrong in (1.0, np.ones(3), np.ones((len(BENT), 1))):
            with self.assertRaisesRegex(ValueError, "dJ_dX has shape"):
                parameter_gradient(system, states[-1], seed, dJ_dX=wrong)
        one = [{KEY: np.ones_like(BENT)}]
        for call in (
            lambda: equilibrium_gradient(system, states[-1], seed),
            lambda: run_gradient(system, states, {-1: seed}),
            lambda: solve_on_tape(system, wp.Tape()),
            lambda: check_parameter_gradients(system, lambda u: (0.0, seed)),
            lambda: run_sensitivity(system, states, one),
            lambda: output_jacobian(system, states, one, lambda s: s.u),
            lambda: parameter_sensitivity(system, states[-1], one, local=True),
        ):
            with self.assertRaisesRegex(NotImplementedError, KEY + "|node positions"):
                call()
        positions.array.assign(BENT + 1e-3)
        for call in (
            lambda: run(system),
            lambda: equilibrate(system, states[-1]),
            lambda: parameter_gradient(system, states[-1], seed, dJ_dX=0.0),
            lambda: parameter_sensitivity(system, states[-1], one),
        ):
            with self.assertRaisesRegex(ValueError, "was changed"):
                call()

    def test_a_step_with_another_parameter_keeps_to_the_elements(self):
        """A modulus of 1000 beside a node: the step is the smaller of the two."""
        system, states = solved(frame(BENT, (0.3, -0.4, 0.8)))
        system.follow_node_positions()
        V = np.random.default_rng(4).normal(size=BENT.shape)
        modulus = np.eye(8)[1]
        both, node, young = parameter_sensitivity(
            system, states[-1], [{KEY: V, "Wire.section": modulus}, {KEY: V}, {"Wire.section": modulus}]
        )
        np.testing.assert_allclose(both, node + young, atol=1e-6 * np.abs(node).max())


if __name__ == "__main__":
    unittest.main()
