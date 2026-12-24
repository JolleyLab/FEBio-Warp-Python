# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The nodal tether (constraints/nodal_tether.py): each node of a set tied
to a displacement of its own by a spring that may fade. A crimp by
prescribed motion that is let go gradually (docs/design/beams.md, 13.6).

FEBio counterpart: none. FEBio-Warp only (docs/design/beyond_febio.md,
A40). Unverified against FEBio: the force against the formula of the
module's docstring, the runs against a cantilever's closed form and against
the same ring crimped and released by the `rigid cylinder`, the gradients
against differences of runs.

What is covered
    force       force, blocks and results against the formula: a map and a
                number as targets with a curve each, a component left free
    fade        the factor with and without `decades`, and past its end
    wire        a cantilever held at its tip and let go; for a superelastic
                one, the gradient of the tip half way through the release
                with respect to `penalty` and `target`
    refusals    settings that are not read or not valid
    ring        the elastic and the superelastic ring crimped by its geometry
                and released into a vessel: no time step fails, and from 4 it
                ends where the ring released by the cylinder does (a stored
                value); let go in one step it fails; (all tier) other crimps;
                (all tier) the gradient through crimp and release

Tolerances. Force and blocks: closed form, 1e-12. The deployed radius: the
ring's end depends weakly on its path (martensite, sliding). Against the
cylinder's: 0.002 mm lower from 4, 0.005 from 6, 0.011 from 8, where the value
held is the tether's own. Gradients: central
differences of whole runs, 1e-5. That of the penalty is taken during the
release: at its end it is 2e-10 mm per unit, and a difference of two runs
would have to agree to the last digits of the radius.
"""

import re
import unittest

import numpy as np
from support import (  # noqa: F401  (device for the module)
    DEVICE,
    all_tier,
    comprehensive_tier,
    setUpModule,
    tearDownModule,
)
from test_beam_contact import wire_over_plate
from test_ring_in_tube import Deployment, ring_in_tube

from febio_warp.analysis.choices import FEBIO_4_13, FEBIO_WARP
from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.assembly.system import SolveError, State
from febio_warp.constraints import nodal_tether
from febio_warp.io import read_feb_string
from febio_warp.sensitivity.over_steps import run_gradient

CURVE = (
    '<load_controller id="{}" type="loadcurve"><interpolate>LINEAR</interpolate><extend>CONSTANT</extend>'
    "<points>{}</points></load_controller>"
)


def curve(number, *points):
    return CURVE.format(number, "".join(f"<pt>{t},{v}</pt>" for t, v in points))


def tethered_ring(settings, crimp_to=4.0, curves="", **options):
    """The text of the ring model with a nodal tether in place of its
    crimping cylinder. The maps `to_x` and `to_y` are the displacements that
    bring each node to the radius `crimp_to` along its own radius."""
    text, count = ring_in_tube(crimp_to=crimp_to, **options)
    nodes = re.findall(r'<node id="\d+">([^<]+)</node>', text)[:count]
    X = np.array([[float(v) for v in n.split(",")] for n in nodes])
    goal = X * (crimp_to / np.hypot(X[:, 0], X[:, 1]) - 1.0)[:, None]
    maps = "".join(
        f'<NodeData name="to_{c}" node_set="ring_nodes" data_type="scalar">'
        + "".join(f'<node lid="{i + 1}">{float(v)!r}</node>' for i, v in enumerate(goal[:, k]))
        + "</NodeData>"
        for k, c in enumerate("xy")
    )
    tether = f'<constraint name="crimp" type="nodal tether" node_set="ring_nodes">{settings}</constraint>'
    text, replaced = re.subn(r'<constraint name="crimper".*?</constraint>', tether, text)
    assert replaced == 1
    text = text.replace("</MeshDomains>", f"</MeshDomains><MeshData>{maps}</MeshData>")
    return text.replace("</LoadData>", curves + "</LoadData>"), count, goal


TARGETS = '<x type="map" lc="4">to_x</x><y type="map" lc="4">to_y</y>'


class TetheredRing(Deployment):
    """The ring crimped by its geometry (time 0 to 1), held while the
    contact comes on (to 2) and released by a fading tether (to 3)."""

    def __init__(self, crimp_to=4.0, released_at=3, **options):
        text, self.count, _ = tethered_ring(
            f'<penalty lc="5">10000.0</penalty><decades>10</decades>{TARGETS}',
            crimp_to,
            curve(4, (0, 0), (1, 1)) + curve(5, (2, 1), (released_at, 0)),
            tube_E=3.0,
            steps=60,
            **options,
        )
        self.model = read_feb_string(text)
        self.system = build_system(self.model, device=DEVICE, **FEBIO_4_13)
        self.X = self.model.mesh.nodes[: self.count]
        self.entries = self.system.fields.entries_of("displacement", np.arange(self.count))
        self.results, self.states = run(self.system, keep_states=True)


class ForceTests(unittest.TestCase):
    def case(self, settings, curves=""):
        text, count, goal = tethered_ring(settings, curves=curves, vessel=False)
        system = build_system(read_feb_string(text), device=DEVICE)
        term = next(t for t in system.terms if isinstance(t, nodal_tether.NodalTether))
        return system, term, goal

    def evaluate(self, system, term, u, time):
        import warp as wp

        state = State(u=wp.array(u, dtype=wp.vec3d, device=DEVICE), time=time, dt=0.1)
        term.update(state)
        out = wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE)
        term.residual(state, None, out)
        return out.numpy(), term.linearize(state, None).vals.numpy()

    def test_force_blocks_and_results(self):
        system, term, goal = self.case(
            '<penalty lc="5">7.0</penalty><x type="map" lc="4">to_x</x><z lc="6">0.3</z>',
            curve(4, (0, 0), (1, 1)) + curve(5, (0, 1), (1, 3)) + curve(6, (0, 2), (1, 2)),
        )
        u = np.random.default_rng(3).normal(size=(system.n, 3))
        force, blocks = self.evaluate(system, term, u, 0.25)
        eps, e = 7.0 * 1.5, term.entries.numpy()
        target = np.column_stack([0.25 * goal[:, 0], np.zeros(len(e)), np.full(len(e), 0.6)])
        away = (target - u[e]) * [1.0, 0.0, 1.0]
        expected = np.zeros_like(force)
        expected[e] = eps * away
        np.testing.assert_allclose(force, expected, atol=1e-12 * abs(expected).max())
        np.testing.assert_allclose(blocks, np.tile(np.diag([eps, 0.0, eps]), (len(e), 1, 1)), rtol=1e-12)
        size = np.linalg.norm(away, axis=1)
        for key, value in (
            ("penalty", eps),
            ("distance", size.max()),
            ("force", eps * size.sum()),
            ("energy", 0.5 * eps * (size**2).sum()),
        ):
            self.assertAlmostEqual(term.results()[key] / value, 1.0, places=12, msg=key)

    def test_the_fade(self):
        """At a curve value of 1, 1/2, 1e-6, 1e-12 (round-off: the end of a
        fade by decades), 0 and -1/2."""
        curves = curve(5, (0, 1), (1, 0), (2, -1))
        times = (0.0, 0.5, 1.0 - 1e-6, 1.0 - 1e-12, 1.0, 1.5)
        for decades, expected in (
            ("", (1.0, 0.5, 1e-6, 1e-12, 0.0, 0.0)),
            ("<decades>4</decades>", (1.0, 1e-2, 10 ** (-4 * (1 - 1e-6)), 0.0, 0.0, 0.0)),
        ):
            system, term, _ = self.case(f'<penalty lc="5">2.0</penalty>{decades}<x>0.1</x>', curves)
            for time, factor in zip(times, expected, strict=True):
                with self.subTest(decades=decades, time=time):
                    _, blocks = self.evaluate(system, term, np.zeros((system.n, 3)), time)
                    np.testing.assert_allclose(blocks[:, 0, 0], 2.0 * factor, rtol=1e-12, atol=1e-15)


def difference(system, key, index, h, output):
    """The central difference of `output(states)` over whole runs, for a
    step `h` of one entry of a parameter."""
    array = system.parameters()[key]
    base = array.numpy().copy()
    values = []
    try:
        for sign in (1.0, -1.0):
            moved = base.copy()
            moved[index] += sign * h
            array.assign(moved)
            values.append(output(run(system, keep_states=True)[1]))
    finally:
        array.assign(base)
    return (values[0] - values[1]) / (2.0 * h)


HELD_TIP = (
    '<constraint name="hold" type="nodal tether" node_set="tip"><penalty lc="4">2000.0</penalty>'
    '<decades>6</decades><z lc="3">-0.5</z></constraint>'
)


def wire(tether, **options):
    """A cantilever wire under a small load at its tip that grows to the end
    (time 2), with a tether on curves that bring the target on (3, to time
    1) and fade it (4, to time 2). The system and the entry of the tip."""
    text = wire_over_plate(height=5.0, force=0.02, steps=20, min_residual=1e-20, **options)
    text = text.replace("<step_size>0.05<", "<step_size>0.1<").replace("<pt>1,1</pt>", "<pt>2,1</pt>")
    text = text.replace("</Constraints>", tether + "</Constraints>").replace(
        "</LoadData>", curve(3, (0, 0), (1, 1)) + curve(4, (1, 1), (2, 0)) + "</LoadData>"
    )
    system = build_system(read_feb_string(text), device=DEVICE, **FEBIO_WARP)
    return system, system.fields.entries_of("displacement", np.arange(11))[-1]


class WireTests(unittest.TestCase):
    def test_a_wire_held_and_let_go(self):
        """The tip of a cantilever is brought 0.5 down and let go, under a
        small load that grows to the end. It ends where the load alone holds
        it, in the time steps asked: the stiffness falls by 4 in each, so no
        step moves the tip by R_out, 0.2. While held, the tip misses the target by
        the tether's force over its penalty."""

        def tip_path(tether):
            system, tip = wire(tether)
            results, states = run(system, keep_states=True)
            return results, states, np.array([s.u.numpy()[tip] for s in states])

        _, _, free = tip_path("")
        results, states, path = tip_path(HELD_TIP)
        self.assertEqual(len(states), 21)
        held = results.states[10].contact["hold"]
        np.testing.assert_allclose(abs(path[10, 2] + 0.5), held["force"] / 2000.0, rtol=1e-6)
        self.assertLess(held["distance"], 5e-3)
        self.assertLess(free[-1, 2], -0.04)
        np.testing.assert_allclose(path[-1], free[-1], atol=1e-10)

    def test_the_gradient_during_the_release(self):
        """The tip's height at time 1.4, where eps has fallen from 2000 to
        8, by the reverse sweep over the time steps. Components of the
        target that are not given have the gradient zero."""
        system, tip = wire(HELD_TIP, superelastic=True)
        states = run(system, keep_states=True)[1]
        self.assertAlmostEqual(states[14].time, 1.4, places=9)
        weights = np.zeros((system.n, 3))
        weights[tip, 2] = 1.0
        gradients = run_gradient(system, states, {14: weights})
        height = lambda states: float(states[14].u.numpy()[tip, 2])
        for key, index, h in (("hold.penalty", (0,), 2.0), ("hold.target", (0, 2), 1e-5)):
            with self.subTest(key=key):
                expected = difference(system, key, index, h, height)
                np.testing.assert_allclose(np.asarray(gradients[key])[index], expected, rtol=1e-5)
        np.testing.assert_array_equal(np.asarray(gradients["hold.target"])[0, :2], 0.0)


class RefusalTests(unittest.TestCase):
    def report(self, settings):
        text, _, _ = tethered_ring(settings, curves=curve(5, (0, 1), (1, 0)), vessel=False)
        return inspect_model(read_feb_string(text))

    def test_what_is_refused(self):
        for settings, text in (
            ("<penalty>1</penalty>", "no target"),
            ("<x>1</x>", "no penalty"),
            ("<penalty>0</penalty><x>1</x>", "not positive"),
            ("<penalty>nan</penalty><x>1</x>", "no penalty"),
            ("<penalty>1</penalty><x>1</x><w>1</w>", "not read: w"),
            ('<penalty lc="5">1</penalty><decades>-1</decades><x>1</x>', "decades"),
            ("<penalty>1</penalty><decades>3</decades><x>1</x>", "without a load curve"),
            ('<penalty>1</penalty><x type="map">nowhere</x>', "no NodeData"),
            ('<penalty lc="5">1</penalty><decades lc="5">3</decades><x>1</x>', "a load curve on decades"),
            ('<penalty lc="99">1</penalty><x>1</x>', "no load controller with id 99"),
            ('<penalty>1</penalty><x lc="abc">1</x>', "no load controller with id abc"),
            ("<penalty>1</penalty><x>1</x><x>2</x>", "given twice: x"),
        ):
            with self.subTest(settings=settings):
                report = self.report(settings)
                self.assertFalse(report.runnable)
                self.assertIn(text, report.table())

    def test_a_node_listed_twice(self):
        text, _, _ = tethered_ring("<penalty>1</penalty><x>1</x>", vessel=False)
        text, n = re.subn(r'(<NodeSet name="ring_nodes">)', r"\g<1>1,", text)
        self.assertEqual(n, 1)
        self.assertIn("listed twice", inspect_model(read_feb_string(text)).table())

    def test_a_valid_one_is_not(self):
        report = self.report('<penalty lc="5">1</penalty><decades>3</decades><x type="map">to_x</x>')
        self.assertTrue(report.runnable, report.table())


class RingTests(unittest.TestCase):
    def assert_released(self, ring, radius):
        """In about the 60 time steps asked (61 to 63 states: the stepper
        shortens a few after one of many iterations), and none fails."""
        self.assertLess(len(ring.states), 70)
        self.assertEqual(sum(c.retries for c in ring.results.counts), 0)
        self.assertAlmostEqual(ring.states[-1].time, 3.0, places=12)
        self.assertEqual(ring.results.states[-1].contact["crimp"]["force"], 0.0)
        np.testing.assert_allclose(ring.radius(ring.states[-1]), radius, atol=0.01)

    @comprehensive_tier("crimp and release of the superelastic ring; about 10 s")
    def test_the_superelastic_ring(self):
        ring = TetheredRing(superelastic=True)
        np.testing.assert_allclose(ring.radius(ring.states[ring.at(1.0)]), 4.0, atol=0.02)
        self.assert_released(ring, 10.379)

    @comprehensive_tier("the same let go in one time step, which fails; about 8 s")
    def test_let_go_in_one_step_it_fails(self):
        """What the fade is for: the tether gone within the first time step
        of the release, as a prescribed displacement that ends."""
        with self.assertRaises(SolveError):
            TetheredRing(superelastic=True, released_at=2.0001)

    @all_tier("four more releases; about 21 s")
    def test_other_crimps_and_the_elastic_ring(self):
        for crimp_to, superelastic, radius in (
            (3.0, True, 10.379),
            (6.0, True, 10.379),
            (8.0, True, 10.389),
            (8.0, False, 10.642),
        ):
            with self.subTest(crimp_to=crimp_to, superelastic=superelastic):
                self.assert_released(TetheredRing(crimp_to, superelastic=superelastic), radius)

    @all_tier("the release with its gradient against eight more runs; about 45 s")
    def test_the_gradient_through_crimp_and_release(self):
        ring = TetheredRing(superelastic=True)
        beam = next(t for t in ring.system.terms if getattr(t, "history", False))
        gradients = run_gradient(ring.system, ring.states, {-1: ring.radius_weights()})
        for key, index, h in (
            ("Vessel.material", (0, 0), 1e-4),
            ("Ring.law", (0, beam.law.param_names.index("s_MA_s")), 1e-4),
            # 8e-5 per mm, small beside the curvature: a step of 1e-5 mm.
            ("crimp.target", (3, 0), 1.4e-6),
        ):
            with self.subTest(key=key):
                expected = ring.difference(key, index, h)
                np.testing.assert_allclose(np.asarray(gradients[key])[index], expected, rtol=1e-5)
        # The penalty: in the middle of the release (module docstring).
        k = ring.at(2.35)
        with self.subTest(key="crimp.penalty"):
            gradients = run_gradient(ring.system, ring.states, {k: ring.radius_weights(k)})
            expected = difference(ring.system, "crimp.penalty", (0,), 1.0, lambda states: ring.radius(states[k]))
            np.testing.assert_allclose(np.asarray(gradients["crimp.penalty"])[0], expected, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
