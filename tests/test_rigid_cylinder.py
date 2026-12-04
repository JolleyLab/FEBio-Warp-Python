# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The rigid cylinder (constraints/rigid_cylinder.py): nodes held inside or
outside a cylinder given by a formula, whose radius follows a load curve.
A crimping tool moved by a prescribed radius in place of crimping forces
(docs/design/beams.md, 13.4, T2).

DRAFT (crimping a frame, December 2026).

FEBio counterpart: none. FEBio-Warp only (docs/design/beyond_febio.md,
A23); the nearest in FEBio is its rigid wall (tests/test_rigid_wall.py).
Unverified against FEBio: the force and the blocks against the formulas
of the module's docstring written out in NumPy, the blocks against central
differences of the residual, gradients against differences of runs.

The cases are the ring of tests/test_ring_in_tube.py, alone (no vessel),
with the cylinder about its axis.

What is covered
    force       the gap, the force and the block of every node against the
                formulas, inside and outside, with an `offset`, a tilted
                axis off the origin, and an extent (`z_min`, `z_max`) with a
                `ramp`, in which the push along the axis acts
    tangent     the blocks are symmetric and are the derivative of the force
    curve       the radius follows its load curve, and so does `z_max`
    crimp       the elastic ring is crimped to the radius asked, the radial
                force rises as the cylinder closes and is zero once it has
                opened, and the ring returns to its shape
    gradient    of the crimped mean radius with respect to the cylinder's
                `radius`, `penalty` and `offset`, by the adjoint of the
                crimped state, against differences of runs
    refusals    settings that are not read or not valid
    history     the superelastic ring crimped by the cylinder: the reverse
                sweep through the history against differences of runs
    vessel      (all tier) the superelastic ring crimped by the cylinder
                to 4 into a vessel and released: it converges, and deploys
                where the ring crimped by forces does. The ring alone
                crimped to 3 does not converge in its release (a step jumps
                to another branch, then Newton fails); crimped to 4 it
                does, in about 800 time steps (docs/design/beams.md, 13.6)

Tolerances. Force and blocks: products of a few numbers of order 1 to 1e3,
at 1e-12 relative to the largest. Tangent: central differences with a step
of 1e-6 on a force with a corner where a node touches, at 1e-6 of the
largest block. Gradients: central differences of whole runs with a relative
step of 1e-4, compared at 1e-5 (as tests/test_ring_in_tube.py); observed
4e-11 to 1e-8 for the crimp of the superelastic ring on CPU. Crimp: the
penetration of the crowns is the force over the penalty, about 0.007 here.
"""

import unittest

import numpy as np
import warp as wp
from support import DEVICE, all_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)
from test_ring_in_tube import WIRE, Deployment, ring_in_tube

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.constraints import rigid_cylinder
from febio_warp.io import read_feb_string
from febio_warp.sensitivity.adjoint import parameter_gradient
from febio_warp.sensitivity.over_steps import run_gradient

CLOSED_FORM = 1e-12
TANGENT = 1e-6
GRADIENT = 1e-5
CRIMP_TO = 4.0


def ring_with(settings: str, node_set="ring_nodes", curves=""):
    """The ring alone with one rigid cylinder of the given settings (XML)."""
    text, count = ring_in_tube(vessel=False, crimp_to=CRIMP_TO, steps=30)
    start = text.index('<constraint name="crimper"')
    end = text.index("</constraint>", start) + len("</constraint>")
    constraint = f'<constraint name="crimper" type="rigid cylinder" node_set="{node_set}">{settings}</constraint>'
    text = text[:start] + constraint + text[end:]
    text = text.replace("</LoadData>", curves + "</LoadData>")
    return read_feb_string(text), count


def cylinder_of(system):
    return next(t for t in system.all_terms if isinstance(t, rigid_cylinder.RigidCylinder))


def window(z, z_min, z_max, ramp):
    """(w, w', w'') of the module's docstring, "extent"."""

    def fade(t):
        t = np.clip(t, 0.0, 1.0)
        inside = (t > 0.0) & (t < 1.0)
        return (
            t * t * (3.0 - 2.0 * t),
            np.where(inside, 6.0 * t * (1.0 - t), 0.0),
            np.where(inside, 6.0 - 12.0 * t, 0.0),
        )

    if ramp == 0.0:
        w = ((z >= z_min) & (z <= z_max)).astype(float)
        return w, 0.0 * w, 0.0 * w
    lo, dlo, ddlo = fade((z - z_min) / ramp)
    hi, dhi, ddhi = fade((z_max - z) / ramp)
    dlo, ddlo, dhi, ddhi = dlo / ramp, ddlo / ramp**2, -dhi / ramp, ddhi / ramp**2
    return lo * hi, dlo * hi + lo * dhi, ddlo * hi + 2.0 * dlo * dhi + lo * ddhi


class ForceTests(unittest.TestCase):
    # (name, settings, side, radius, offset, axis, point, z_min, z_max, ramp)
    CASES = (
        ("inside", "<penalty>2000.0</penalty><radius>11.1</radius><offset>0.1</offset>", 1.0, 11.1, 0.1),
        (
            "outside",
            "<penalty>2000.0</penalty><radius>10.95</radius><offset>0.05</offset><side>outside</side>",
            -1.0,
            10.95,
            0.05,
        ),
        (
            "extent",
            "<penalty>2000.0</penalty><radius>11.1</radius><offset>0.1</offset><axis>0.05,0.0,2.0</axis>"
            "<point>0.1,-0.1,0.3</point><z_min>-1.0</z_min><z_max>1.5</z_max><ramp>0.8</ramp>",
            1.0,
            11.1,
            0.1,
        ),
    )

    def setUp(self):
        self.rng = np.random.default_rng(5)

    def case(self, settings):
        model, count = ring_with(settings)
        system = build_system(model, device=DEVICE)
        cylinder = cylinder_of(system)
        state = system.state()
        state.u.assign(0.05 * self.rng.standard_normal((system.n, 3)))
        system.update(state)
        return model, system, cylinder, state

    def expected(self, model, system, cylinder, state, side, radius, offset):
        record = next(c for s in model.other_sections if s.tag == "Constraints" for c in s.children)
        a = np.asarray(record.get("axis", (0.0, 0.0, 1.0)), dtype=float).ravel()
        a = a / np.linalg.norm(a)
        point = np.asarray(record.get("point", (0.0, 0.0, 0.0)), dtype=float).ravel()
        z_min, z_max = float(record.get("z_min", -1e300)), float(record.get("z_max", 1e300))
        ramp = float(record.get("ramp", 0.0))
        entries = cylinder.entries.numpy()
        p = model.mesh.nodes[cylinder.nodes] + state.u.numpy()[entries] - point
        z = p @ a
        rho = p - z[:, None] * a
        r = np.linalg.norm(rho, axis=1)
        n = rho / r[:, None]
        g = side * (r - radius) + offset
        w, dw, ddw = window(z, z_min, z_max, ramp)
        eps, gp = 2000.0, np.maximum(g, 0.0)
        force = -(w * eps * gp * side)[:, None] * n - (dw * eps * gp**2 / 2.0)[:, None] * a
        blocks = np.zeros((len(r), 3, 3))
        aa = np.outer(a, a)
        for k in range(len(r)):
            if g[k] <= 0.0:
                continue
            nn = np.outer(n[k], n[k])
            around = np.eye(3) - aa - nn
            blocks[k] = w[k] * eps * (nn + gp[k] * side / r[k] * around)
            blocks[k] += dw[k] * eps * gp[k] * side * (np.outer(n[k], a) + np.outer(a, n[k]))
            blocks[k] += ddw[k] * eps * gp[k] ** 2 / 2.0 * aa
        return entries, g, w, dw, force, blocks

    def test_gap_force_and_blocks(self):
        for name, settings, side, radius, offset in self.CASES:
            with self.subTest(case=name):
                model, system, cylinder, state = self.case(settings)
                entries, g, w, dw, force, blocks = self.expected(model, system, cylinder, state, side, radius, offset)
                # Nodes that press and nodes that do not; for the extent,
                # nodes inside a ramp, where the push along the axis acts.
                self.assertTrue((g > 0).any() and (g < 0).any())
                if name == "extent":
                    self.assertTrue(((g > 0) & (dw != 0.0)).any() and ((g > 0) & (w == 0.0)).any())
                R = wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE)
                cylinder.residual(state, None, R)
                expected = np.zeros((system.n, 3))
                expected[entries] = force
                scale = np.abs(force).max()
                np.testing.assert_allclose(R.numpy(), expected, atol=CLOSED_FORM * scale)
                cylinder.linearize(state, None, True)
                np.testing.assert_allclose(cylinder.vals.numpy(), blocks, atol=CLOSED_FORM * np.abs(blocks).max())
                np.testing.assert_array_equal(cylinder.rows.numpy(), entries)
                np.testing.assert_array_equal(cylinder.cols.numpy(), entries)
                result = cylinder.results()
                np.testing.assert_allclose(result["gap"], g.max(), rtol=CLOSED_FORM)
                np.testing.assert_allclose(result["force"], (w * 2000.0 * np.maximum(g, 0.0)).sum(), rtol=CLOSED_FORM)
                self.assertEqual(result["nodes"], int(((g > 0) & (w > 0)).sum()))

    def test_blocks_are_symmetric_and_the_derivative_of_the_force(self):
        for name, settings, *_ in self.CASES:
            with self.subTest(case=name):
                _, system, cylinder, state = self.case(settings)
                cylinder.linearize(state, None, True)
                blocks = cylinder.vals.numpy().copy()
                np.testing.assert_allclose(blocks, blocks.transpose(0, 2, 1), atol=CLOSED_FORM * np.abs(blocks).max())
                u0 = state.u.numpy().copy()
                h = 1e-6

                def force(u):
                    state.u.assign(u)
                    R = wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE)
                    cylinder.residual(state, None, R)
                    return R.numpy()

                for k, e in enumerate(cylinder.entries.numpy()):
                    for c in range(3):
                        du = np.zeros_like(u0)
                        du[e, c] = h
                        column = -(force(u0 + du) - force(u0 - du))[e] / (2 * h)
                        np.testing.assert_allclose(column, blocks[k][:, c], atol=TANGENT * abs(blocks).max())

    def test_the_radius_and_an_end_follow_their_curves(self):
        curves = (
            '<load_controller id="4" type="loadcurve"><interpolate>LINEAR</interpolate><extend>CONSTANT</extend>'
            "<points><pt>0,1</pt><pt>3,-0.5</pt></points></load_controller>"
        )
        model, _ = ring_with(
            '<penalty>2000.0</penalty><radius lc="3">1.0</radius><z_max lc="4">2.0</z_max>', curves=curves
        )
        system = build_system(model, device=DEVICE)
        cylinder = cylinder_of(system)
        state = system.state()
        for time, radius, z_max in (
            (0.0, 11.25, 2.0),
            (0.5, 0.5 * (11.25 + CRIMP_TO), 1.5),
            (2.5, 0.5 * (CRIMP_TO + 12.5), -0.5),
        ):
            state.time = time
            system.update(state)
            np.testing.assert_allclose(cylinder.current_radius(), radius, rtol=1e-14)
            np.testing.assert_allclose(cylinder.z_max, z_max, rtol=1e-14)


class CrimpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = Deployment(vessel=False, crimp_to=CRIMP_TO, steps=30)
        cls.cylinder = cylinder_of(cls.d.system)

    def test_the_ring_is_crimped_and_returns(self):
        d = self.d
        report = inspect_model(d.model)
        self.assertTrue(report.runnable, report.table())
        self.assertIn("FEBio-Warp only: a cylinder as a formula", report.table())
        crimped = d.states[d.at(1.0)]
        self.assertAlmostEqual(crimped.time, 1.0, places=12)
        x = d.positions(crimped)
        # The crowns are through the cylinder by their force over the
        # penalty, which is the largest gap.
        outer = np.hypot(x[:, 0], x[:, 1]).max() + WIRE
        crimper = d.results.states[d.at(1.0)].contact["crimper"]
        self.assertTrue(CRIMP_TO < outer < CRIMP_TO + 0.01, outer)
        np.testing.assert_allclose(outer - CRIMP_TO, crimper["gap"], rtol=1e-10)
        # The radial force rises while the cylinder closes, and is zero once
        # it has opened past the ring.
        closing = [s for s in d.results.states if 0.2 <= s.time <= 1.0 + 1e-12]
        force = [s.contact["crimper"]["force"] for s in closing]
        self.assertTrue(np.all(np.diff(force) > 0.0), force)
        radii = [s.contact["crimper"]["radius"] for s in closing]
        self.assertTrue(np.all(np.diff(radii) < 0.0))
        last = d.results.states[-1].contact["crimper"]
        self.assertEqual((last["nodes"], last["force"]), (0, 0.0))
        np.testing.assert_allclose(last["radius"], 12.5, rtol=1e-14)
        # Elastic: the ring returns to its shape.
        np.testing.assert_allclose(d.positions(d.states[-1]), d.X, atol=1e-6)

    def test_the_gradient_of_the_crimped_radius(self):
        """The ring is elastic and frictionless and the steps are static, so
        the crimped state stands alone: the adjoint of that state."""
        d = self.d
        k = d.at(1.0)
        x = d.positions(d.states[k])
        r = np.hypot(x[:, 0], x[:, 1])
        weights = np.zeros((d.system.n, 3))
        weights[d.entries, 0] = x[:, 0] / r / d.count
        weights[d.entries, 1] = x[:, 1] / r / d.count
        gradients, _ = parameter_gradient(d.system, d.states[k], weights)
        for key in ("crimper.radius", "crimper.penalty", "crimper.offset"):
            array = d.system.parameters()[key]
            base = array.numpy().copy()
            h = 1e-4 * abs(base[0])
            values = []
            try:
                for sign in (1.0, -1.0):
                    array.assign(base + sign * h)
                    states = run(d.system, keep_states=True)[1]
                    at = int(np.argmin([abs(s.time - 1.0) for s in states]))
                    self.assertAlmostEqual(states[at].time, 1.0, places=12)
                    values.append(d.radius(states[at]))
            finally:
                array.assign(base)
            expected = (values[0] - values[1]) / (2.0 * h)
            np.testing.assert_allclose(np.asarray(gradients[key])[0], expected, rtol=GRADIENT, err_msg=key)
        # The ring follows the cylinder; a thicker offset holds it smaller.
        self.assertGreater(np.asarray(gradients["crimper.radius"])[0], 0.0)
        self.assertLess(np.asarray(gradients["crimper.offset"])[0], 0.0)


class RefusalTests(unittest.TestCase):
    def refused(self, settings, text, node_set="ring_nodes"):
        model, _ = ring_with(settings, node_set=node_set)
        report = inspect_model(model)
        self.assertFalse(report.runnable)
        self.assertIn(text, report.table())

    def test_what_is_refused(self):
        self.refused(
            "<penalty>1.0</penalty><radius>4.0</radius><friction>0.1</friction>", "setting(s) not read: friction"
        )
        self.refused("<radius>4.0</radius>", "no penalty")
        self.refused("<penalty>1.0</penalty><radius>0.0</radius>", "no radius, or one that is not positive")
        self.refused("<penalty>1.0</penalty><radius>4.0</radius><axis>0,0,0</axis>", "the axis is zero")
        self.refused("<penalty>1.0</penalty><radius>4.0</radius><side>between</side>", "side 'between'")
        self.refused("<penalty>1.0</penalty><radius>4.0</radius><ramp>-1</ramp>", "a negative ramp or offset")
        self.refused("<penalty>1.0</penalty><radius>4.0</radius>", "not found or empty", node_set="nowhere")

    def test_a_valid_one_is_not(self):
        model, _ = ring_with("<penalty>1.0</penalty><radius>4.0</radius><side>Outside</side>")
        report = inspect_model(model)
        self.assertTrue(report.runnable, report.table())


class SuperelasticCrimpTests(unittest.TestCase):
    def test_the_sweep_through_the_history_of_a_crimp(self):
        """The superelastic ring alone crimped to 6 (time 0 to 1, its fibers
        fully transformed): the reverse sweep through the history, with the
        cylinder, against differences of runs, for the cylinder's radius
        and penalty and the law's forward start stress."""
        text, count = ring_in_tube(vessel=False, crimp_to=6.0, steps=60, superelastic=True)
        model = read_feb_string(text.replace("<time_steps>60</time_steps>", "<time_steps>20</time_steps>"))
        system = build_system(model, device=DEVICE)
        X = model.mesh.nodes[:count]
        entries = system.fields.entries_of("displacement", np.arange(count))

        def radius(state):
            x = X + state.u.numpy()[entries]
            return float(np.hypot(x[:, 0], x[:, 1]).mean())

        states = run(system, keep_states=True)[1]
        self.assertAlmostEqual(states[-1].time, 1.0, places=12)
        beam = next(t for t in system.terms if getattr(t, "history", False))
        self.assertEqual(beam.fiber_state(states[-1])[..., 0].max(), 1.0)
        x = X + states[-1].u.numpy()[entries]
        r = np.hypot(x[:, 0], x[:, 1])
        weights = np.zeros((system.n, 3))
        weights[entries, 0] = x[:, 0] / r / count
        weights[entries, 1] = x[:, 1] / r / count
        gradients = run_gradient(system, states, {-1: weights})
        names = beam.law.param_names
        for key, index in (
            ("crimper.radius", (0,)),
            ("crimper.penalty", (0,)),
            ("Ring.law", (0, names.index("s_AM_s"))),
        ):
            array = system.parameters()[key]
            base = array.numpy().copy()
            h = 1e-4 * abs(base[index])
            values = []
            try:
                for sign in (1.0, -1.0):
                    moved = base.copy()
                    moved[index] += sign * h
                    array.assign(moved)
                    values.append(radius(run(system, keep_states=True)[1][-1]))
            finally:
                array.assign(base)
            expected = (values[0] - values[1]) / (2.0 * h)
            np.testing.assert_allclose(
                np.asarray(gradients[key])[index], expected, rtol=GRADIENT, err_msg=f"{key}{index}"
            )


class VesselTests(unittest.TestCase):
    @all_tier("the superelastic ring crimped by the cylinder into a vessel; about 17 min on a Quadro RTX 8000")
    def test_the_superelastic_ring_crimped_by_the_cylinder(self):
        """Crimped to 4 and released into the vessel of modulus 3: the run
        converges, and the ring deploys where the ring crimped by forces
        does (10.379, docs/design/beams.md, 13.5; this run gave 10.3781 on
        a GPU). The release takes about 800 time steps, so the gradient
        here is held by its sign only; the sweep with the cylinder is held
        against differences on the crimp (SuperelasticCrimpTests)."""
        d = Deployment(crimp_to=CRIMP_TO, tube_E=3.0, steps=60, superelastic=True)
        beam = next(t for t in d.system.terms if getattr(t, "history", False))
        self.assertAlmostEqual(d.states[-1].time, 3.0, places=12)
        self.assertEqual(beam.fiber_state(d.states[d.at(1.0)])[..., 0].max(), 1.0)
        np.testing.assert_allclose(d.radius(d.states[-1]), 10.379, atol=0.005)
        self.assertEqual(d.results.states[-1].contact["crimper"]["nodes"], 0)
        gradients = run_gradient(d.system, d.states, {-1: d.radius_weights()})
        self.assertLess(np.asarray(gradients["Vessel.material"])[0, 0], 0.0)


if __name__ == "__main__":
    unittest.main()
