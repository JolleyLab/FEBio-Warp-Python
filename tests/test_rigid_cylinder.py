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
    centreline  a tube about a polyline (`centreline`): a centreline of two
                points is the straight cylinder; force and blocks against
                the formulas on segments and at vertices, in ramps; the
                blocks are the derivative of the force; a node on the
                inner side of a vertex either side of the bisector, the
                jump of the force (2 sin(theta / 2)) and of w in a ramp
                (w' r theta); the tape's derivative of the residual with
                respect to the points; the elastic ring crimped in a tube
                about an arc of radius of curvature 5 times the open radius
                and returning to its shape; the gradient of its crimped
                radius for the radius and for points of the centreline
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

from febio_warp.analysis.choices import FEBIO_4_13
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


# -- about a centreline (T0, T1 of the crimp about a centreline) ------------------

#: Radius of curvature of the arc of the ring's tube: 5 times the open radius.
ARC = 5.0 * 11.25


def pts(points) -> str:
    """<centreline> of points."""
    return (
        "<centreline>"
        + "".join("<pt>" + ",".join(repr(float(v)) for v in q) + "</pt>" for q in points)
        + "</centreline>"
    )


def arc(spacing, half_length=30.0, rho=ARC):
    """A circular arc through the origin, tangent to z there, bending toward +x
    with radius of curvature rho, sampled every `spacing` of arc length."""
    phi = np.linspace(-half_length / rho, half_length / rho, int(round(2.0 * half_length / spacing)) + 1)
    return np.stack([rho * (1.0 - np.cos(phi)), 0.0 * phi, rho * np.sin(phi)], axis=1)


def on_line(x, points, point):
    """(s, r, n, a, segment, t) of nodes x about a centreline, in NumPy from the
    module's docstring ("About a centreline")."""
    Q = rigid_cylinder.extend(points)
    j, t, r = rigid_cylinder.closest_on_polyline(x, Q)
    L = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    S = np.r_[0.0, np.cumsum(L)]
    j0, t0, _ = rigid_cylinder.closest_on_polyline(point, Q)
    s0 = S[j0[0]] + t0[0] * L[j0[0]]
    d = Q[j + 1] - Q[j]
    c = Q[j] + t[:, None] * d
    a = np.where(((t > 0.0) & (t < 1.0))[:, None], d / L[j][:, None], 0.0)
    s = S[j] + t * L[j] - s0
    n = (x - c) / r[:, None]
    return s, r, n, a, j, t


def expected_line(x, points, point, eps, radius, offset, side, z_min, z_max, ramp):
    """Force and blocks of nodes at x (module docstring, with z -> s)."""
    s, r, n, a, j, t = on_line(x, points, point)
    g = side * (r - radius) + offset
    w, dw, ddw = window(s, z_min, z_max, ramp)
    gp = np.maximum(g, 0.0)
    force = -(w * eps * gp * side)[:, None] * n - (dw * eps * gp**2 / 2.0)[:, None] * a
    blocks = np.zeros((len(r), 3, 3))
    for k in range(len(r)):
        if g[k] <= 0.0:
            continue
        nn, aa = np.outer(n[k], n[k]), np.outer(a[k], a[k])
        blocks[k] = w[k] * eps * (nn + gp[k] * side / r[k] * (np.eye(3) - aa - nn))
        blocks[k] += dw[k] * eps * gp[k] * side * (np.outer(n[k], a[k]) + np.outer(a[k], n[k]))
        blocks[k] += ddw[k] * eps * gp[k] ** 2 / 2.0 * aa
    return dict(s=s, r=r, g=g, w=w, dw=dw, t=t, force=force, blocks=blocks)


class CentrelineForceTests(unittest.TestCase):
    """T0: force and blocks of the tube about a centreline, on the ring's
    nodes (all of them, or one) placed by a displacement."""

    POINT = (0.2, 0.1, 0.4)

    def setUp(self):
        self.rng = np.random.default_rng(7)

    def case(self, settings, node_set="ring_nodes", u=None):
        model, count = ring_with(settings, node_set=node_set)
        system = build_system(model, device=DEVICE)
        cylinder = cylinder_of(system)
        state = system.state()
        state.u.assign(0.05 * self.rng.standard_normal((system.n, 3)) if u is None else u)
        system.update(state)
        return model, system, cylinder, state

    def positions(self, model, cylinder, state):
        return model.mesh.nodes[cylinder.nodes] + state.u.numpy()[cylinder.entries.numpy()]

    def forces(self, system, cylinder, state):
        R = wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE)
        cylinder.residual(state, None, R)
        cylinder.linearize(state, None, True)
        return R.numpy()[cylinder.entries.numpy()], cylinder.vals.numpy().copy()

    def test_two_points_are_the_straight_cylinder(self):
        """A centreline of two points along a tilted axis gives the straight
        cylinder's force, blocks and results, with an extent and ramps."""
        a = np.array([0.05, 0.0, 2.0])
        a /= np.linalg.norm(a)
        point = np.array([0.1, -0.1, 0.3])
        common = "<penalty>2000.0</penalty><radius>11.1</radius><offset>0.1</offset><point>0.1,-0.1,0.3</point>"
        common += "<z_min>-1.0</z_min><z_max>1.5</z_max><ramp>0.8</ramp>"
        out = []
        for settings in (common + "<axis>0.05,0.0,2.0</axis>", common + pts([point - 3.0 * a, point + 5.0 * a])):
            self.rng = np.random.default_rng(7)
            model, system, cylinder, state = self.case(settings)
            out.append((*self.forces(system, cylinder, state), cylinder.results()))
        (F1, K1, r1), (F2, K2, r2) = out
        np.testing.assert_allclose(F2, F1, atol=CLOSED_FORM * np.abs(F1).max())
        np.testing.assert_allclose(K2, K1, atol=CLOSED_FORM * np.abs(K1).max())
        for key in ("nodes", "force", "energy", "gap"):
            np.testing.assert_allclose(r2[key], r1[key], rtol=CLOSED_FORM, err_msg=key)

    def coarse(self, extra=""):
        """The ring in a tube about a coarse arc (2 apart, so that nodes on the
        outer side of a bend see a vertex), with an extent in s and ramps."""
        line = arc(2.0, half_length=20.0)
        settings = (
            f"<penalty>2000.0</penalty><radius>11.05</radius><offset>0.1</offset>"
            f"<point>{','.join(map(str, self.POINT))}</point>{pts(line)}{extra}"
        )
        return line, settings

    def test_force_and_blocks_against_the_formulas(self):
        """On segments and at vertices (a = 0), inside the tube's ramps and
        outside its extent."""
        line, settings = self.coarse("<z_min>-1.2</z_min><z_max>1.0</z_max><ramp>0.9</ramp>")
        model, system, cylinder, state = self.case(settings)
        x = self.positions(model, cylinder, state)
        e = expected_line(x, line, np.array(self.POINT), 2000.0, 11.05, 0.1, 1.0, -1.2, 1.0, 0.9)
        pressing = e["g"] > 0.0
        at_vertex = (e["t"] == 0.0) | (e["t"] == 1.0)
        self.assertTrue((pressing & at_vertex & (e["w"] > 0)).any() and (pressing & ~at_vertex).any())
        self.assertTrue((pressing & (e["dw"] != 0.0)).any() and (pressing & (e["w"] == 0.0)).any())
        self.assertTrue((~pressing).any())
        F, K = self.forces(system, cylinder, state)
        np.testing.assert_allclose(F, e["force"], atol=CLOSED_FORM * np.abs(e["force"]).max())
        np.testing.assert_allclose(K, e["blocks"], atol=CLOSED_FORM * np.abs(e["blocks"]).max())
        result = cylinder.results()
        np.testing.assert_allclose(result["gap"], e["g"].max(), rtol=CLOSED_FORM)
        np.testing.assert_allclose(result["force"], (e["w"] * 2000.0 * np.maximum(e["g"], 0.0)).sum(), rtol=CLOSED_FORM)

    def test_blocks_are_symmetric_and_the_derivative_of_the_force(self):
        """On both sides of the bend, at vertices and inside a ramp; no node
        is within the step of a change of its closest segment."""
        line, settings = self.coarse("<z_min>-1.2</z_min><z_max>1.0</z_max><ramp>0.9</ramp>")
        model, system, cylinder, state = self.case(settings)
        x = self.positions(model, cylinder, state)
        Q = rigid_cylinder.extend(line)
        F, K = self.forces(system, cylinder, state)
        np.testing.assert_allclose(K, K.transpose(0, 2, 1), atol=CLOSED_FORM * np.abs(K).max())
        u0 = state.u.numpy().copy()
        entries = cylinder.entries.numpy()
        h = 1e-6
        j = rigid_cylinder.closest_on_polyline(x, Q)[0]
        for k, e in enumerate(entries):
            for c in range(3):
                columns = []
                for sign in (1.0, -1.0):
                    du = np.zeros_like(u0)
                    du[e, c] = sign * h
                    state.u.assign(u0 + du)
                    moved = rigid_cylinder.closest_on_polyline(x[k] + du[e], Q)[0][0]
                    self.assertEqual(moved, j[k])
                    columns.append(self.forces(system, cylinder, state)[0][k])
                column = -(columns[0] - columns[1]) / (2 * h)
                np.testing.assert_allclose(column, K[k][:, c], atol=TANGENT * np.abs(K).max())
        state.u.assign(u0)

    def one_node(self, settings, x):
        """Node 1 of the ring alone, placed at x."""
        model, count = ring_with(settings, node_set="at_0")
        system = build_system(model, device=DEVICE)
        cylinder = cylinder_of(system)
        state = system.state()
        u = np.zeros((system.n, 3))
        u[cylinder.entries.numpy()[0]] = x - model.mesh.nodes[0]
        state.u.assign(u)
        system.update(state)
        return self.forces(system, cylinder, state)[0][0], cylinder

    def test_the_jump_on_the_inner_side_of_a_vertex(self):
        """A node on the inner side of a vertex that turns by theta, either
        side of the bisector: the force turns by theta (a jump of
        2 sin(theta / 2) of its size), and s jumps by 2 r tan(theta / 2), so
        inside a ramp w jumps with it (module docstring)."""
        theta = 0.25 / ARC  # a curve of radius of curvature ARC resampled every 0.25
        vertex = np.zeros(3)
        line = [
            vertex - 5.0 * np.array([0.0, 0.0, 1.0]),
            vertex,
            vertex + 5.0 * np.array([np.sin(theta), 0.0, np.cos(theta)]),
        ]
        bisector = np.array([np.cos(theta / 2.0), 0.0, -np.sin(theta / 2.0)])  # into the bend
        along = np.array([np.sin(theta / 2.0), 0.0, np.cos(theta / 2.0)])
        dist, R = 4.3, 4.0
        for name, extent in (("no extent", ""), ("in a ramp", "<z_min>-1.0</z_min><ramp>1.5</ramp>")):
            with self.subTest(case=name):
                settings = f"<penalty>2000.0</penalty><radius>{R}</radius><point>0,0,0</point>{pts(line)}{extent}"
                F = {}
                for sign in (1.0, -1.0):
                    x = vertex + dist * bisector + sign * 1e-9 * along
                    F[sign], cylinder = self.one_node(settings, x)
                    j = rigid_cylinder.closest_on_polyline(x, rigid_cylinder.extend(np.array(line)))[0][0]
                    self.assertEqual(j, 2 if sign > 0 else 1)  # the second segment ahead, the first behind
                r = dist * np.cos(theta / 2.0)
                z_min, ramp = (-1.0, 1.5) if extent else (-1e300, 0.0)
                for sign in (1.0, -1.0):
                    x = vertex + dist * bisector + sign * 1e-9 * along
                    e = expected_line(x[None], np.array(line), vertex, 2000.0, R, 0.0, 1.0, z_min, 1e300, ramp)
                    np.testing.assert_allclose(F[sign], e["force"][0], atol=1e-12 * np.linalg.norm(F[sign]))
                # s either side: the projections ahead of and behind the vertex.
                s = np.array([r * np.tan(theta / 2.0), -r * np.tan(theta / 2.0)])
                w, dw, _ = window(s, z_min, 1e300, ramp)
                if not extent:
                    turn = np.arccos(F[1.0] @ F[-1.0] / np.linalg.norm(F[1.0]) / np.linalg.norm(F[-1.0]))
                    np.testing.assert_allclose(turn, theta, rtol=1e-5)
                    jump = np.linalg.norm(F[1.0] - F[-1.0]) / np.linalg.norm(F[1.0])
                    np.testing.assert_allclose(jump, 2.0 * np.sin(theta / 2.0), rtol=1e-5)
                else:
                    # w jumps by w' r theta to first order: s by 2 r tan(theta / 2).
                    np.testing.assert_allclose(w[0] - w[1], dw.mean() * r * theta, rtol=1e-3)
                    self.assertGreater(w[0] - w[1], 0.0)

    def test_the_gradient_of_one_node_force_with_respect_to_a_point(self):
        """dR/d(centreline) of one pressing node inside a ramp, by the tape,
        against central differences of the residual: the arc lengths and the
        origin of s are formed from the points on the tape."""
        line = arc(1.0, half_length=6.0)
        settings = f"<penalty>2000.0</penalty><radius>10.0</radius><point>0,0,0.3</point><z_min>-3.0</z_min><ramp>3.0</ramp>{pts(line)}"
        model, count = ring_with(settings, node_set="at_0")
        system = build_system(model, device=DEVICE)
        cylinder = cylinder_of(system)
        state = system.state()
        system.update(state)
        e = cylinder.entries.numpy()[0]
        x = model.mesh.nodes[0]
        j = rigid_cylinder.closest_on_polyline(x, rigid_cylinder.extend(line))[0][0]
        weights = np.zeros((system.n, 3))
        weights[e] = (0.3, -0.7, 1.1)
        lam = wp.array(weights, dtype=wp.vec3d, device=DEVICE)
        tape = wp.Tape()
        with tape:
            system.update(state)
            R = system.residual(state, requires_grad=True)
        tape.backward(grads={R: lam})
        grad = cylinder.centreline.grad.numpy().copy()
        tape.zero()
        P = line.copy()
        h = 1e-6
        checked = 0
        for i in (j - 1, j, 0, 1, len(line) - 1):  # the segment's ends (Q is P shifted by one), the ends
            for c in range(3):
                values = []
                for sign in (1.0, -1.0):
                    moved = P.copy()
                    moved[i, c] += sign * h
                    cylinder.centreline.assign(moved)
                    system.update(state)
                    values.append(float((system.residual(state).numpy()[e] * weights[e]).sum()))
                cylinder.centreline.assign(P)
                expected = (values[0] - values[1]) / (2.0 * h)
                np.testing.assert_allclose(
                    grad[i, c], expected, atol=1e-6 * max(1.0, abs(expected)), err_msg=f"{i},{c}"
                )
                checked += abs(expected) > 1e-3
        self.assertGreater(checked, 3)

    def test_resampled_centreline(self):
        """resample_centreline: on the curve, no step longer than asked."""
        coarse = arc(6.0)
        fine = rigid_cylinder.resample_centreline(coarse, 0.25)
        self.assertLessEqual(np.linalg.norm(np.diff(fine, axis=0), axis=1).max(), 0.25 * (1 + 1e-12))
        off = np.abs(np.hypot(fine[:, 0] - ARC, fine[:, 2]) - ARC).max()
        self.assertLess(off, 1e-3)
        np.testing.assert_array_equal(rigid_cylinder.resample_centreline(coarse[:2]), coarse[:2])

    def test_what_is_refused(self):
        refused = RefusalTests.refused
        refused(
            self,
            "<penalty>1.0</penalty><radius>4.0</radius><centreline><pt>0,0,0</pt></centreline>",
            "not at least two",
        )
        refused(
            self,
            "<penalty>1.0</penalty><radius>4.0</radius><centreline><pt>0,0,0</pt><pt>0,0,0</pt></centreline>",
            "coincide",
        )
        refused(
            self,
            "<penalty>1.0</penalty><radius>4.0</radius><axis>0,0,1</axis><centreline><pt>0,0,0</pt><pt>0,0,1</pt></centreline>",
            "both an axis and a centreline",
        )


class CentrelineCrimpTests(unittest.TestCase):
    """T1: the elastic ring crimped by a tube about a circular arc of radius
    of curvature 5 times the open radius, curved from the start, resampled
    every 0.25; and the gradients of the crimped radius."""

    @classmethod
    def setUpClass(cls):
        line = rigid_cylinder.resample_centreline(arc(3.0), rigid_cylinder.SPACING)
        cls.line = line
        text, cls.count = ring_in_tube(vessel=False, crimp_to=CRIMP_TO, steps=30)
        start = text.index('<constraint name="crimper"')
        end = text.index("</constraint>", start) + len("</constraint>")
        constraint = (
            '<constraint name="crimper" type="rigid cylinder" node_set="ring_nodes"><penalty>2000.0</penalty>'
            f'<radius lc="3">1.0</radius><offset>{WIRE!r}</offset>{pts(line)}</constraint>'
        )
        text = text[:start] + constraint + text[end:]
        # Open a little wider than the ring at time 0: about the arc the ring's
        # nodes are up to 0.07 further from the axis than from the ring's own axis.
        text = text.replace(f"<pt>0,{float(11.0 + WIRE)!r}</pt>", "<pt>0,11.4</pt>")
        cls.model = read_feb_string(text)
        cls.system = build_system(cls.model, device=DEVICE, **FEBIO_4_13)
        cls.X = cls.model.mesh.nodes[: cls.count]
        cls.entries = cls.system.fields.entries_of("displacement", np.arange(cls.count))
        cls.log = []
        cls.results, cls.states = run(
            cls.system, log=lambda *m: cls.log.append(" ".join(map(str, m))), keep_states=True
        )
        cls.cylinder = cylinder_of(cls.system)

    def at(self, time):
        return int(np.argmin([abs(s.time - time) for s in self.states]))

    def positions(self, state):
        return self.X + state.u.numpy()[self.entries]

    def test_the_ring_is_crimped_and_returns(self):
        # Not held here: "no failed time step". Time steps fail and are retried
        # where the ring leaves the tube in the release, at about t 2.85: 5
        # about the arc, 3 with min_residual 1e-10, and 11 with the straight
        # cylinder on the same ring at the same moment, so a defect of this
        # ring's release, not of the centreline (docs/design/beams.md, 13.6).
        self.failed = [m for m in self.log if "failed" in m]
        self.assertAlmostEqual(self.states[-1].time, 3.0, places=12)
        crimped = self.states[self.at(1.0)]
        x = self.positions(crimped)
        _, r, *_ = on_line(x, self.line, np.zeros(3))
        crimper = self.results.states[self.at(1.0)].contact["crimper"]
        np.testing.assert_allclose((r + WIRE).max() - CRIMP_TO, crimper["gap"], rtol=1e-10)
        self.assertTrue(0.0 < crimper["gap"] < 0.01, crimper["gap"])
        last = self.results.states[-1].contact["crimper"]
        self.assertEqual((last["nodes"], last["force"]), (0, 0.0))
        # The ring returns to its shape. Its holds (test_ring_in_tube.py) leave
        # one rigid motion free, a rotation about z with the translation that
        # keeps node 1 at y = 0 and the node at 90 degrees at x = 0; the tube
        # about the arc, not symmetric about the ring, moves it along that
        # motion (0.02 here), and nothing brings it back once the ring is free
        # (probably also why time steps fail as the ring leaves the tube,
        # straight or about the arc). So the shape, less a rigid motion.
        x = self.positions(self.states[-1])
        p, q = x - x.mean(0), self.X - self.X.mean(0)
        U, _, Vt = np.linalg.svd(p.T @ q)
        D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
        np.testing.assert_allclose(p @ (U @ D @ Vt), q, atol=1e-6)

    def test_the_gradient_of_the_crimped_radius(self):
        """The adjoint of the crimped state, for the radius and for points
        of the centreline near the ring, against differences of runs."""
        k = self.at(1.0)
        x = self.positions(self.states[k])
        r = np.hypot(x[:, 0], x[:, 1])
        weights = np.zeros((self.system.n, 3))
        weights[self.entries, 0] = x[:, 0] / r / self.count
        weights[self.entries, 1] = x[:, 1] / r / self.count
        gradients, _ = parameter_gradient(self.system, self.states[k], weights)
        middle = int(np.argmin(np.abs(self.line[:, 2])))

        def mean_radius(states):
            at = int(np.argmin([abs(s.time - 1.0) for s in states]))
            self.assertAlmostEqual(states[at].time, 1.0, places=12)
            y = self.positions(states[at])
            return float(np.hypot(y[:, 0], y[:, 1]).mean())

        for key, index, h in (
            ("crimper.radius", (0,), 1e-4),
            ("crimper.centreline", (middle, 0), 1e-4),
            ("crimper.centreline", (middle + 3, 0), 1e-4),
        ):
            array = self.system.parameters()[key]
            base = array.numpy().copy()
            values = []
            try:
                for sign in (1.0, -1.0):
                    moved = base.copy()
                    moved[index] += sign * h
                    array.assign(moved)
                    values.append(mean_radius(run(self.system, keep_states=True)[1]))
            finally:
                array.assign(base)
            expected = (values[0] - values[1]) / (2.0 * h)
            got = np.asarray(gradients[key])[index]
            np.testing.assert_allclose(got, expected, rtol=GRADIENT, atol=1e-8, err_msg=f"{key}{index}")
        self.assertGreater(np.asarray(gradients["crimper.radius"])[0], 0.0)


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
