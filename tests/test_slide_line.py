# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The slide-line constraint (constraints/slide_line.py).

DRAFT (shape enforcement, November 2026). What is covered:

    force       against an independent NumPy evaluation of the formulas of
                FESlideLineConstraint (closest point over all segments, gap,
                weights, force on the node and on the segment), at a state
                where some nodes project inside a segment and some at an end
    tangent     the exact tangent against central differences of the
                residual, with the secondary line free to move; its
                symmetry; where FEBio's stiffness equals it and where not
    FEBio       `sl_fixed_curve` and `sl_moving_curve` of
                references/small_problems against FEBio 4.13.0 (source build
                at e4df3f8): displacement of all 67 nodes and stress of the
                36 leaflet elements at every step, and FEBio's iteration
                counts when its stiffness is used
    gradient    the adjoint gradient of an output with respect to the
                penalty against central differences
    coverage    the report; seg_up and a laugon other than PENALTY and AUGLAG are
                refused (AUGLAG: tests/test_slide_line_auglag.py)

Measured, CPU and CUDA: with the stiffness of FEBio 4.13.0
(tangent "febio-4.13") the displacement agrees to 4e-12 and the iteration
counts are FEBio's (105 and 111). With the exact tangent the same solution
is reached to 1.5e-9 (FEBio 4.13.0 stops at dtol = 1e-7 on a linearly
converging iteration) in 47 iterations.

FEBio's commit e71ed38 (develop, December 1, 2026) replaced its stiffness
with the linearization of the force. FEBio at that commit (a source build;
not a stored reference) takes the iterations of the exact tangent here:
47 on `sl_fixed_curve` and on `sl_moving_curve`, the same in every step,
and 47 against 48 on `sl_smooth_step`, where one step ends an iteration
sooner on a residual norm at round-off beside min_residual. Its
displacements agree with the exact tangent's to 4e-12, and with a penalty
of 8, where 4.13.0 fails, it completes in 45 iterations, as here.
"""

import copy
import hashlib
import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.constraints.slide_line import SlideLine
from febio_warp.io import read_feb

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def record(ref, name):
    rec = next(r for r in ref["records"] if name in r["data"])
    return rec["items"], np.array(rec["values"]), rec["data"]


def slide_line(system) -> SlideLine:
    return next(t for t in system.terms if isinstance(t, SlideLine))


def constraint(model):
    section = next(s for s in model.other_sections if s.tag == "Constraints")
    return section.children[0]


def perturbed_state(system, model, seed=3, size=0.4):
    """A state with every node moved a little, so that the lines are in
    general position: projections inside segments and at both ends."""
    rng = np.random.default_rng(seed)
    state = system.state()
    state.time = 0.7  # the penalty curve is 0.7 there
    state.u.assign(size * rng.standard_normal((system.n, 3)))
    return state


def term_residual(system, term, u, time=0.7):
    state = system.state()
    state.time = time
    state.u.assign(u)
    term.update(state)
    out = wp.zeros(system.n, dtype=wp.vec3d, device=system.device)
    term.residual(state, None, out)
    return out.numpy()


def dense(term, exact):
    rows, cols, vals = (a.numpy() for a in term.blocks(exact))
    K = np.zeros((3 * term.n, 3 * term.n))
    for r, c, v in zip(rows, cols, vals):
        K[3 * r : 3 * r + 3, 3 * c : 3 * c + 3] += v
    return K


class ForceTests(unittest.TestCase):
    def test_force_matches_the_formulas_of_febio(self):
        _, model = load("sl_moving_curve")
        system = build_system(model, device=DEVICE)
        term = slide_line(system)
        state = perturbed_state(system, model)
        u = state.u.numpy()
        entry = system.fields.entries_of("displacement")
        x = model.mesh.nodes + u[entry]
        primary = model.mesh.edge("free_edge")
        secondary = model.mesh.edge("target_curve")
        eps = 4.0 * 0.7
        want = np.zeros((len(x), 3))
        inside = 0
        nodes = list(dict.fromkeys(primary.ravel()))
        for p in nodes:
            # LoadVector: half the reference length of every segment at the node.
            w = sum(0.5 * np.linalg.norm(model.mesh.nodes[b] - model.mesh.nodes[a]) for a, b in primary if p in (a, b))
            best = None
            for a, b in secondary:  # FESlideLine::ClosestProjection
                e = x[b] - x[a]
                l = min(max((x[p] - x[a]) @ e / (e @ e), 0.0), 1.0)
                q = x[a] + l * e
                d2 = (x[p] - q) @ (x[p] - q)
                if best is None or d2 < best[0]:
                    best = (d2, a, b, l, q)
            _, a, b, l, q = best
            inside += 0.0 < l < 1.0
            gap = np.linalg.norm(q - x[p])
            f = w * eps * gap * (q - x[p]) / gap  # ContactNodalForce
            want[p] += f
            want[a] -= (1 - l) * f
            want[b] -= l * f
        self.assertTrue(0 < inside < len(nodes), "the state should have both kinds of projection")
        got = term_residual(system, term, u)[entry]
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-13 * abs(want).max())
        np.testing.assert_allclose(got.sum(axis=0), 0.0, atol=1e-13 * abs(want).max())  # action and reaction
        gaps = term.results()["gap"]
        self.assertEqual(len(gaps), len(nodes))
        self.assertTrue((gaps > 0).all())

    def test_penalty_follows_its_load_curve(self):
        _, model = load("sl_fixed_curve")
        system = build_system(model, device=DEVICE)
        term = slide_line(system)
        u = np.zeros((system.n, 3))
        half = term_residual(system, term, u, time=0.5)
        full = term_residual(system, term, u, time=1.0)
        self.assertGreater(abs(full).max(), 0.0)
        np.testing.assert_allclose(half, 0.5 * full, rtol=1e-14, atol=0)
        np.testing.assert_array_equal(term_residual(system, term, u, time=0.0), 0.0)


class TangentTests(unittest.TestCase):
    def setUp(self):
        _, self.model = load("sl_moving_curve")
        self.system = build_system(self.model, device=DEVICE)
        self.term = slide_line(self.system)
        self.state = perturbed_state(self.system, self.model)
        self.term.update(self.state)

    def test_exact_tangent_is_the_derivative_of_the_force(self):
        u = self.state.u.numpy()
        K = dense(self.term, exact=True)
        h = 1e-6
        rng = np.random.default_rng(0)
        for _ in range(6):
            du = rng.standard_normal(u.shape)
            fd = (
                term_residual(self.system, self.term, u + h * du) - term_residual(self.system, self.term, u - h * du)
            ) / (2 * h)
            # K = -dR/du
            np.testing.assert_allclose(-(K @ du.ravel()), fd.ravel(), rtol=0, atol=2e-8 * abs(fd).max())
        np.testing.assert_allclose(K, K.T, rtol=0, atol=1e-13 * abs(K).max())

    def test_febio_stiffness_is_exact_only_inside_a_segment_of_a_fixed_line(self):
        exact, febio = dense(self.term, True), dense(self.term, False)
        primary = self.term.primary.numpy()
        segment = self.term.segment.numpy()
        segments = self.term.segments.numpy()
        x = self.term.x.numpy()
        same = different = 0
        for p, k in zip(primary, segment):
            a, b = x[segments[k]]
            l = (x[p] - a) @ (b - a) / ((b - a) @ (b - a))
            block = slice(3 * p, 3 * p + 3)
            gap = abs(exact[block, block] - febio[block, block]).max() / abs(exact[block, block]).max()
            if 0.0 < l < 1.0:
                # The node-node block: what remains when the secondary line is fixed.
                self.assertLess(gap, 1e-13)
                same += 1
            else:
                self.assertGreater(gap, 1e-2)
                different += 1
        self.assertTrue(same and different)
        # With the secondary line free to move, the two differ as a whole.
        self.assertGreater(abs(exact - febio).max() / abs(exact).max(), 1e-2)


class FebioAgreementTests(unittest.TestCase):
    #: FEBio 4.13.0 at e4df3f8: equilibrium iterations in each of the ten steps.
    ITERATIONS = {
        "sl_fixed_curve": [12, 7, 8, 9, 10, 10, 11, 12, 13, 13],
        "sl_moving_curve": [12, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        "sl_smooth_step": [8, 10, 7, 8, 10, 11, 12, 13, 13, 13],
    }
    #: FEBio at e71ed38 (develop, December 1, 2026, with the corrected
    #: stiffness; a source build beside the pinned one, run once on December
    #: 2, 2026): equilibrium iterations in each of the ten steps. The exact
    #: tangent takes the same here; a count within 2 over the run is asked,
    #: since a step can end an iteration sooner or later where the residual
    #: norm is at round-off beside min_residual.
    ITERATIONS_E71ED38 = {
        "sl_fixed_curve": [10, 5, 4, 4, 4, 4, 4, 4, 4, 4],
        "sl_moving_curve": [10, 5, 4, 4, 4, 4, 4, 4, 4, 4],
    }

    def compare(self, case, tangent, tolerance):
        ref, model = load(case)
        system = build_system(model, device=DEVICE)
        slide_line(system).tangent = tangent
        results = run(system)
        items, logged, _ = record(ref, "ux")
        nodes = model.mesh.node_index(items)
        u = np.stack([s.displacement[nodes] for s in results.states])
        self.assertEqual(u.shape, logged.shape)
        self.assertLess(abs(u - logged).max() / abs(logged).max(), tolerance)
        items, logged, _ = record(ref, "sx")
        stress = np.stack([s.stress["Leaflet"] for s in results.states])
        count = stress.shape[1]
        self.assertEqual(items[:count], list(range(1, count + 1)))
        self.assertLess(abs(stress - logged[:, :count]).max() / abs(logged).max(), tolerance)
        return [s.iterations for s in results.states[1:]]

    def test_fixed_curve_with_febio_stiffness(self):
        iterations = self.compare("sl_fixed_curve", "febio-4.13", 1e-10)
        self.assertEqual(iterations, self.ITERATIONS["sl_fixed_curve"])

    def test_fixed_curve_with_exact_tangent(self):
        # The same solution in fewer than half the iterations. Agreement is
        # to FEBio's convergence tolerance and not to round-off, because
        # FEBio's iteration converges linearly and stops at dtol = 1e-7.
        iterations = self.compare("sl_fixed_curve", "exact", 1e-8)
        self.assertLess(sum(iterations), sum(self.ITERATIONS["sl_fixed_curve"]) // 2)
        # And the iterations of the FEBio that has the corrected stiffness.
        self.assertLessEqual(abs(sum(iterations) - sum(self.ITERATIONS_E71ED38["sl_fixed_curve"])), 2)

    def test_penalty_on_a_smooth_step_curve(self):
        # The same input with the load curve of the penalty interpolated by
        # SMOOTH STEP (PointCurve::value), as the slide-line inputs of the
        # FINESSE workflow have it. Every step sees another penalty than with
        # LINEAR, so agreement at every step checks the interpolation.
        iterations = self.compare("sl_smooth_step", "febio-4.13", 1e-10)
        self.assertEqual(iterations, self.ITERATIONS["sl_smooth_step"])

    @comprehensive_tier("the second slide-line case, with a secondary line that moves")
    def test_moving_curve_with_febio_stiffness(self):
        iterations = self.compare("sl_moving_curve", "febio-4.13", 1e-10)
        self.assertEqual(iterations, self.ITERATIONS["sl_moving_curve"])

    @comprehensive_tier("the second slide-line case with the exact tangent")
    def test_moving_curve_with_exact_tangent(self):
        iterations = self.compare("sl_moving_curve", "exact", 1e-8)
        self.assertLess(sum(iterations), sum(self.ITERATIONS["sl_moving_curve"]) // 2)
        self.assertLessEqual(abs(sum(iterations) - sum(self.ITERATIONS_E71ED38["sl_moving_curve"])), 2)

    @comprehensive_tier("a penalty at which FEBio's own iteration does not converge")
    def test_twice_the_penalty_converges_with_the_exact_tangent(self):
        # With a penalty of 8 in place of 4, FEBio 4.13.0 stops with "failed
        # to converge" at time 1.0 on this input (25 reformations), and so
        # does this code with that stiffness. With the exact tangent the
        # run completes, in 45 iterations; so does FEBio at e71ed38, in 45
        # (observed once; no stored reference).
        _, model = load("sl_fixed_curve")
        constraint(model).child("penalty").value = 8.0
        system = build_system(model, device=DEVICE)
        results = run(system)
        self.assertEqual(len(results.states), 11)
        self.assertLess(max(s.iterations for s in results.states[1:]), 12)


class GradientTests(unittest.TestCase):
    def test_gradient_with_respect_to_the_penalty(self):
        from febio_warp.sensitivity.check import check_parameter_gradients

        _, model = load("sl_moving_curve")
        # Tight tolerances, so that the central differences are clean.
        solver = model.steps[0].control.child("solver")
        solver.set("dtol", 1e-11)
        solver.set("etol", 1e-20)
        system = build_system(model, device=DEVICE)
        entry = system.fields.entries_of("displacement")
        free_edge = entry[np.unique(model.mesh.edge("free_edge"))]

        def output(u):
            # The mean height of the free edge.
            dJ = np.zeros_like(u)
            dJ[free_edge, 2] = 1.0 / len(free_edge)
            return float(u[free_edge, 2].mean()), dJ

        # Only the penalty: two runs, where every parameter would be twenty.
        penalty = [key for key in system.parameters() if key.endswith(".penalty")]
        rows = check_parameter_gradients(system, output, rel_step=1e-4, parameters=penalty)
        self.assertEqual(len(rows), 1)
        self.assertGreater(abs(rows[0].adjoint), 1e-3)
        # Measured: adjoint 0.00854433238, central difference 0.00854433245 (CPU and CUDA).
        self.assertLess(rows[0].relative_error, 1e-6)


class CoverageTests(unittest.TestCase):
    def test_report(self):
        _, model = load("sl_fixed_curve")
        report = inspect_model(model)
        self.assertTrue(report.runnable, report.table())
        self.assertIn("slide-line", report.table())
        self.assertIn("6 line2 segments", report.table())

    def test_refused(self):
        _, model = load("sl_fixed_curve")
        for tag, value, text in (
            # AUGLAG is read since December 2026 (tests/test_slide_line_auglag.py).
            ("laugon", "2", "laugon '2'"),
            ("seg_up", 2, "seg_up"),
            ("secondary", "absent", "secondary edge"),
        ):
            changed = copy.deepcopy(model)
            constraint(changed).set(tag, value)
            report = inspect_model(changed)
            self.assertFalse(report.runnable)
            self.assertIn(text, report.table())


if __name__ == "__main__":
    unittest.main()
