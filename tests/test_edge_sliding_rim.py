# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The open rim of `edge-to-surface sliding` (contact/edge_sliding.py): the
rounded rim, and the reproducer of what it replaced.

The reproducer (December 7, 2026; docs/design/beams.md,
'Robustness'): the cantilever wire over a plate of test_beam_contact.py,
moved sideways past the plate's open rim (y = 1). Before, a point whose
closest point was on the rim got the signed distance to the rim edge as its
gap: lowered through the plane of the plate's top 0.5 beside the rim, the
wire (which never touches the plate) jumped from no force to 375, and a run
that pushed its tip down stopped ("no convergence at time 0.9"). That jump
held the remeshed TPVR frame behind the ends of its crimping tubes, until a
non-converged state with a node near a whole turn ended the run. Now a
point past the rim is held by the plane of the rim facet with a taper over
the rim width (a quarter of the open edges, here 0.5), and nothing beyond.
"""

import unittest

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401
from test_beam_contact import ELEMENTS, INERTIA, LENGTH, SLIDING, wire_over_plate

from febio_warp.analysis.steps import build_system, run
from febio_warp.assembly.coloring import check_tangent
from febio_warp.assembly.system import State
from febio_warp.contact import edge_sliding
from febio_warp.contact.edge_sliding import RIM_FRACTION, EdgeSliding, open_rim
from febio_warp.io import read_feb_string
from febio_warp.sensitivity.adjoint import parameter_gradient


def beside(y, **options):
    """The wire of test_beam_contact.py moved to y (the rim is at y = 1)."""
    text = wire_over_plate(contact=SLIDING, **options)
    assert text.count(",0.0,1.0</node>") == ELEMENTS + 1
    return build_system(read_feb_string(text.replace(",0.0,1.0</node>", f",{y!r},1.0</node>")), device=DEVICE)


def term(system):
    return next(t for t in system.terms if isinstance(t, EdgeSliding))


def lowered(system, height):
    """The State with the wire moved rigidly to `height` above the plane of the plate's top."""
    u = np.zeros((system.n, 3))
    u[system.fields.entries_of("displacement", np.arange(ELEMENTS + 1)), 2] = height - 1.0
    return State(1.0, wp.array(u, dtype=wp.vec3d, device=DEVICE))


def force_on_wire(system, height):
    t = term(system)
    t.update(lowered(system, height))
    fp = t.data["fp"].numpy()
    return (fp[:, 0] + fp[:, 1]).sum(0)


class OpenRim(unittest.TestCase):
    def test_rim_bits(self):
        # Two triangles of a square: the diagonal is shared, the four sides are open.
        X = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
        bits, width = open_rim(np.array([[0, 1, 2], [0, 2, 3]]), X)
        # Opposite corner 0, 1, 2: triangle 0 has 1-2, 2-0 (the diagonal), 0-1; triangle 1 has 2-3, 3-0, 0-2 (the diagonal).
        self.assertEqual(bits.tolist(), [0b111101, 0b111011])
        self.assertAlmostEqual(width, 1.0)
        self.assertEqual(term(beside(1.5)).rim_width, RIM_FRACTION * 2.0)


class BesideTheRim(unittest.TestCase):
    """0.6 beside the rim, beyond its width: the wire never touches the plate."""

    def test_no_force_through_the_plane(self):
        system = beside(1.6)
        for height in (0.02, 0.001, -0.001, -0.02, -0.5):
            np.testing.assert_array_equal(force_on_wire(system, height), 0.0)

    def test_run_is_a_free_cantilever(self):
        system = beside(1.6)
        results, states = run(system, keep_states=True)
        self.assertEqual(len(results.iterations), 10)
        tip = states[-1].u.numpy()[system.fields.entries_of("displacement", np.array([ELEMENTS]))[0], 2]
        # The linear formula F L^3 / 3 E I, a little above it for the large deflection.
        linear = -0.6 * LENGTH**3 / (3.0 * 50000.0 * INERTIA)
        self.assertLess(abs(tip - linear), 0.05 * abs(linear))
        self.assertEqual(term(system).pairs, 0)


class RoundedRim(unittest.TestCase):
    """0.2 beside the rim, within its width: the rounded part holds the wire."""

    def test_force_is_continuous_across_the_plane_and_the_rim(self):
        system = beside(1.2)
        radius = 0.25
        # Across the plane: a touch at h = radius, the force grows from zero.
        above, below = force_on_wire(system, radius + 1e-6), force_on_wire(system, radius - 1e-6)
        self.assertLess(np.abs(above).max(), 1e-12)
        self.assertLess(np.abs(below).max(), 1e-3)
        # Pressing: the force is up (and out, past the rim), weaker than over the plate by psi.
        f = force_on_wire(system, 0.1)
        over = force_on_wire(beside(1.0 - 1e-9), 0.1)
        s2 = (0.2 / 0.5) ** 2
        self.assertAlmostEqual(f[2] / over[2], (1.0 - s2) ** 2, places=6)
        # Across the rim edge: the force there is that of the face.
        np.testing.assert_allclose(force_on_wire(beside(1.0 + 1e-7), 0.1), over, rtol=1e-6, atol=1e-4)

    def test_force_is_the_gradient_of_the_energy(self):
        system = beside(1.2)
        t = term(system)
        state = lowered(system, 0.05)
        rng = np.random.default_rng(1)
        direction = rng.standard_normal((system.n, 3)) * 0.1

        def energy(s):
            u = state.u.numpy() + s * direction
            t.update(State(1.0, wp.array(u, dtype=wp.vec3d, device=DEVICE)))
            return float(t.data["energy"].numpy().sum())

        energy(0.0)
        out = wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE)
        t.residual(state, None, out)
        h = 1e-6
        derivative = (energy(h) - energy(-h)) / (2.0 * h)
        # The contact force is external: minus the gradient of the energy.
        self.assertGreater(t.pairs, 0)
        np.testing.assert_allclose(-(out.numpy() * direction).sum(), derivative, rtol=1e-6)

    def test_tangent_against_differences(self):
        system = beside(1.2, force=0.9)
        _, states = run(system, keep_states=True)
        self.assertGreater(term(system).pairs, 0)
        self.assertLess(check_tangent(system, states[-1], exact=True).relative, 1e-6)

    @comprehensive_tier(
        "adjoint against differences of five runs through the rounded rim; about 13 s on one core (the force and tangent checks above are the fast case)"
    )
    def test_gradients_against_differences_of_runs(self):
        """The penalty, the load and the section, through a run that presses
        the wire onto the rounded rim."""
        system = beside(1.2, force=0.9)
        _, states = run(system, keep_states=True)
        self.assertGreater(term(system).pairs, 0)
        weights = np.random.default_rng(0).standard_normal((system.n, 3))
        gradients, _ = parameter_gradient(system, states[-1], weights)

        def output():
            return float((weights * run(system, keep_states=True)[1][-1].u.numpy()).sum())

        keys = list(system.parameters())
        cases = [("wire_on_plate.penalty", [(0,)]), ("push.scale", [(0,)])]
        cases += [(k, [(1,), (6,)]) for k in keys if k.endswith(".section")][:1]  # E and I1
        self.assertEqual(len(cases), 3, keys)
        for key, indices in cases:
            array = system.parameters()[key]
            base = array.numpy().copy()
            for index in indices:
                h = 1e-5 * abs(base[index])
                values = []
                for sign in (1.0, -1.0):
                    moved = base.copy()
                    moved[index] += sign * h
                    array.assign(moved)
                    values.append(output())
                array.assign(base)
                expected = (values[0] - values[1]) / (2.0 * h)
                found = np.asarray(gradients[key])[index]
                np.testing.assert_allclose(found, expected, rtol=1e-4, err_msg=f"{key}{index}")


def pair(xs, rim, width, flip=1.0, radius=0.25, tangent=False):
    """One pair of the kernel: xs (5, 3) two wire nodes (weights 0.3, 0.7)
    and a triangle. The energy, the forces (5, 3), the gap and, with
    `tangent`, the 15 x 15 derivative of the forces by reverse mode."""
    dev = dict(device=DEVICE)
    dp = wp.zeros((1, 5), dtype=wp.vec3d, requires_grad=True, **dev)
    fp = wp.zeros((1, 5), dtype=wp.vec3d, requires_grad=True, **dev)
    gap = wp.zeros(1, dtype=wp.float64, requires_grad=True, **dev)
    energy = wp.zeros(1, dtype=wp.float64, requires_grad=True, **dev)
    inputs = [
        wp.array(xs, dtype=wp.vec3d, **dev),
        wp.array([[0, 1]], dtype=wp.int32, **dev),
        wp.array([[0.3, 0.7]], dtype=wp.float64, **dev),
        wp.array([0.8], dtype=wp.float64, **dev),
        wp.array([0], dtype=wp.int32, **dev),
        wp.array([[2, 3, 4]], dtype=wp.int32, **dev),
        wp.array([rim], dtype=wp.int32, **dev),
        width,
        flip,
        wp.array([radius], dtype=wp.float64, **dev),
        wp.array([50.0], dtype=wp.float64, **dev),
        1.0,
        dp,
    ]
    tape = wp.Tape()
    with tape:
        wp.launch(edge_sliding._pairs, dim=1, inputs=inputs, outputs=[fp, gap, energy], **dev)
    K = None
    if tangent:
        K = np.zeros((15, 15))
        for i in range(15):
            seed = np.zeros((1, 5, 3))
            seed[0, i // 3, i % 3] = 1.0
            tape.backward(grads={fp: wp.array(seed, dtype=wp.vec3d, **dev)})
            K[i] = dp.grad.numpy().reshape(15)
            tape.zero()
    return float(energy.numpy()[0]), fp.numpy()[0].copy(), float(gap.numpy()[0]), K


class Kernel(unittest.TestCase):
    """The rim branch of the pair kernel on a skewed triangle, at all five
    nodes: the force is minus the gradient of the energy (the turn of the
    facet's normal included) and the tangent is the derivative of the force."""

    A, B, C = np.array([0.0, 0, 0]), np.array([1.1, 0.1, 0.05]), np.array([0.2, 0.9, -0.1])

    def wire(self, p):
        t = np.array([0.3, 0.2, 0.1])
        return np.array([p - 0.7 * t, p + 0.3 * t, self.A, self.B, self.C])

    def check(self, xs, rim, flip, radius=0.25):
        E, F, gap, K = pair(xs, rim, 0.5, flip, radius, tangent=True)
        self.assertLess(gap, 0.0)
        h = 1e-6
        gradient, dF = np.zeros(15), np.zeros((15, 15))
        for i in range(15):
            step = np.zeros(15)
            step[i] = h
            Ep, Fp, _, _ = pair(xs + step.reshape(5, 3), rim, 0.5, flip, radius)
            Em, Fm, _, _ = pair(xs - step.reshape(5, 3), rim, 0.5, flip, radius)
            gradient[i] = (Ep - Em) / (2 * h)
            dF[:, i] = (Fp - Fm).reshape(15) / (2 * h)
        np.testing.assert_allclose(F.reshape(15), -gradient, rtol=0, atol=1e-7 * np.abs(F).max())
        np.testing.assert_allclose(K, dF, rtol=0, atol=1e-7 * np.abs(dF).max())
        np.testing.assert_allclose(F.sum(0), 0.0, atol=1e-12 * np.abs(F).max())

    def test_edge_and_corners(self):
        A, B, C = self.A, self.B, self.C
        normal = np.cross(B - A, C - A)
        normal /= np.linalg.norm(normal)
        edge = B - A
        out = np.cross(edge, normal)
        out /= np.linalg.norm(out)
        if out @ (C - A) > 0:
            out = -out
        for flip in (1.0, -1.0):
            m = flip * normal
            with self.subTest(flip=flip, case="edge, above"):
                self.check(self.wire(A + 0.4 * edge + 0.15 * out + 0.1 * m), 0b011100, flip)
            with self.subTest(flip=flip, case="edge, behind"):
                self.check(self.wire(A + 0.4 * edge + 0.15 * out - 0.2 * m), 0b011100, flip)
            with self.subTest(flip=flip, case="corner"):
                self.check(self.wire(A - 0.1 * edge / np.linalg.norm(edge) + 0.12 * out - 0.2 * m), 0b001000, flip)

    def test_a_degenerate_facet_is_finite(self):
        xs = self.wire(np.array([0.3, 0.0, -0.1]))
        xs[4] = xs[2] + 2.0 * (xs[3] - xs[2])  # a triangle of no area
        for rim in (0, 0b111111):
            E, F, gap, K = pair(xs, rim, 0.5, tangent=True)
            self.assertTrue(np.isfinite([E, gap]).all() and np.isfinite(F).all() and np.isfinite(K).all(), rim)


class KeptMatrixTests(unittest.TestCase):
    """EdgeSliding keeps its contact matrices (`_K`) from call to call and
    refills them through a triplet map (assembly/refill.py), where before
    each call built a new one."""

    def test_adjoint_solves_give_the_gradients_of_new_matrices(self):
        """Adjoint solves in a row through the kept matrices, at the last
        state, at one between and at the last again, against those with a
        new matrix at every call (the unmapped build): the same gradients,
        to the last bit on the CPU. On a GPU the adjoint solve varies from
        run to run (about 1e-13 of the largest entry, with new matrices or
        kept, Warp's deterministic mode or not), so there the bound is 1e-10
        of it, far below the difference between the two states."""
        system = beside(1.2, force=0.9)
        _, states = run(system, keep_states=True)
        t = term(system)
        self.assertGreater(t.pairs, 0)
        weights = np.random.default_rng(0).standard_normal((system.n, 3))
        middle = next(i for i in range(len(states) // 2, len(states)) if (t.update(states[i]), t.pairs)[1])
        order = [len(states) - 1, middle, len(states) - 1]
        kept_runs = [parameter_gradient(system, states[i], weights)[0] for i in order]
        self.assertGreater(sum(r.refills for r in t._refill.values()), 0)
        kept = t._matrix

        def new_each_call(*args, **kwargs):
            t._K = dict.fromkeys((False, True))
            return kept(*args, **kwargs)

        t._matrix = new_each_call
        try:
            fresh = {i: parameter_gradient(system, states[i], weights)[0] for i in set(order)}
        finally:
            del t._matrix
        exact = DEVICE == "cpu"

        def scale(key, i):
            return np.abs(np.asarray(fresh[i][key])).max()

        between = max(
            np.abs(np.asarray(fresh[order[0]][k]) - np.asarray(fresh[middle][k])).max() / max(scale(k, middle), 1e-300)
            for k in fresh[middle]
        )
        self.assertGreater(between, 1e-6)
        for i, found in zip(order, kept_runs):
            self.assertEqual(sorted(found), sorted(fresh[i]))
            for key in found:
                a, b = np.asarray(found[key]), np.asarray(fresh[i][key])
                self.assertEqual(a.shape, b.shape, key)
                if exact:
                    self.assertTrue(np.array_equal(a.view(np.uint64), b.view(np.uint64)), f"{key} at state {i}")
                else:
                    np.testing.assert_allclose(
                        a, b, rtol=0.0, atol=1e-10 * scale(key, i), err_msg=f"{key} at state {i}"
                    )


if __name__ == "__main__":
    unittest.main()
