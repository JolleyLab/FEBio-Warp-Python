# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The prestrain gradient from a flat template (materials/template_prestrain.py).

F0 = [s1 s2 n] [t1 t2 e3]^-1 per tri3 element: the gradient of the map from
the template's triangle to the surface's, with a unit stretch along the
normal (docs/design/patch_planning.md, section 6, X3). FEBio has no
counterpart for the computation; it reads the result as a "mat3"
<ElementData> map of the generator "prestrain gradient".

On one and two elements: the identity template, a uniform stretch, a rigid
rotation of the surface, a shear; the Warp kernel against the NumPy copy;
the refusals; and the kernel's gradient with respect to the template
against central differences.

Against FEBio (4.13.0 at e4df3f8, the pinned build) on two inputs of
references/small_problems (generate_template_prestrain.py), one tri3
`elastic-shell` element of "prestrain elastic" around neo-Hookean with F0
from this helper as a map over the elements and `ramp` on a load curve:

    tp_tri3_held   the element tipped out of the xy plane, every node held
                   on both faces: the stress is the child's at Fp
    tp_tri3_relax  the element in the xy plane, free in it: it takes the
                   shape of its template, with no stress

Compared: the displacement of every node and the stress of the element at
every state, to 1e-10 of the largest value of the record (FEBio's log has
twelve digits), and the number of Newton iterations; and both against the
closed forms.
"""

import hashlib
import json
import pathlib
import sys
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.io import read_feb
from febio_warp.materials import template_prestrain as tp

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"

#: One element; two elements sharing the edge 1-2 (a unit square).
ONE = np.array([[0, 1, 2]])
TWO = np.array([[0, 1, 2], [1, 3, 2]])
SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])


def flat(template):
    """The template laid in the x-y plane, as a 3D surface."""
    return np.column_stack([template, np.zeros(len(template))])


def rotation(axis, angle):
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def warp_F0(surface, template, triangles):
    return tp.template_prestrain(surface, template, triangles, device=DEVICE).numpy()


class TemplatePrestrainTests(unittest.TestCase):
    def both(self, surface, template, triangles, expected):
        """The Warp kernel and the NumPy copy give `expected` per element."""
        for F0 in (warp_F0(surface, template, triangles), tp.template_prestrain_numpy(surface, template, triangles)):
            np.testing.assert_allclose(F0, np.broadcast_to(expected, F0.shape), rtol=0, atol=1e-14)

    def test_identity_template(self):
        """The surface is the template in the x-y plane: F0 = I."""
        for tri, nodes in ((ONE, SQUARE[:3]), (TWO, SQUARE)):
            self.both(flat(nodes), nodes, tri, np.eye(3))

    def test_uniform_stretch(self):
        """The surface is the template stretched by 1.3 and 0.8: F0 =
        diag(1.3, 0.8, 1), the normal unstretched."""
        U = np.diag([1.3, 0.8, 1.0])
        for tri, nodes in ((ONE, SQUARE[:3]), (TWO, SQUARE)):
            self.both(flat(nodes) @ U.T, nodes, tri, U)

    def test_rigid_rotation(self):
        """Rotating the surface rigidly by R turns F0 into R F0: the same
        stretch U (F0 = R U), and F0 = R itself for an unstretched surface."""
        R = rotation([1.0, 2.0, -0.5], 0.7)
        U = np.diag([1.3, 0.8, 1.0])
        for tri, nodes in ((ONE, SQUARE[:3]), (TWO, SQUARE)):
            surface = flat(nodes) + np.array([0.3, -2.0, 5.0])  # and moved
            self.both(surface @ R.T, nodes, tri, R)
            F0 = warp_F0(surface @ U.T @ R.T, nodes, tri)
            np.testing.assert_allclose(F0, np.broadcast_to(R @ U, F0.shape), rtol=0, atol=1e-14)
            # The right stretch tensor of F0 is U whatever R is.
            np.testing.assert_allclose(
                np.einsum("eji,ejk->eik", F0, F0), np.broadcast_to(U @ U, F0.shape), rtol=0, atol=1e-14
            )

    def test_shear(self):
        """A simple shear of the template in its plane: F0 is the shear."""
        G = np.array([[1.0, 0.4, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        for tri, nodes in ((ONE, SQUARE[:3]), (TWO, SQUARE)):
            self.both(flat(nodes) @ G.T, nodes, tri, G)

    def test_template_frame(self):
        """F0 maps the template's edges to the surface's and e3 to the
        normal, for a template placed anywhere in its plane (rotated and
        moved) and a surface bent across the shared edge."""
        template = SQUARE @ rotation([0, 0, 1], 0.4)[:2, :2].T + np.array([2.0, -1.0])
        surface = np.array([[0.0, 0.0, 0.0], [1.1, 0.0, 0.1], [0.0, 0.9, 0.2], [1.0, 1.0, 0.8]])
        F0 = warp_F0(surface, template, TWO)
        np.testing.assert_allclose(F0, tp.template_prestrain_numpy(surface, template, TWO), rtol=0, atol=1e-14)
        for e, (a, b, c) in enumerate(TWO):
            for i, j in ((a, b), (a, c)):
                np.testing.assert_allclose(
                    F0[e] @ np.append(template[j] - template[i], 0.0), surface[j] - surface[i], atol=1e-14
                )
            n = np.cross(surface[b] - surface[a], surface[c] - surface[a])
            np.testing.assert_allclose(F0[e] @ [0, 0, 1], n / np.linalg.norm(n), atol=1e-14)
            self.assertGreater(np.linalg.det(F0[e]), 0)
        # The two elements bend about the shared edge, so their F0 differ.
        self.assertGreater(np.abs(F0[0] - F0[1]).max(), 0.1)

    def test_refusals(self):
        """A template turned the other way (det F0 < 0) or a degenerate
        triangle is refused before the kernel runs."""
        with self.assertRaisesRegex(ValueError, "turned the other way"):
            tp.template_prestrain(flat(SQUARE[:3]), SQUARE[:3] * [1.0, -1.0], ONE, device=DEVICE)
        with self.assertRaisesRegex(ValueError, "degenerate template"):
            tp.template_prestrain(flat(SQUARE[:3]), np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]), ONE, device=DEVICE)
        line = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
        with self.assertRaisesRegex(ValueError, "degenerate surface"):
            tp.template_prestrain(line, SQUARE[:3], ONE, device=DEVICE)

    def test_element_data_xml(self):
        """The map is written as FEBio reads a mat3: nine numbers row by row."""
        F0 = np.arange(18.0).reshape(2, 3, 3) / 7
        xml = tp.element_data_xml(F0, "F0_map", "Part1")
        self.assertIn('<ElementData name="F0_map" elem_set="Part1" data_type="mat3">', xml)
        rows = [line.split(">")[1].split("<")[0] for line in xml.splitlines() if "<e lid" in line]
        np.testing.assert_array_equal(np.array([[float(v) for v in r.split(",")] for r in rows]), F0.reshape(2, 9))

    def test_gradient_wrt_template(self):
        """dJ/dt through the kernel on a tape against central differences in
        the template coordinates, J = sum W : F0 with a fixed W, on two
        elements of a bent surface."""
        rng = np.random.default_rng(3)
        template = SQUARE + 0.05 * rng.standard_normal(SQUARE.shape)
        surface = np.array([[0.0, 0.0, 0.0], [1.1, 0.0, 0.1], [0.0, 0.9, 0.2], [1.0, 1.0, 0.8]])
        W = rng.standard_normal((2, 3, 3))

        t = wp.array(template, dtype=wp.vec2d, device=DEVICE, requires_grad=True)
        w = wp.array(W, dtype=wp.mat33d, device=DEVICE)
        J = wp.zeros(1, dtype=wp.float64, device=DEVICE, requires_grad=True)
        tape = wp.Tape()
        with tape:
            F0 = tp.template_prestrain(surface, t, TWO, device=DEVICE)
            wp.launch(contract, dim=2, inputs=[F0, w], outputs=[J], device=DEVICE)
        tape.backward(loss=J)
        grad = t.grad.numpy()
        self.assertGreater(np.abs(grad).max(), 0.1)

        def value(tt):
            return float(np.sum(W * tp.template_prestrain_numpy(surface, tt, TWO)))

        h = 1e-6
        fd = np.zeros_like(template)
        for i in range(template.shape[0]):
            for k in range(2):
                plus, minus = template.copy(), template.copy()
                plus[i, k] += h
                minus[i, k] -= h
                fd[i, k] = (value(plus) - value(minus)) / (2 * h)
        np.testing.assert_allclose(grad, fd, rtol=1e-7, atol=1e-8)

        # The closed form per element: dF0 = -F0 dT T^-1.
        T = np.zeros((3, 3))
        T[:2, 0] = template[1] - template[0]
        T[:2, 1] = template[2] - template[0]
        T[2, 2] = 1.0
        F0_np = tp.template_prestrain_numpy(surface, template, TWO)[0]
        dT = np.zeros((3, 3))
        dT[0, 0] = 1.0  # moving node 1 along x changes t1 only
        dF0 = -F0_np @ dT @ np.linalg.inv(T)
        plus, minus = template.copy(), template.copy()
        plus[1, 0] += h
        minus[1, 0] -= h
        fd_F0 = (
            tp.template_prestrain_numpy(surface, plus, TWO)[0] - tp.template_prestrain_numpy(surface, minus, TWO)[0]
        ) / (2 * h)
        np.testing.assert_allclose(dF0, fd_F0, rtol=0, atol=1e-8)


#: FEBio 4.13.0's Newton iterations over the ten time steps, from its log of
#: the run that made the reference (the reference stores the states, not the
#: counts): one per time step for the held element, which has no equations,
#: and three per time step for the free one. Allowed difference: 2, as in
#: tests/test_patch_constraints.py.
FEBIO_ITERATIONS = {"tp_tri3_held": 10, "tp_tri3_relax": 30}
COUNT = 2


def reference(case):
    """FEBio's reference of a case, checked against the hash of its input."""
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    assert hashlib.sha256((CASES / ref["input"]).read_bytes()).hexdigest() == ref["input_sha256"], case
    return ref


def generator():
    """generate_template_prestrain.py, for the geometry of the cases."""
    sys.path.insert(0, str(CASES))
    try:
        import generate_template_prestrain
    finally:
        sys.path.remove(str(CASES))
    return generate_template_prestrain


def neo_hookean(F, E=1.0, v=0.3):
    """FEBio's neo-Hookean Cauchy stress (FENeoHookean::Stress), as sx, sy,
    sz, sxy, syz, sxz."""
    mu, lam = E / (2 * (1 + v)), E * v / ((1 + v) * (1 - 2 * v))
    J = np.linalg.det(F)
    s = mu / J * (F @ F.T - np.eye(3)) + lam * np.log(J) / J * np.eye(3)
    return np.array([s[0, 0], s[1, 1], s[2, 2], s[0, 1], s[1, 2], s[0, 2]])


class FEBioTests(unittest.TestCase):
    """One tri3 `elastic-shell` element with F0 from a template, against
    FEBio and against the closed forms."""

    def run_case(self, case):
        ref = reference(case)
        model = read_feb(CASES / "inputs" / f"{case}.feb")
        report = inspect_model(model)
        self.assertTrue(report.runnable, msg=report.table())
        results = run(build_system(model, device=DEVICE))
        mine = {
            "ux": np.stack([s.displacement for s in results.states]),
            "sx": np.stack([np.asarray(s.stress["Part1"]).reshape(-1, 6) for s in results.states]),
        }
        logged = {rec["data"][0]: np.array(rec["values"]) for rec in ref["records"]}
        for key, values in logged.items():
            with self.subTest(case=case, record=key):
                got = mine[key].reshape(values.shape)
                # A floor for a record that is round-off throughout (the
                # stress of tp_tri3_relax, which can follow every Fp of the
                # ramp without stress).
                np.testing.assert_allclose(got, values, rtol=0, atol=1e-10 * max(abs(values).max(), 1e-3))
        counts = [s.iterations for s in results.states[1:]]
        self.assertLessEqual(abs(sum(counts) - FEBIO_ITERATIONS[case]), COUNT, msg=f"{case}: {counts}")
        return ref, mine, results

    def test_held(self):
        """Every node held: no displacement, and the stress of neo-Hookean at
        Fp = (1 - ramp) I + ramp F0 at every state, in FEBio and here."""
        ref, mine, _ = self.run_case("tp_tri3_held")
        g = generator()
        F0 = tp.template_prestrain_numpy(g.HELD_SURFACE, g.HELD_TEMPLATE, ONE)[0]
        times = ref["records"][1]["times"]
        closed = np.array([neo_hookean(np.eye(3) + t * (F0 - np.eye(3))) for t in times])
        logged = np.array(ref["records"][1]["values"]).reshape(len(times), 6)
        self.assertGreater(abs(closed).max(), 0.05)
        # FEBio's log has twelve significant digits.
        np.testing.assert_allclose(logged, closed, rtol=0, atol=1e-12)
        np.testing.assert_allclose(mine["sx"].reshape(len(times), 6), closed, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(mine["ux"], 0.0)

    def test_relax(self):
        """Free in its plane, the element takes its template's shape at
        ramp = 1, front and back faces alike, and its stress goes to zero,
        in FEBio and here."""
        ref, mine, results = self.run_case("tp_tri3_relax")
        g = generator()
        target = np.column_stack([g.RELAX_TEMPLATE, np.zeros(3)]) - g.RELAX_SURFACE
        logged = np.array(ref["records"][0]["values"])
        np.testing.assert_allclose(logged[-1], target, rtol=0, atol=1e-12)
        np.testing.assert_allclose(mine["ux"][-1], target, rtol=0, atol=1e-13)
        np.testing.assert_allclose(results.states[-1].shell_displacement, target, rtol=0, atol=1e-13)
        # Without stress at every state: the element can follow every Fp of
        # the ramp, a uniform deformation in its plane.
        self.assertGreater(abs(logged).max(), 0.1)
        self.assertLess(abs(np.array(ref["records"][1]["values"])).max(), 1e-14)
        self.assertLess(abs(mine["sx"]).max(), 1e-14)


@wp.kernel
def contract(F0: wp.array(dtype=wp.mat33d), W: wp.array(dtype=wp.mat33d), J: wp.array(dtype=wp.float64)):
    e = wp.tid()
    wp.atomic_add(J, 0, wp.ddot(W[e], F0[e]))


if __name__ == "__main__":
    unittest.main()
