# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FEBio's `edge-to-surface sliding contact` (contact/edge_to_surface_sliding.py).

Against FEBio 4.13.0 (the build at e4df3f8 with MKL Pardiso, symmetric storage, one thread;
references/small_problems, generate_edge_contact_febio.py), cases E1 and E2
of Handoff AE: a truss segment driven through one facet and back, a tri3
(the top face of a tet4) and a warped quad4 (the top face of a hex8), the
facet's nodes free in z. Compared in every state: the displacements of the
facet's and the wire's nodes and the reaction at the support's bottom nodes
(whose sum is the contact force), relative to the largest logged value, at
1e-9 (FEBio's log has 12 significant digits; the measured difference is
below 1e-12); and FEBio's iterations in every time step.

The stiffness is checked against central differences of the term's own
residual at held weights W (FEBio leaves their change out of its matrix),
on a tri3 and a warped quad4, with both nodes behind the facet and all
components free.
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.assembly.system import State
from febio_warp.contact import edge_to_surface_sliding as ets
from febio_warp.coverage import IMPLEMENTED
from febio_warp.io import read_feb

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
AGREE = 1e-9
# Per case: FEBio 4.13.0's iterations in each of the 20 time steps (its log).
FEBIO_ITERATIONS = {
    "es_e1_segment_through_tri3": [1] * 5 + [3] * 6 + [4, 3, 3, 3, 4] + [1] * 4,
    "es_e2_segment_through_warped_quad4": [1] * 5 + [3, 4, 4, 4, 5, 4, 4, 4, 3, 3, 4] + [1] * 4,
    "es_e8_ring_released_in_tube": [1] * 10 + [4] * 10,
    "es_e8_ring_released_in_tube_dynamic": [1] * 10 + [4] * 20,
    "es_e9_ring_three_steps": [1] * 10 + [4, 4, 4, 4, 6] + [1] * 5 + [4, 1, 1, 1, 1],
    "es_e9_ring_three_steps_dynamic": [1] * 10 + [4, 4, 4, 4, 6] + [4] * 6 + [3] * 4,
}


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    if hashlib.sha256(deck.read_bytes()).hexdigest() != ref["input_sha256"]:
        raise ValueError(f"{deck.name} is not the input its FEBio reference was made from")
    return ref, read_feb(deck)


def the_term(system):
    return next(t for t in system.terms if isinstance(t, ets.EdgeToSurfaceSliding))


class TestAgainstFEBio(unittest.TestCase):
    def agree(self, case):
        ref, model = load(case)
        self.assertTrue(inspect_model(model).runnable)
        results = run(build_system(model, device=DEVICE))
        self.assertEqual([s.iterations for s in results.states[1:]], FEBIO_ITERATIONS[case])
        for record, field in ((ref["records"][0], "displacement"), (ref["records"][1], "reaction_force")):
            nodes = model.mesh.node_index(record["items"])
            logged = np.array(record["values"])
            ours = np.stack([getattr(s, field)[nodes] for s in results.states])
            self.assertEqual(ours.shape, logged.shape)
            self.assertLess(abs(ours - logged).max() / abs(logged).max(), AGREE, field)
        # The wire pressed and let go: a force while it was behind the
        # facet, none at the start and at the end.
        force = np.array([s.reaction_force[nodes].sum(axis=0)[2] for s in results.states])
        self.assertLess(abs(force[0]), 1e-10)
        self.assertGreater(abs(force).max(), 0.1)
        self.assertLess(abs(force[-1]), 1e-10)

    def test_segment_through_a_tri3_facet(self):
        self.agree("es_e1_segment_through_tri3")

    def test_segment_through_a_warped_quad4_facet(self):
        self.agree("es_e2_segment_through_warped_quad4")


class TestInSteps(unittest.TestCase):
    """Interfaces declared in a step (STEP_CONSTRAINTS): the first projection
    is the first update of the step. Cases E8 and E9 of Handoff AE, shared
    with the penalty form (generate_edge_sliding.py; FEBio 4.13.0 at e4df3f8
    with MKL Pardiso, non-symmetric storage): a ring of beams crimped by
    prescribed displacement and let out by a tri3 tube that moves out, E8
    with the tube's interface declared in step 2, E9 with it in the model and
    the vessel's quad4 lumen taking the ring by interfaces declared in steps
    2 and 3. Every logged record in every state, relative to its largest
    value, at 1e-9 (measured: 2.9e-12), and FEBio's iterations. The tube's
    nodes are all prescribed, so their reaction is the ring's contact force,
    which FEBio counts there (counts_in_reaction)."""

    def agree(self, case):
        ref, model = load(case)
        self.assertTrue(inspect_model(model).runnable)
        results = run(build_system(model, device=DEVICE))
        self.assertEqual([s.iterations for s in results.states[1:]], FEBIO_ITERATIONS[case])
        for record in ref["records"]:
            field = "displacement" if record["data"][0] == "ux" else "reaction_force"
            nodes = model.mesh.node_index(record["items"])
            logged = np.array(record["values"])
            ours = np.stack([getattr(s, field)[nodes] for s in results.states])
            self.assertEqual(ours.shape, logged.shape)
            self.assertLess(abs(ours - logged).max() / abs(logged).max(), AGREE, field)

    def test_interface_declared_in_step_2(self):
        self.agree("es_e8_ring_released_in_tube")

    def test_interface_declared_in_step_2_dynamic(self):
        self.agree("es_e8_ring_released_in_tube_dynamic")

    def test_three_steps(self):
        self.agree("es_e9_ring_three_steps")

    def test_three_steps_dynamic(self):
        self.agree("es_e9_ring_three_steps_dynamic")


def closest_point_force(x, y, eps, W):
    """FEBio's force of one node on one facet, W t N with t = <eps g>, in
    NumPy, with the closest point converged to round-off (project2quad stops
    at a squared increment of 1e-10 and leaves it out, so its (r, s) is off
    by up to 1e-5, too much for differences with h = 1e-6)."""
    if len(y) == 3:
        e1, e2 = y[1] - y[0], y[2] - y[0]
        G = np.array([[e1 @ e1, e1 @ e2], [e1 @ e2, e2 @ e2]])
        r, s = np.linalg.solve(G, [e1 @ (x - y[0]), e2 @ (x - y[0])])
        H = np.array([1 - r - s, r, s])
        n = np.cross(e1, e2)
    else:
        gr, gs = np.array([-1, 1, 1, -1.0]), np.array([-1, -1, 1, 1.0])
        r = s = 0.0
        for _ in range(100):
            H = 0.25 * (1 + gr * r) * (1 + gs * s)
            yr, ys = (0.25 * gr * (1 + gs * s)) @ y, (0.25 * gs * (1 + gr * r)) @ y
            f = x - H @ y
            yrs = (0.25 * gr * gs) @ y
            A = np.array([[yr @ yr, yr @ ys - f @ yrs], [yr @ ys - f @ yrs, ys @ ys]])
            d = np.linalg.solve(A, [f @ yr, f @ ys])
            r, s = r + d[0], s + d[1]
            if d @ d < 1e-30:
                break
        H = 0.25 * (1 + gr * r) * (1 + gs * s)
        n = np.cross((0.25 * gr * (1 + gs * s)) @ y, (0.25 * gs * (1 + gr * r)) @ y)
    n = n / np.linalg.norm(n)
    t = max(0.0, eps * -(n @ (x - H @ y)))
    return W * t * np.concatenate([n, *(-h * n for h in H)])


class TestStiffness(unittest.TestCase):
    """K against central differences of the force, with W held; both wire
    nodes behind the facet, every component free.

    On a tri3 the differences are of the term's own residual (its projection
    is exact). On a quad4 they are of the same force in NumPy with the
    closest point converged to round-off, and the term's force is checked
    against that one at the state differentiated. Leaving the twist K_12 out
    of the quad4's stiffness, or turning its sign, puts it 2e-2 and 4e-2
    (relative) from the differences, far above the tolerance."""

    def setup(self, case, shift):
        _, model = load(case)
        system = build_system(model, device=DEVICE)
        term = the_term(system)
        rng = np.random.default_rng(7)
        u = rng.uniform(-0.02, 0.02, (system.n, 3))
        u[term.edge.numpy(), 2] -= shift  # both wire nodes behind the facet
        state = State(1.0, wp.array(u, dtype=wp.vec3d, device=DEVICE))
        term.update(state)
        self.assertEqual(term.found, 2)
        self.assertTrue((term.gap.numpy() > 0.0).all())
        rows, cols, vals = (a.numpy() for a in term.stiffness_triplets())
        K = np.zeros((3 * system.n, 3 * system.n))
        for r, c, v in zip(rows, cols, vals):
            K[3 * r : 3 * r + 3, 3 * c : 3 * c + 3] += v
        np.testing.assert_allclose(K, K.T, atol=1e-12 * abs(K).max())
        nodes = sorted({*rows.tolist(), *cols.tolist()})
        return system, term, state, u, K, [3 * k + d for k in nodes for d in range(3)]

    def test_tri3(self):
        system, term, state, u, K, dofs = self.setup("es_e1_segment_through_tri3", 0.22)
        facet = term.facet.numpy().copy()
        weight = wp.clone(term.weight)

        def residual(v):
            moved = State(1.0, wp.array(v, dtype=wp.vec3d, device=DEVICE))
            term.update(moved)
            wp.copy(term.weight, weight)  # W held
            np.testing.assert_array_equal(term.facet.numpy(), facet)
            out = wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE)
            term.residual(moved, None, out)
            return out.numpy().ravel()

        h = 1e-6
        for j in dofs:
            plus, minus = u.ravel().copy(), u.ravel().copy()
            plus[j] += h
            minus[j] -= h
            column = -(residual(plus.reshape(-1, 3)) - residual(minus.reshape(-1, 3))) / (2 * h)
            np.testing.assert_allclose(K[dofs, j], column[dofs], rtol=0, atol=1e-7 * abs(K).max(), err_msg=f"dof {j}")

    def test_warped_quad4(self):
        system, term, state, u, K, dofs = self.setup("es_e2_segment_through_warped_quad4", 0.22)
        X = term.X.numpy()
        eps = float(term.penalty.numpy()[0])
        corners = list(term.nodes.numpy()[term.facets.numpy()[0]])
        edge = list(term.edge.numpy())
        weight = term.weight.numpy()

        def force(v):
            """The force of both wire nodes, on (wire nodes, facet nodes)."""
            x = X + v.reshape(-1, 3)
            out = np.zeros((2 + 4, 3))
            for i, e in enumerate(edge):
                f = closest_point_force(x[e], x[corners], eps, float(weight[i])).reshape(5, 3)
                out[i] += f[0]
                out[2:] += f[1:]
            return out.ravel()

        order = [3 * e + d for e in edge + corners for d in range(3)]
        h = 1e-6
        Kfd = np.zeros((18, 18))
        for col, j in enumerate(order):
            plus, minus = u.ravel().copy(), u.ravel().copy()
            plus[j] += h
            minus[j] -= h
            Kfd[:, col] = -(force(plus) - force(minus)) / (2 * h)
        np.testing.assert_allclose(K[np.ix_(order, order)], Kfd, rtol=0, atol=1e-6 * abs(Kfd).max())
        # The term's forces against the converged ones, at FEBio's
        # projection tolerance.
        out = wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE)
        term.residual(state, None, out)
        expect = force(u.ravel())
        np.testing.assert_allclose(out.numpy().ravel()[order], expect, rtol=0, atol=1e-6 * abs(expect).max())


class TestCoverage(unittest.TestCase):
    def test_seg_up_is_refused(self):
        _, model = load("es_e1_segment_through_tri3")
        record = next(r for s in model.other_sections if s.tag == "Constraints" for r in s.children)
        record.child("seg_up").value = 2
        status, note = ets.inspect_constraint(record, model)
        self.assertNotEqual(status, IMPLEMENTED)
        self.assertIn("seg_up", note)

    def test_no_effect_settings_are_named(self):
        _, model = load("es_e1_segment_through_tri3")
        record = next(r for s in model.other_sections if s.tag == "Constraints" for r in s.children)
        status, note = ets.inspect_constraint(record, model)
        self.assertEqual(status, IMPLEMENTED)
        self.assertIn("tolerance, minaug, maxaug: no effect", note)


if __name__ == "__main__":
    unittest.main()
