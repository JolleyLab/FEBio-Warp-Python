# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FEBio's `edge-to-surface sliding contact` (contact/edge_to_surface_sliding.py).

Against FEBio 4.13.0 (the build at e4df3f8 with MKL Pardiso, symmetric storage, one thread;
references/small_problems, generate_edge_contact_febio.py), cases E1 and E2
of Handoff AE: a truss segment driven through one facet and back, a tri3
(the top face of a tet4) and a warped quad4 (the top face of a hex8), the
facet's nodes free in z. Compared in every state: the displacements of the
facet's and the wire's nodes and the reaction at a bottom node of the
support (the contact force), relative to the largest logged value, at
1e-9 (FEBio's log has 12 significant digits; the measured difference is
below 1e-12); and FEBio's iterations in every time step.

The stiffness is checked against central differences of the term's own
residual at held weights W (FEBio leaves their change out of its matrix),
on a tri3 and a warped quad4, with both nodes behind the facet and all
components free; the exact tangent the adjoint solves with (FEBio's plus the
change of W) against differences with W free. Gradients through the adjoint,
with the pairing of a kept State held, against differences of the
equilibrium (E1) and of the whole run (E2), each with one wire node free in
z (docs/design/contact.md, "Gradients (stage E-G)").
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
from febio_warp.io.feb import read_feb_string
from febio_warp.sensitivity.adjoint import hold_history
from febio_warp.sensitivity.check import check_equilibrium_gradients, check_parameter_gradients
from febio_warp.sensitivity.forward import parameter_sensitivity, unit_directions

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
AGREE = 1e-9
# Per case: FEBio 4.13.0's iterations in each of its time steps (its log).
FEBIO_ITERATIONS = {
    "es_e1_segment_through_tri3": [1] * 5 + [3] * 6 + [4, 3, 3, 3, 4] + [1] * 4,
    "es_e2_segment_through_warped_quad4": [1] * 5 + [3, 4, 4, 4, 5, 4, 4, 4, 3, 3, 4] + [1] * 4,
    "es_e3_beam_on_tri3_plate": [16, 7] + [4] * 8,
    "es_e3_beam_on_tri3_plate_dynamic": [2, 3, 3, 8, 5, 6] + [4] * 14,
    "es_e4_beam_on_quad4_plate": [17, 8, 4, 5, 4, 4, 4, 5, 5, 5],
    "es_e4_beam_on_quad4_plate_dynamic": [2, 3, 3, 8, 5, 5, 5] + [4] * 13,
    # E5: FEBio's iterations up to the time step where the tip, over the
    # ridge, projects on the edge the two facets share (TestPlate).
    "es_e5_beam_slid_tol_0p3": [6, 3] + [4] * 9 + [5, 4, 7, 5, 5, 5, 5, 5, 20],
    "es_e5_beam_slid_tol_0p01": [6] + [4] * 9 + [5, 5, 5, 5, 5, 4, 5, 19, 7, 10],
    "es_beam_slid_seg_up_1": [6] + [4] * 9 + [5, 5, 5, 5, 5, 4, 5, 6, 6, 6],
    "es_beam_slid_seg_up_3": [6] + [4] * 9 + [5, 5, 5, 5, 5, 4, 5, 8, 9, 8],
    "es_e6_segment_search_radius": [1] * 5 + [3] * 10 + [4] + [1] * 4,
    # E7: its 30 time steps (27 retries between them).
    "es_e7_slide_with_retries": [5] + [3] * 9 + [4] * 4 + [5] * 5 + [4] + [1] * 10,
    "es_af2_beam_past_tube_end": [6] + [3] * 9,
    "es_af2_beam_out_and_back": [6, 3, 8, 3, 3, 5]
    + [3] * 4
    + [1] * 9
    + [4]
    + [1] * 4
    + [8, 5]
    + [1] * 4
    + [4]
    + [1] * 9,
    "es_af2_wire_behind_distant_facet": [1],
    "es_af2_tip_off_flat_plate": [6, 3] + [4] * 9 + [5, 4, 5, 5, 5, 4, 4, 4, 4],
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


def compare(test, case, agree=AGREE, iterations=None, time_steps=None):
    """Run a case and compare every logged record in every state with
    FEBio's, relative to the record's largest value; and FEBio's iterations
    in every time step, or in the first `iterations` of them. With
    `time_steps`, the (one-step) case is run for that many time steps only."""
    ref, model = load(case)
    test.assertTrue(inspect_model(model).runnable)
    if time_steps is not None:
        model.steps[0].control.set("time_steps", time_steps)
    results = run(build_system(model, device=DEVICE))
    ours = [s.iterations for s in results.states[1:]]
    if iterations is None and time_steps is None:
        test.assertEqual(ours, FEBIO_ITERATIONS[case])
    else:
        count = len(ours) if iterations is None else iterations
        test.assertEqual(ours[:count], FEBIO_ITERATIONS[case][:count])
    for record in ref["records"]:
        field = "displacement" if record["data"][0] == "ux" else "reaction_force"
        nodes = model.mesh.node_index(record["items"])
        logged = np.array(record["values"])
        if time_steps is not None:  # the run is cut short; FEBio's is not
            logged = logged[: len(results.states)]
        found = np.stack([getattr(s, field)[nodes] for s in results.states])
        test.assertEqual(found.shape, logged.shape)
        scale = abs(logged).max()
        if scale == 0:  # a record of held nodes only
            test.assertEqual(abs(found).max(), 0.0, field)
        else:
            test.assertLess(abs(found - logged).max() / scale, agree, field)
    return results


class TestPlate(unittest.TestCase):
    """Stage E-C of Handoff AE: E3, E4 and E5 (generate_edge_sliding.py;
    FEBio 4.13.0 at e4df3f8 with MKL Pardiso,
    non-symmetric storage) and E6 (generate_edge_contact_febio.py).

    E3 and E4, a cantilever beam pressed onto a plate of tri3 or warped
    quad4 shells, static and dynamic: FEBio's iterations in every time step,
    every record at 1e-9 (measured: 4.2e-12).

    E5, the beam slid over facet boundaries, a ridge between facets that
    face apart and off the plate's edge: the states at 1e-7 (measured:
    1.3e-8, in the reaction at the plate's held edge), and FEBio's
    iterations up to the time step in which the tip, over the ridge,
    projects on the edge the two facets share (ProjectSpecial). Both
    facets give the same point there, so FEBio's choice between them, the
    first whose squared distance is strictly smaller, is decided by
    rounding; the facets' normals differ, so the iterates do. In our run
    the two distances are equal to the last bit at t = 0.9 (tol 0.01) and
    the first facet of the node's star is kept; FEBio takes the second.
    Made to take the second, the run follows FEBio's norms in the first two
    iterations of that time step and parts at the next such tie. So E5 is
    compared to FEBio's digits and iterations up to that time step; the
    whole run, on CPU only, by its states. On a GPU the atomic sums of the
    force round differently from run to run, the ties go either way, and
    the last time step takes from 9 to 20 iterations (FEBio: 20); in one of
    17 runs on a P100 it did not converge in 25 reformations.

    E6, E1 with `search_radius` 0.3: one end is within it of a facet node,
    the other is not and passes through the facet with no force."""

    def test_beam_on_tri3_plate(self):
        compare(self, "es_e3_beam_on_tri3_plate")

    def test_beam_on_tri3_plate_dynamic(self):
        compare(self, "es_e3_beam_on_tri3_plate_dynamic")

    def test_beam_on_warped_quad4_plate(self):
        compare(self, "es_e4_beam_on_quad4_plate")

    def test_beam_on_warped_quad4_plate_dynamic(self):
        compare(self, "es_e4_beam_on_quad4_plate_dynamic")

    def test_beam_slid_search_tol_0p3(self):
        compare(self, "es_e5_beam_slid_tol_0p3", time_steps=19)

    def test_beam_slid_search_tol_0p01(self):
        compare(self, "es_e5_beam_slid_tol_0p01", time_steps=17)

    def test_seg_up_1(self):
        """E5 at `search_tol` 0.01 with `seg_up` 1: a node changes facet in
        the first two iterations of a time step only. FEBio's iterations
        up to the tie at the ridge (t = 0.9, where ours takes 7 to FEBio's
        6 and ends at the same state), every state at 1e-9 (measured
        2.6e-10). Its states differ from those of `seg_up` 0 by 0.8 percent
        of the largest displacement from t = 0.6 on. On a GPU the tie goes
        the other way and the run does not join FEBio's again, so there it
        is compared to the time step before the tie."""
        if DEVICE == "cpu":
            compare(self, "es_beam_slid_seg_up_1", iterations=17)
        else:
            compare(self, "es_beam_slid_seg_up_1", time_steps=17)

    def test_seg_up_3(self):
        """The same with `seg_up` 3, to the time step before the second tie
        (t = 0.95, where the run parts from FEBio's by 0.8 percent and
        joins it again at t = 1). On a GPU the tie at t = 0.9 goes the other
        way, so there it is compared to the time step before it."""
        compare(self, "es_beam_slid_seg_up_3", time_steps=18 if DEVICE == "cpu" else 17)

    @unittest.skipIf(DEVICE != "cpu", "the ties at the ridge go either way on a GPU")
    def test_beam_slid_to_the_end(self):
        compare(self, "es_e5_beam_slid_tol_0p3", agree=1e-7, iterations=19)
        compare(self, "es_e5_beam_slid_tol_0p01", agree=1e-7, iterations=17)

    def test_search_radius(self):
        case = "es_e6_segment_search_radius"
        results = compare(self, case)
        # Without the radius the far end presses too, from t = 0.45: a
        # larger force.
        ref, model = load(case)
        record = next(r for sec in model.other_sections if sec.tag == "Constraints" for r in sec.children)
        record.set("search_radius", 0.0)
        unlimited = run(build_system(model, device=DEVICE))
        nodes = model.mesh.node_index(ref["records"][1]["items"])
        force = lambda res: max(abs(s.reaction_force[nodes].sum(axis=0)[2]) for s in res.states)
        self.assertGreater(force(unlimited), 1.05 * force(results))  # 1.106 and 1.009


class TestOpenEnd(unittest.TestCase):
    """Handoff AF, AF2: a surface's open end, against FEBio 4.13.0 (e4df3f8
    with MKL Pardiso, non-symmetric storage). FEBio's iterations in every
    time step, every record at 1e-9 (measured: 5.4e-12).

    AD4's three cases (generate_edge_sliding.py): a beam pressed outward in
    a tri3 tube and running 0.75 past its open end, the beam drawn out past
    the end and pushed back, and a held wire 1 behind a plate with
    `search_radius` 0. E5's beam slid off a flat plate's edge
    (generate_edge_contact_febio.py), where its tip leaves the surface with
    no ridge tie on the way.

    Two things of FEBio's model, kept here: a node 0.25 past the tube's end
    is still paired, through the search's step on interior edges, and in the
    last state it is the beam's only node in contact; a node behind a facet
    is paired at any distance with `search_radius` 0, its whole distance the
    gap."""

    @staticmethod
    def pairs(case):
        ref, model = load(case)
        system = build_system(model, device=DEVICE)
        run(system)
        (term,) = [t for t in system.terms if isinstance(t, ets.EdgeToSurfaceSliding)]
        return term.facet.numpy(), term.gap.numpy()

    def test_beam_past_tube_end(self):
        compare(self, "es_af2_beam_past_tube_end")
        facet, gap = self.pairs("es_af2_beam_past_tube_end")
        # The beam's nodes from its root at z = 0.5 to 2.75, 0.25 apart; the tube ends at z = 2.
        self.assertTrue((facet[:8] >= 0).all())  # up to z = 2.25, 0.25 past the end
        self.assertTrue((facet[8:] == -1).all())
        self.assertEqual(int(np.argmax(gap)), 7)
        self.assertTrue((gap[:7] < 0).all() and gap[7] > 0)

    def test_beam_out_and_back(self):
        compare(self, "es_af2_beam_out_and_back")

    def test_wire_behind_distant_facet(self):
        compare(self, "es_af2_wire_behind_distant_facet")
        # The same system run again: the state at time zero, which FEBio
        # writes before any residual, has no reaction in either run.
        _, model = load("es_af2_wire_behind_distant_facet")
        system = build_system(model, device=DEVICE)
        for _ in range(2):
            results = run(system)
            self.assertLess(abs(results.states[0].reaction_force).max(), 1e-12)  # 400 on a rerun before the fix
            self.assertGreater(abs(results.states[-1].reaction_force).max(), 100.0)
        facet, gap = self.pairs("es_af2_wire_behind_distant_facet")
        self.assertTrue((facet[:4] >= 0).all())
        np.testing.assert_allclose(gap[:4], 1.0, atol=1e-12)
        self.assertTrue((facet[4:] == -1).all())  # past the plate's edge

    def test_tip_off_flat_plate(self):
        compare(self, "es_af2_tip_off_flat_plate")


class TestRetries(unittest.TestCase):
    """Stage E-D of Handoff AE: E7 (generate_edge_contact_febio.py), E5's
    beam slid fast over a flat tri3 plate with `max_refs` 5 and FEBio's time
    stepper, so that time steps fail and are tried again (27 retries), those
    of the slide while the beam's nodes change facet.

    A retried time step goes on from (r, s), normal and gap of the last
    converged state and the facet of the failed attempt, as FEBio does
    (decision E2), and the beam's integration points keep what the failed
    attempt left, as FEBio's do (`beam_retry`, deviations.md row 8l). With
    both, the whole run is FEBio's: its 30 time steps at its times, with its
    iterations, every record at 1e-9 (measured: 3.8e-12, CPU and a P100).
    With the beam's points restored (`beam_retry="restored"`) the run
    follows FEBio for 16 time steps and then converges at t = 0.569906
    where FEBio does at 0.567249."""

    case = "es_e7_slide_with_retries"

    def test_all_time_steps(self):
        ref, model = load(self.case)
        self.assertTrue(inspect_model(model).runnable)
        results = run(build_system(model, device=DEVICE))
        times = ref["records"][0]["times"]
        self.assertEqual(len(results.states), len(times))
        np.testing.assert_allclose([s.time for s in results.states], times, rtol=0, atol=1e-9)
        self.assertEqual([s.iterations for s in results.states[1:]], FEBIO_ITERATIONS[self.case])
        for record in ref["records"]:
            field = "displacement" if record["data"][0] == "ux" else "reaction_force"
            nodes = model.mesh.node_index(record["items"])
            logged = np.array(record["values"])
            found = np.stack([getattr(s, field)[nodes] for s in results.states])
            self.assertLess(abs(found - logged).max() / abs(logged).max(), AGREE, field)

    def test_beam_points_restored(self):
        ref, model = load(self.case)
        results = run(build_system(model, device=DEVICE, beam_retry="restored"))
        n = 17  # the states up to t = 0.546
        times = ref["records"][0]["times"]
        np.testing.assert_allclose([s.time for s in results.states[:n]], times[:n], rtol=0, atol=1e-9)
        self.assertEqual([s.iterations for s in results.states[1:n]], FEBIO_ITERATIONS[self.case][: n - 1])
        self.assertAlmostEqual(results.states[n].time, 0.569906, places=5)
        self.assertAlmostEqual(times[n], 0.567249, places=5)


class TestInSteps(unittest.TestCase):
    """Interfaces declared in a step (STEP_CONSTRAINTS): the first projection
    is the first update of the step. Cases E8 and E9 of Handoff AE
    (generate_edge_sliding.py; FEBio 4.13.0 at e4df3f8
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

    exact = False  # FEBio's stiffness; TestExactTangent: with the change of W
    tri3_tolerance = 1e-7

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
        term.linearize(state, None, exact=self.exact)
        K = np.zeros((3 * system.n, 3 * system.n))
        nodes = set()
        for triplets in term._tangent_triplets():
            rows, cols, vals = (a.numpy() for a in triplets)
            for r, c, v in zip(rows, cols, vals):
                K[3 * r : 3 * r + 3, 3 * c : 3 * c + 3] += v
            nodes |= {*rows.tolist(), *cols.tolist()}
        if not self.exact:
            np.testing.assert_allclose(K, K.T, atol=1e-12 * abs(K).max())
        return system, term, state, u, K, [3 * k + d for k in sorted(nodes) for d in range(3)]

    def test_tri3(self):
        system, term, state, u, K, dofs = self.setup("es_e1_segment_through_tri3", 0.22)
        facet = term.facet.numpy().copy()
        weight = wp.clone(term.weight)

        def residual(v):
            moved = State(1.0, wp.array(v, dtype=wp.vec3d, device=DEVICE))
            term.update(moved)
            if not self.exact:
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
            np.testing.assert_allclose(
                K[dofs, j], column[dofs], rtol=0, atol=self.tri3_tolerance * abs(K).max(), err_msg=f"dof {j}"
            )

    def test_warped_quad4(self):
        system, term, state, u, K, dofs = self.setup("es_e2_segment_through_warped_quad4", 0.22)
        X = term.X.numpy()
        eps = float(term.penalty.numpy()[0])
        corners = list(term.nodes.numpy()[term.facets.numpy()[0]])
        edge = list(term.edge.numpy())
        held = term.weight.numpy()
        segments = term.segments.numpy()

        def force(v):
            """The force of both wire nodes, on (wire nodes, facet nodes)."""
            x = X + v.reshape(-1, 3)
            weight = held
            if self.exact:  # W at these positions: half of each segment at the node
                weight = np.zeros(len(edge))
                for a, b in segments:
                    half = np.linalg.norm(x[edge[b]] - x[edge[a]]) / 2
                    weight[a] += half
                    weight[b] += half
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


def five_node_wire():
    """E1's input with a wire of five nodes and four segments, one reversed;
    with random displacements and 0.22 down in z it has end and interior
    nodes, nodes pressing, one with gap < 0 and one with no facet."""
    deck = CASES / json.loads((CASES / "febio" / "es_e1_segment_through_tri3.json").read_text())["input"]
    text = deck.read_text()
    for old, new in [
        (
            '<node id="6">0.45,0.3,0.15</node>',
            '<node id="6">0.45,0.3,0.15</node>\n<node id="7">0.6,0.2,0.12</node>\n'
            '<node id="8">0.3,0.5,0.6</node>\n<node id="9">1.5,1.5,0.1</node>',
        ),
        (
            '<elem id="2">5,6</elem>',
            '<elem id="2">5,6</elem><elem id="3">7,6</elem><elem id="4">7,8</elem><elem id="5">8,9</elem>',
        ),
        (
            '<line2 id="1">5,6</line2>',
            '<line2 id="1">5,6</line2><line2 id="2">7,6</line2><line2 id="3">7,8</line2><line2 id="4">8,9</line2>',
        ),
        ('<NodeSet name="wire">5,6</NodeSet>', '<NodeSet name="wire">5,6,7,8,9</NodeSet>'),
    ]:
        assert old in text
        text = text.replace(old, new)
    return text


class TestExactTangent(TestStiffness):
    """The tangent the adjoint solves with, `linearize(..., exact=True)`:
    FEBio's stiffness plus the change of W, against central differences of
    the force with W free (at the positions). Measured 5e-11 (tri3) and
    7e-8 (quad4); FEBio's stiffness alone is 0.36 off on the tri3, which
    `test_febio_stiffness_is_not_the_derivative` holds."""

    exact = True
    tri3_tolerance = 1e-8

    def test_segments_of_every_kind(self):
        """Five wire nodes and four segments, one reversed: end and interior
        nodes, a node on the facet pressing, one on it with gap < 0 and one
        with no facet. Every component free; the exact tangent against the
        differences of the term's own residual (measured 6e-11)."""
        text = five_node_wire()
        system = build_system(read_feb_string(text), device=DEVICE)
        term = the_term(system)
        u = np.random.default_rng(3).uniform(-0.02, 0.02, (system.n, 3))
        u[term.edge.numpy(), 2] -= 0.22
        state = State(1.0, wp.array(u, dtype=wp.vec3d, device=DEVICE))
        term.update(state)
        facet, gap = term.facet.numpy().copy(), term.gap.numpy()
        self.assertTrue((facet < 0).any() and (gap[facet >= 0] > 0).any() and (gap[facet >= 0] < 0).any())
        term.linearize(state, None, exact=True)
        K = np.zeros((3 * system.n, 3 * system.n))
        for triplets in term._tangent_triplets():
            for r, c, v in zip(*(a.numpy() for a in triplets)):
                K[3 * r : 3 * r + 3, 3 * c : 3 * c + 3] += v

        def residual(v):
            moved = State(1.0, wp.array(v.reshape(-1, 3), dtype=wp.vec3d, device=DEVICE))
            term.update(moved)
            np.testing.assert_array_equal(term.facet.numpy(), facet)
            out = wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE)
            term.residual(moved, None, out)
            return out.numpy().ravel()

        h = 1e-6
        differences = np.zeros_like(K)
        for j in range(3 * system.n):
            plus, minus = u.ravel().copy(), u.ravel().copy()
            plus[j] += h
            minus[j] -= h
            differences[:, j] = -(residual(plus) - residual(minus)) / (2 * h)
        np.testing.assert_allclose(K, differences, rtol=0, atol=1e-8 * abs(differences).max())

    def test_febio_stiffness_is_not_the_derivative(self):
        system, term, state, u, K, dofs = self.setup("es_e1_segment_through_tri3", 0.22)
        exact = K[np.ix_(dofs, dofs)]
        term.linearize(state, None, exact=False)
        febio = np.zeros_like(K)
        for r, c, v in zip(*(a.numpy() for a in term.stiffness_triplets())):
            febio[3 * r : 3 * r + 3, 3 * c : 3 * c + 3] += v
        self.assertGreater(abs(febio[np.ix_(dofs, dofs)] - exact).max(), 0.1 * abs(exact).max())


#: The contact's, the support's and the wire's.
PARAMETERS = ["wire_on_facet.penalty", "Support.material", "Wire.material", "Wire.area"]


def free_wire(case, wire, driven, change=lambda text: text):
    """The input of `case` with only the wire node `driven` moved in z and
    the other free in z, so that the change of the weights W with the
    segment's length enters the free block (with both driven it does not)."""
    text = (CASES / json.loads((CASES / "febio" / f"{case}.json").read_text())["input"]).read_text()
    node_set = f'<NodeSet name="wire">{wire}</NodeSet>'
    assert node_set in text
    text = text.replace(node_set, f'{node_set}\n\t\t<NodeSet name="driven">{driven}</NodeSet>')
    text = text.replace('<bc name="wire_z" node_set="wire"', '<bc name="wire_z" node_set="driven"')
    return read_feb_string(change(text))


def pressed_facet(model_text):
    """The facet's nodes moved by a `normal displacement` (`press`, scale
    0.02 on the load curve) in place of being held in x and y: a parameter
    of a prescribed condition, which reaches the free components through
    lambda . dR/du at the prescribed ones."""
    held = """<bc name="top_xy" node_set="top" type="zero displacement">
\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof>
\t\t</bc>"""
    assert held in model_text
    return model_text.replace(
        held,
        """<bc name="press" surface="facet" type="normal displacement">
\t\t\t<scale lc="1">0.02</scale>
\t\t\t<surface_hint>0</surface_hint>
\t\t\t<relative>0</relative>
\t\t</bc>""",
    )


def pressing(model):
    """The system of `model` run to t = 0.5 (10 time steps), where both wire
    nodes press on the facet, with its kept States."""
    model.steps[0].control.child("solver").set("dtol", 1e-11)
    model.steps[0].control.set("time_steps", 10)
    system = build_system(model, device=DEVICE)
    _, states = run(system, keep_states=True)
    record = states[-1].restart.terms[the_term(system).name]
    np.testing.assert_array_equal(record["facet"], [0, 0])
    assert (record["gap"] > 0.0).all()
    return system, states


def largest_displacement(system, u):
    k = np.unravel_index(np.argmax(abs(u) * system.fields.free), u.shape)

    def output(u, k=k):
        dJ = np.zeros_like(u)
        dJ[k] = 1.0
        return float(u[k]), dJ

    return output


class TestGradients(unittest.TestCase):
    """The adjoint, with the pairing of the kept State held, against
    differences: the largest free displacement (the free wire node's z) with
    respect to `penalty`, the support's material and the wire's material and
    area. Leaving the change of W out of the adjoint's tangent puts them
    1.3e-2 (E1) and 5e-3 (E2) off."""

    def assert_rows(self, rows, rtol):
        """Every row that the adjoint or the differences give as nonzero
        (an adjoint wrongly zero is checked too); the density of the wire is
        the one that moves nothing in a static step."""
        checked = [row for row in rows if row.adjoint != 0.0 or row.finite_difference != 0.0]
        self.assertGreaterEqual(
            {row.parameter for row in checked}, {key for key in PARAMETERS if key != "Wire.material"}
        )
        for row in checked:
            self.assertLess(row.relative_error, rtol, msg=f"{row.parameter} {row.index}")

    def test_equilibrium_tri3(self):
        """E1 with the upper wire node free in z: differences of the
        equilibrium at the State; measured 2e-6."""
        system, states = pressing(free_wire("es_e1_segment_through_tri3", "5,6", 5))
        output = largest_displacement(system, states[-1].u.numpy())
        rows = check_equilibrium_gradients(system, states[-1], output, rel_step=1e-4, parameters=PARAMETERS)
        self.assert_rows(rows, 1e-5)

    def test_run_warped_quad4(self):
        """E2 with the upper wire node free in z: differences of the whole
        run; measured 2e-5. Not of the equilibrium at the State: the closest
        point on a quad4 stops at FEBio's tolerance and holds (r, s) for a
        small change (1e-3 off; docs/design/contact.md)."""
        system, states = pressing(free_wire("es_e2_segment_through_warped_quad4", "9,10", 9))
        output = largest_displacement(system, states[-1].u.numpy())
        self.assert_rows(check_parameter_gradients(system, output, rel_step=1e-4, parameters=PARAMETERS), 1e-4)

    def test_prescribed_condition_parameter(self):
        """E1 with the upper wire node free and the facet pressed by a
        `normal displacement`: its `scale` against differences of the
        equilibrium (measured 2e-6) and of the run (5e-11). The force kernel
        reads work arrays the tape does not follow to u, so without the
        term's own reverse step (`_record_displacement_gradient`) the
        adjoint gives 0 here, against 0.72."""
        system, states = pressing(free_wire("es_e1_segment_through_tri3", "5,6", 5, pressed_facet))
        output = largest_displacement(system, states[-1].u.numpy())
        keys = ["press.scale", "wire_on_facet.penalty"]
        for rows in (
            check_equilibrium_gradients(system, states[-1], output, rel_step=1e-4, parameters=keys),
            check_parameter_gradients(system, output, rel_step=1e-4, parameters=keys),
        ):
            self.assertEqual({row.parameter for row in rows}, set(keys))
            for row in rows:
                self.assertNotEqual(row.finite_difference, 0.0)
                self.assertLess(row.relative_error, 1e-5, msg=row.parameter)

    def test_recorded_reverse_step(self):
        """The term's own reverse step alone, on the wire of five nodes: u.grad
        after a reverse pass seeded with a random lambda at R, against
        central differences of lambda . R in every component (measured 4e-9
        of the largest entry). Holds the weight part, which no parameter of
        the gradient cases reaches (their prescribed components are the
        facet's)."""
        system = build_system(read_feb_string(five_node_wire()), device=DEVICE)
        term = the_term(system)
        rng = np.random.default_rng(3)
        u0 = rng.uniform(-0.02, 0.02, (system.n, 3))
        u0[term.edge.numpy(), 2] -= 0.22
        lam = rng.uniform(-1.0, 1.0, (system.n, 3))

        def residual(v):
            moved = State(1.0, wp.array(v.reshape(-1, 3), dtype=wp.vec3d, device=DEVICE))
            term.update(moved)
            out = wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE)
            term.residual(moved, None, out)
            return out.numpy()

        u = wp.array(u0, dtype=wp.vec3d, device=DEVICE, requires_grad=True)
        state = State(1.0, u)
        tape = wp.Tape()
        with tape:
            term.update(state)
            out = wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE, requires_grad=True)
            term.residual(state, None, out)
        tape.backward(grads={out: wp.array(lam, dtype=wp.vec3d, device=DEVICE)})
        got = u.grad.numpy().copy()
        tape.zero()
        h = 1e-6
        expect = np.zeros(3 * system.n)
        for j in range(3 * system.n):
            plus, minus = u0.ravel().copy(), u0.ravel().copy()
            plus[j] += h
            minus[j] -= h
            expect[j] = ((residual(plus) - residual(minus)) * lam).sum() / (2 * h)
        np.testing.assert_allclose(got.ravel(), expect, rtol=0, atol=1e-7 * abs(expect).max())

    def test_prescribed_condition_parameter_dynamic(self):
        """The same `scale` through the sweep over the steps of a dynamic run
        (`run_gradient`), with rhoi 0.5 (alpha_f 2/3) and a wire of density
        5: against differences of the run (measured 6e-10; 0 with the term's
        reverse step left out)."""

        def dynamic(text):
            text = pressed_facet(text).replace("<analysis>STATIC</analysis>", "<analysis>DYNAMIC</analysis>")
            text = text.replace("<max_refs>25</max_refs>", "<max_refs>25</max_refs><rhoi>0.5</rhoi>")
            wire = "<density>1</density>\n\t\t\t<E>1000</E>"
            assert wire in text and "<analysis>DYNAMIC</analysis>" in text and "<rhoi>" in text
            return text.replace(wire, "<density>5</density>\n\t\t\t<E>1000</E>")

        model = free_wire("es_e1_segment_through_tri3", "5,6", 5, dynamic)
        model.steps[0].control.child("solver").set("dtol", 1e-11)
        model.steps[0].control.set("time_steps", 10)
        system = build_system(model, device=DEVICE)
        _, states = run(system, keep_states=True)
        self.assertIsNotNone(states[-1].v)
        self.assertLess(system.time_integration.alpha_f, 1.0)
        output = largest_displacement(system, states[-1].u.numpy())
        keys = ["press.scale", "wire_on_facet.penalty", "Wire.area"]
        rows = check_parameter_gradients(system, output, rel_step=1e-4, parameters=keys)
        self.assertEqual({row.parameter for row in rows}, set(keys))
        for row in rows:
            self.assertNotEqual(row.adjoint, 0.0, msg=row.parameter)
            self.assertLess(row.relative_error, 1e-6, msg=row.parameter)

    def test_state_without_record_is_refused(self):
        _, model = load("es_e1_segment_through_tri3")
        system = build_system(model, device=DEVICE)
        state = State(0.5, wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE))
        with self.assertRaisesRegex(NotImplementedError, "restart record"):
            hold_history(system, state)

    def test_forward_sensitivities_are_refused(self):
        _, model = load("es_e1_segment_through_tri3")
        system = build_system(model, device=DEVICE)
        state = State(0.5, wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE))
        with self.assertRaisesRegex(NotImplementedError, "the adjoint"):
            parameter_sensitivity(system, state, unit_directions(system, PARAMETERS))


class TestCoverage(unittest.TestCase):
    def test_seg_up_is_supported(self):
        _, model = load("es_beam_slid_seg_up_1")
        record = next(r for s in model.other_sections if s.tag == "Constraints" for r in s.children)
        status, _ = ets.inspect_constraint(record, model)
        self.assertEqual(status, IMPLEMENTED)

    def test_no_effect_settings_are_named(self):
        _, model = load("es_e1_segment_through_tri3")
        record = next(r for s in model.other_sections if s.tag == "Constraints" for r in s.children)
        status, note = ets.inspect_constraint(record, model)
        self.assertEqual(status, IMPLEMENTED)
        self.assertIn("tolerance, minaug, maxaug: no effect", note)


if __name__ == "__main__":
    unittest.main()
