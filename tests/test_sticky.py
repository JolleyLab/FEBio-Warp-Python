# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Sticky contact in its penalty form (contact/sticky.py).

FEBio's `sticky` interface in its penalty form: a node attaches when it
crosses the secondary surface (or comes within `snap_tol` of it) and is
released when the traction along the surface normal exceeds `max_traction`
(never, at zero, which is how the published mitral clip repairs use it).
What is covered:

    grasp       `st_grasp_tri3` and `st_grasp_quad4` of
                references/small_problems against FEBio 4.13.0: a rigid arm
                (tet4 with a tri3 face, hex8 with a quad4 face) that the
                input turns up into a pinned shell patch and back down. 16
                of the 20 face nodes attach in the seventh time step and
                the other 4 in the sixteenth, while the arm pulls the patch
                down; `gap_offset` along a nodal normal that FEBio takes in
                the reference configuration and does not turn with the arm;
                `flip_secondary` 1 and 0; the penalty on a load curve.
                Displacement of the 81 patch nodes and stress of the 64
                patch elements at all 20 time steps
    deformable  `st_block_on_slab`: an elastic block pushed into an elastic
                slab and pulled back. The primary is a face of the block, so
                the forces on the primary nodes act (in the grasp cases the
                primary is rigid and they are masked), and the secondary is
                a face of solid elements. Displacement of all 77 nodes and
                stress of all 24 elements
    release     `st_block_released`: the block and the slab again, with
                `max_traction` 0.2 and `snap_tol` 0.004. The nodes attach a
                time step earlier (within `snap_tol`, before they cross) and
                come off on the way back, 9, 6, 4, 1
    again       `st_block_reattached`: the same with `snap_tol` 0.02, above
                `max_traction` over the penalty (0.01), and a third stroke:
                all nodes come off, and attach again when the block is
                pushed back. On the way in, a node between the two
                distances attaches and is released in turn from one update
                to the next, and the residual in between has no force on
                it (the cap of FEBio's LoadVector); FEBio's 5, 5 and 4
                iterations of the first three time steps are met only with
                that cap
    suite       co42 of FEBio's test suite, a strip peeled off a rigid
                surface (`max_traction`, `snap_tol`; 124 nodes attach in
                the first time step and all come off by the fifteenth),
                with the two free components of the rigid body that pulls
                it held; see below
    in a step   `st_grasp_in_step`: the interface declared in the second of
                two steps, after the arm has passed through the patch; every
                node beyond the patch attaches at once, up to 0.9 away
                (FEBio's projection has no search radius).
                `st_block_snap_in_step`: an interface declared in the second
                step with nodes within `snap_tol` of the slab, not behind
                it, when the step starts, and moving away. FEBio activates
                the interface (a projection without `snap_tol`) and then
                updates it, with `snap_tol`, before the first residual of
                the step: the nodes attach where the step starts and hold
    the term    areas and normals per node written out; the stiffness
                against a difference of the forces; the forces sum to zero;
                attachments kept on a converged step and restored when a
                time step is tried again; nothing attaches at penalty zero;
                release above `max_traction` and not below, and a released
                node attaching again from the next update; `snap_tol`, and
                not at activation; the cap of the force; the activation of
                an interface of a step
    coverage    the inputs are runnable; refused with the reason: a `laugon`
                other than PENALTY and AUGLAG, a tri3 secondary, a primary with facets other
                than tri3 and quad4, a surface pair that is not found, a
                setting that is not known, a load curve on a setting other
                than the penalty, and a primary on a rigid body with a free
                component; the adjoint refuses the term

FEBio's suite has three sticky inputs (co42, sh30, sh31), all with
`max_traction` and `snap_tol`. None runs as published: in each the body
that pulls is rigid and free in two components (x, and the rotation about
y), and this code reads rigid bodies that are fixed or moved by the input.
sh30 also joins shells to solid elements and sh31 has quadratic elements.
co42 needs nothing else, so it is run with those two components held: the
strip is then pulled straight up and still peels off node by node. FEBio
4.13.0 was run on the same changed input (references/febio_suite/
held_reference.py; its results are in co42_held.json, the input is not
stored). The input asks for BFGS, and the run follows it (`**FEBIO_4_13`), since
releases too are decided at iterates: observed on CPU and on a Quadro RTX
8000, FEBio's 29 time steps at FEBio's times with FEBio's iterations in
every one (162), and the displacement of all 388 nodes within 5e-12 of the
largest at the stored states while nodes hold. In the step where the last 12
nodes come off (32 iterations) the strip is left held at one end only and
its state is found to the convergence tolerance, `dtol` 1e-3: 1.6e-5 from
FEBio's on CPU and 2.0e-6 on the GPU; compared at 1e-3. The coverage test
names what the report says of the three as published.

Tolerances. FEBio's log has 12 digits. Which point of the patch a node
attaches to is decided at an iterate of Newton's method, so agreement at
round-off needs FEBio's iterates, not only its converged states: the inputs
ask for full Newton (`max_ups` 0), and the first right-hand side of a time
step takes the increment of the rigid nodes as FEBio does, linear in the
rotation increment (FieldTable.rigid_first_increments; with the increment
of the rotation itself the last four nodes attach 1e-4 away from FEBio's
points). Observed on CPU and on a Quadro RTX 8000: 6.4e-13 of the largest
displacement and 3.4e-12 of the largest stress for the grasp, 9.1e-13 and
2.9e-12 in a step, 8.3e-13 and 7.8e-13 for the block on the slab, with
release and without, 8.3e-13 and 8.0e-13 with re-attachment, 1.6e-12 and
3.2e-12 with `snap_tol` in a step; compared at 1e-9. Iterations per time step are FEBio's
in all but one time step of `st_grasp_in_step` (4 here, 5 in FEBio, at the
convergence threshold), so a count may differ by 1.
"""

import copy
import hashlib
import json
import os
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import FEBIO_4_13
from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.assembly.system import State
from febio_warp.constraints import rigid
from febio_warp.contact import sticky
from febio_warp.io import read_feb
from febio_warp.model import Record
from febio_warp.sensitivity.adjoint import adjoint_solve

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
SUITE = os.environ.get("FEBIO_TEST_SUITE")

GRASP = 1e-9
# Iterations per time step in FEBio 4.13.0's log of each case.
FEBIO_ITERATIONS = {
    "st_grasp_tri3": [1] * 6 + [5] * 4 + [4] * 10,
    "st_grasp_quad4": [1] * 6 + [5] * 4 + [4] * 10,
    "st_grasp_in_step": [1] * 10 + [7, 4, 4, 4, 4, 4, 4, 4, 5, 4],
    "st_block_on_slab": [3, 5, 4] + [3] * 17,
    "st_block_released": [3, 5, 4] + [3] * 14 + [5, 5, 5],
    "st_block_reattached": [5, 5, 4] + [3] * 13 + [5, 5, 5, 5, 1, 1, 1, 1, 5, 5, 3, 3, 3, 3],
    "st_block_snap_in_step": [1] * 10 + [3] * 10,
}
# The suite problem run with two rigid components held (module docstring).
HELD = CASES.parent / "febio_suite" / "co42_held.json"
HELD_COMPONENTS = ("Rx_dof", "Rv_dof")
PEEL = 1e-9  # while nodes hold
FREED = 1e-3  # the step that frees the strip: FEBio's dtol


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    if hashlib.sha256(deck.read_bytes()).hexdigest() != ref["input_sha256"]:
        raise ValueError(f"{deck.name} is not the input its FEBio reference was made from")
    return ref, read_feb(deck)


def against_febio(case, ref, model, results, parts=("Leaflet",)):
    """Largest difference from FEBio's log over all states, relative to the
    largest logged value: (displacement, stress of the elements of `parts`)."""
    nodes_rec = next(r for r in ref["records"] if "ux" in r["data"])
    stress_rec = next(r for r in ref["records"] if "sx" in r["data"])
    logged_u, logged_s = np.array(nodes_rec["values"]), np.array(stress_rec["values"])
    nodes = model.mesh.node_index(nodes_rec["items"])
    u = np.stack([s.displacement[nodes] for s in results.states])
    stress = np.stack([np.concatenate([s.stress[part] for part in parts]) for s in results.states])
    case.assertEqual(u.shape, logged_u.shape)
    case.assertEqual(stress.shape, logged_s.shape)
    return abs(u - logged_u).max() / abs(logged_u).max(), abs(stress - logged_s).max() / abs(logged_s).max()


def held(model):
    """`model` (co42 of the suite) with the free components of the rigid
    body that pulls the strip held, as held_reference.py changes the input."""
    record = next(r for r in rigid.rigid_records(model) if r.name == "RigidFixed54")
    for tag in HELD_COMPONENTS:
        record.child(tag).value = 1
    return model


def facet_normals(term):
    """Per primary node, the unit normal of its kept facet in the reference
    configuration, reversed by `flip_secondary` (flat facets only)."""
    X, nodes = term.X.numpy(), term.nodes.numpy()
    y = X[nodes[term.facets.numpy()[term.attachments()[0]]]]
    nu = np.cross(y[:, 1] - y[:, 0], y[:, 3] - y[:, 0])
    return term.normal_sign * nu / np.linalg.norm(nu, axis=1, keepdims=True)


def grasp_term(model):
    """The system of a grasp case, its sticky term, and a state with the arm
    where the input puts it at time 1 (turned up through the patch) and the
    patch at rest."""
    system = build_system(model, device=DEVICE)
    term = next(t for t in system.terms if isinstance(t, sticky.Sticky))
    u = system.fields.prescribed_values(model, 1.0)
    return system, term, State(1.0, wp.array(u, dtype=wp.vec3d, device=DEVICE))


class FebioAgreementTests(unittest.TestCase):
    def agree(self, name, attached, parts=("Leaflet",), releases=False):
        ref, model = load(name)
        results = run(build_system(model, device=DEVICE))
        du, ds = against_febio(self, ref, model, results, parts)
        self.assertLess(du, GRASP)
        self.assertLess(ds, GRASP)
        ours = np.array([s.iterations for s in results.states[1:]])
        self.assertLessEqual(int(abs(ours - np.array(FEBIO_ITERATIONS[name])).max()), 1)
        # Attached nodes per state. FEBio's log does not give them, so these
        # are this code's own counts, decided at iterates: a node may attach
        # one time step earlier or later where it meets the surface near the
        # end of a step. What is asserted: the count at the end, that no
        # node is released (without `max_traction`), and the counts in time
        # with one row of the face (4 nodes here, 3 on the block) of
        # allowance.
        interface = next(iter(results.states[-1].contact))
        counts = [s.contact[interface]["attached nodes"] for s in results.states if interface in s.contact]
        self.assertEqual(counts[-1], attached[-1])
        if not releases:
            self.assertTrue((np.diff(counts) >= 0).all())
        self.assertLessEqual(int(abs(np.array(counts) - np.array(attached)).max()), 4)
        return results

    def test_grasp_by_a_tri3_face(self):
        results = self.agree("st_grasp_tri3", [0] * 7 + [16] * 9 + [20] * 5)
        # The arm holds the patch: it is pushed up, then pulled below its plane.
        uz = np.array([s.displacement[:81, 2] for s in results.states])
        self.assertGreater(uz[10].max(), 0.7)
        self.assertLess(uz[20].min(), -0.6)
        # FEBio's surface outputs of a sticky interface are zero.
        surface = results.states[-1].surface
        self.assertEqual(surface["arm"]["contact area"], 0.0)
        self.assertFalse(surface["leaflet"]["contact gap"].any())

    def test_grasp_by_a_quad4_face(self):
        self.agree("st_grasp_quad4", [0] * 7 + [16] * 9 + [20] * 5)

    def test_deformable_primary_on_a_solid_face(self):
        """`st_block_on_slab`: the primary is a face of an elastic block, so
        the forces on the primary nodes act, and the secondary is a face of
        solid elements. Nodes attach row by row: 3, 6, 9."""
        results = self.agree("st_block_on_slab", [0, 3, 6] + [9] * 18, parts=("Slab", "Block"))
        # At the end the block is pulled away from the slab and the nodes
        # hold: the net force of the interface on the block is toward the
        # slab (+z), where at the top of the stroke it pushed the block back.
        force = lambda k: results.states[k].contact["hold"]["force"].sum(axis=0)[2]
        self.assertLess(force(10), -0.1)
        self.assertGreater(force(20), 0.1)

    def test_release_and_snap(self):
        """`st_block_released`: `snap_tol` attaches the first row a time
        step before it crosses the slab (3 nodes after the first step, where
        `st_block_on_slab` has none), and `max_traction` takes the block off
        the slab on the way back, where without it all 9 nodes hold to the end."""
        results = self.agree(
            "st_block_released", [0, 3, 6] + [9] * 15 + [6, 4, 1], parts=("Slab", "Block"), releases=True
        )
        counts = [s.contact["hold"]["attached nodes"] for s in results.states]
        self.assertGreaterEqual(counts[1], 3)
        self.assertEqual(max(counts), 9)
        self.assertLess(counts[-1], 9)

    def test_released_nodes_attach_again(self):
        """`st_block_reattached`: every node comes off on the second stroke
        and attaches again on the third, with `snap_tol` above
        `max_traction` over the penalty (module docstring, "again")."""
        attached = [0, 6, 6] + [9] * 14 + [7, 6, 1] + [0] * 5 + [3] + [9] * 5
        results = self.agree("st_block_reattached", attached, parts=("Slab", "Block"), releases=True)
        counts = [s.contact["hold"]["attached nodes"] for s in results.states]
        first_free = counts.index(0, 1)
        self.assertEqual(max(counts[:first_free]), 9)
        self.assertEqual(counts[-1], 9)
        # The iterations of the first three time steps are FEBio's, which
        # they are not without the cap of the force (4, 3, 4).
        self.assertEqual([s.iterations for s in results.states[1:4]], FEBIO_ITERATIONS["st_block_reattached"][:3])

    def test_snap_tol_of_an_interface_declared_in_a_step(self):
        """`st_block_snap_in_step`: the nodes within `snap_tol` when step 2
        starts attach before its first residual and hold while the block
        moves away (module docstring, "in a step")."""
        results = self.agree("st_block_snap_in_step", [3] * 10, parts=("Slab", "Block"))
        self.assertNotIn("hold", results.states[10].contact)
        self.assertEqual(results.states[11].contact["hold"]["attached nodes"], 3)
        # The interface pulls the block toward the slab at the end.
        self.assertGreater(results.states[-1].contact["hold"]["force"].sum(axis=0)[2], 0.01)

    @unittest.skipUnless(SUITE, "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite")
    def test_suite_peel_with_the_pulling_body_held(self):
        """co42 with the two free components of its rigid body held, against
        FEBio 4.13.0 on the same changed input (module docstring)."""
        ref = json.loads(HELD.read_text())
        deck = pathlib.Path(SUITE) / ref["suite_input"]
        if hashlib.sha256(deck.read_bytes()).hexdigest() != ref["suite_input_sha256"]:
            self.skipTest(f"{deck.name} of this checkout is not the one the reference was made from")
        model = held(read_feb(deck))
        report = inspect_model(model)
        self.assertTrue(report.runnable, report.table())
        results = run(build_system(model, device=DEVICE, **FEBIO_4_13))
        # FEBio's time steps (the stepper follows the iteration counts).
        self.assertEqual(len(results.times), len(ref["times"]))
        np.testing.assert_allclose(results.times, ref["times"], rtol=1e-8)
        ours = np.array([s.iterations for s in results.states[1:]])
        self.assertLessEqual(int(abs(ours - np.array(ref["iterations"])).max()), 1)
        counts = [s.contact["Sticky01"]["attached nodes"] for s in results.states]
        # The strip lies on the surface: nothing is behind it at
        # activation, where FEBio tests without snap_tol. In the first time
        # step the nodes within snap_tol attach (124 in its first update)
        # and those near the lifted end come off again: 92 hold at its end.
        # From there they come off a row (4 nodes) or more per step, and
        # none attaches again. These are this code's counts, decided at
        # iterates: two rows of allowance.
        self.assertEqual(counts[0], 0)
        self.assertLessEqual(abs(counts[1] - 92), 8)
        self.assertTrue((np.diff(counts[1:]) <= 0).all())
        self.assertEqual(counts[-1], 0)
        freed = counts.index(0, 1)
        self.assertLessEqual(abs(freed - 15), 1)
        nodes = model.mesh.node_index(ref["items"])
        for state, values in zip(ref["steps"], ref["values"]):
            with self.subTest(state=state):
                logged = np.array(values)
                difference = abs(results.states[state].displacement[nodes] - logged).max() / abs(logged).max()
                self.assertLess(difference, FREED if state == freed else PEEL)

    def test_interface_declared_in_a_step(self):
        # All 20 nodes attach in the first update of step 2, the farthest
        # 0.9 from the patch. The term does not act in step 1.
        results = self.agree("st_grasp_in_step", [20] * 10)
        self.assertNotIn("grasp", results.states[5].contact)

    def test_the_comparison_sees_the_offset(self):
        """With the offset left out the result is far from FEBio's, so the
        agreement above does test `gap_offset` and the normal it is along."""
        ref, model = load("st_grasp_tri3")
        system = build_system(model, device=DEVICE)
        next(t for t in system.terms if isinstance(t, sticky.Sticky)).offset.zero_()
        du, _ = against_febio(self, ref, model, run(system))
        self.assertGreater(du, 1e-2)


class TermTests(unittest.TestCase):
    def test_areas_and_normals_written_out(self):
        """A unit square as one quad4 and as two tri3, in the plane z = 0."""
        X = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
        nodes, area, normal = sticky.nodal_areas_and_normals(X, [np.array([0, 1, 2, 3])])
        np.testing.assert_array_equal(nodes, [0, 1, 2, 3])
        # FE_QUAD4NI: weight 1 at each corner, Jacobian 1/4 for a unit square.
        np.testing.assert_allclose(area, 0.25, rtol=1e-15)
        np.testing.assert_allclose(normal, [[0, 0, 1]] * 4, atol=1e-15)
        # FE_TRI3NI: a third of each triangle to each of its nodes.
        _, area, normal = sticky.nodal_areas_and_normals(X, [np.array([0, 1, 2]), np.array([0, 2, 3])])
        np.testing.assert_allclose(area, [1 / 3, 1 / 6, 1 / 3, 1 / 6], rtol=1e-15)
        np.testing.assert_allclose(normal, [[0, 0, 1]] * 4, atol=1e-15)

    def test_offset_is_along_the_reference_normal(self):
        """The face of the arm is flat and tilted 20 degrees down about x in
        the reference configuration: its normal is (0, sin 20, cos 20) at
        every node, and the offset is 0.2 along it whatever the arm does."""
        _, model = load("st_grasp_tri3")
        _, term, state = grasp_term(model)
        expected = 0.2 * np.array([0.0, np.sin(np.radians(20.0)), np.cos(np.radians(20.0))])
        np.testing.assert_allclose(term.offset.numpy(), np.tile(expected, (term.count, 1)), atol=1e-14)
        term.update(state)
        np.testing.assert_allclose(term.offset.numpy(), np.tile(expected, (term.count, 1)), atol=1e-14)
        # The face of 3 x 4 quads of 3.7 x 5.1 has that area.
        np.testing.assert_allclose(term.area.numpy().sum(), 3.7 * 5.1, rtol=1e-13)

    def test_forces_and_stiffness(self):
        for case in ("st_grasp_tri3", "st_grasp_quad4"):
            with self.subTest(case):
                _, model = load(case)
                system, term, state = grasp_term(model)
                term.update(state)
                # At time 1 the arm has turned 30 degrees: all 20 nodes are beyond the patch.
                self.assertEqual(term.attached, 20)
                facet, where = term.attachments()
                self.assertTrue((facet >= 0).all())
                self.assertLessEqual(abs(where).max(), 1.0 + term.search_tolerance)
                n = system.n
                R = wp.zeros(n, dtype=wp.vec3d, device=DEVICE)
                term.residual(state, None, R)
                R = R.numpy()
                scale = abs(R).max()
                self.assertGreater(scale, 1.0)
                # Action and reaction: the forces of each node and its facet sum to zero.
                np.testing.assert_allclose(R.sum(axis=0), 0.0, atol=1e-12 * scale)
                # The force on each arm node, as the results give it.
                out = term.results()
                entries = term.primary.numpy()
                np.testing.assert_allclose(R[entries], out["force"], rtol=1e-13, atol=1e-13 * scale)
                # The force is linear with the attachments held, so
                # R(u + du) - R(u) = -K du to round-off, with K from the
                # matrix and from `apply_own_tangent`.
                rng = np.random.default_rng(3)
                du = rng.standard_normal((n, 3))
                moved = State(1.0, wp.array(state.u.numpy() + du, dtype=wp.vec3d, device=DEVICE))
                R2 = wp.zeros(n, dtype=wp.vec3d, device=DEVICE)
                term.residual(moved, None, R2)
                ones = wp.array(np.ones((n, 3)), dtype=wp.vec3d, device=DEVICE)
                K = term.contact_matrix(ones)
                x = wp.array(du, dtype=wp.vec3d, device=DEVICE)
                Kx = wp.zeros(n, dtype=wp.vec3d, device=DEVICE)
                wp.sparse.bsr_mv(K, x, Kx, alpha=1.0, beta=0.0)
                tol = 1e-12 * abs(Kx.numpy()).max()
                np.testing.assert_allclose(R2.numpy() - R, -Kx.numpy(), atol=tol)
                own = wp.zeros(n, dtype=wp.vec3d, device=DEVICE)
                term.apply_own_tangent(x, own, 1.0)
                np.testing.assert_allclose(own.numpy(), Kx.numpy(), atol=tol)
                # FEBio's stiffness is symmetric.
                Kt = wp.zeros(n, dtype=wp.vec3d, device=DEVICE)
                wp.sparse.bsr_mv(wp.sparse.bsr_transposed(K), x, Kt, alpha=1.0, beta=0.0)
                np.testing.assert_allclose(Kt.numpy(), Kx.numpy(), atol=tol)

    def test_attachments_are_kept_and_restored(self):
        _, model = load("st_grasp_tri3")
        system, term, beyond = grasp_term(model)
        rest = lambda time: State(time, wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE))
        # Activation with the arm below the patch: nothing attaches.
        term.update(rest(0.5))
        self.assertEqual(term.attached, 0)
        # An iterate of the step to time 1 with the arm beyond the patch.
        term.update(beyond)
        self.assertEqual(term.attached, 20)
        kept = term.attachments()
        # The step fails and is tried again to another time: the attachments
        # are those of the last converged state, none.
        term.update(rest(0.9))
        self.assertEqual(term.attached, 0)
        # The step converges: the attachments stay, also with the arm taken
        # back below the patch (no release), at the points first met.
        term.update(beyond)
        term.commit(None)
        term.update(rest(1.1))
        self.assertEqual(term.attached, 20)
        np.testing.assert_array_equal(term.attachments()[0], kept[0])
        np.testing.assert_allclose(term.attachments()[1], kept[1], rtol=1e-12, atol=1e-12)
        term.rollback()
        self.assertEqual(term.attached, 20)

    def test_release_above_max_traction(self):
        """FEStickyInterface::Update releases an attached node when nu . t
        exceeds `max_traction`, with nu the normal of its facet and t the
        penalty times the gap. A node released in an update is not tested
        for attachment in that update; in the next it is, like any other."""
        _, model = load("st_grasp_tri3")
        system, term, beyond = grasp_term(model)
        term.update(beyond)
        self.assertEqual(term.attached, 20)
        kept = term.attachments()
        # The arm back where it started, below the patch, in the same time
        # step: every node pulls on its point of the patch.
        back = State(1.0, wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE))
        term.update(back)
        self.assertEqual(term.attached, 20)  # max_traction 0: no release
        term.residual(back, None, wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE))
        pull = np.einsum("ni,ni->n", term.results()["contact traction"], facet_normals(term))
        self.assertGreater(pull.min(), 0.0)
        # Just above the largest: nothing is released.
        term.max_traction = float(pull.max()) * (1.0 + 1e-9)
        term.update(back)
        self.assertEqual(term.attached, 20)
        # In the widest gap between two of the values (rows of the face
        # pull alike): the nodes above it are released, the others not.
        ordered = np.sort(pull)
        k = int(np.argmax(np.diff(ordered)))
        self.assertGreater(ordered[k + 1] - ordered[k], 1e-3 * ordered[-1])
        term.max_traction = float(0.5 * (ordered[k] + ordered[k + 1]))
        term.update(back)
        np.testing.assert_array_equal(term.attachments()[0] < 0, pull > term.max_traction)
        self.assertEqual(term.attached, k + 1)
        self.assertLess(term.attached, 20)
        # The others keep their points.
        still = term.attachments()[0] >= 0
        np.testing.assert_array_equal(term.attachments()[0][still], kept[0][still])
        np.testing.assert_allclose(term.attachments()[1][still], kept[1][still], rtol=1e-12, atol=1e-12)
        # Below the patch nothing attaches again...
        term.update(back)
        self.assertEqual(term.attached, k + 1)
        # ... unless it is within snap_tol: the released nodes attach in the
        # next update, at the points nearest to them now.
        term.snap_tol = 10.0
        term.max_traction = float(pull.max()) * 2.0
        term.update(back)
        self.assertEqual(term.attached, 20)

    def test_snap_tol_attaches_before_crossing(self):
        """The attachment test is nu . (q - x) > -snap_tol: a node within
        `snap_tol` of the surface on the near side attaches."""
        _, model = load("st_grasp_tri3")
        for snap, expected in ((0.0, 0), (10.0, 20)):
            with self.subTest(snap_tol=snap):
                system, term, _ = grasp_term(model)
                term.snap_tol = snap
                # The arm where it starts, below the patch. The first update
                # is the activation, where FEBio tests without snap_tol.
                rest = State(0.5, wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE))
                term.update(rest)
                self.assertEqual(term.attached, 0)
                term.update(rest)
                self.assertEqual(term.attached, expected)

    def test_force_is_capped_above_max_traction(self):
        """FEStickyInterface::LoadVector sets the traction of a node to zero
        where nu . t exceeds `max_traction`. That is a node which attached
        in the last update by `snap_tol`: it is attached, has its
        stiffness, and carries no force until the next update releases it."""
        _, model = load("st_grasp_tri3")
        system, term, _ = grasp_term(model)
        term.snap_tol = 10.0
        rest = State(0.5, wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE))
        term.update(rest)  # activation: nothing is behind the patch
        term.update(rest)  # every node attaches from below, within snap_tol
        self.assertEqual(term.attached, 20)
        out = wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE)
        term.residual(rest, None, out)
        pull = np.einsum("ni,ni->n", term.results()["contact traction"], facet_normals(term))
        self.assertGreater(pull.min(), 0.0)
        # A limit between two of the pulls: the nodes above it have no
        # traction and add nothing to the residual; the others are as before.
        ordered = np.sort(pull)
        k = int(np.argmax(np.diff(ordered)))
        term.max_traction = float(0.5 * (ordered[k] + ordered[k + 1]))
        capped = wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE)
        term.residual(rest, None, capped)
        traction = term.results()["contact traction"]
        above = pull > term.max_traction
        self.assertTrue(above.any() and not above.all())
        self.assertFalse(traction[above].any())
        np.testing.assert_allclose(
            np.einsum("ni,ni->n", traction, facet_normals(term))[~above], pull[~above], rtol=1e-12
        )
        self.assertEqual(term.attached, 20)  # still attached, with their stiffness
        self.assertEqual(term.contact_matrix(system.free).nnz_sync() > 0, True)
        self.assertLess(abs(capped.numpy()).sum(), abs(out.numpy()).sum())
        # The next update releases exactly those nodes.
        term.snap_tol = 0.0
        term.update(rest)
        np.testing.assert_array_equal(term.attachments()[0] < 0, above)

    def test_activation_of_an_interface_of_a_step(self):
        """`activate` (FEStickyInterface::Activate, when the step starts) is
        the projection without `snap_tol`, with the penalty of the time the
        step starts at; the first update of the step's first time step then
        tests with `snap_tol` at the same positions. Once only."""
        _, model = load("st_grasp_tri3")
        system, term, beyond = grasp_term(model)
        term.snap_tol = 10.0
        rest = State(1.0, wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE))
        term.activate(rest)
        self.assertEqual(term.attached, 0)  # below the patch: not behind it
        term.update(State(1.1, rest.u))
        self.assertEqual(term.attached, 20)  # within snap_tol
        term.activate(State(1.1, beyond.u))  # a second call does nothing
        self.assertEqual(term.attached, 20)
        # A time step tried again starts from what the activation left.
        system, term, beyond = grasp_term(model)
        term.activate(beyond)
        self.assertEqual(term.attached, 20)
        term.update(State(1.1, rest.u))
        term.rollback()
        self.assertEqual(term.attached, 20)

    def test_nothing_attaches_at_penalty_zero(self):
        """The penalty is also the switch (FEStickyInterface::Update tests
        attachment only while it is not zero). The curve of the input is
        zero at time zero."""
        _, model = load("st_grasp_tri3")
        system, term, beyond = grasp_term(model)
        term.update(State(0.0, beyond.u))
        self.assertEqual(term.attached, 0)
        self.assertIsNone(term.contact_matrix(system.free))
        term.update(State(0.05, beyond.u))
        self.assertEqual(term.attached, 20)

    def test_nodes_beyond_the_patch_at_activation_attach(self):
        """FEStickyInterface::Activate projects the surface once: with a
        penalty that is not zero then, what is beyond the surface attaches
        and the first time step starts from it."""
        _, model = load("st_grasp_tri3")
        _, term, beyond = grasp_term(model)
        term.update(State(0.05, beyond.u))  # the first update of the term
        term.update(State(0.15, beyond.u))  # a time step starts: the kept state
        self.assertEqual(term.attached, 20)


class CoverageTests(unittest.TestCase):
    def test_the_cases_are_runnable(self):
        for case in (
            "st_block_on_slab",
            "st_block_released",
            "st_block_reattached",
            "st_grasp_tri3",
            "st_grasp_quad4",
            "st_block_snap_in_step",
            "st_grasp_in_step",
        ):
            with self.subTest(case):
                _, model = load(case)
                report = inspect_model(model)
                self.assertTrue(report.runnable, report.table())
                row = next(e for e in report.entries if e.febio_name == "sticky")
                self.assertIn("a node attaches when it crosses", row.note)
        self.assertIn("step 2", row.where)

    def test_penalty_defaults_to_one(self):
        """FEBio's default (the constructor of FEStickyInterface)."""
        _, model = load("st_grasp_tri3")
        changed = copy.deepcopy(model)
        record = changed.contact[0]
        record.children = [c for c in record.children if c.tag != "penalty"]
        self.assertTrue(inspect_model(changed).runnable)
        _, term, _ = grasp_term(changed)
        self.assertEqual(float(term.penalty.numpy()[0]), 1.0)
        self.assertIsNone(term.load_controller)

    def test_what_is_refused(self):
        _, model = load("st_grasp_tri3")
        changed = copy.deepcopy(model)
        # FEBio's enum for sticky is PENALTY and AUGLAG (built,
        # tests/test_sticky_auglag.py); any other value is refused.
        changed.contact[0].child("laugon").value = "LAGMULT"
        report = inspect_model(changed)
        self.assertFalse(report.runnable)
        row = next(e for e in report.entries if e.febio_name == "sticky")
        self.assertIn("laugon 'LAGMULT'", row.note)
        # Release and snap are read.
        changed = copy.deepcopy(model)
        changed.contact[0].child("max_traction").value = 0.01
        changed.contact[0].child("snap_tol").value = 0.01
        self.assertTrue(inspect_model(changed).runnable)
        # The patch as the primary and the tri3 face of the arm as the secondary.
        changed = copy.deepcopy(model)
        pair = next(r for r in changed.mesh.other if r.tag == "SurfacePair")
        pair.child("primary").value, pair.child("secondary").value = "leaflet", "arm"
        row = next(e for e in inspect_model(changed).entries if e.febio_name == "sticky")
        self.assertIn("secondary facets other than quad4", row.note)

        def refused(change, reason):
            changed = copy.deepcopy(model)
            change(changed)
            report = inspect_model(changed)
            self.assertFalse(report.runnable, reason)
            row = next(e for e in report.entries if e.febio_name == "sticky")
            self.assertIn(reason, row.note)

        # A primary facet of another type (sh31 of the suite has quad8).
        def quad8(m):
            m.mesh.surfaces["arm"].facet_types[0] = "quad8"

        refused(quad8, "primary facets other than tri3 and quad4")
        # A surface pair that is not in the mesh, and one that names a surface that is not.
        refused(
            lambda m: m.contact[0].attrs.update(surface_pair="nowhere"), "surface pair 'nowhere' is not in the model"
        )

        def lost(m):
            next(r for r in m.mesh.other if r.tag == "SurfacePair").child("primary").value = "nowhere"

        refused(lost, "surface 'nowhere' is not in the model")
        # A setting that is not one of FEBio's for this interface.
        refused(lambda m: m.contact[0].children.append(Record("knee", value=1)), "setting 'knee'")
        # A load curve on a setting other than the penalty: FEBio scales
        # the value by it, and here it would be read as a constant.
        for tag in ("max_traction", "snap_tol", "gap_offset"):
            with self.subTest(load_curve_on=tag):
                refused(
                    lambda m, tag=tag: m.contact[0].child(tag).attrs.update(lc="1"),
                    f"a load curve on {tag!r} (only the penalty's is read)",
                )
        self.assertTrue(inspect_model(model).runnable)  # the penalty's is read

    def test_a_primary_on_a_body_that_can_move_is_refused(self):
        """With the arm's prescribed rotation taken out, that component is
        free and the body has unknowns (since December 2, 2026 such a body
        is solved for, constraints/rigid_system.py). The sticky surface is
        then on a body with unknowns, and the interface is read: the system
        carries its stiffness to the body. `st_grasp_free_arm` is this
        input with a moment on the arm, in a dynamic step, against FEBio
        (tests/test_rigid_contact.py). The method keeps its name from when
        this was refused."""
        _, model = load("st_grasp_tri3")
        changed = copy.deepcopy(model)
        section = next(r for r in changed.other_sections if r.tag == "Rigid")
        section.children = [c for c in section.children if c.name != "turn"]
        report = inspect_model(changed)
        self.assertTrue(report.runnable, report.table())
        self.assertIn("rigid body with unknowns", report.table())

    def test_the_adjoint_refuses_the_term(self):
        _, model = load("st_grasp_tri3")
        system, _, state = grasp_term(model)
        with self.assertRaisesRegex(NotImplementedError, "gradients through this term"):
            adjoint_solve(system, state, np.zeros((system.n, 3)))

    @unittest.skipUnless(SUITE, "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite")
    def test_suite_sticky_inputs(self):
        """The three sticky inputs of the FEBio test suite (commit 986005f)
        as published. In each the rigid body that pulls is free in two
        components. Until December 2, 2026 that refused all three; since
        then such a body has unknowns (constraints/rigid_system.py), and
        co42 runs as published and agrees with FEBio
        (tests/test_rigid_unknowns.py): its sticky interface (with
        `max_traction` and `snap_tol`) and the node set tied to the body are
        read. sh30 also joins shells to solid elements, and sh31 has quad8
        facets and quadratic elements; both tie nodes of a shell part."""
        for name, runs, sticky_reads, others in (
            ("co42", True, True, ()),
            ("sh30", False, True, ("shell attached to solid elements",)),
            ("sh31", False, False, ("shell attached to solid elements", "hex20", "quad8")),
        ):
            with self.subTest(name):
                model = read_feb(pathlib.Path(SUITE) / "Verify" / f"{name}.feb")
                report = inspect_model(model)
                self.assertEqual(report.runnable, runs, report.table())
                row = next(e for e in report.entries if e.febio_name == "sticky")
                if sticky_reads:
                    self.assertIn("released above max_traction", row.note)
                else:
                    self.assertIn("primary facets other than tri3 and quad4", row.note)
                table = report.table()
                for other in others:
                    self.assertIn(other, table)
                tied = next(e for e in report.entries if e.febio_name == "rigid" and e.category == "boundary condition")
                if runs:
                    self.assertIn("rigid body with unknowns", table)
                    self.assertIn("which has unknowns", tied.note)
        # With the body held nothing else of co42 is refused.
        model = held(read_feb(pathlib.Path(SUITE) / "Verify" / "co42.feb"))
        report = inspect_model(model)
        self.assertTrue(report.runnable, report.table())
        tied = next(e for e in report.entries if e.febio_name == "rigid" and e.category == "boundary condition")
        self.assertIn("16 nodes follow rigid body 'Material3'", tied.note)


if __name__ == "__main__":
    unittest.main()
