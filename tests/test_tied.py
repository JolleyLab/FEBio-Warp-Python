# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Tied contact, node on facet, in its penalty form (contact/tied.py).

FEBio's `tied-node-on-facet` interface: every node of the primary surface
with a projection on the secondary surface is tied to it when the interface
is activated, and the whole gap vector is held to zero by a penalty. It is
one setting of the anchored-point term (contact/anchored.py), of which
`sticky` is another. What is covered:

    suite       co26 of FEBio's test suite, the one input with this
                interface: two blocks of hex8 with matching faces that
                touch, pulled apart by 1 over ten time steps. FEBio's
                stored steps, iterations and solution norm, with FEBio's
                strategy (the input asks for BFGS)
    gap         `ti_blocks` of references/small_problems against FEBio
                4.13.0: faces that do not match (16 nodes on 4 facets) and
                start up to 0.12 apart, so the first time step closes the
                gap vector
    distance    `ti_blocks_max_distance`: `max_distance` 0.07 leaves the 8
                nodes that start farther away untied
    in a step   `ti_blocks_in_step`: the interface declared in the second
                of two steps, with its penalty on a load curve; the nodes
                are tied to the points they are over when the step starts
    special     `ti_ridge` and `ti_ridge_not_special`: four nodes above a
                ridge of the secondary surface project inside neither facet
                at their nearest node. With `special` 1 (the default) FEBio's
                projection goes through its special cases and ties them to
                the ridge edge; with 0 they are not tied. This is also the
                one comparison with FEBio of the special cases of the
                projection, which `sticky` shares
    shells      `ti_shell_on_block`: a shell patch tied to the face of a
                block with `offset_shells`, each node held half a thickness
                from the face along the facet normal as it turns
    the term    forces sum to zero; the stiffness against a difference of
                the forces, exact without a shell offset and not with one
                (FEBio leaves the turning of the normal out); the anchors
                are chosen once, stay when the surfaces move apart or the
                penalty is zero, and are kept for a restart under the keys
                every setting of the anchored-point term uses
    coverage    the inputs are runnable; refused with the reason: augmented
                Lagrangian, Lagrange multipliers, `node_reloc` 1, a tri3
                secondary, a setting that is not known, a load curve on a
                setting other than the penalty; the adjoint refuses the term

Tolerances. FEBio's log has 12 digits. The anchors are chosen once, before
the first iterate, so the result does not depend on the iterates and full
Newton (which the generated inputs ask for) meets FEBio at round-off.
Observed on CPU and on a Tesla P100 (December 2, 2026): 1.7e-12 of the
largest displacement and 3.0e-12 of the largest stress over the six cases,
with FEBio's iterations in every time step; compared at 1e-9. co26: FEBio's
10 steps and 30 iterations, the norm to 2.6e-13; compared at 1e-9.
"""

import ast
import copy
import hashlib
import json
import os
import pathlib
import re
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import FEBIO_4_13
from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.assembly.system import State
from febio_warp.contact import tied
from febio_warp.contact.anchored import AT_ACTIVATION, AnchoredPoints
from febio_warp.discretization.fields import FREE
from febio_warp.io import read_feb
from febio_warp.model import Record
from febio_warp.sensitivity.adjoint import adjoint_solve

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
SUITE = os.environ.get("FEBIO_TEST_SUITE")

AGREE = 1e-9
# Per case: iterations per time step in FEBio 4.13.0's log, and the number of tied nodes of the primary's.
FEBIO_CASES = {
    "ti_blocks": ([3] * 10, 16, 16),
    "ti_blocks_max_distance": ([3] * 10, 8, 16),
    "ti_blocks_in_step": ([1] * 5 + [3] * 5, 16, 16),
    "ti_ridge": ([4] + [3] * 9, 12, 12),
    "ti_ridge_not_special": ([4] + [3] * 9, 8, 12),
    "ti_shell_on_block": ([5] * 10, 16, 16),
}


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    if hashlib.sha256(deck.read_bytes()).hexdigest() != ref["input_sha256"]:
        raise ValueError(f"{deck.name} is not the input its FEBio reference was made from")
    return ref, read_feb(deck)


def against_febio(case, ref, model, results):
    """Largest difference from FEBio's log over all states, relative to the
    largest logged value: (displacement of every node, stress of every element)."""
    nodes_rec = next(r for r in ref["records"] if "ux" in r["data"])
    stress_rec = next(r for r in ref["records"] if "sx" in r["data"])
    logged_u, logged_s = np.array(nodes_rec["values"]), np.array(stress_rec["values"])
    nodes = model.mesh.node_index(nodes_rec["items"])
    u = np.stack([s.displacement[nodes] for s in results.states])
    stress = np.stack([np.concatenate([s.stress[b.name] for b in model.mesh.blocks]) for s in results.states])
    case.assertEqual(u.shape, logged_u.shape)
    case.assertEqual(stress.shape, logged_s.shape)
    return abs(u - logged_u).max() / abs(logged_u).max(), abs(stress - logged_s).max() / abs(logged_s).max()


def term_of(system):
    return next(t for t in system.all_terms if isinstance(t, tied.TiedNodeOnFacet))


def at_rest(system, time=0.0):
    return State(time, wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE))


class FebioAgreementTests(unittest.TestCase):
    def agree(self, name):
        ref, model = load(name)
        system = build_system(model, device=DEVICE)
        results = run(system)
        du, ds = against_febio(self, ref, model, results)
        self.assertLess(du, AGREE)
        self.assertLess(ds, AGREE)
        iterations, tied_nodes, count = FEBIO_CASES[name]
        # Short runs of full Newton whose anchors do not depend on the
        # iterates: FEBio's count in every time step.
        self.assertEqual([s.iterations for s in results.states[1:]], iterations)
        term = term_of(system)
        self.assertEqual((term.attached, term.count), (tied_nodes, count))
        return system, results

    def test_faces_that_start_apart(self):
        _, results = self.agree("ti_blocks")
        # Tied from the state at time zero on, and in every state after.
        self.assertEqual([s.contact["tie"]["attached nodes"] for s in results.states], [16] * 11)

    def test_max_distance(self):
        system, _ = self.agree("ti_blocks_max_distance")
        # The lower face of the upper block rises with x: its two rows at
        # the low end are within max_distance of the lower block.
        term = term_of(system)
        facet, _ = term.attachments()
        x = system.model.mesh.nodes[term.primary_nodes, 0]
        np.testing.assert_array_equal(facet >= 0, x < 1.0)

    def test_interface_declared_in_a_step(self):
        _, results = self.agree("ti_blocks_in_step")
        self.assertNotIn("tie", results.states[3].contact)
        self.assertEqual(results.states[-1].contact["tie"]["attached nodes"], 16)

    def test_special_cases_of_the_projection(self):
        system, _ = self.agree("ti_ridge")
        # The four nodes beside the ridge line are tied to the ridge edge:
        # on the edge of their facet in facet coordinates.
        term = term_of(system)
        facet, where = term.attachments()
        x = system.model.mesh.nodes[term.primary_nodes, 0]
        beside = abs(x - 1.02) < 1e-12
        self.assertEqual(int(beside.sum()), 4)
        self.assertTrue((facet[beside] >= 0).all())
        np.testing.assert_allclose(abs(where[beside]).max(axis=1), 1.0, atol=1e-9)

    def test_without_the_special_cases(self):
        system, _ = self.agree("ti_ridge_not_special")
        term = term_of(system)
        facet, _ = term.attachments()
        x = system.model.mesh.nodes[term.primary_nodes, 0]
        np.testing.assert_array_equal(facet < 0, abs(x - 1.02) < 1e-12)
        # FEBio's two results differ, so the pair of comparisons does test the setting.
        a, b = (np.array(load(n)[0]["records"][0]["values"]) for n in ("ti_ridge", "ti_ridge_not_special"))
        self.assertGreater(abs(a - b).max() / abs(a).max(), 1e-3)

    def test_shell_offset(self):
        self.agree("ti_shell_on_block")

    def test_the_comparison_sees_the_shell_offset(self):
        """With the offset left out the shell is pulled onto the face, far
        from FEBio's result, so the agreement above does test `offset_shells`."""
        ref, model = load("ti_shell_on_block")
        system = build_system(model, device=DEVICE)
        term_of(system).shell_offset.zero_()
        du, _ = against_febio(self, ref, model, run(system))
        self.assertGreater(du, 1e-2)

    @unittest.skipUnless(SUITE, "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite")
    def test_suite_co26(self):
        """co26 against the suite's stored steps, iterations and solution
        norm, with the value of FEBio 4.13.0 in every area (the input asks for BFGS)."""
        text = (pathlib.Path(SUITE) / "code" / "linuxGoldStandards.py").read_text()
        row = ast.literal_eval(re.search(r"'co26':\s*(\[[^\]]*\])", text).group(1))
        steps, iterations, norm = int(row[1]), int(row[2]), float(row[6])
        model = read_feb(pathlib.Path(SUITE) / "Verify" / "co26.feb")
        report = inspect_model(model)
        self.assertTrue(report.runnable, report.table())
        system = build_system(model, device=DEVICE, **FEBIO_4_13)
        results, states = run(system, keep_states=True)
        self.assertEqual(len(results.states) - 1, steps)
        # Three iterations in each of ten steps, no update of BFGS decides anything.
        self.assertEqual(sum(s.iterations for s in results.states[1:]), iterations)
        mine = float(np.linalg.norm(states[-1].u.numpy()[system.fields.bc == FREE]))
        self.assertLess(abs(mine - norm) / norm, AGREE)
        # The faces match: each of the 9 primary nodes is tied.
        term = term_of(system)
        self.assertEqual((term.attached, term.count), (9, 9))


class TermTests(unittest.TestCase):
    def moved(self, system, scale=0.05, time=0.3, seed=5):
        rng = np.random.default_rng(seed)
        return State(time, wp.array(scale * rng.standard_normal((system.n, 3)), dtype=wp.vec3d, device=DEVICE))

    def test_it_is_a_setting_of_the_anchored_point_term(self):
        _, model = load("ti_blocks")
        term = term_of(build_system(model, device=DEVICE))
        self.assertIsInstance(term, AnchoredPoints)
        self.assertEqual(term.chosen, AT_ACTIVATION)
        self.assertEqual((term.max_traction, term.snap_tol, term.gap_offset), (0.0, 0.0, 0.0))
        self.assertFalse(term.adjoint_ready)

    def stiffness_error(self, case):
        """Forces at two states and the stiffness: (|R2 - R1 + K du| / |K du|, K du, the term)."""
        _, model = load(case)
        system = build_system(model, device=DEVICE)
        term = term_of(system)
        term.update(at_rest(system))
        self.assertEqual(term.attached, term.count)
        n = system.n
        first, second = self.moved(system, seed=5), self.moved(system, seed=6)
        R = []
        for state in (first, second):
            out = wp.zeros(n, dtype=wp.vec3d, device=DEVICE)
            term.residual(state, None, out)
            R.append(out.numpy())
        # Action and reaction: the forces of each node and its facet sum to zero.
        np.testing.assert_allclose(R[0].sum(axis=0), 0.0, atol=1e-12 * abs(R[0]).max())
        # The force on each primary node is minus its traction times its area.
        np.testing.assert_allclose(
            R[1][term.primary.numpy()], term.results()["force"], rtol=1e-13, atol=1e-13 * abs(R[1]).max()
        )
        du = second.u.numpy() - first.u.numpy()
        x = wp.array(du, dtype=wp.vec3d, device=DEVICE)
        K = term.contact_matrix(wp.array(np.ones((n, 3)), dtype=wp.vec3d, device=DEVICE))
        Kx = wp.zeros(n, dtype=wp.vec3d, device=DEVICE)
        wp.sparse.bsr_mv(K, x, Kx, alpha=1.0, beta=0.0)
        own = wp.zeros(n, dtype=wp.vec3d, device=DEVICE)
        term.apply_own_tangent(x, own, 1.0)
        np.testing.assert_allclose(own.numpy(), Kx.numpy(), atol=1e-12 * abs(Kx.numpy()).max())
        return abs(R[1] - R[0] + Kx.numpy()).max() / abs(Kx.numpy()).max()

    def test_forces_and_stiffness(self):
        """With the anchors held the force is linear in the positions, and
        FEBio's stiffness is its exact derivative: R(u2) - R(u1) = -K (u2 - u1)."""
        self.assertLess(self.stiffness_error("ti_blocks"), 1e-12)

    def test_stiffness_with_a_shell_offset_is_febios(self):
        """With `offset_shells` the gap has the term -off nu, and nu turns
        with the facet. FETiedInterface::StiffnessMatrix has no part for
        that, and neither has this term: its stiffness is then not the
        derivative of its force, by about the offset over the facet size
        times the tilt."""
        error = self.stiffness_error("ti_shell_on_block")
        self.assertGreater(error, 1e-6)
        self.assertLess(error, 0.1)

    def test_shell_offsets(self):
        _, model = load("ti_shell_on_block")
        nodes = np.arange(len(model.mesh.nodes))
        half = tied.shell_offsets(model, nodes)
        shell = np.unique(model.mesh.blocks[0].connectivity)
        self.assertEqual(model.mesh.blocks[0].name, "Patch")
        np.testing.assert_allclose(half[shell], 0.05, rtol=1e-15)
        np.testing.assert_array_equal(np.delete(half, shell), 0.0)
        # Without offset_shells the term holds no offset.
        _, plain = load("ti_blocks")
        np.testing.assert_array_equal(term_of(build_system(plain, device=DEVICE)).shell_offset.numpy(), 0.0)

    def test_anchors_are_chosen_once_and_kept(self):
        _, model = load("ti_blocks_max_distance")
        system = build_system(model, device=DEVICE)
        term = term_of(system)
        term.update(at_rest(system))
        self.assertEqual(term.attached, 8)
        kept = term.attachments()
        # Later updates choose nothing and release nothing, wherever the
        # nodes are: not the 8 nodes that were too far at activation, and
        # none of the 8 that are tied, also when a time step is tried again.
        for time, seed in ((0.1, 1), (0.1, 2), (0.05, 3), (0.2, 4)):
            term.update(self.moved(system, scale=0.5, time=time, seed=seed))
            self.assertEqual(term.attached, 8)
            np.testing.assert_array_equal(term.attachments()[0], kept[0])
            np.testing.assert_array_equal(term.attachments()[1], kept[1])
        term.rollback()
        self.assertEqual(term.attached, 8)

    def test_anchors_in_the_restart_record(self):
        """The anchors of a converged state, under the keys and in the
        order every setting of the anchored-point term uses."""
        _, model = load("ti_blocks_max_distance")
        system = build_system(model, device=DEVICE)
        term = term_of(system)
        term.update(at_rest(system))
        data = term.restart_data()
        self.assertEqual(sorted(data), ["facet", "where"])
        self.assertEqual(data["facet"].shape, (term.count,))
        self.assertEqual(data["where"].shape, (term.count, 2))
        np.testing.assert_array_equal(data["facet"], term.attachments()[0])
        # Put back on a new system: tied as before, and not projected again.
        other = build_system(model, device=DEVICE)
        again = term_of(other)
        again.set_restart_data(data, at_rest(other, 0.4))
        self.assertEqual(again.attached, 8)
        again.update(self.moved(other, scale=0.5, time=0.5))
        np.testing.assert_array_equal(again.attachments()[0], data["facet"])
        # A term that did not act at the state returns to how it was built.
        again.set_restart_data(None, at_rest(other))
        self.assertEqual(again.attached, 0)

    def test_tied_at_penalty_zero(self):
        """FETiedInterface::ProjectSurface does not ask for the penalty
        (FEStickyInterface does): with the penalty at zero when the
        interface is activated the nodes are tied, and carry no force."""
        _, model = load("ti_blocks")
        system = build_system(model, device=DEVICE)
        term = term_of(system)
        term.penalty.zero_()
        term.update(at_rest(system))
        self.assertEqual(term.attached, 16)
        out = wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE)
        term.residual(self.moved(system), None, out)
        np.testing.assert_array_equal(out.numpy(), 0.0)
        self.assertIsNone(term.contact_matrix(system.free))

    def test_penalty_defaults_to_one(self):
        """FEBio's default (the constructor of FETiedInterface)."""
        _, model = load("ti_blocks")
        changed = copy.deepcopy(model)
        record = changed.contact[0]
        record.children = [c for c in record.children if c.tag != "penalty"]
        self.assertTrue(inspect_model(changed).runnable)
        term = term_of(build_system(changed, device=DEVICE))
        self.assertEqual(float(term.penalty.numpy()[0]), 1.0)
        self.assertIsNone(term.load_controller)


class CoverageTests(unittest.TestCase):
    def test_the_cases_are_runnable(self):
        for case in FEBIO_CASES:
            with self.subTest(case):
                _, model = load(case)
                report = inspect_model(model)
                self.assertTrue(report.runnable, report.table())
                row = next(e for e in report.entries if e.febio_name == "tied-node-on-facet")
                self.assertIn("never released", row.note)
        _, model = load("ti_blocks_in_step")
        row = next(e for e in inspect_model(model).entries if e.febio_name == "tied-node-on-facet")
        self.assertIn("step 2", row.where)

    def test_what_is_refused(self):
        _, model = load("ti_blocks")

        def refused(change, reason):
            changed = copy.deepcopy(model)
            change(changed)
            report = inspect_model(changed)
            self.assertFalse(report.runnable, reason)
            row = next(e for e in report.entries if e.febio_name == "tied-node-on-facet")
            self.assertIn(reason, row.note)

        def setting(tag, value):
            return lambda m: setattr(m.contact[0].child(tag), "value", value)

        refused(setting("laugon", "AUGLAG"), "augmented Lagrangian")
        refused(setting("laugon", "LAGMULT"), "Lagrange multipliers")
        # FEBio's elements keep the reference gradients of the mesh as
        # written when the nodes are moved (contact/tied.py).
        refused(setting("node_reloc", 1), "node_reloc 1")
        refused(lambda m: m.contact[0].children.append(Record("knee", value=1)), "setting 'knee'")
        for tag in ("max_distance", "search_tolerance"):
            with self.subTest(load_curve_on=tag):
                refused(
                    lambda m, tag=tag: m.contact[0].child(tag).attrs.update(lc="1"),
                    f"a load curve on {tag!r} (only the penalty's is read)",
                )

        def tri3(m):
            m.mesh.surfaces["lower_top"].facet_types[0] = "tri3"

        refused(tri3, "secondary facets other than quad4")
        refused(
            lambda m: m.contact[0].attrs.update(surface_pair="nowhere"), "surface pair 'nowhere' is not in the model"
        )
        # The settings of the augmented form are read and do nothing here.
        changed = copy.deepcopy(model)
        changed.contact[0].child("tolerance").value = 0.5
        changed.contact[0].child("maxaug").value = 3
        self.assertTrue(inspect_model(changed).runnable)

    def test_the_adjoint_refuses_the_term(self):
        _, model = load("ti_blocks")
        system = build_system(model, device=DEVICE)
        with self.assertRaisesRegex(NotImplementedError, "gradients through this term"):
            adjoint_solve(system, at_rest(system), np.zeros((system.n, 3)))

    @unittest.skipUnless(SUITE, "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite")
    def test_suite_input_is_runnable(self):
        model = read_feb(pathlib.Path(SUITE) / "Verify" / "co26.feb")
        report = inspect_model(model)
        self.assertTrue(report.runnable, report.table())


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
