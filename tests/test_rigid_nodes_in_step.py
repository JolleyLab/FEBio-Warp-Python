# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A `rigid` node set declared in a step (Handoff AG, piece 4a), against FEBio develop.

The boundary condition `rigid` (FERigidNodeSet) declared in a step ties its
nodes to a rigid body while that step runs: each node from the place it has
in the frame of the body when the step starts, and free again, with the
displacement it has, when the step ends (constraints/rigid_parts.py,
StepTie; docs/design/rigid_bodies.md, section 18).

Inputs of references/small_problems (generate_rigid_nodes_in_step.py), each
`bk_rigid_tied_nodes` in two steps, run with FEBio's value in every area and
compared with FEBio develop a2a2bdac (`febio_dev/`):

    rn_grab_moved       the upper face of a block that a nodal force has
                        displaced is tied in step 2 to a lid that the input
                        has moved and turned, and goes on with it: a body
                        kept as geometry
    rn_grab_free        the same with the rotation of the lid open in
                        step 2: a body with an unknown
    rn_release_moved    the face tied to the moved lid in step 1 and free in
                        step 2, under a nodal force
    rn_release_free     the same with the rotation of the lid open while it
                        holds the face
    rn_*_dynamic        the four with both steps dynamic: the velocity and
                        the acceleration of a node go on through the step in
                        which it is taken or let go

and `ms04` of FEBio's test suite (two plates and a bar, the lower plate let
go in step 2; dynamic), against the suite's stored steps, iterations and
norm.

Measured December 6, 2026, on CPU and a Quadro RTX 8000: FEBio's iterations
(the totals below), the logged displacement and stress within 5e-12 of the
largest value.
"""

import json
import os
import pathlib
import tempfile
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
SUITE = os.environ.get("FEBIO_TEST_SUITE")

#: FEBio develop's total of equilibrium iterations, and the tolerance on the
#: logged values, as a fraction of the largest value of a record.
FEBIO = {
    "rn_grab_moved": (30, 1e-10),
    "rn_grab_free": (41, 1e-10),
    "rn_release_moved": (32, 1e-10),
    "rn_release_free": (42, 1e-10),
    "rn_grab_moved_dynamic": (27, 1e-10),
    "rn_grab_free_dynamic": (41, 1e-10),
    "rn_release_moved_dynamic": (36, 1e-10),
    "rn_release_free_dynamic": (45, 1e-10),
}

try:
    import warp as wp

    wp.config.quiet = True
    HAVE_WARP = True
except ImportError:
    HAVE_WARP = False


def model_of(case):
    from febio_warp.io import read_feb

    ref = json.loads((CASES / "febio_dev" / f"{case}.json").read_text())
    return read_feb(CASES / ref["input"]), ref


def changed(case, old, new):
    """The Model of the input of `case` with `old` replaced by `new`, once."""
    from febio_warp.io import read_feb

    text = (CASES / "inputs" / f"{case}.feb").read_text()
    assert text.count(old) == 1, old
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "case.feb"
        path.write_text(text.replace(old, new))
        return read_feb(path)


class Reading(unittest.TestCase):
    """What the model says of a `rigid` condition of a step, and what is refused."""

    def test_step_ties(self):
        from febio_warp.constraints.rigid_parts import step_ties, tied_nodes

        for case, step in (("rn_grab_moved", 1), ("rn_release_free", 0)):
            model, _ = model_of(case)
            (tie,) = step_ties(model)
            self.assertEqual((tie.material, tie.step, tie.name), ("lid", step, "tie"))
            np.testing.assert_array_equal(tie.nodes, np.arange(18, 27))
            self.assertEqual(tied_nodes(model), {})  # none of the model

    def test_field_table(self):
        from febio_warp.discretization.fields import DEPENDENT, FREE, PRESCRIBED, build_field_table

        top = np.arange(18, 27)
        # A body kept as geometry: prescribed in the step of the tie, free in the other.
        fields = build_field_table(model_of("rn_grab_moved")[0])
        self.assertTrue((fields.steps[0].bc[top] == FREE).all())
        self.assertTrue((fields.steps[1].bc[top] == PRESCRIBED).all())
        self.assertEqual([t.step for t in fields.tied], [1])
        # A body with unknowns: dependent in the step of the tie.
        fields = build_field_table(model_of("rn_release_free")[0])
        self.assertTrue((fields.steps[0].bc[top] == DEPENDENT).all())
        self.assertTrue((fields.steps[1].bc[top] == FREE).all())
        (body,) = fields.bodies
        np.testing.assert_array_equal(body.nodes[body.acting[0] & ~body.acting[1]], top)
        np.testing.assert_array_equal(body.entries_in(1), fields.entries_of("displacement", np.arange(27, 35)))

    def report(self, model):
        from febio_warp.analysis.steps import inspect_model

        return inspect_model(model)

    def test_supported(self):
        for case in ("rn_grab_moved", "rn_grab_free"):
            report = self.report(model_of(case)[0])
            self.assertTrue(report.runnable, report.table())
            self.assertIn("while step 2 runs, from where they are when it starts", report.table())

    def test_refused_nodes_of_a_body(self):
        model = changed("rn_grab_moved", '<bc name="tie" node_set="top" type="rigid">', '<bc name="tie" node_set="all" type="rigid">')  # fmt: skip
        report = self.report(model)
        self.assertFalse(report.runnable)
        self.assertIn("8 of its nodes are nodes of rigid body 'lid' already", report.table())

    def test_refused_prescribed_nodes(self):
        held = (
            '<Boundary>\n\t\t<bc name="held" node_set="top" type="prescribed displacement">\n\t\t\t<dof>x</dof>\n'
            '\t\t\t<value lc="1">0.01</value>\n\t\t\t<relative>0</relative>\n\t\t</bc>\n'
            '\t\t<bc name="tie" node_set="top" type="rigid">'
        )
        model = changed("rn_grab_moved", '<Boundary>\n\t\t<bc name="tie" node_set="top" type="rigid">', held)
        report = self.report(model)
        self.assertFalse(report.runnable)
        self.assertIn("9 of its nodes are prescribed while the step runs", report.table())

    def test_refused_tied_twice(self):
        twice = (
            '<bc name="tie" node_set="top" type="rigid">\n\t\t\t<rb>lid</rb>\n\t\t</bc>\n'
            '\t\t<bc name="again" node_set="top" type="rigid">'
        )
        report = self.report(changed("rn_grab_moved", '<bc name="tie" node_set="top" type="rigid">', twice))
        self.assertFalse(report.runnable)
        self.assertIn("9 of its nodes are tied twice in step 2", report.table())

    def test_refused_contact_on_the_tied_nodes(self):
        """A surface on nodes that a step ties to a body with unknowns:
        refused for every interface. On a body kept as geometry the nodes
        are prescribed nodes, and nothing is refused."""
        from febio_warp.analysis.steps import _surface_on_a_body_with_unknowns
        from febio_warp.model.model import Record, Surface

        record = Record("contact", {"name": "c", "surface": "upper", "type": "contact potential"}, None, [])
        for case, refused in (("rn_grab_free", True), ("rn_grab_moved", False)):
            model, _ = model_of(case)
            facet = np.array([18, 19, 22, 21], dtype=np.int32)
            model.mesh.surfaces["upper"] = Surface("upper", ["quad4"], [facet], np.array([1]))
            note = _surface_on_a_body_with_unknowns(record, model, tied_in_a_step=True)
            self.assertEqual(bool(note), refused)
            if refused:
                self.assertIn("ties to rigid body 'lid'", note)
            self.assertEqual(_surface_on_a_body_with_unknowns(record, model), "")

    def test_refused_edge_contact_on_the_tied_nodes(self):
        """The same for the edge of an edge contact (edge-to-surface sliding
        contact, edge-to-surface contact potential): refused through
        constraint_support when a step ties its nodes to a body with
        unknowns."""
        from febio_warp.analysis.steps import _surface_on_a_body_with_unknowns
        from febio_warp.model.model import Record

        edge = Record("Edge", {"name": "rim"}, None, [Record("line2", {"id": "1"}, np.array([19, 20]), [])])
        record = Record("contact", {"name": "c", "type": "edge-to-surface sliding contact"}, None, [])
        record.children.append(Record("edgelist", {}, "rim", []))
        for case, refused in (("rn_grab_free", True), ("rn_grab_moved", False)):
            model, _ = model_of(case)
            model.mesh.other.append(edge)
            note = _surface_on_a_body_with_unknowns(record, model, tied_in_a_step=True)
            self.assertEqual(bool(note), refused)
            if refused:
                self.assertIn("edge 'rim' has nodes that a \"rigid\" condition of a step ties", note)


@unittest.skipUnless(HAVE_WARP, "Warp is not installed (pip install 'febio_warp[warp]')")
class Reduction(unittest.TestCase):
    def test_set_own(self):
        """An entry that follows in one step and is free in another: free,
        it keeps its value and takes nothing from its masters; a component
        the table was not laid out for is refused."""
        from febio_warp.assembly.reduction import Reduction

        ever = np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
        table = Reduction(4, [0, 1], np.zeros((2, 3)), [0, 1], [3, 3], DEVICE, own_in_some_step=ever)
        table.set_matrices(np.tile(np.eye(3), (2, 1, 1)))
        x = lambda: wp.array(np.arange(12.0).reshape(4, 3), dtype=wp.vec3d, device=DEVICE)
        y = x()
        table.spread(y)
        np.testing.assert_array_equal(y.numpy()[:2], [[9.0, 10.0, 11.0]] * 2)
        table.set_own(ever)
        table.set_matrices(np.array([np.zeros((3, 3)), np.eye(3)]))
        y = x()
        table.spread(y)
        np.testing.assert_array_equal(y.numpy()[:2], [[0.0, 1.0, 2.0], [9.0, 10.0, 11.0]])
        with self.assertRaisesRegex(ValueError, "not laid out"):
            table.set_own(np.ones((2, 3)))


@unittest.skipUnless(HAVE_WARP, "Warp is not installed (pip install 'febio_warp[warp]')")
class AgainstFEBio(unittest.TestCase):
    def compare(self, case):
        from febio_warp.analysis.choices import FEBIO as FEBIO_CHOICES
        from febio_warp.analysis.steps import build_system, run
        from febio_warp.output.logdata import log_records, record_values

        model, ref = model_of(case)
        results = run(build_system(model, device=DEVICE, **FEBIO_CHOICES))
        iterations, tolerance = FEBIO[case]
        self.assertEqual(sum(s.iterations for s in results.states[1:]), iterations)
        times = np.array([s.time for s in results.states])
        records = [r for r in log_records(model) if r.file is None and not r.problem]
        for r, theirs in zip(records, ref["records"], strict=True):
            with self.subTest(record=";".join(r.names)):
                at = [int(np.argmin(abs(times - t))) for t in theirs["times"]]
                np.testing.assert_allclose(times[at], theirs["times"], rtol=0, atol=1e-9)
                mine = np.array([record_values(model, r, results.states[k]) for k in at])
                logged = np.array(theirs["values"])
                self.assertLessEqual(abs(mine - logged).max(), tolerance * abs(logged).max())

    def test_grab_moved(self):
        self.compare("rn_grab_moved")

    def test_grab_free(self):
        self.compare("rn_grab_free")

    def test_release_moved(self):
        self.compare("rn_release_moved")

    def test_release_free(self):
        self.compare("rn_release_free")

    def test_grab_moved_dynamic(self):
        self.compare("rn_grab_moved_dynamic")

    def test_grab_free_dynamic(self):
        self.compare("rn_grab_free_dynamic")

    def test_release_moved_dynamic(self):
        self.compare("rn_release_moved_dynamic")

    def test_release_free_dynamic(self):
        self.compare("rn_release_free_dynamic")


@unittest.skipUnless(SUITE, "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite")
class SuiteTests(unittest.TestCase):
    def test_ms04(self):
        """`ms04`: two rigid plates joined by an elastic bar, both steps
        dynamic. The bar is tied to the upper, fixed plate by a condition of
        the model and to the lower one, which falls under a body force with
        its z translation open, by a condition of step 1; in step 2 it is
        let go and recoils. FEBio's time steps, iterations and norm.

        The norm of the suite is that of FEBio's solution vector, which each
        step starts again from the displacements of the nodes
        (FESolidSolver2::Init: m_Ut is zeroed and gathered from the mesh),
        so the equation of a body holds its displacement since the start of
        the step: the z translation of the lower plate counts from the start
        of step 2."""
        from test_febio_suite import stored_values

        from febio_warp.analysis.choices import FEBIO_4_13
        from febio_warp.analysis.steps import build_system, inspect_model, run
        from febio_warp.discretization.fields import FREE
        from febio_warp.io import read_feb

        steps, iterations, norm = stored_values()["ms04"]
        model = read_feb(pathlib.Path(SUITE) / "Verify" / "ms04.feb")
        report = inspect_model(model)
        self.assertTrue(report.runnable, report.table())
        self.assertIn("while step 1 runs", report.table())
        system = build_system(model, device=DEVICE, **FEBIO_4_13)
        results, states = run(system, keep_states=True)
        self.assertEqual(len(results.states) - 1, steps)
        self.assertLessEqual(abs(sum(s.iterations for s in results.states[1:]) - iterations), 2)
        u = states[-1].u.numpy().copy()
        (body,) = system.fields.bodies
        start = next(s for s in states if s.step == 0 and abs(s.time - 1.0) < 1e-9)
        u[body.displacement] -= start.u.numpy()[body.displacement]
        found = float(np.linalg.norm(u[system.fields.bc == FREE]))
        self.assertLess(abs(found - norm) / norm, 1e-9)


@unittest.skipUnless(HAVE_WARP, "Warp is not installed (pip install 'febio_warp[warp]')")
class Continued(unittest.TestCase):
    """A run continued from a state inside the step of the tie, and one run
    twice: the places of the tied nodes are taken again from the state."""

    def check(self, case):
        from febio_warp.analysis.choices import FEBIO as FEBIO_CHOICES
        from febio_warp.analysis.steps import build_system, run

        model, _ = model_of(case)
        system = build_system(model, device=DEVICE, **FEBIO_CHOICES)
        full, states = run(system, keep_states=True)
        last = full.states[-1].displacement
        scale = abs(last).max()
        for k in (2, 7):  # inside step 1, inside step 2
            continued = run(system, start=states[k])
            self.assertEqual(len(continued.states), len(full.states) - 1 - k)
            self.assertLessEqual(abs(continued.states[-1].displacement - last).max(), 1e-9 * scale)
        again = run(system)
        self.assertEqual([s.iterations for s in again.states], [s.iterations for s in full.states])
        self.assertLessEqual(abs(again.states[-1].displacement - last).max(), 1e-12 * scale)

    def test_grab_moved(self):
        self.check("rn_grab_moved")

    def test_grab_free(self):
        self.check("rn_grab_free")

    def test_release_moved(self):
        self.check("rn_release_moved")

    def test_release_free(self):
        self.check("rn_release_free")


@unittest.skipUnless(HAVE_WARP, "Warp is not installed (pip install 'febio_warp[warp]')")
class Gradients(unittest.TestCase):
    """None through a tie of a later step: its nodes start from the state
    that step starts from (a body kept as geometry), or are dependent
    entries (a body with unknowns). Both are refused with the reason."""

    def refused(self, case, reason):
        from febio_warp.analysis.steps import build_system, run
        from febio_warp.sensitivity.check import check_parameter_gradients

        system = build_system(model_of(case)[0], device=DEVICE)
        _, states = run(system, keep_states=True)

        def output(u):
            dJ = np.zeros_like(u)
            dJ[13, 0] = 1.0
            return float(u[13, 0]), dJ

        with self.assertRaisesRegex(NotImplementedError, reason):
            check_parameter_gradients(system, output, rel_step=1e-4)

    def test_a_body_kept_as_geometry(self):
        self.refused("rn_grab_moved", "declared in a later step")

    def test_a_body_with_unknowns(self):
        self.refused("rn_grab_free", "a rigid body with unknowns")


if __name__ == "__main__":
    unittest.main()
