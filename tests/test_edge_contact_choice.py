# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The run choice edge_contact: FEBio's `edge-to-surface sliding contact`
(the default) or this code's `edge-to-surface sliding` in its place
("closest", the preset of this code).

The reproducer (December 6, 2026; docs/design/beams.md,
'Robustness'): case E3 (a cantilever wire of six line2 elements pressed by
nodal forces onto a tri3 plate) with the plate folded into a valley along
the wire, z = 0.125 |y - 1| (14.25 degrees between its sides, as two facets
of the vessel of the remeshed TPVR baseline where a wire node came to rest),
every plate node held, the wire started on the surface 0.03 beside the
valley and free to slide into it. With FEBio's form a node that rests on the
edge between the two facets is pushed along the normal of one facet or of
the other as it changes facet: the residual jumps and has no root there, and
Newton stalls (at t = 0.3 with the invariant beam). With the closest point
the force turns continuously across the edge and the run ends; its states
are roots, and the gradient by the adjoint agrees with differences of runs.
"""

import pathlib
import re
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401

from febio_warp.analysis.choices import DEFAULTS, FEBIO, FEBIO_WARP
from febio_warp.analysis.steps import build_system, run
from febio_warp.assembly.system import SolveError
from febio_warp.contact.edge_sliding import EdgeSliding
from febio_warp.contact.edge_to_surface_sliding import EdgeToSurfaceSliding
from febio_warp.io import read_feb, read_feb_string
from febio_warp.sensitivity.adjoint import parameter_gradient

INPUTS = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems" / "inputs"
SLOPE, START = 0.125, 0.97
#: A start 0.1 up the slope: with FEBio's line search the first increment
#: crosses the valley into the far side and is cut to about a tenth at every
#: iteration on a correct tangent (19 iterations; the bracketing line search
#: takes 9).
FAR = 0.9


def valley(slope=SLOPE, start=START) -> str:
    """E3 with its plate folded into a valley along the wire (module docstring)."""
    text = (INPUTS / "es_e3_beam_on_tri3_plate.feb").read_text()
    root = ET.fromstring(re.sub(r"<!--.*?-->", "", text, flags=re.S))
    for nodes in root.iter("Nodes"):
        for n in nodes:
            x, y, z = map(float, n.text.split(","))
            if nodes.get("name") == "Beam":
                y, z = start, z - 0.05  # on the surface (E3 has it 0.05 above), beside the valley
            n.text = f"{x!r},{y!r},{z + slope * abs(y - 1.0)!r}"
    boundary = root.find("Boundary")
    boundary.remove(next(b for b in boundary if b.get("name") == "guide"))
    next(s for s in root.iter("NodeSet") if s.get("name") == "rim").text = ",".join(str(i) for i in range(1, 26))
    return ET.tostring(root, encoding="unicode")


def build(edge_contact, start=START, line_search="febio"):
    return build_system(
        read_feb_string(valley(start=start)),
        device=DEVICE,
        beams="invariant",
        edge_contact=edge_contact,
        line_search=line_search,
    )


class Choice(unittest.TestCase):
    def test_values(self):
        self.assertEqual(
            (DEFAULTS["edge_contact"], FEBIO["edge_contact"], FEBIO_WARP["edge_contact"]), ("febio", "febio", "closest")
        )
        with self.assertRaises(ValueError):
            build_system(read_feb_string(valley()), device=DEVICE, edge_contact="smooth")

    def test_the_interface_it_builds(self):
        """FEBio's form by default; with "closest", this code's interface
        under the record's name, said in the report."""
        system = build("febio")
        self.assertEqual([type(t) for t in system.terms if t.name == "beam_on_plate"], [EdgeToSurfaceSliding])
        system = build("closest")
        (term,) = [t for t in system.terms if t.name == "beam_on_plate"]
        self.assertIsInstance(term, EdgeSliding)
        self.assertEqual(float(term.penalty.numpy()[0]), 1000.0)
        self.assertEqual(float(term.radius.numpy()[0]), 0.0)
        rows = [e for e in system.report.entries if e.febio_name == "edge-to-surface sliding contact"]
        self.assertEqual(len(rows), 1)  # one row: the coverage row says what runs
        self.assertTrue(rows[0].note.startswith('edge_contact="closest"'))

    def test_declared_in_steps(self):
        """The two interfaces that the small TPVR deployment declares in its
        steps act in those steps only, as FEBio's do."""
        model = read_feb(INPUTS / "tv_small_deploy.feb")
        system = build_system(model, device=DEVICE, beams="invariant", edge_contact="closest")
        steps = {t.name: t.steps for t in system.all_terms if isinstance(t, EdgeSliding)}
        self.assertEqual(
            steps, {"Stent_top_tube": None, "Stent_bottom_tube": None, "stent_distal": (1,), "stent_proximal": (2,)}
        )

    def test_penalty_absent(self):
        """FEBio's default penalty (1) when the record has none."""
        text = re.sub(r"<penalty[^>]*>[^<]*</penalty>", "", valley(), count=1)
        system = build_system(read_feb_string(text), device=DEVICE, beams="invariant", edge_contact="closest")
        (term,) = [t for t in system.terms if t.name == "beam_on_plate"]
        self.assertEqual(float(term.penalty.numpy()[0]), 1.0)

    def test_friction_is_refused(self):
        text = valley().replace("<seg_up>", "<fric_coeff>0.1</fric_coeff><seg_up>", 1)
        with self.assertRaises(ValueError):
            build_system(read_feb_string(text), device=DEVICE, beams="invariant", edge_contact="closest")


class Valley(unittest.TestCase):
    def test_febio_form_stalls(self):
        with self.assertRaises(SolveError):
            run(build("febio"))

    def test_closest_runs_to_the_end_with_roots(self):
        system = build("closest")
        results, states = run(system, keep_states=True)
        self.assertEqual(len(results.iterations), 10)
        self.assertAlmostEqual(states[-1].time, 1.0)
        # The wire is in the valley: its free end within the penetration of the edge's line.
        tip = system.model.mesh.nodes[31] + states[-1].u.numpy()[system.fields.entry[31, 0]]
        self.assertLess(abs(tip[1] - 1.0), 0.005)  # it started 0.03 away
        # A root: the residual on the free components is small beside the load.
        system.update(states[-1])
        R = system.residual(states[-1]).numpy()
        free = np.asarray(system.fields.free, dtype=bool)
        self.assertLess(np.abs(R[free]).max(), 1e-6)

    def test_far_start_with_the_bracket(self):
        """FEBio's search takes about a tenth of the step at each iteration
        of the first time step: on the CPU it gets through in 19 iterations
        (it stalled in 25 before the rim was rounded); on a Tesla P100 it
        runs out of the 25 reformations, a path that rounding decides near a
        stall (with the host's direct solve on the device too). The bracket
        takes 9 on the CPU and 8 on the P100."""
        try:
            febio_first = run(build("closest", start=FAR)).iterations[0]
        except SolveError:
            febio_first = float("inf")
        bracket = run(build("closest", start=FAR, line_search="bracket")).iterations
        self.assertEqual(len(bracket), 10)
        self.assertLessEqual(bracket[0], 9)
        self.assertLess(bracket[0], febio_first)

    @comprehensive_tier(
        "adjoint against differences of runs through the valley with the bracket; about 11 s on one core (the runs above are the fast case)"
    )
    def test_gradients_against_differences_of_runs(self):
        """The penalty, the section and the load, through the run that slides
        from 0.1 up the slope into the valley, with both the closest-point
        contact and the bracketing line search acting."""
        system = build("closest", start=FAR, line_search="bracket")
        _, states = run(system, keep_states=True)
        weights = np.random.default_rng(0).standard_normal((system.n, 3))
        gradients, _ = parameter_gradient(system, states[-1], weights)

        def output():
            return float((weights * run(system, keep_states=True)[1][-1].u.numpy()).sum())

        keys = list(system.parameters())
        cases = [("beam_on_plate.penalty", [(0,)]), ("press.scale", [(0,)])]
        cases += [(k, [(1,), (6,)]) for k in keys if k.endswith(".section")][:1]  # E and I1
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


class BracketLineSearch(unittest.TestCase):
    """bracket_line_search on scalar works r(s) along a step."""

    def call(self, work):
        from febio_warp.solvers.nonlinear.newton import NewtonSettings, bracket_line_search

        seen = []

        def evaluate(s):
            seen.append(s)
            return work(s)

        return bracket_line_search(NewtonSettings(), work(0.0), evaluate), seen

    def test_full_step_kept(self):
        s, seen = self.call(lambda s: 1.0 - s)  # a quadratic energy: r(1) = 0
        self.assertEqual((s, seen), (1.0, [1.0]))

    def test_overshoot_bracketed(self):
        """A wall at s = 0.3 with a steep far side: r changes sign there."""
        work = lambda s: 1.0 - s if s < 0.3 else 0.7 - 50.0 * (s - 0.3)
        s, seen = self.call(work)
        self.assertLessEqual(abs(work(s)), 0.5)
        self.assertLess(len(seen), 12)
        self.assertEqual(seen[-1], s)  # the model is left at the step taken

    def test_same_sign_follows_febio(self):
        from febio_warp.solvers.nonlinear.newton import NewtonSettings, line_search

        work = lambda s: 1.0 - 0.05 * s
        theirs = line_search(NewtonSettings(), 1.0, work)
        s, _ = self.call(work)
        self.assertEqual(s, theirs)

    def test_full_step_on_lstol(self):
        """The full step is accepted on FEBio's lstol, not on the bracket's."""
        from febio_warp.solvers.nonlinear.newton import NewtonSettings, bracket_line_search, line_search

        work = lambda s: 1.0 - 1.45 * s  # r(1) / r0 = -0.45
        settings = NewtonSettings(lstol=0.3)
        theirs = line_search(settings, 1.0, work)
        self.assertNotEqual(bracket_line_search(settings, 1.0, work), 1.0)
        self.assertNotEqual(theirs, 1.0)
        self.assertEqual(bracket_line_search(NewtonSettings(), 1.0, work), 1.0)  # lstol 0.9

    def test_failed_update_with_check_jacobians(self):
        """With ls_check_jacobians a trial that fails is the far end of the
        bracket, and a failure at s = 1 hands over to FEBio's halving; without
        it the failure is raised, as FEBio's search raises it."""
        from febio_warp.solvers.nonlinear.newton import NewtonSettings, bracket_line_search

        def work(s):
            if s > 0.6:
                raise SolveError("negative Jacobian")
            return 1.0 - s if s < 0.3 else 0.7 - 50.0 * (s - 0.3)

        s = bracket_line_search(NewtonSettings(ls_check_jacobians=True), 1.0, work)
        self.assertLess(s, 0.6)
        with self.assertRaises(SolveError):
            bracket_line_search(NewtonSettings(), 1.0, work)

    def test_choice(self):
        self.assertEqual(
            (DEFAULTS["line_search"], FEBIO["line_search"], FEBIO_WARP["line_search"]),
            ("febio", "febio", "edge-contact"),
        )

    def test_preset_brackets_only_with_edge_contact(self):
        """The preset's line search is the bracket in a model with an edge
        contact, of either form, and FEBio's in any other; "bracket" asked
        for is the bracket in any model."""
        from febio_warp.analysis.choices import line_search_in_use

        cases = [
            ("edge-contact", ["edge-to-surface sliding contact"], "bracket"),
            ("edge-contact", ["edge-to-surface sliding", "sliding-elastic"], "bracket"),
            ("edge-contact", ["sliding-elastic", "contact potential"], "febio"),
            ("edge-contact", [], "febio"),
            ("bracket", [], "bracket"),
            ("febio", ["edge-to-surface sliding contact"], "febio"),
        ]
        for value, types, used in cases:
            with self.subTest(value=value, types=types):
                self.assertEqual(line_search_in_use(value, types), used)
        for edge_contact in ("febio", "closest"):
            with self.subTest(edge_contact=edge_contact):
                self.assertEqual(build(edge_contact, line_search="edge-contact").line_search, "bracket")


if __name__ == "__main__":
    unittest.main()
