# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A suture on a ring of shells, held three ways, against FEBio.

The cases `sh_two_step_suture_ring_*` of references/small_problems
(generate_suture_ring.py; docs/design/constraints.md, section 10): a ring of
72 Lee-Sacks shells whose outer edge is the annulus, static, two steps. In
step 1 the end node E of a suture is drawn toward its start node S until
the two are 3 apart, both free to move; in step 2 a pressure loads the ring
with the suture held. The three forms:

    prescribed   a prescribed displacement of E, held: E stays where step 1
                 left it, whatever S does
    linear       `linear constraint` boundary conditions u_E = u_S + offset,
                 the offset on a load curve: the vector from S to E is held
    distance     `node distance`, relative, its target on a load curve,
                 augmented Lagrangian: the distance is held

What is compared, on FEBio's path (the value of FEBio 4.13.0 in every area):
the displacement of every node and the stress of every element at all 21
states against FEBio 4.13.0's log, the iteration counts, and what each form
holds in step 2.

Three more cases hold the suture as the annuloplasty project writes it on
the valve: S pinned, and no shell dof the parent of a `linear constraint`,
which FEBio 4.13.0 does not carry (docs/design/open_questions.md, question
33). T is the annulus node past E, tied to E:

    pinned_linear         front faces of E and T follow S with the offset,
                          their back faces drawn by the same vector
    pinned_distance       the node distance, E's front face following its
                          back face
    pinned_distance_tied  the same, T's front face following E's back face
                          and T's back face following E's by a linear
                          constraint set (penalty)

Observed on December 4, 2026, on CPU: 3.2e-12 of the largest value at most,
and FEBio's iteration count in every time step but one (the prescribed form,
6 against 5 in one time step of step 1, at the threshold of dtol).
Tolerances as tests/test_two_step_held_map.py.
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import FEBIO_4_13
from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.io import read_feb

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
CUDA = DEVICE.startswith("cuda")
AGAINST_FEBIO = 1e-7 if CUDA else 1e-9
# Iteration counts per step against FEBio: a run of tens of iterations, a
# count can move by one at the threshold of dtol (tests/test_steps.py).
COUNT = 2
STEP_1 = 10
S, E = 1, 4  # node IDs of the start and the end of the suture
STOP = 3.0  # their distance after step 1
# What a form holds is exact for the elimination (written, not solved for),
# and to the augmentation tolerance for the node distance (augtol 0.01 of
# the multiplier: observed 2e-5 of the distance).
WRITTEN = 1e-12
AUGMENTED = 1e-3
# T's back face against E's, by the penalty of the linear constraint set with
# augmentation (tol 0.01 on the multipliers): observed 3.4e-4 of E's motion.
TIED_BACK = 1e-3


def load(form):
    ref = json.loads((CASES / "febio" / f"sh_two_step_suture_ring_{form}.json").read_text())
    deck = CASES / ref["input"]
    if hashlib.sha256(deck.read_bytes()).hexdigest() != ref["input_sha256"]:
        raise ValueError(f"{deck.name} is not the input its FEBio reference was made from")
    return ref, read_feb(deck)


# FEBio 4.13.0's iterations in each step, from its log of the run that made
# the reference (the reference stores the states, not the counts).
FEBIO_ITERATIONS = {
    "prescribed": (57, 65),
    "linear": (55, 62),
    "distance": (91, 72),
    "pinned_linear": (50, 52),
    "pinned_distance": (108, 59),
    "pinned_distance_tied": (166, 54),
}
T = 5  # node ID of the node tied to E in the pinned cases


class _Ring:
    form = ""
    iterations = (0, 0)

    @classmethod
    def setUpClass(cls):
        cls.ref, cls.model = load(cls.form)
        cls.results = run(build_system(cls.model, device=DEVICE, **FEBIO_4_13))
        rec = next(r for r in cls.ref["records"] if "ux" in r["data"])
        cls.items = list(rec["items"])
        cls.u_febio = np.array(rec["values"])
        cls.u = np.stack([s.displacement[cls.model.mesh.node_index(rec["items"])] for s in cls.results.states])

    def position(self, k, node):
        i = self.items.index(node)
        return self.model.mesh.nodes[self.model.mesh.node_index([node])[0]] + self.u[k][i]

    def test_against_febio(self):
        self.assertEqual(self.u.shape, self.u_febio.shape)
        self.assertLess(abs(self.u - self.u_febio).max() / abs(self.u_febio).max(), AGAINST_FEBIO)
        srec = next(r for r in self.ref["records"] if "sx" in r["data"])
        logged = np.array(srec["values"])
        stress = np.stack([s.stress["Ring"] for s in self.results.states])
        self.assertEqual(stress.shape, logged.shape)
        self.assertLess(abs(stress - logged).max() / abs(logged).max(), AGAINST_FEBIO)
        counts = [s.iterations for s in self.results.states[1:]]
        self.assertLessEqual(abs(sum(counts[:STEP_1]) - self.iterations[0]), COUNT)
        self.assertLessEqual(abs(sum(counts[STEP_1:]) - self.iterations[1]), COUNT)

    def test_coverage(self):
        report = inspect_model(self.model)
        self.assertTrue(report.runnable, report.table())


class PrescribedTests(_Ring, unittest.TestCase):
    form = "prescribed"
    iterations = FEBIO_ITERATIONS["prescribed"]

    def test_end_node_is_held_in_space(self):
        """E does not move in step 2; S does, so the suture is not what is held."""
        for k in range(STEP_1, 21):
            np.testing.assert_allclose(self.position(k, E), self.position(STEP_1, E), rtol=0, atol=WRITTEN)
        self.assertGreater(np.linalg.norm(self.position(20, S) - self.position(STEP_1, S)), 0.5)


class LinearConstraintTests(_Ring, unittest.TestCase):
    form = "linear"
    iterations = FEBIO_ITERATIONS["linear"]

    def test_vector_from_start_to_end_is_held(self):
        """After step 1, E is STOP from S, and the vector between them is
        the same at every state of step 2 while both move."""
        v = self.position(STEP_1, E) - self.position(STEP_1, S)
        self.assertAlmostEqual(float(np.linalg.norm(v)), STOP, delta=WRITTEN * 10)
        for k in range(STEP_1, 21):
            np.testing.assert_allclose(self.position(k, E) - self.position(k, S), v, rtol=0, atol=WRITTEN * 10)
        self.assertGreater(np.linalg.norm(self.position(20, E) - self.position(STEP_1, E)), 0.5)

    def test_reaction_at_the_suture_is_febio_s(self):
        """FEBio's Rx, Ry, Rz at S (the child) and E (the parent): zero at
        the parent, which has no equation, and at the child minus the
        residual after the parent's share is carried to it
        (constraints/linear_constraints.py, `carry_reaction`). Observed
        3.7e-11 of the largest value (8.3)."""
        rec = next(r for r in self.ref["records"] if "Rx" in r["data"])
        logged = np.array(rec["values"])
        reaction = np.stack([s.reaction_force[self.model.mesh.node_index(rec["items"])] for s in self.results.states])
        self.assertEqual(reaction.shape, logged.shape)
        self.assertLess(abs(reaction - logged).max() / abs(logged).max(), AGAINST_FEBIO)

    def test_coverage_names_the_offset(self):
        notes = [e.note for e in inspect_model(self.model).entries if "by elimination" in (e.note or "")]
        self.assertEqual(len(notes), 3)
        self.assertEqual(sum("offset" in n and "load curve 1" in n for n in notes), 2)  # x and y; z is zero


class NodeDistanceTests(_Ring, unittest.TestCase):
    form = "distance"
    iterations = FEBIO_ITERATIONS["distance"]

    def test_distance_is_held(self):
        for k in range(STEP_1, 21):
            d = np.linalg.norm(self.position(k, E) - self.position(k, S))
            self.assertAlmostEqual(float(d), STOP, delta=AUGMENTED)
        self.assertGreater(np.linalg.norm(self.position(20, E) - self.position(STEP_1, E)), 0.5)


class _Pinned(_Ring):
    def shell_position(self, k, node):
        i = self.model.mesh.node_index([node])[0]
        return self.model.mesh.nodes[i] + self.results.states[k].shell_displacement[i]

    def test_no_shell_dof_is_a_parent(self):
        parents = {r.get("dof") for r in self.model.boundary if r.type == "linear constraint"}
        self.assertTrue(parents)
        self.assertFalse(parents & {"sx", "sy", "sz"})

    def test_start_node_stays(self):
        for k in range(21):
            np.testing.assert_array_equal(self.u[k][self.items.index(S)], 0.0)


class PinnedLinearTests(_Pinned, unittest.TestCase):
    form = "pinned_linear"
    iterations = FEBIO_ITERATIONS["pinned_linear"]

    def test_both_faces_of_end_and_tied_nodes_follow_the_draw(self):
        """With S pinned, u = u_S + offset on the front face is the draw, as
        the back face's prescribed displacement is: E and T move by the same
        vector on both faces, held in step 2."""
        mesh = self.model.mesh
        d = mesh.nodes[mesh.node_index([S])[0]] - mesh.nodes[mesh.node_index([E])[0]]
        d *= 1.0 - STOP / np.linalg.norm(d)
        for k in range(21):
            scale = min(k / STEP_1, 1.0)
            for node in (E, T):
                i = mesh.node_index([node])[0]
                state = self.results.states[k]
                np.testing.assert_allclose(state.displacement[i], scale * d, rtol=0, atol=WRITTEN * 10)
                np.testing.assert_allclose(state.shell_displacement[i], scale * d, rtol=0, atol=WRITTEN * 10)


class PinnedDistanceTests(_Pinned, unittest.TestCase):
    form = "pinned_distance"
    iterations = FEBIO_ITERATIONS["pinned_distance"]

    def test_distance_is_held_and_end_node_moves_as_one(self):
        for k in range(STEP_1, 21):
            d = np.linalg.norm(self.position(k, E) - self.position(k, S))
            self.assertAlmostEqual(float(d), STOP, delta=AUGMENTED)
        i = self.model.mesh.node_index([E])[0]
        for state in self.results.states:
            np.testing.assert_allclose(state.displacement[i], state.shell_displacement[i], rtol=0, atol=WRITTEN)


class PinnedDistanceTiedTests(_Pinned, unittest.TestCase):
    form = "pinned_distance_tied"
    iterations = FEBIO_ITERATIONS["pinned_distance_tied"]

    def test_tied_node_follows_the_end_node(self):
        """T's front face is written from E's back face; T's back face is
        held to E's by a penalty with augmentation (tolerance 0.01 on the
        multipliers): within TIED_BACK of E's motion."""
        mesh = self.model.mesh
        e, t = mesh.node_index([E])[0], mesh.node_index([T])[0]
        for k in range(STEP_1, 21):
            d = np.linalg.norm(self.position(k, E) - self.position(k, S))
            self.assertAlmostEqual(float(d), STOP, delta=AUGMENTED)
        for state in self.results.states:
            np.testing.assert_allclose(state.displacement[t], state.shell_displacement[e], rtol=0, atol=WRITTEN)
            gap = abs(state.shell_displacement[t] - state.shell_displacement[e]).max()
            self.assertLessEqual(gap, TIED_BACK * max(abs(state.shell_displacement[e]).max(), 1.0))


if __name__ == "__main__":
    unittest.main()
