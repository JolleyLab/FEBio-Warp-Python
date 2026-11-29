"""Trusses as chordae: rest lengths as parameters, and a valve-like case.

Thread G, November 2026 (docs/design/trusses_and_springs.md, section 13).
Every comparison is with FEBio 4.13.0 (source build at e4df3f8, no MKL) on
the input named, on the device of the run (CPU and CUDA).

Rest lengths (item G2)
    FEBio takes the length of a truss or a spring from its reference nodes.
    Here it is a parameter array that defaults to that distance. A changed
    rest length has a FEBio counterpart in two cases, and both are compared:

    trusses   a network of trusses only (`ch_truss_rest_length`). Its free
              node touches no other element, so where the node is drawn
              matters only through the lengths. The model here has the node
              moved and the rest lengths of FEBio's input; the current
              positions, stresses and stretches must be FEBio's.
    springs   `ch_spring_chords`. A tension-only spring with a slack length
              is a spring that much longer with no slack. The model here
              has slack_length 0 and the rest lengths raised by FEBio's
              slack length.

A valve-like case (item G3)
    `vl_fold_truss_chords`: a folded leaflet with self-contact, pressure,
    mass damping and a branched truss network in a dynamic step, one chord
    in compression. Run with FEBio's value in every area of choice.

Tolerances. FEBio logs 12 digits and converges to its own tolerances (dtol
1e-7, etol 1e-12 in these inputs), so two solutions agree to the Newton
tolerance and not to round-off. Static truss cases are compared at 1e-8 of
the largest value (measured 5e-12); the dynamic case with contact at 1e-6
(measured 1e-8 in displacement, 5e-9 in chord stress), its contact area at
1e-4 of the largest area (measured 3e-11; it is a sum over points that are
in contact or not), and its iteration count within 2 percent of FEBio's 762
(measured 761).
"""

import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from warp_febio.analysis.choices import FEBIO
from warp_febio.analysis.steps import build_system, run
from warp_febio.elements.truss_domain import TrussDomain
from warp_febio.io import read_feb

wp.config.quiet = True

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    return ref, read_feb(CASES / ref["input"])


def records(ref, name):
    """Every log record of the reference that has `name`: [(items, values
    (states, items, names), names)]."""
    return [(r["items"], np.array(r["values"]), r["data"]) for r in ref["records"] if name in r["data"]]


def close(test, value, reference, rtol, what):
    scale = np.abs(reference).max()
    test.assertLess(np.abs(np.asarray(value) - reference).max() / scale, rtol, what)


class TrussRestLengthTests(unittest.TestCase):
    """`ch_truss_rest_length`, with the junction drawn elsewhere and the rest
    lengths of FEBio's input."""

    TOLERANCE = 1e-8
    OFFSET = np.array([0.3, -0.2, 0.5])  # where the junction is drawn here, from FEBio's place

    def setUp(self):
        self.ref, self.model = load("ch_truss_rest_length")
        block = self.model.mesh.block("Chords")
        ((items, self.u_febio, _),) = records(self.ref, "ux")
        self.junction = int(self.model.mesh.node_index(items)[0])
        self.X_febio = self.model.mesh.nodes.copy()
        X = self.X_febio[block.connectivity]
        self.lengths = np.linalg.norm(X[:, 1] - X[:, 0], axis=1)  # FEBio's L0
        self.anchors = block.connectivity[:, 0]
        self.model.mesh.nodes[self.junction] += self.OFFSET

    def compare(self, results, system):
        # Current position of the junction, from the second state on: at
        # time zero nothing is solved and the model here is not at rest.
        x_febio = self.X_febio[self.junction] + self.u_febio[1:, 0]
        x = self.model.mesh.nodes[self.junction] + np.stack([s.displacement[self.junction] for s in results.states[1:]])
        close(self, x, x_febio, self.TOLERANCE, "junction position")
        ((_, stress, _),) = records(self.ref, "sx")
        close(self, np.stack([s.stress["Chords"] for s in results.states[1:]]), stress[1:], self.TOLERANCE, "stress")
        # The stretch FEBio has for these trusses: current over reference length.
        l = np.linalg.norm(x_febio[:, None, :] - self.X_febio[self.anchors][None], axis=2)
        stretch = np.stack([s.truss_stretch["Chords"] for s in results.states[1:]])
        np.testing.assert_allclose(stretch, l / self.lengths, rtol=self.TOLERANCE)
        # Two trusses are stretched and one is shortened, so both branches
        # of the law are in the comparison.
        self.assertEqual(sorted(np.sign(stretch[-1] - 1.0)), [-1.0, 1.0, 1.0])
        rows = [e for e in system.report.entries if e.febio_name == "rest length"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].where, "part Chords")
        self.assertIn("3 of 3 rest lengths differ", rows[0].note)
        self.assertIn("Not a FEBio input", rows[0].note)

    def test_rest_lengths_given_at_build_time(self):
        system = build_system(self.model, device=DEVICE, rest_length={"Chords": self.lengths})
        self.compare(run(system), system)

    def test_rest_lengths_set_on_the_parameter_array(self):
        system = build_system(self.model, device=DEVICE)
        self.assertEqual([e for e in system.report.entries if e.febio_name == "rest length"], [])
        system.parameters()["Chords.rest_length"].assign(self.lengths)
        self.compare(run(system), system)

    def test_without_them_the_moved_model_is_another_problem(self):
        """The check above can fail: with the node distances as rest lengths
        the moved model does not give FEBio's positions."""
        system = build_system(self.model, device=DEVICE)
        results = run(system)
        x = self.model.mesh.nodes[self.junction] + results.states[-1].displacement[self.junction]
        self.assertGreater(np.abs(x - self.X_febio[self.junction] - self.u_febio[-1, 0]).max(), 0.1)
        self.assertEqual([e for e in system.report.entries if e.febio_name == "rest length"], [])

    def test_mass_keeps_the_node_distance(self):
        system = build_system(self.model, device=DEVICE, rest_length={"Chords": self.lengths})
        (term,) = [t for t in system.all_terms if isinstance(t, TrussDomain)]
        X = self.model.mesh.nodes[self.model.mesh.block("Chords").connectivity]
        distance = np.linalg.norm(X[:, 1] - X[:, 0], axis=1)
        self.assertGreater(np.abs(distance - self.lengths).min(), 0.05)
        # FELinearTrussDomain::ElementMassMatrix: rho A L0 / 3 on the diagonal.
        np.testing.assert_allclose(term.mass_blocks()[:, 0, 0], term.density * 1.0 * distance / 3.0, rtol=1e-13)

    def test_what_is_refused(self):
        with self.assertRaisesRegex(ValueError, "not a truss part or a discrete set"):
            build_system(self.model, device=DEVICE, rest_length={"chords": self.lengths})
        with self.assertRaisesRegex(ValueError, "must be positive"):
            build_system(self.model, device=DEVICE, rest_length={"Chords": [1.0, 0.0, 2.0]})


class SpringRestLengthTests(unittest.TestCase):
    """`ch_spring_chords`: FEBio's slack length as a rest length."""

    TOLERANCE = 1e-8
    SLACK = 0.05  # slack_length of the set "tension_only" in the input

    def test_longer_spring_without_slack_is_febio_spring_with_slack(self):
        ref, model = load("ch_spring_chords")
        section = next(s for s in model.other_sections if s.tag == "Discrete")
        material = next(m for m in section.all("discrete_material") if m.name == "tension_only")
        self.assertEqual(float(material.get("slack_length")), self.SLACK)
        material.child("slack_length").value = 0.0
        pairs = next(p for name, p, *_ in model.discrete_sets() if name == "tension_only")
        distance = np.linalg.norm(model.mesh.nodes[pairs[:, 1]] - model.mesh.nodes[pairs[:, 0]], axis=1)
        system = build_system(model, device=DEVICE, rest_length={"tension_only": distance + self.SLACK})
        results = run(system)
        ((items, u, _),) = records(ref, "ux")
        nodes = model.mesh.node_index(items)
        close(self, np.stack([s.displacement[nodes] for s in results.states]), u, self.TOLERANCE, "displacement")
        # The set is FEBio's second record of spring data.
        _, logged, names = records(ref, "discrete element force")[1]
        force = np.stack([s.discrete["tension_only"]["discrete element signed force"] for s in results.states])
        close(self, force, logged[:, :, names.index("discrete element force")], self.TOLERANCE, "spring force")
        self.assertGreater(force[-1].min(), 0.0)
        # The rule for outputs: the elongation is measured from the rest
        # length, so it is FEBio's, measured from the nodes, less the slack.
        elongation = np.stack([s.discrete["tension_only"]["discrete element elongation"] for s in results.states])
        febio = logged[:, :, names.index("discrete element elongation")]
        np.testing.assert_allclose(elongation, febio - self.SLACK, atol=self.TOLERANCE * np.abs(febio).max())
        (row,) = [e for e in system.report.entries if e.febio_name == "rest length"]
        self.assertEqual(row.where, "discrete set tension_only")
        self.assertIn("2 of 2 rest lengths differ", row.note)
        self.assertNotIn("mass", row.note)  # springs have none


class ValveLikeTrussCaseTests(unittest.TestCase):
    """`vl_fold_truss_chords` against FEBio, with FEBio's value in every area
    of choice (FEBio's contact potential, damping tangent and strategy)."""

    TOLERANCE = 1e-6
    FEBIO_ITERATIONS = 762  # "Total number of equilibrium iterations" of FEBio's log, 60 time steps

    @classmethod
    def setUpClass(cls):
        cls.ref, cls.model = load("vl_fold_truss_chords")
        cls.system = build_system(cls.model, device=DEVICE, **FEBIO)
        cls.results = run(cls.system)

    def test_what_the_case_holds(self):
        """The pieces the case is there for, read from FEBio's own results."""
        network, flap = (values[:, :, :3].sum(axis=2) for _, values, _ in records(self.ref, "sx"))
        self.assertEqual(network.shape[1], 3)
        self.assertGreater(network[1:].min(), 0.0)  # trunk and branches: in tension from the first step
        self.assertLess(flap[5:].max(), -1.0)  # the flap chord: in compression
        ((_, area, _),) = records(self.ref, "contact area")
        self.assertEqual(float(area[:30].max()), 0.0)
        self.assertGreater(float(area[-1].min()), 1.0)  # the flaps meet
        # The junction of the network belongs to trusses only.
        chords = self.model.mesh.block("Chords").connectivity
        junction = np.intersect1d(chords[0], chords[1])
        self.assertEqual(len(junction), 1)
        self.assertFalse(np.isin(junction, self.model.mesh.block("Leaflet").connectivity).any())
        self.assertEqual(str(self.model.steps[0].control.get("analysis")).upper(), "DYNAMIC")

    def test_matches_febio(self):
        self.assertEqual(len(self.results.states), 61)
        ((items, u, _),) = records(self.ref, "ux")
        nodes = self.model.mesh.node_index(items)
        close(self, np.stack([s.displacement[nodes] for s in self.results.states]), u, self.TOLERANCE, "displacement")
        for name, (_, stress, _) in zip(("Chords", "FlapChord"), records(self.ref, "sx")):
            mine = np.stack([s.stress[name] for s in self.results.states])
            close(self, mine, stress, self.TOLERANCE, f"stress of {name}")
        ((_, area, _),) = records(self.ref, "contact area")
        mine = np.array([s.surface["leaflet"]["contact area"] for s in self.results.states])
        np.testing.assert_allclose(mine, area[:, 0, 0], atol=1e-4 * area.max())
        iterations = sum(s.iterations for s in self.results.states)
        self.assertLess(abs(iterations - self.FEBIO_ITERATIONS), 0.02 * self.FEBIO_ITERATIONS)

    def test_chord_tensions(self):
        """The axial force kept in the results: positive in the network,
        negative in the flap chord, and the trunk carries what its two
        branches carry, to the 2 percent that the inertia and the mass
        damping of the junction node take in this dynamic step (measured:
        0.9 percent)."""
        last = self.results.states[-1]
        trunk, left, right = last.axial_force["Chords"]
        self.assertGreater(min(trunk, left, right), 1.0)
        self.assertLess(last.axial_force["FlapChord"][0], -1.0)
        x = self.model.mesh.nodes + last.displacement
        chords = self.model.mesh.block("Chords").connectivity
        axis = x[chords[:, 1]] - x[chords[:, 0]]
        axis /= np.linalg.norm(axis, axis=1)[:, None]
        # Forces on the junction: the trunk pulls it back, the branches forward.
        net = -trunk * axis[0] + left * axis[1] + right * axis[2]
        self.assertLess(np.linalg.norm(net), 0.02 * trunk)


if __name__ == "__main__":
    unittest.main()
