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

Chords that carry no compression (item G4)
    The `trusses` choice of `build_system` and the smooth tension-only truss
    law. FEBio has neither, so the checks are: equality with FEBio's linear
    truss where every chord is stretched (`ch_truss_chords`), closed forms,
    central differences, and the valve-like case, where the chord FEBio
    compresses carries nothing.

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
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import FEBIO_4_13
from febio_warp.analysis.steps import build_system, run
from febio_warp.assembly.system import SolveError, State
from febio_warp.elements.line_builders import slack_junctions
from febio_warp.elements.truss_domain import TrussDomain
from febio_warp.io import read_feb
from febio_warp.materials.models.linear_truss import SMOOTH_TENSION_ONLY_LINEAR_TRUSS, TENSION_ONLY_LINEAR_TRUSS
from febio_warp.model import Record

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


@comprehensive_tier("the valve-like case against FEBio: 60 dynamic steps with self-contact, 7 s on CPU")
class ValveLikeTrussCaseTests(unittest.TestCase):
    """`vl_fold_truss_chords` against FEBio, with FEBio's value in every area
    of choice (FEBio's contact potential, damping tangent and strategy)."""

    TOLERANCE = 1e-6
    FEBIO_ITERATIONS = 762  # "Total number of equilibrium iterations" of FEBio's log, 60 time steps

    @classmethod
    def setUpClass(cls):
        cls.ref, cls.model = load("vl_fold_truss_chords")
        cls.system = build_system(cls.model, device=DEVICE, **FEBIO_4_13)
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


class SmoothTensionOnlyTrussTests(unittest.TestCase):
    """The smooth tension-only linear truss (FEBio-Warp only): the
    tension-only truss outside a band around a stretch of 1, so FEBio's
    linear truss above the band; continuous stiffness inside it; a two-sided
    gradient with respect to the rest length at the corner. Closed forms
    and central differences: FEBio has no such law."""

    E, AREA, LENGTH, W = 150.0, 0.5, 2.0, 0.01

    def one_truss(self, law, row, stretch, rest_length=None):
        """One truss along x of length LENGTH, its second node moved so that
        the current length is stretch times LENGTH."""
        X = np.array([[0.0, 0, 0], [self.LENGTH, 0, 0]])
        rest = None if rest_length is None else [rest_length]
        term = TrussDomain("one", X[None], np.array([[0, 1]]), self.AREA, [row], 2, DEVICE, model=law, rest_length=rest)
        u = [[0.0, 0, 0], [(stretch - 1.0) * self.LENGTH, 0, 0]]
        return term, State(0.0, wp.array(u, dtype=wp.vec3d, device=DEVICE))

    def force(self, law, row, stretch, rest_length=None):
        term, state = self.one_truss(law, row, stretch, rest_length)
        self.assertEqual(term.update(state), 0)
        return float(term.data["axial_force"].numpy()[0]), float(term.data["axial_tangent"].numpy()[0])

    def test_is_the_tension_only_truss_outside_the_band_and_at_zero_width(self):
        smooth, sharp = SMOOTH_TENSION_ONLY_LINEAR_TRUSS, TENSION_ONLY_LINEAR_TRUSS
        for stretch in (0.8, np.exp(-1.5 * self.W), np.exp(1.5 * self.W), 1.1, 1.5):
            np.testing.assert_allclose(
                self.force(smooth, [self.E, 0.5, self.W], stretch),
                self.force(sharp, [self.E, 0.5], stretch),
                atol=1e-13,
            )
        # Two kernels, so equal to round-off and not bit for bit; a slack
        # truss carries exactly nothing in both.
        for stretch in (0.9, 0.999, 1.0, 1.001, 1.2):
            at_zero_width = self.force(smooth, [self.E, 0.5, 0.0], stretch)
            np.testing.assert_allclose(at_zero_width, self.force(sharp, [self.E, 0.5], stretch), rtol=1e-13, atol=0.0)
            if stretch < 1.0:
                self.assertEqual(at_zero_width, (0.0, 0.0))
        # Above the band both are FEBio's linear truss: N = E ln(lambda) L A / l.
        N, _ = self.force(smooth, [self.E, 0.5, self.W], 1.1)
        self.assertAlmostEqual(N, self.E * np.log(1.1) * self.AREA / 1.1, delta=1e-12)

    def test_force_is_within_its_bound_and_stiffness_is_its_derivative(self):
        smooth, sharp = SMOOTH_TENSION_ONLY_LINEAR_TRUSS, TENSION_ONLY_LINEAR_TRUSS
        row, h = [self.E, 0.5, self.W], 1e-6
        worst = 0.0
        # 24 points, so that none is an edge of the band, where the slope
        # has a kink and a central difference is of first order only; the
        # middle of the band is checked after the loop.
        for x in np.linspace(-1.2 * self.W, 1.2 * self.W, 24):
            stretch = float(np.exp(x))
            N, dN = self.force(smooth, row, stretch)
            N_sharp, _ = self.force(sharp, row[:2], stretch)
            worst = max(worst, (N - N_sharp) * stretch / self.AREA)  # as a Kirchhoff stress
            self.assertGreaterEqual(N, 0.0)
            # dN/dl against a central difference in the current length.
            up, down = (self.force(smooth, row, stretch + sign * h / self.LENGTH)[0] for sign in (1.0, -1.0))
            self.assertAlmostEqual(dN, (up - down) / (2 * h), delta=1e-6 * self.E)
        # The largest difference is E w / 4, at a stretch of 1.
        self.assertLess(worst, self.E * self.W / 4.0)
        self.assertGreater(worst, 0.8 * self.E * self.W / 4.0)
        at_rest, _ = self.force(smooth, row, 1.0)
        self.assertAlmostEqual(at_rest, self.E * self.W / 4.0 * self.AREA, delta=1e-12)

    def test_gradient_with_respect_to_the_rest_length_is_two_sided(self):
        """At its rest length the smooth truss has a gradient with respect to
        the rest length that equals the central difference. The tension-only
        truss has a corner there: reverse mode returns the slope of the
        active side, -E A / L, and the central difference is half of it."""
        h = 1e-6

        def gradient_and_difference(law, row):
            term, state = self.one_truss(law, row, 1.0)
            tape = wp.Tape()
            with tape:
                N = term.axial_force(state)
            tape.backward(grads={N: wp.ones(1, dtype=wp.float64, device=DEVICE)})
            adjoint = float(term.rest_length.grad.numpy()[0])
            up, down = (self.force(law, row, 1.0, self.LENGTH + sign * h)[0] for sign in (1.0, -1.0))
            return adjoint, (up - down) / (2 * h)

        slope = self.E * self.AREA / self.LENGTH
        adjoint, fd = gradient_and_difference(SMOOTH_TENSION_ONLY_LINEAR_TRUSS, [self.E, 0.5, self.W])
        # d/dL of E (x + w)^2 / (4 w) L A / l at l = L, x = ln(l / L) = 0.
        self.assertAlmostEqual(adjoint, -slope / 2.0 + self.E * self.W * self.AREA / (4.0 * self.LENGTH), delta=1e-10)
        self.assertAlmostEqual(adjoint, fd, delta=1e-6 * slope)
        adjoint, fd = gradient_and_difference(TENSION_ONLY_LINEAR_TRUSS, [self.E, 0.5])
        self.assertAlmostEqual(adjoint, -slope, delta=1e-10)
        self.assertAlmostEqual(fd, -slope / 2.0, delta=1e-5 * slope)


class TrussChoiceTests(unittest.TestCase):
    """`build_system(model, trusses=...)`: the linear truss parts of an input
    run as chords that carry no compression, without editing the input."""

    def chord_stress(self, results, part):
        return np.stack([s.stress[part][:, :3].sum(axis=1) for s in results.states])

    def test_default_is_the_input(self):
        _, model = load("vl_fold_truss_chords")
        system = build_system(model, device=DEVICE)
        self.assertEqual(system.choices["trusses"], "febio")
        self.assertEqual(
            [t.law.febio_type for t in system.all_terms if isinstance(t, TrussDomain)], ["linear truss"] * 2
        )
        self.assertFalse(any("trusses=" in e.note for e in system.report.entries))

    def test_tension_only_equals_febio_while_every_chord_is_stretched(self):
        """`ch_truss_chords`: four chords, all in tension. FEBio's results for
        its linear truss are those of the tension-only truss."""
        ref, model = load("ch_truss_chords")
        system = build_system(model, device=DEVICE, trusses="tension-only")
        results = run(system)
        ((items, u, _),) = records(ref, "ux")
        nodes = model.mesh.node_index(items)
        close(self, np.stack([s.displacement[nodes] for s in results.states]), u, 1e-8, "displacement")
        ((_, stress, _),) = records(ref, "sx")
        close(self, np.stack([s.stress["Chords"] for s in results.states]), stress, 1e-8, "stress")
        (row,) = [e for e in system.report.entries if "trusses=" in e.note]
        self.assertEqual((row.febio_name, row.where), ("linear truss", "part Chords"))
        self.assertIn("not a FEBio material", row.note)

    def test_a_shortened_chord_carries_nothing(self):
        """The quick case, `ch_truss_rest_length`: FEBio's linear truss holds
        the chord that ends shorter in compression. As a tension-only truss
        it carries exactly zero and the two others hold the junction."""
        ref, model = load("ch_truss_rest_length")
        febio = records(ref, "sx")[0][1][-1, :, :3].sum(axis=1)
        self.assertEqual(sorted(np.sign(febio)), [-1.0, 1.0, 1.0])
        results = run(build_system(model, device=DEVICE, trusses="tension-only"))
        stress = self.chord_stress(results, "Chords")[-1]
        np.testing.assert_array_equal(stress[febio < 0.0], 0.0)
        self.assertGreater(stress[febio > 0.0].min(), 0.0)
        np.testing.assert_array_equal(results.states[-1].axial_force["Chords"][febio < 0.0], 0.0)

    def test_a_junction_that_only_slack_chords_hold_is_named(self):
        """Not regularized: with every chord at a free junction slack, a
        static step is singular, and the error says which node and why."""
        _, model = load("ch_truss_rest_length")
        system = build_system(model, device=DEVICE, trusses="tension-only", rest_length={"Chords": 100.0})
        (row,) = [e for e in system.report.entries if "trusses=" in e.note]
        self.assertIn("has no stiffness", row.note)
        with self.assertRaisesRegex(SolveError, "node 4.*held only by slack tension-only trusses|held only by.*node 4"):
            run(system)
        # With FEBio's law the same lengths are a model that runs.
        self.assertEqual(slack_junctions(build_system(model, device=DEVICE), State(0.0, None)), [])

    @comprehensive_tier("the valve-like case once more, 7 s on CPU")
    def test_a_chord_that_febio_compresses_carries_nothing(self):
        """`vl_fold_truss_chords`: in FEBio the flap chord is in compression
        from the first step. As a tension-only truss it carries exactly
        zero, the network stays in tension, and the flaps still meet."""
        ref, model = load("vl_fold_truss_chords")
        febio_flap = records(ref, "sx")[1][1][:, 0, :3].sum(axis=1)
        self.assertLess(febio_flap[-1], -100.0)  # kPa: FEBio's chord pushes
        system = build_system(model, device=DEVICE, **{**FEBIO_4_13, "trusses": "tension-only"})
        results = run(system)
        self.assertEqual(len(results.states), 61)
        np.testing.assert_array_equal(self.chord_stress(results, "FlapChord")[1:], 0.0)
        np.testing.assert_array_equal(np.stack([s.axial_force["FlapChord"] for s in results.states[1:]]), 0.0)
        network = self.chord_stress(results, "Chords")
        self.assertGreater(network[1:].min(), 0.0)
        # The network is not the flap chord's neighbor, so its stress stays
        # near FEBio's: within 5 percent of the largest value (measured: 0.9).
        febio_network = records(ref, "sx")[0][1][:, :, :3].sum(axis=2)
        self.assertLess(np.abs(network - febio_network).max(), 0.05 * febio_network.max())
        self.assertGreater(results.states[-1].surface["leaflet"]["contact area"], 1.0)
        notes = [e.where for e in system.report.entries if 'trusses="tension-only"' in e.note]
        self.assertEqual(notes, ["part Chords", "part FlapChord"])

    @comprehensive_tier("three more runs of the valve-like case")
    def test_smooth_is_within_its_bound_of_tension_only(self):
        _, model = load("vl_fold_truss_chords")
        w = 1e-4
        system = build_system(model, device=DEVICE, truss_smoothing_strain=w, **{**FEBIO_4_13, "trusses": "smooth"})
        results = run(system)
        flap = self.chord_stress(results, "FlapChord")
        E = 150000.0
        # Never compression, and never more than the law gives at a stretch
        # of 1: tau = E w / 4, as a Cauchy stress (v = 0.5, so J = 1).
        self.assertGreaterEqual(flap.min(), 0.0)
        self.assertLessEqual(flap.max(), E * w / 4.0 * (1.0 + 1e-9))
        # At rest the smooth law pulls with E w / 4, which the network gives
        # up in the first steps (its trunk is slack for two of them); after
        # that the network is in tension, as with the tension-only law.
        network = self.chord_stress(results, "Chords")
        np.testing.assert_allclose(network[0], E * w / 4.0, rtol=1e-12)
        self.assertGreaterEqual(network.min(), 0.0)
        self.assertGreater(network[10:].min(), 0.0)
        rows = [e for e in system.report.entries if 'trusses="smooth"' in e.note]
        self.assertEqual(len(rows), 2)
        self.assertIn(f"at most {E * w / 4.0:g}", rows[0].note)
        # A smoothing strain of zero is the tension-only law.
        sharp = run(build_system(model, device=DEVICE, **{**FEBIO_4_13, "trusses": "tension-only"}))
        zero = run(
            build_system(model, device=DEVICE, truss_smoothing_strain=0.0, **{**FEBIO_4_13, "trusses": "smooth"})
        )
        np.testing.assert_allclose(zero.states[-1].displacement, sharp.states[-1].displacement, atol=1e-10)
        # And the rounded law ends within 1 percent of it in the network.
        np.testing.assert_allclose(network[-1], self.chord_stress(sharp, "Chords")[-1], rtol=0.01)

    def test_what_is_refused(self):
        _, model = load("ch_truss_chords")
        with self.assertRaisesRegex(ValueError, "needs truss_smoothing_strain"):
            build_system(model, device=DEVICE, trusses="smooth")
        with self.assertRaisesRegex(ValueError, "no effect"):
            build_system(model, device=DEVICE, truss_smoothing_strain=1e-3)
        with self.assertRaisesRegex(ValueError, "trusses must be one of"):
            build_system(model, device=DEVICE, trusses="slack")

    def test_material_type_in_an_input(self):
        """The law can also be named in an input, which FEBio will not read;
        the coverage report says so."""
        _, model = load("ch_truss_chords")
        material = model.material("chord")
        material.params.attrs["type"] = "smooth tension-only linear truss"
        material.params.children.append(Record("smoothing_strain", {}, value=1e-3))
        system = build_system(model, device=DEVICE)
        (term,) = [t for t in system.all_terms if isinstance(t, TrussDomain)]
        self.assertIs(term.law, SMOOTH_TENSION_ONLY_LINEAR_TRUSS)
        np.testing.assert_allclose(term.params.numpy()[0], [150.0, 0.5, 1e-3])
        notes = [e.note for e in system.report.entries if e.febio_name == "smooth tension-only linear truss"]
        self.assertTrue(any("FEBio will not read this input" in n for n in notes))


if __name__ == "__main__":
    unittest.main()
