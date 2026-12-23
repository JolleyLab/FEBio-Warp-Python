# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Forward (tangent) sensitivities (sensitivity/forward.py): du/dp for a set
of parameter directions, at a static state and through the steps of a
dynamic run.

DRAFT (forward sensitivities, November 2026). FEBio has no sensitivities of
a solution, so there are two references, both of this code:

    adjoint       For a random weight w on every displacement component,
                  w . (du/dp dp_j) from the forward columns against the
                  gradient of J = w . u from the adjoint
                  (`parameter_gradient`, `run_gradient`). The two share the
                  exact tangent and nothing else: one solves with K and
                  differences the residual, the other solves with K^T and
                  runs a tape backward.
    differences   Central differences of whole runs at two steps,
                  extrapolated to step zero (Richardson:
                  (4 D(h/2) - D(h)) / 3), which share nothing with either.

Cases, with the solver tolerance of the inputs tightened to dtol 1e-11 and
fixed time steps:

    ch_truss_rest_length    three trusses to a free junction; static, and
                            dynamic with a density, where the mass follows
                            the area.
    hex8_pressure           one hex8 under a follower pressure, static.
    sh_lee_sacks_pressure   a quad4 shell patch under pressure with mass
                            damping, dynamic from rest.
    bk_mass_damping         a hex8 block with a load at time zero: the sweep
                            starts from the sensitivity of FEBio's initial
                            accelerations.
    sh_self_contact_fold    as a dynamic series with the smooth contact
                            tier; contact starts on the way.
    vl_fold_truss_chords    a folded leaflet with truss chords, smooth
                            contact and smooth tension-only trusses.

Tolerances. Against the adjoint: 1e-6 of the largest gradient entry of the
parameter array. Measured on CPU, November 30, 2026: 1e-9 or better on the
truss, shell and block cases and 1.4e-7 at worst (an anchor position of
`vl_fold_truss_chords`, where a chord sits in the smoothing band of its
law), with the default central difference of the residual at a relative
step of 1e-5; what is left is the truncation and round-off of that
difference. Against extrapolated differences of runs: 1e-5 of the largest
entry of the column, the differences being the less accurate side.
"""

import importlib.util
import json
import pathlib
import unittest
import warnings

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, run
from febio_warp.io import read_feb
from febio_warp.sensitivity import forward
from febio_warp.sensitivity.adjoint import parameter_gradient
from febio_warp.sensitivity.chord_tension import chord_tension_gradient
from febio_warp.sensitivity.forward import (
    displacement_jacobian,
    output_jacobian,
    parameter_sensitivity,
    run_sensitivity,
    unit_directions,
)
from febio_warp.sensitivity.over_steps import run_gradient

wp.config.quiet = True

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
HAVE_CUDSS = importlib.util.find_spec("nvmath") is not None and importlib.util.find_spec("cupy") is not None
needs_cudss = unittest.skipUnless(
    HAVE_CUDSS and DEVICE.startswith("cuda"), "needs nvmath-python, CuPy and FEBIO_WARP_TEST_DEVICE=cuda:N"
)


def system_of(case, steps=None, dynamic=False, density=None, **choices):
    if case == "hex8_pressure":
        model = read_feb(ROOT / "references" / "single_element" / "hex8_pressure.feb")
    else:
        ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
        model = read_feb(CASES / ref["input"])
    control = model.steps[0].control
    control.child("solver").set("dtol", 1e-11)
    if steps is not None:
        control.set("time_steps", steps)
    if dynamic:
        control.set("analysis", "DYNAMIC")
    if density is not None:
        model.material("chord").params.set("density", density)
    return build_system(model, device=DEVICE, **choices)


def states_of(system, linear_solver="direct"):
    return run(system, linear_solver=linear_solver, keep_states=True)[1]


def is_dynamic(states):
    return any(s.v is not None for s in states)


def columns(system, states, directions, **options):
    """du/dp dp at the last state, (k, n, 3), static or dynamic."""
    if is_dynamic(states):
        return run_sensitivity(system, states, directions, **options)[-1]
    return parameter_sensitivity(system, states[-1], directions, **options)


class Checks(unittest.TestCase):
    def against_the_adjoint(self, system, states, parameters=None, entries=None, rtol=1e-6, seed=0, **options):
        """w . du/dp from the forward columns against d(w . u)/dp from the
        adjoint, for a random w and every scalar of the arrays named."""
        w = np.random.default_rng(seed).normal(size=(system.n, 3))
        if is_dynamic(states):
            gradients = run_gradient(system, states, {-1: w})
        else:
            gradients, _ = parameter_gradient(system, states[-1], w)
        directions, labels = unit_directions(system, parameters, entries)
        dU = columns(system, states, directions, **options)
        self.assertEqual(dU.shape, (len(directions), system.n, 3))
        seen = set()
        for j, (key, index) in enumerate(labels):
            scale = abs(gradients[key]).max()
            if scale == 0.0:
                continue  # a parameter that does not act in this case
            seen.add(key)
            forward = float((w * dU[j]).sum())
            self.assertLess(abs(forward - gradients[key][index]), rtol * scale, msg=f"{key} {index}")
        self.assertTrue(seen)
        return dU, labels, seen

    def against_differences(self, system, key, index, column, h, rtol=1e-5, linear_solver="direct"):
        """One column against central differences of whole runs in that
        scalar, at steps h and h / 2, extrapolated to step zero."""
        array = system.parameters()[key]
        base = array.numpy().copy()

        def difference(step):
            ends = []
            for sign in (1.0, -1.0):
                trial = base.copy()
                trial[index] += sign * step
                array.assign(trial)
                ends.append(states_of(system, linear_solver)[-1].u.numpy())
            array.assign(base)
            return (ends[0] - ends[1]) / (2.0 * step)

        want = (4.0 * difference(0.5 * h) - difference(h)) / 3.0
        self.assertGreater(abs(want).max(), 0.0)
        np.testing.assert_allclose(column, want, rtol=0.0, atol=rtol * abs(want).max(), err_msg=f"{key} {index}")


class StaticTests(Checks):
    def test_trusses_against_the_adjoint_and_differences(self):
        """Every parameter of the truss network: modulus, areas, rest
        lengths, anchor positions and the nodal loads."""
        system = system_of("ch_truss_rest_length")
        states = states_of(system)
        self.assertFalse(is_dynamic(states))
        dU, labels, seen = self.against_the_adjoint(system, states)
        self.assertLessEqual({"Chords.material", "Chords.area", "Chords.rest_length"}, seen)
        rest = system.parameters()["Chords.rest_length"].numpy()
        for j, (key, index) in enumerate(labels):
            if key == "Chords.rest_length":
                self.against_differences(system, key, index, dU[j], 1e-4 * rest[index])

    def test_a_solid_under_pressure_against_the_adjoint_and_differences(self):
        system = system_of("hex8_pressure")
        states = states_of(system)
        dU, labels, _ = self.against_the_adjoint(system, states)
        for j, (key, index) in enumerate(labels):
            value = system.parameters()[key].numpy()[index]
            self.against_differences(system, key, index, dU[j], 1e-3 * abs(value))

    def test_the_tangent_newton_uses_gives_other_columns(self):
        """The columns need the exact tangent, as the adjoint does: with
        FEBio's symmetrized pressure stiffness they are off, which also
        shows that the comparison with the adjoint can fail."""
        system = system_of("hex8_pressure")
        states = states_of(system)
        directions, _ = unit_directions(system, ["TopPressure.pressure"])
        exact = parameter_sensitivity(system, states[-1], directions)
        newton = parameter_sensitivity(system, states[-1], directions, exact=False)
        self.assertGreater(abs(exact - newton).max(), 1e-2 * abs(exact).max())

    def test_a_direction_is_a_combination_of_scalars(self):
        """du/dp is linear in the direction: a direction over two arrays
        gives the same combination of the unit columns. To 1e-7 of the
        column (each side carries the error of its own difference)."""
        system = system_of("ch_truss_rest_length")
        states = states_of(system)
        directions, _ = unit_directions(system, ["Chords.rest_length", "Chords.area"])
        dU = parameter_sensitivity(system, states[-1], directions)
        weights = np.random.default_rng(1).normal(size=len(directions))
        both = {}
        for weight, d in zip(weights, directions):
            for key, dp in d.items():
                both[key] = both.get(key, 0.0) + weight * dp
        one = parameter_sensitivity(system, states[-1], both)  # one dict: one direction
        want = np.tensordot(weights, dU, axes=1)
        np.testing.assert_allclose(one[0], want, rtol=0.0, atol=1e-7 * abs(want).max())

    def options_give_the_default(self, cases):
        system = system_of("ch_truss_rest_length")
        states = states_of(system)
        directions, _ = unit_directions(system, ["Chords.rest_length", "Chords.material", "pull_z.scale"])
        want = parameter_sensitivity(system, states[-1], directions)
        scale = abs(want).max()
        for case, rtol in cases:
            # One step for every direction, where a step is given.
            options = dict(steps=[case["steps"]] * len(directions)) if "steps" in case else case
            with self.subTest(**case):
                got = parameter_sensitivity(system, states[-1], directions, **options)
                np.testing.assert_allclose(got, want, rtol=0.0, atol=rtol * scale)

    def test_options_of_the_difference_and_of_the_solve(self):
        """The fourth-order difference, the terms of the direction alone
        (`local`), steps given by the caller, small batches and the sparse
        LU by name give the columns of the default, to 1e-7 of the largest
        entry."""
        self.options_give_the_default(
            [
                (dict(stencil=4, rel_step=1e-4), 1e-7),
                (dict(local=True), 1e-7),
                (dict(steps=2e-6), 1e-7),
                (dict(batch=2), 1e-7),
                (dict(linear_solver="sparse"), 1e-7),
            ]
        )

    @comprehensive_tier(
        "the Krylov solvers, a column at a time; about 4 s on CPU and 14 s on a GPU, most of it kernel loading"
    )
    def test_the_krylov_solvers_give_the_same_columns(self):
        """To 1e-6: they stop at their own tolerance."""
        self.options_give_the_default([(dict(linear_solver="gmres"), 1e-6), (dict(linear_solver="bicgstab"), 1e-6)])

    def test_what_is_refused(self):
        system = system_of("ch_truss_rest_length")
        states = states_of(system)
        rest = system.parameters()["Chords.rest_length"].numpy()
        with self.assertRaises(KeyError):  # not a parameter array
            parameter_sensitivity(system, states[-1], [{"Chords.length": np.ones(3)}])
        with self.assertRaises(ValueError):  # not the shape of the array
            parameter_sensitivity(system, states[-1], [{"Chords.rest_length": np.ones(len(rest) + 1)}])
        with self.assertRaises(ValueError):  # a zero direction
            parameter_sensitivity(system, states[-1], [{"Chords.rest_length": np.zeros_like(rest)}])
        with self.assertRaises(ValueError):  # no direction
            parameter_sensitivity(system, states[-1], [])
        with self.assertRaises(ValueError):  # a difference that is not built
            parameter_sensitivity(system, states[-1], [{"Chords.rest_length": np.ones_like(rest)}], stencil=3)
        with self.assertRaises(ValueError):  # one step for two directions
            parameter_sensitivity(system, states[-1], unit_directions(system, ["Chords.area"], 2)[0], steps=[1e-6])
        with self.assertRaises(ValueError):  # a static run
            run_sensitivity(system, states, [{"Chords.rest_length": np.ones_like(rest)}])
        with self.assertRaises(KeyError):
            unit_directions(system, ["Chords.length"])
        dynamic = system_of("sh_lee_sacks_pressure", 3)
        kept = states_of(dynamic)
        directions, _ = unit_directions(dynamic, ["p.pressure"])
        with self.assertRaises(ValueError):  # a state of a dynamic step
            parameter_sensitivity(dynamic, kept[-1], directions)
        with self.assertRaises(ValueError):  # a state of the run is missing
            run_sensitivity(dynamic, [kept[0], kept[2], kept[3]], directions)

    def test_a_difference_across_a_slack_corner_is_said(self):
        """Heavy tension-only chords that start at their rest lengths and
        hardly move: a relative step of 1e-5 takes them across the corner of
        their law. One warning a call names the parameter; with a smaller
        step the column is that of the reverse sweep, and nothing is said."""
        key = "Chords.rest_length"
        for law, step, said in (("tension-only", 1e-5, 1), ("tension-only", 1e-9, 0), ("febio", 1e-5, 0)):
            with self.subTest(law=law, rel_step=step):
                system = system_of("ch_truss_rest_length", steps=4, dynamic=True, density=300.0, trusses=law)
                states = states_of(system)
                directions, _ = unit_directions(system, [key])
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    dU = run_sensitivity(system, states, directions, rel_step=step)[-1]
                self.assertEqual(len(caught), said)
                for warning in caught:
                    self.assertRegex(str(warning.message), f"{key}.*smaller rel_step.*run_gradient")
                w = np.random.default_rng(0).normal(size=(system.n, 3))
                want = run_gradient(system, states, {-1: w})[key]
                off = abs((dU * w).sum(axis=(1, 2)) - want).max() / abs(want).max()
                self.assertTrue(off > 1e-3 if said else off < 1e-5, off)

    def test_the_slack_corner_along_an_anchor_and_its_rest_length(self):
        """The changes of length and rest length in one direction add with
        their signs. At the corner, an anchor moved with the rest length
        following, or across the chord, takes nothing over it; an anchor and
        a rest length that both open a chord 1.5 steps slack do together,
        and neither does alone."""
        system = system_of("ch_truss_rest_length", trusses="tension-only")
        for key, value in (("pull_x.scale", 1.0), ("pull_y.scale", -0.5), ("pull_z.scale", 8.0)):
            system.parameters()[key].fill_(value)
        chords = next(term for term in system.terms if term.name == "Chords")
        taut = 0.98 * chords.rest_length.numpy()
        chords.rest_length.assign(taut)
        state = states_of(system)[-1]
        chords.update(state)
        length, axis = chords.data["length"].numpy()[0], chords.data["axis"].numpy()[0]
        across = np.cross(axis, [0.0, 1.0, 0.0])

        def moved(anchor=None, rest_length=0.0):
            direction = {"Chords.rest_length": np.array([rest_length, 0.0, 0.0])}
            if anchor is not None:
                direction["Chords.reference_position"] = np.zeros((3, 2, 3))
                direction["Chords.reference_position"][0, 0] = anchor
            return direction

        at_corner, slack, w = 1.0 - 1e-9, 1.0 + 1.5e-5, np.random.default_rng(0).normal(size=(system.n, 3))
        for name, rest, direction, said in (
            ("along the chord", at_corner, moved(axis), 1),
            ("the rest length follows", at_corner, moved(axis, -1.0), 0),
            ("across the chord", at_corner, moved(across / np.linalg.norm(across)), 0),
            ("both open it", slack, moved(-axis, -1.0), 1),
            ("only the anchor opens it", slack, moved(-axis), 0),
            ("only the rest length opens it", slack, moved(None, -1.0), 0),
        ):
            with self.subTest(name):
                chords.rest_length.assign(np.r_[length * rest, taut[1:]])
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    dU = parameter_sensitivity(system, state, [direction], rel_step=1e-5)[0]
                self.assertEqual(len(caught), said)
                gradients, _ = parameter_gradient(system, state, w)
                want = sum(float((gradients[key] * dp).sum()) for key, dp in direction.items())
                off = abs(float((dU * w).sum()) - want)
                self.assertTrue(off > 0.1 if said else off < 1e-6, off)

    @needs_cudss
    def test_cudss_takes_the_columns_as_one_right_hand_side(self):
        """With "cudss" the columns go to cuDSS as a matrix right-hand side,
        here 4 at a time for 9 directions. Against the host sparse LU to
        1e-7 of the largest entry."""
        system = system_of("sh_self_contact_fold", 2, contact="smooth")
        states = states_of(system)
        directions, _ = unit_directions(system)
        directions = directions + [{"Part1.material": np.random.default_rng(s).normal(size=(1, 4))} for s in range(4)]
        want = parameter_sensitivity(system, states[-1], directions, "sparse")
        got = parameter_sensitivity(system, states[-1], directions, "cudss", batch=4)
        np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-7 * abs(want).max())


class SharedEvaluationTests(Checks):
    """Directions whose terms state that they act on no free entry in common
    (`Term.parameter_entries`) are differenced in one evaluation of the
    residual (`share`, the default)."""

    PATCH = ROOT / "references" / "small_meshes" / "shell_patch_truss_chords.feb"

    def patch(self):
        """Nine quad4 shells held by four truss chords, each from a fixed
        anchor to a free node of its own."""
        system = build_system(read_feb(self.PATCH), device=DEVICE)
        chords = next(t for t in system.terms if getattr(t, "element_type", "") == "line2")
        return system, states_of(system), chords

    def evaluations(self, system, states, directions, **options):
        forward.reset_stats()
        dU = columns(system, states, directions, **options)
        return dU, forward.STATS["residual_evaluations"]

    def test_chords_with_no_free_node_in_common_share_an_evaluation(self):
        """Four rest lengths and four areas: one direction at a time takes
        16 evaluations of the residual. The four chords share no free node,
        so the four directions of an array go together, and the two arrays
        go apart since both reach the same nodes: 4 evaluations. The columns
        are those of one at a time to 1e-9 of the largest entry (the
        residual at a node is differenced with other chords moved or not,
        which changes its round-off and nothing else), and pass the check
        against the adjoint."""
        system, states, chords = self.patch()
        keys = [f"{chords.name}.rest_length", f"{chords.name}.area"]
        directions, _ = unit_directions(system, keys)
        self.assertEqual(len(directions), 8)
        apart, count_apart = self.evaluations(system, states, directions, share=False)
        shared, count_shared = self.evaluations(system, states, directions)
        self.assertEqual((count_apart, count_shared), (16, 4))
        np.testing.assert_allclose(shared, apart, rtol=0.0, atol=1e-9 * abs(apart).max())
        local, count_local = self.evaluations(system, states, directions, local=True)
        self.assertEqual(count_local, 4)
        np.testing.assert_allclose(local, apart, rtol=0.0, atol=1e-9 * abs(apart).max())
        self.against_the_adjoint(system, states, keys)
        # Material parameters are shared by the part: one at a time.
        material, _ = unit_directions(system, [f"{chords.name}.material"])
        _, count = self.evaluations(system, states, material)
        self.assertEqual(count, 2 * len(material))

    def test_a_free_node_in_common_keeps_directions_apart(self):
        """`ch_truss_rest_length`: three trusses from fixed anchors to one
        free junction. The fixed anchors do not count, the junction does:
        no two rest lengths share an evaluation."""
        system = system_of("ch_truss_rest_length")
        states = states_of(system)
        directions, _ = unit_directions(system, ["Chords.rest_length"])
        _, count = self.evaluations(system, states, directions)
        self.assertEqual(count, 2 * len(directions))

    def test_a_direction_over_several_chords_and_through_dynamic_steps(self):
        """A direction that moves two chords reaches the nodes of both and
        shares with what is left. Through dynamic steps, where the mass of a
        truss follows its area, the shared columns are those of one at a
        time."""
        system, states, chords = self.patch()
        key = f"{chords.name}.rest_length"
        rest = system.parameters()[key].numpy()
        pair = np.zeros_like(rest)
        pair[[0, 1]] = rest[[0, 1]]
        directions = [{key: pair}] + unit_directions(system, [key])[0]
        apart, count_apart = self.evaluations(system, states, directions, share=False)
        shared, count_shared = self.evaluations(system, states, directions)
        self.assertEqual((count_apart, count_shared), (10, 4))  # {pair, 2, 3} and {0, 1}
        np.testing.assert_allclose(shared, apart, rtol=0.0, atol=1e-9 * abs(apart).max())

        system = system_of(
            "vl_fold_truss_chords", steps=4, contact="smooth", trusses="smooth", truss_smoothing_strain=0.02
        )
        states = states_of(system)
        self.assertTrue(is_dynamic(states))
        directions, _ = unit_directions(system, ["Chords.area", "Chords.rest_length", "FlapChord.rest_length"])
        apart, count_apart = self.evaluations(system, states, directions, share=False)
        shared, count_shared = self.evaluations(system, states, directions)
        self.assertLess(count_shared, count_apart)
        np.testing.assert_allclose(shared, apart, rtol=0.0, atol=1e-8 * abs(apart).max())

    def test_the_entries_a_term_states_must_be_complete(self):
        """What sharing rests on, and a check that these tests can fail: a
        truss that states only its first node loses the part of its column
        at the other, and the columns are then wrong."""
        system, states, chords = self.patch()
        key = f"{chords.name}.rest_length"
        self.assertEqual(chords.parameter_entries("rest_length").shape, (chords.count, 2))
        self.assertEqual(chords.parameter_entries("area").shape, (chords.count, 2))
        self.assertIsNone(chords.parameter_entries("material"))
        directions, _ = unit_directions(system, [key])
        right = columns(system, states, directions)
        stated = chords.parameter_entries
        fixed = ~system.fields.free.any(axis=1)
        # Keep, of each truss, only the end that is fixed.
        chords.parameter_entries = lambda name: np.array([[e for e in row if fixed[e]] for row in stated(name)])
        try:
            wrong = columns(system, states, directions)
        finally:
            del chords.parameter_entries
        self.assertEqual(abs(wrong).max(), 0.0)  # no free entry reached: zero columns
        self.assertGreater(abs(right).max(), 0.0)

    def test_springs_state_the_ends_of_each_set(self):
        """The rest lengths of a discrete set reach the two ends of its
        springs; the shared columns pass the check against the adjoint."""
        system = system_of("ch_spring_chords")
        states = states_of(system)
        springs = next(t for t in system.all_terms if getattr(t, "qualified_parameters", False))
        keys = [key for key in springs.parameters() if key.endswith(".rest_length")]
        self.assertTrue(keys)
        for key in keys:
            reach = springs.parameter_entries(key)
            self.assertEqual(reach.shape, (system.parameters()[key].shape[0], 2))
            self.assertIsNone(springs.parameter_entries(key.replace(".rest_length", ".material")))
        self.against_the_adjoint(system, states, keys)


class DynamicTests(Checks):
    def test_shell_under_pressure_over_six_steps(self):
        system = system_of("sh_lee_sacks_pressure", 6)
        states = states_of(system)
        self.assertEqual(len(states), 7)
        dU, labels, seen = self.against_the_adjoint(system, states)
        self.assertEqual(seen, {"Part1.material", "p.pressure", "mass damping.C"})
        for j, (key, index) in enumerate(labels):
            if (key, index) in (("p.pressure", (0,)), ("Part1.material", (0,)), ("mass damping.C", (0,))):
                value = system.parameters()[key].numpy()[index]
                self.against_differences(system, key, index, dU[j], 1e-3 * abs(value))

    def test_load_at_time_zero_and_mass_damping(self):
        """The run starts with FEBio's initial accelerations, M a = F, which
        depend on the load: the sweep starts from their sensitivity."""
        system = system_of("bk_mass_damping", 5)
        states = states_of(system)
        self.assertGreater(abs(states[0].a.numpy()).max(), 0.0)
        self.against_the_adjoint(system, states)

    def test_trusses_whose_mass_follows_the_area(self):
        """The truss network with a density, dynamic: the mass of a truss
        follows its area, so the inertial force is differenced with it.
        `local` (the truss term and the mass alone) gives the same columns
        as the whole residual, to 1e-7 of the largest entry."""
        system = system_of("ch_truss_rest_length", steps=4, dynamic=True, density=5.0)
        states = states_of(system)
        self.assertTrue(is_dynamic(states))
        dU, labels, seen = self.against_the_adjoint(system, states)
        self.assertLessEqual({"Chords.area", "Chords.rest_length"}, seen)
        local, _, _ = self.against_the_adjoint(system, states, local=True)
        np.testing.assert_allclose(local, dU, rtol=0.0, atol=1e-7 * abs(dU).max())
        rest = system.parameters()["Chords.rest_length"].numpy()
        area = system.parameters()["Chords.area"].numpy()
        for j, (key, index) in enumerate(labels):
            if key == "Chords.rest_length" and index == (0,):
                self.against_differences(system, key, index, dU[j], 1e-4 * rest[index])
            if key == "Chords.area" and index == (1,):
                self.against_differences(system, key, index, dU[j], 1e-3 * area[index])

    def test_states_along_the_run(self):
        """`at` names the states returned; the last one is that of the
        default, and a state on the way is that of a run that ends there."""
        system = system_of("sh_lee_sacks_pressure", 6)
        states = states_of(system)
        directions, _ = unit_directions(system, ["p.pressure", "mass damping.C"])
        out = run_sensitivity(system, states, directions, at=(0, 3, -1))
        self.assertEqual(set(out), {0, 3, -1})
        self.assertEqual(abs(out[0]).max(), 0.0)  # the run starts at rest, whatever the parameters
        to_three = run_sensitivity(system, states[:4], directions)[-1]
        np.testing.assert_allclose(out[3], to_three, rtol=0.0, atol=1e-9 * abs(to_three).max())
        last = run_sensitivity(system, states, directions)[-1]
        np.testing.assert_allclose(out[-1], last, rtol=0.0, atol=1e-9 * abs(last).max())

    def contact_fold(self, steps, parameters=None, entries=None):
        system = system_of("sh_self_contact_fold", steps, dynamic=True, contact="smooth")
        states = states_of(system)
        self.assertTrue(is_dynamic(states))
        system.update(states[-1])
        contact = next(t for t in system.terms if hasattr(t, "contact_matrix"))
        self.assertIsNotNone(contact.contact_matrix(system.free))  # pairs are active at the end
        return system, states, self.against_the_adjoint(system, states, parameters, entries)

    def test_through_dynamic_steps_with_self_contact(self):
        """Contact starts along the way; the pairs of each converged state
        are held, as in the reverse sweep."""
        self.contact_fold(30, ["self.kc", "Part1.material"], 2)

    @comprehensive_tier("every parameter, and whole runs for the differences; about 15 s on CPU")
    def test_through_dynamic_steps_with_self_contact_against_differences(self):
        system, states, (dU, labels, _) = self.contact_fold(30)
        for j, (key, index) in enumerate(labels):
            if (key, index) in (("self.kc", (0,)), ("Part1.material", (1,))):
                value = system.parameters()[key].numpy()[index]
                self.against_differences(system, key, index, dU[j], 1e-3 * abs(value))

    @comprehensive_tier("a folded leaflet with truss chords and contact, every parameter; about 30 s on CPU")
    def test_leaflet_with_truss_chords_and_contact(self):
        """Smooth contact and the smooth tension-only truss: 73 scalar
        parameters through the dynamic steps, against the adjoint."""
        system = system_of("vl_fold_truss_chords", contact="smooth", trusses="smooth", truss_smoothing_strain=0.02)
        states = states_of(system)
        self.assertTrue(is_dynamic(states))
        dU, labels, seen = self.against_the_adjoint(system, states)
        self.assertLessEqual({"Chords.rest_length", "FlapChord.rest_length", "Leaflet.material", "self.kc"}, seen)
        local = columns(system, states, unit_directions(system, ["Chords.rest_length"])[0], local=True)
        whole = np.array([dU[j] for j, (key, _) in enumerate(labels) if key == "Chords.rest_length"])
        np.testing.assert_allclose(local, whole, rtol=0.0, atol=1e-7 * abs(whole).max())

    @needs_cudss
    def test_cudss_through_dynamic_steps(self):
        """The sweep with "cudss": the contact pattern changes along the
        run, so the solver for the matrix right-hand side is analysed anew
        where it does. Against the host sparse LU to 1e-6 of the largest
        entry (the sensitivities pass through thirty solves)."""
        system = system_of("sh_self_contact_fold", 30, dynamic=True, contact="smooth")
        states = states_of(system)
        directions, _ = unit_directions(system)
        want = run_sensitivity(system, states, directions, "sparse")[-1]
        got = run_sensitivity(system, states, directions, "cudss", batch=3)[-1]
        np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-6 * abs(want).max())


class JacobianTests(Checks):
    def test_jacobian_of_chosen_displacements(self):
        """Rows are the components of the entries chosen, columns the
        directions; static and dynamic."""
        for dynamic in (False, True):
            with self.subTest(dynamic=dynamic):
                options = dict(steps=4, dynamic=True, density=5.0) if dynamic else {}
                system = system_of("ch_truss_rest_length", **options)
                states = states_of(system)
                directions, labels = unit_directions(system, ["Chords.rest_length", "Chords.area"])
                node = int(system.model.mesh.node_index([4])[0])  # the free junction
                entries = system.fields.entries_of("displacement", [node])
                J = displacement_jacobian(system, states, directions, entries)
                self.assertEqual(J.shape, (3, len(labels)))
                dU = columns(system, states, directions)
                np.testing.assert_allclose(J, dU[:, entries[0]].T, rtol=0.0, atol=1e-9 * abs(J).max())
                full = displacement_jacobian(system, states, directions)
                self.assertEqual(full.shape, (3 * system.n, len(labels)))
                np.testing.assert_allclose(full[3 * entries[0] : 3 * entries[0] + 3], J, rtol=0.0, atol=1e-12)
                # Three displacement components cannot determine six
                # parameters: three singular values, the others at zero.
                s = np.linalg.svd(J, compute_uv=False)
                self.assertEqual(len(s), 3)
                self.assertGreater(s[-1], 1e-6 * s[0])

    def test_jacobian_of_chord_tensions_with_their_direct_part(self):
        """`output_jacobian` for the axial forces of the three trusses: an
        output that reads the parameters directly (area, modulus, rest
        length, anchor position). Against `chord_tension_gradient`, the
        adjoint with the direct part added, for random weights on the
        trusses: 1e-6 of the largest gradient entry of each array. Static,
        and through dynamic steps with a mass that follows the area."""
        for dynamic in (False, True):
            with self.subTest(dynamic=dynamic):
                options = dict(steps=4, dynamic=True, density=5.0) if dynamic else {}
                system = system_of("ch_truss_rest_length", **options)
                states = states_of(system)
                chords = next(t for t in system.all_terms if t.name == "Chords")
                weights = np.random.default_rng(2).normal(size=chords.count)
                _, gradients = chord_tension_gradient(system, states, {"Chords": weights})
                directions, labels = unit_directions(system)
                J = output_jacobian(system, states, directions, chords.axial_force)
                self.assertEqual(J.shape, (chords.count, len(labels)))
                seen = set()
                for j, (key, index) in enumerate(labels):
                    scale = abs(gradients[key]).max()
                    if scale == 0.0:
                        continue
                    seen.add(key)
                    self.assertLess(abs(weights @ J[:, j] - gradients[key][index]), 1e-6 * scale, msg=f"{key} {index}")
                self.assertLessEqual({"Chords.material", "Chords.area", "Chords.rest_length"}, seen)
                # With the displacements as the output it is the displacement
                # Jacobian, to 1e-7 (one more difference on top of the columns).
                through_u = output_jacobian(system, states, directions, lambda state: state.u)
                dU = columns(system, states, directions)
                want = dU.reshape(len(labels), -1).T
                np.testing.assert_allclose(through_u, want, rtol=0.0, atol=1e-7 * abs(want).max())

    def test_the_example_finds_what_a_shape_determines(self):
        """examples/chordae/chord_parameter_jacobian.py: nine chord
        parameters of four chords, and one loaded shape. Four singular
        values stand above zero, one per chord, and the combination "modulus
        up, every area down by the same factor" changes nothing: its column
        sum is zero to 1e-8 of the largest singular value. With the chord
        tensions among the outputs the count stays at four."""
        path = ROOT / "examples" / "chordae" / "chord_parameter_jacobian.py"
        spec = importlib.util.spec_from_file_location("chord_parameter_jacobian", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        J, labels, s, _ = module.jacobian(DEVICE)
        self.assertEqual(J.shape[1], 9)
        self.assertEqual(int((s > 1e-8 * s[0]).sum()), 4)
        combination = np.array(
            [1.0 if key.endswith(".material") else -1.0 if key.endswith(".area") else 0.0 for key, _ in labels]
        )
        self.assertEqual(abs(combination).sum(), 5.0)
        self.assertLess(abs(J @ combination).max(), 1e-8 * s[0])
        # The four tensions as outputs too: still four. A tension changes
        # through the shape and the same four force changes. The threshold
        # is 1e-6: these rows carry one more difference (`output_jacobian`),
        # and the singular values at zero were measured at 1e-10 of the
        # largest.
        J, _, s, _ = module.jacobian(DEVICE, with_tensions=True)
        self.assertEqual(J.shape, (J.shape[0], 9))
        self.assertEqual(int((s > 1e-6 * s[0]).sum()), 4)


if __name__ == "__main__":
    unittest.main()
