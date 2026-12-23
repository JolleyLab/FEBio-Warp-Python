# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A dynamic step with alpha_f below 1 (FEBio's `rhoi` above 0), against FEBio.

Design note: docs/design/dynamics.md, section 12.

With alpha_f below 1 FEBio evaluates its elastic domains and its trusses at
alpha_f x + (1 - alpha_f) x_n, a body force at the velocity interpolated the
same way, and scales their stiffness with alpha_f; at alpha_f = 1/2 it also
corrects the stress so that the strain energy is conserved over the time
step (analysis/dynamics.py, `interpolate`; elements/brick_domain.py,
`update_midpoint`).

References, all from FEBio 4.13.0 at e4df3f8:

    suite dy10, dy11, dy13, dy14   one hex8 and one quad4 shell at rhoi = 1
                                   under a constant body force: the suite's
                                   stored steps, iterations and solution norm
    references/small_problems      eleven of the inputs written by
                                   generate_alpha_f.py, existing inputs of
                                   that folder with rhoi
                                   0.5 (alpha_f = 2/3) and 1 (alpha_f = 1/2):
                                   a hex8 with a pressure and mass damping, a
                                   three-field hex8, a block on trusses, a
                                   Lee-Sacks shell patch, a tet4 block, and a
                                   viscoelastic block at 0.5

FEBio has no adjoint: the gradients are checked against central differences
of this code, and the exact tangent against differences of the residual.
"""

import ast
import hashlib
import json
import os
import pathlib
import re
import tempfile
import unittest

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import FEBIO_4_13
from febio_warp.analysis.dynamics import TimeIntegration
from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.assembly.coloring import check_tangent
from febio_warp.discretization.fields import FREE
from febio_warp.io import read_feb
from febio_warp.io.state_file import read_state, write_state
from febio_warp.sensitivity.check import check_parameter_gradients
from febio_warp.sensitivity.chord_tension import chord_tension, chord_tension_gradient
from febio_warp.sensitivity.forward import run_sensitivity
from febio_warp.sensitivity.over_steps import run_gradient

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
# A checkout of https://github.com/febiosoftware/TestSuite; see test_febio_suite.py.
SUITE = os.environ.get("FEBIO_TEST_SUITE")

#: FEBio's total number of equilibrium iterations on each input (its log,
#: 4.13.0 at e4df3f8, skyline solver), and what is compared with its logged
#: data: the node displacements and velocities, and the stress of the part.
#: case: (FEBio's iterations, iterations allowed to differ, part whose stress is logged, tolerance)
SMALL = {
    # Round-off: FEBio's log has 12 digits, and 3e-11 was the largest
    # difference seen (CPU, and cuda:6 with cuDSS).
    "bk_mass_damping_rhoi05": (277, 0, "Part1", 1e-9),
    "bk_mass_damping_midpoint": (272, 0, "Part1", 1e-9),
    "bk_three_field_rhoi05": (363, 0, "Part1", 1e-9),
    # 1,907 iterations in 40 time steps: FEBio's tangent of the midpoint rule
    # on the three-field solid is far from the derivative (its stress has a
    # difference quotient of U where its stiffness has U'), and both codes
    # converge linearly to dtol 1e-7. The counts were equal on CPU and on a
    # GPU; a few are allowed, as for sh_lee_sacks_pressure.
    "bk_three_field_midpoint": (1907, 5, "Part1", 1e-6),
    "ch_truss_chords_rhoi05": (150, 0, "Chords", 1e-9),
    "ch_truss_chords_midpoint": (150, 0, "Chords", 1e-9),
    "bk_tet4_mass_damping_rhoi05": (595, 0, "Part1", 1e-9),
    "bk_tet4_mass_damping_midpoint": (588, 0, "Part1", 1e-9),
    # The shell patch: FEBio's shell stiffness takes the gradients of the
    # shape functions at the end of the time step when alpha_f is below 1,
    # so its iteration converges linearly here too; both codes stop at dtol
    # 1e-7 (810 of 810 and 927 of 926 iterations on CPU).
    "sh_lee_sacks_pressure_rhoi05": (810, 5, "Part1", 1e-6),
    "sh_lee_sacks_pressure_midpoint": (926, 5, "Part1", 1e-6),
    # FEBio's viscoelastic material, with history at the integration points
    # (5e-12 on CPU and on a GPU).
    "ve_block_creep_rhoi05": (36, 0, "Part1", 1e-9),
}
QUICK = (
    "bk_mass_damping_rhoi05",
    "bk_mass_damping_midpoint",
    "bk_three_field_rhoi05",
    "ch_truss_chords_midpoint",
    "ve_block_creep_rhoi05",
)


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def system_of(case, steps=None, dtol=None, **chosen):
    _, model = load(case)
    control = model.steps[0].control
    if steps is not None:
        control.set("time_steps", steps)
    if dtol is not None:
        control.child("solver").set("dtol", dtol)
    return build_system(model, device=DEVICE, **chosen)


def largest_displacement(system, u):
    k = np.unravel_index(np.argmax(abs(u) * system.fields.free), u.shape)

    def output(u, k=k):
        dJ = np.zeros_like(u)
        dJ[k] = 1.0
        return float(u[k]), dJ

    return output


class Rules(unittest.TestCase):
    def test_rhoi_between_zero_and_one(self):
        """FESolidSolver2::Init: alpha_f = 1 / (1 + rhoi), alpha_m = (2 - rhoi) / (1 + rhoi),
        beta = (1 + alpha_m - alpha_f)^2 / 4, gamma = 1/2 + alpha_m - alpha_f."""
        _, model = load("bk_mass_damping_rhoi05")
        ti = TimeIntegration.from_control(model.steps[0].control)
        np.testing.assert_allclose((ti.alpha_f, ti.alpha_m, ti.beta, ti.gamma), (2 / 3, 1.0, 4 / 9, 5 / 6), rtol=1e-15)

    def test_coverage(self):
        for case, note in (("bk_mass_damping_rhoi05", "alpha_f x + (1 - alpha_f) x_n"), ("dy_midpoint", "midpoint")):
            with self.subTest(case=case):
                _, model = load(case if case != "dy_midpoint" else "bk_mass_damping_midpoint")
                report = inspect_model(model)
                self.assertTrue(report.runnable)
                entry = next(e for e in report.entries if e.category == "analysis")
                self.assertIn(note, entry.note)

    def test_the_midpoint_rule_through_warp_fem_is_refused(self):
        """FEBio's energy-conserving stress is not built for a solid through
        warp.fem, the second implementation of hex8 and tet4 that the caller
        chooses: the domain says so. On the dedicated kernels, the default,
        tet4 runs at the midpoint (`bk_tet4_mass_damping_midpoint`)."""
        _, model = load("bk_tet4_mass_damping_midpoint")
        self.assertTrue(inspect_model(model).runnable)
        system = build_system(model, device=DEVICE, solids="warp.fem")
        with self.assertRaisesRegex(NotImplementedError, "warp.fem"):
            run(system)

    def test_the_midpoint_rule_with_a_material_with_history_is_refused(self):
        """FEBio's energy-conserving stress needs the strain energy of the
        material, which a material with history does not give here."""
        _, model = load("ve_block_creep_rhoi05")
        self.assertTrue(inspect_model(model).runnable)
        model.steps[0].control.child("solver").set("rhoi", 1)
        report = inspect_model(model)
        self.assertFalse(report.runnable)
        self.assertTrue(any("viscoelastic" in e.note and "midpoint" in e.note for e in report.entries))
        # The domain refuses if it is reached all the same.
        model.steps[0].control.child("solver").set("rhoi", 0.5)
        system = build_system(model, device=DEVICE)
        domain = next(t for t in system.terms if getattr(t, "history", False))
        state = system.state()
        state.alpha_f, state.dt, state.u_previous, state.u_alpha = 0.5, 0.05, state.u, state.u
        with self.assertRaises(NotImplementedError):
            domain.update(state)

    def test_the_history_that_is_kept_is_the_one_at_alpha_f(self):
        """FEBio's material point has the deformation gradient of
        alpha_f x + (1 - alpha_f) x_n when the material updates its history.
        The first value of the history of `viscoelastic` is the second
        Piola-Kirchhoff stress of its child: after the first time step it
        is that of alpha_f u, not of u."""
        _, model = load("ve_block_creep_rhoi05")
        model.steps[0].control.set("time_steps", 1)
        system = build_system(model, device=DEVICE, **FEBIO_4_13)
        _, states = run(system, keep_states=True)
        domain = next(t for t in system.terms if getattr(t, "history", False))
        kept = states[-1].history[domain.name][1].numpy()
        alpha_f = TimeIntegration.from_control(model.steps[0].control).alpha_f

        def history_at(scale):
            static = system.state()
            static.u = wp.array(scale * states[-1].u.numpy(), dtype=states[-1].u.dtype, device=system.device)
            static.dt = states[-1].dt
            domain.update(static)
            return domain.trial.numpy().copy()

        at_alpha, at_end = history_at(alpha_f), history_at(1.0)
        size = abs(kept[:, :6]).max()
        self.assertLess(abs(kept[:, :6] - at_alpha[:, :6]).max(), 1e-12 * size)
        self.assertGreater(abs(kept[:, :6] - at_end[:, :6]).max(), 0.1 * size)


class Beams(unittest.TestCase):
    """FEBio's beam domain has no alpha_f: it is evaluated at the end of the
    time step. Its inertia has no alpha_m either, which this code's mass
    does, so a beam runs at alpha_f below 1 only where alpha_m is 1."""

    def model(self, rhoi):
        model = read_feb(CASES / "inputs" / "bm_spun_arm.feb")
        model.steps[0].control.child("solver").set("rhoi", rhoi)
        return model

    def test_refused_where_alpha_m_is_not_one(self):
        report = inspect_model(self.model(1))
        self.assertFalse(report.runnable)
        self.assertTrue(any("a beam with alpha_m 0.5" in e.note for e in report.entries))
        self.assertTrue(inspect_model(self.model(0.5)).runnable)

    @comprehensive_tier("a beam spun about its base at rhoi 0.5, 100 time steps; about 10 s")
    def test_spun_arm_at_rhoi_one_half(self):
        """Against a FEBio 4.13.0 run (e4df3f8, MKL Pardiso, since the
        input asks for a non-symmetric matrix) of bm_spun_arm with rhoi
        0.5, made once and not stored: 585 iterations there and here, and
        the displacements of the last state to 2e-12. Here the run is held
        to its iteration count."""
        system = build_system(self.model(0.5), device=DEVICE, **FEBIO_4_13)
        results = run(system)
        self.assertLessEqual(abs(sum(s.iterations for s in results.states[1:]) - 585), 3)

    def test_spun_arm_at_rhoi_zero(self):
        """alpha_f 1, alpha_m 2: runs, and differs from FEBio by the beam's
        inertia (docs/design/deviations.md, row 8s). Against a FEBio 4.13.0
        run (e4df3f8, MKL Pardiso) of bm_spun_arm with rhoi 0, made once and
        not stored: 581 iterations there and here, the end states 7e-3
        apart. Held to its iteration count; about 2 s on CPU."""
        system = build_system(self.model(0), device=DEVICE, **FEBIO_4_13)
        results = run(system)
        self.assertEqual(len(results.states) - 1, 200)
        self.assertLessEqual(abs(sum(s.iterations for s in results.states[1:]) - 581), 3)


class StateOfAStep(unittest.TestCase):
    def test_alpha_f_one_forms_nothing(self):
        """rhoi = 0 (both application inputs) and the defaults: no
        interpolated arrays, and every term reads u and v as before."""
        _, model = load("bk_mass_damping_rhoi05")
        model.steps[0].control.set("time_steps", 2)
        model.steps[0].control.child("solver").set("rhoi", 0)
        system = build_system(model, device=DEVICE)
        _, states = run(system, keep_states=True)
        last = states[-1]
        self.assertEqual(last.alpha_f, 1.0)
        self.assertIsNone(last.u_alpha)
        self.assertIs(last.domain_u, last.u)
        self.assertIs(last.domain_v, last.v)

    def test_interpolated_configuration_and_velocity(self):
        system = system_of("bk_mass_damping_rhoi05", steps=3)
        _, states = run(system, keep_states=True)
        before, last = states[-2], states[-1]
        a = 2.0 / 3.0
        self.assertEqual(last.alpha_f, system.time_integration.alpha_f)
        np.testing.assert_allclose(last.u_alpha.numpy(), a * last.u.numpy() + (1 - a) * before.u.numpy(), atol=1e-15)
        np.testing.assert_allclose(last.v_alpha.numpy(), a * last.v.numpy() + (1 - a) * before.v.numpy(), atol=1e-15)
        self.assertFalse(last.energy_reference)  # only at alpha_f = 1/2

    def test_the_midpoint_rule_holds_the_energy_of_the_step_before(self):
        """FEBio's m_Wp is the strain energy of the start of the time step
        once a time step at alpha_f = 1/2 has converged, and zero before."""
        system = system_of("bk_mass_damping_midpoint", steps=2)
        _, states = run(system, keep_states=True)
        self.assertFalse(states[1].energy_reference)
        self.assertTrue(states[2].energy_reference)
        self.assertIs(states[2].u_previous, states[1].u)


class FebioAgreement(unittest.TestCase):
    def compare(self, case):
        febio_iterations, slack, part, tolerance = SMALL[case]
        ref, model = load(case)
        # The value of FEBio 4.13.0 in every area, so that the path is that
        # of the references: its mass damping stiffness, among others
        # (analysis/choices.py, FEBIO_4_13).
        system = build_system(model, device=DEVICE, **FEBIO_4_13)
        results = run(system)
        iterations = sum(s.iterations for s in results.states[1:])
        self.assertLessEqual(abs(iterations - febio_iterations), slack, msg=f"{iterations} iterations")
        compared = 0
        for rec in ref["records"]:
            names, logged = rec["data"], np.array(rec["values"])
            self.assertEqual(len(results.states), len(logged))
            if "sx" in names:
                stress = np.stack([s.stress[part] for s in results.states])
                self.assertEqual(stress.shape, logged.shape)
                self.assertLess(abs(stress - logged).max() / abs(logged).max(), tolerance, msg="stress")
                compared += 1
                continue
            nodes = model.mesh.node_index(rec["items"])
            for k, name in enumerate(names):
                if name[0] not in "uv" or name[1] not in "xyz":
                    continue
                field = "displacement" if name[0] == "u" else "velocity"
                mine = np.array([getattr(s, field)[nodes, "xyz".index(name[1])] for s in results.states])
                # Against the largest logged value of the field: a component
                # that symmetry holds at zero is compared with the others.
                scale = max(abs(logged[:, :, j]).max() for j, other in enumerate(names) if other[0] == name[0])
                self.assertLess(abs(mine - logged[:, :, k]).max() / scale, tolerance, msg=name)
                compared += 1
        self.assertGreaterEqual(compared, 2)

    def test_small_inputs(self):
        """A hex8 with a pressure and mass damping at both values of rhoi,
        the three-field solid, the trusses, and a block of a material with
        history."""
        for case in QUICK:
            with self.subTest(case=case):
                self.compare(case)

    @comprehensive_tier("the other five small inputs with rhoi: about 45 s on CPU")
    def test_every_small_input(self):
        for case in SMALL:
            if case not in QUICK:
                with self.subTest(case=case):
                    self.compare(case)


def stored_values():
    """{problem: (steps, iterations, norm)} from the suite's own file."""
    text = (pathlib.Path(SUITE) / "code" / "linuxGoldStandards.py").read_text()
    out = {}
    for match in re.finditer(r"'(\w+)':\s*(\[[^\]]*\])", text):
        row = ast.literal_eval(match.group(2))
        try:
            out[match.group(1)] = (int(row[1]), int(row[2]), float(row[6]))
        except (ValueError, IndexError):
            continue
    return out


@unittest.skipUnless(SUITE, "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite")
class SuiteProblems(unittest.TestCase):
    """dy10 (isotropic elastic) and dy11 (neo-Hookean) on one hex8, dy13 and
    dy14 the same on one quad4 shell: rhoi = 1, a constant body force, 80
    time steps, max_ups 0. FEBio's 80 steps and 160 iterations, and its
    solution norm to round-off (3e-12 was the largest difference seen)."""

    def test_steps_iterations_and_norm(self):
        stored = stored_values()
        for name in ("dy10", "dy11", "dy13", "dy14"):
            for nonlinear in ("newton", "input"):
                with self.subTest(problem=name, nonlinear=nonlinear):
                    model = read_feb(pathlib.Path(SUITE) / "Verify" / f"{name}.feb")
                    self.assertTrue(inspect_model(model).runnable)
                    chosen = dict(FEBIO_4_13) if nonlinear == "input" else dict(contact="febio-4.13")
                    system = build_system(model, device=DEVICE, **chosen)
                    results, states = run(system, keep_states=True, linear_solver="direct")
                    norm = float(np.linalg.norm(states[-1].u.numpy()[system.fields.bc == FREE]))
                    steps, iterations, febio_norm = stored[name]
                    self.assertEqual(len(results.states) - 1, steps)
                    self.assertEqual(sum(s.iterations for s in results.states[1:]), iterations)
                    self.assertLess(abs(norm - febio_norm) / febio_norm, 1e-9)


class Tangent(unittest.TestCase):
    """The exact tangent is the derivative of the residual when alpha_f is
    not 1/2; the tangent Newton gets is FEBio's, which is not always."""

    def at_last_state(self, case, exact, steps=3):
        system = system_of(case, steps=steps)
        _, states = run(system, keep_states=True)
        return check_tangent(system, states[-1], before=states[-2], exact=exact)

    def test_exact_tangent_is_the_derivative(self):
        """Solid with a pressure and mass damping, three-field solid,
        trusses: 1e-7 relative, the accuracy of the differences."""
        for case in ("bk_mass_damping_rhoi05", "bk_three_field_rhoi05", "ch_truss_chords_rhoi05"):
            with self.subTest(case=case):
                self.assertLess(self.at_last_state(case, exact=True).relative, 1e-6)

    @comprehensive_tier("the same on the shell patch and on tet4; about 20 s on CPU")
    def test_exact_tangent_is_the_derivative_on_shells_and_tet4(self):
        for case in ("sh_lee_sacks_pressure_rhoi05", "bk_tet4_mass_damping_rhoi05"):
            with self.subTest(case=case):
                self.assertLess(self.at_last_state(case, exact=True).relative, 1e-6)

    def test_febio_dilatational_stiffness_has_alpha_f_twice(self):
        """FE3FieldElasticSolidDomain::ElementDilatationalStiffness has
        alpha_f squared where the derivative has alpha_f. Newton gets
        FEBio's, so its tangent is measurably not the derivative."""
        self.assertGreater(self.at_last_state("bk_three_field_rhoi05", exact=False).relative, 1e-3)

    def test_the_midpoint_tangent_is_not_the_derivative(self):
        """At alpha_f = 1/2 the stress has FEBio's energy correction and the
        tangent does not: the reason the adjoint refuses. The gap is small
        for a hyperelastic material, whose midpoint stress nearly conserves
        the energy already: 1.1e-5 relative on this neo-Hookean block, where
        the differences resolve 1e-7 and the same check at alpha_f = 2/3
        gives that."""
        gap = self.at_last_state("bk_mass_damping_midpoint", exact=True).relative
        self.assertGreater(gap, 2e-6)
        self.assertLess(gap, 1e-3)


class Gradients(unittest.TestCase):
    def check(self, case, steps, skip=()):
        system = system_of(case, steps=steps, dtol=1e-11)
        _, states = run(system, keep_states=True)
        output = largest_displacement(system, states[-1].u.numpy())
        parameters = [key for key in system.parameters() if not key.endswith(tuple(skip))] if skip else None
        rows = check_parameter_gradients(system, output, rel_step=1e-4, parameters=parameters)
        largest = max(abs(r.adjoint) for r in rows)
        self.assertGreater(largest, 0.0)
        for r in rows:
            # A parameter with no effect (Poisson's ratio of a truss) has an
            # adjoint of exactly zero, and its differences are the round-off
            # of two runs, which on a GPU is not zero: such a row is held to
            # the size of the other gradients, not to its own.
            if abs(r.adjoint) < 1e-9 * largest and abs(r.finite_difference) < 1e-9 * largest:
                continue
            self.assertLess(r.relative_error, 1e-6, msg=f"{r.parameter} {r.index}")
        return rows

    def test_reverse_sweep_through_steps_at_alpha_f_two_thirds(self):
        """The residual of a step reads the state before it through the
        configuration of the domains and the velocity of the damping, as
        well as through the inertia: the sweep passes all three back. A
        hex8 with a pressure stepped on at time zero and mass damping."""
        rows = self.check("bk_mass_damping_rhoi05", 5)
        self.assertEqual({r.parameter for r in rows}, {"Part1.material", "pull.pressure", "mass damping.C"})

    def test_chord_tension_is_that_of_the_run(self):
        """A truss is evaluated at alpha_f x + (1 - alpha_f) x_n, and so is
        its axial force in the results, as FEBio's truss stress. The gradient
        is of that force, and reads the displacement before as well."""
        system = system_of("ch_truss_chords_rhoi05", steps=5, dtol=1e-11)
        weights = {"Chords": np.array([1.0, 0.5, -0.5, 0.25])}
        results, states = run(system, keep_states=True)
        J, gradients = chord_tension_gradient(system, states, weights)
        of_the_run = results.states[-1].axial_force["Chords"] @ weights["Chords"]
        np.testing.assert_allclose([J, chord_tension(system, states[-1], weights)], of_the_run, rtol=1e-12)
        # The force of the same trusses at the end of the time step is another number.
        self.assertGreater(abs(chord_tension(system, states[-1].at(states[-1].u), weights) / J - 1.0), 1e-3)
        start = states[2]
        continued = run(system, keep_states=True, start=start)[1]
        # The last State alone lacks the one its tension reads; from a saved
        # State the derivative is that of the continued run.
        with self.assertRaisesRegex(ValueError, "the State before the last one"):
            chord_tension_gradient(system, states[-1:], weights)
        # A State from a file does not have the configuration in between.
        with tempfile.TemporaryDirectory() as folder:
            read = read_state(write_state(pathlib.Path(folder) / "s.npz", states[-1], system), system)
        with self.assertRaisesRegex(ValueError, "u_alpha"):
            chord_tension(system, read, weights)
        with self.assertRaisesRegex(ValueError, "u_alpha"):
            chord_tension_gradient(system, [read], weights, start_fixed=True)
        _, from_start = chord_tension_gradient(system, [start, *continued], weights, start_fixed=True)
        wanted = (("Chords.rest_length", (0,)), ("Chords.area", (1,)), ("Block.material", (0, 0)))
        for name, begin, found in (("time zero", None, gradients), ("a saved State", start, from_start)):
            for key, index in wanted:
                array = system.parameters()[key]
                base, values = array.numpy().copy(), []
                for sign in (1.0, -1.0):
                    moved = base.copy()
                    moved[index] *= 1.0 + sign * 1e-5
                    array.assign(moved)
                    values.append(chord_tension(system, run(system, keep_states=True, start=begin)[1][-1], weights))
                array.assign(base)
                expected = (values[0] - values[1]) / (2e-5 * base[index])
                with self.subTest(begins_at=name, parameter=key):
                    self.assertLess(abs(found[key][index] - expected), 1e-5 * abs(expected))

    def test_reverse_sweep_through_a_material_with_history(self):
        """FEBio's viscoelastic material at alpha_f = 2/3. The update of its
        history is at alpha_f u_n + (1 - alpha_f) u_{n-1}, so the
        sensitivity of the history reaches the displacement before as well
        as that of the step (sensitivity/over_steps.py, `first_pass`).
        Without that line the gradients here are 15 to 20 percent off the
        differences of the run."""
        rows = self.check("ve_block_creep_rhoi05", 5)
        self.assertEqual({r.parameter for r in rows}, {"Part1.material", "pull.scale"})

    @comprehensive_tier("the three-field solid, the trusses and the shell patch; about 60 s on CPU")
    def test_reverse_sweep_on_the_other_domains(self):
        with self.subTest(case="bk_three_field_rhoi05"):
            self.check("bk_three_field_rhoi05", 5)
        with self.subTest(case="ch_truss_chords_rhoi05"):
            # Without the anchor positions of the trusses: the central
            # differences of the run resolve those to about 4e-6 only, at
            # alpha_f = 1 as well (measured with rhoi 0 on this input, which
            # runs code that alpha_f does not touch), and get worse with a
            # smaller step. Their gradient at alpha_f = 2/3 is within 2.4e-5
            # of the differences, which is that noise.
            self.check("ch_truss_chords_rhoi05", 5, skip=(".reference_position",))
        with self.subTest(case="sh_lee_sacks_pressure_rhoi05"):
            self.check("sh_lee_sacks_pressure_rhoi05", 4)

    def test_what_is_refused(self):
        """The midpoint rule has no gradient (its stress correction is in no
        tangent), and the forward sensitivities are not built for alpha_f
        below 1. Both say so."""
        system = system_of("bk_mass_damping_midpoint", steps=3)
        _, states = run(system, keep_states=True)
        seed = np.zeros((system.n, 3))
        seed[np.unravel_index(np.argmax(abs(states[-1].u.numpy()) * system.fields.free), seed.shape)] = 1.0
        with self.assertRaisesRegex(NotImplementedError, "alpha_f = 1/2"):
            run_gradient(system, states, {-1: seed})
        system = system_of("bk_mass_damping_rhoi05", steps=3)
        _, states = run(system, keep_states=True)
        with self.assertRaisesRegex(NotImplementedError, "alpha_f below 1"):
            run_sensitivity(system, states, [{"mass damping.C": np.ones(1)}])


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
