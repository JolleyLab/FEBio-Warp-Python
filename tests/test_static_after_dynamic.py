# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A static step after a dynamic one, against FEBio.

DRAFT (Handoff K, December 2026). Design note: docs/design/steps.md,
section 13 (decision ST6).

FEBio keeps velocity and acceleration on its nodes from one step to the
next. In a static step its predictor still changes them once per time step
(FESolidSolver2::PrepStep) and nothing corrects them, and a `mass damping`
load of the step reads the velocity of the material points: the one the
dynamic step ended with on a solid or a shell, the nodal one on a
three-field solid or a truss (analysis/dynamics.py, `static_predictor`;
System._static_damping_residual).

References from FEBio 4.13.0 at e4df3f8, written by
references/small_problems/generate_static_after_dynamic.py:

    sh_two_step_dynamic_static              the Lee-Sacks shell patch under a
                                        pressure ramp with mass damping
    bk_three_field_dynamic_then_static  one three-field hex8 with a pressure
                                        and mass damping
    ch_truss_dynamic_static_dynamic     a block on four trusses with mass
                                        damping on both, in three steps
    ve_block_dynamic_then_static        a block of FEBio's viscoelastic
                                        material (history at the integration
                                        points) under a held force
"""

import hashlib
import json
import os
import pathlib
import tempfile
import unittest

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import FEBIO_4_13
from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.assembly.coloring import check_tangent
from febio_warp.io import read_feb
from febio_warp.io.state_file import read_state, write_state
from febio_warp.sensitivity.adjoint import parameter_gradient
from febio_warp.sensitivity.over_steps import run_gradient

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"

#: FEBio's equilibrium iterations in every time step (its log, 4.13.0 at
#: e4df3f8), with the time steps of the dynamic and of the static steps, and
#: the part whose stress is logged.
#: case: (iterations per time step, index of the first static state, part)
SMALL = {
    "sh_two_step_dynamic_static": ([25, 25, 25, 24, 23, 20, 19, 19, 19, 19, 8, 8, 7], 11, "Part1"),
    "bk_three_field_dynamic_then_static": ([7] * 10 + [34] * 4, 11, "Part1"),
    "ch_truss_dynamic_static_dynamic": ([5] + [6] * 7 + [63, 62, 62, 61] + [6] * 8, 9, "Chords"),
    # FEBio's viscoelastic material: history at the integration points.
    "ve_block_dynamic_then_static": ([3] * 6 + [5, 4, 4, 3, 3, 3], 7, "Part1"),
}
#: Iterations allowed to differ in one time step. The static steps converge
#: linearly, since the tangent of FEBio 4.13.0 has the damping stiffness there: 34 and
#: 62 iterations in a time step, whose last one is decided at a threshold.
#: The counts were FEBio's in every time step on CPU and on a GPU.
SLACK = 2


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def solved(case, **chosen):
    _, model = load(case)
    system = build_system(model, device=DEVICE, **(chosen or FEBIO_4_13))
    results, states = run(system, keep_states=True)
    return system, results, states


class FebioAgreement(unittest.TestCase):
    def compare(self, case):
        iterations, _, part = SMALL[case]
        ref, model = load(case)
        self.assertTrue(inspect_model(model).runnable)
        system = build_system(model, device=DEVICE, **FEBIO_4_13)
        results = run(system)
        mine = [s.iterations for s in results.states[1:]]
        self.assertEqual(len(mine), len(iterations))
        self.assertLessEqual(max(abs(a - b) for a, b in zip(mine, iterations)), SLACK, msg=str(mine))
        fields = {"u": "displacement", "v": "velocity", "a": "acceleration"}
        compared = set()
        for rec in ref["records"]:
            names, logged = rec["data"], np.array(rec["values"])
            self.assertEqual(len(results.states), len(logged))
            if "sx" in names:
                stress = np.stack([s.stress[part] for s in results.states])
                self.assertEqual(stress.shape, logged.shape)
                self.assertLess(abs(stress - logged).max() / abs(logged).max(), 1e-8, msg="stress")
                compared.add("stress")
                continue
            nodes = model.mesh.node_index(rec["items"])
            for k, name in enumerate(names):
                if name[0] not in fields or name[1] not in "xyz":
                    continue
                # FEBio's state at time zero is written before its initial
                # accelerations are solved for; the output follows its file.
                values = np.array([getattr(s, fields[name[0]])[nodes, "xyz".index(name[1])] for s in results.states])
                scale = max(abs(logged[:, :, j]).max() for j, other in enumerate(names) if other[0] == name[0])
                # Round-off (FEBio's log has 12 digits; 4e-12 was seen), with
                # room for the linearly converging static steps at dtol 1e-7.
                self.assertLess(abs(values - logged[:, :, k]).max() / scale, 1e-8, msg=name)
                compared.add(name[0])
        return results, compared

    def test_shell_patch(self):
        """Displacement, velocity and acceleration of the center node, and
        the stress: the velocity of the static step is FEBio's, with its
        sign changed in every time step."""
        results, compared = self.compare("sh_two_step_dynamic_static")
        self.assertEqual(compared, {"u", "v", "a", "stress"})
        first = SMALL["sh_two_step_dynamic_static"][1]
        v = [s.velocity for s in results.states]
        self.assertGreater(abs(v[first - 1]).max(), 1.0)  # still moving when the dynamic step ends
        for k in range(first, len(v)):
            np.testing.assert_allclose(v[k], -v[k - 1], rtol=0, atol=1e-9 * abs(v[k]).max())

    def test_three_field_solid(self):
        _, compared = self.compare("bk_three_field_dynamic_then_static")
        self.assertEqual(compared, {"u", "v", "stress"})

    def test_trusses_and_a_dynamic_step_after_the_static_one(self):
        """The second dynamic step starts from the velocity and acceleration
        the static step left on the nodes."""
        _, compared = self.compare("ch_truss_dynamic_static_dynamic")
        self.assertEqual(compared, {"u", "stress"})

    def test_a_material_with_history(self):
        """FEBio's viscoelastic material: the static step goes on from the
        history the dynamic step committed. The block is in motion when the
        dynamic step ends and jumps when the inertia is gone, and then
        creeps under the held force."""
        results, compared = self.compare("ve_block_dynamic_then_static")
        self.assertEqual(compared, {"u", "stress"})
        first = SMALL["ve_block_dynamic_then_static"][1]
        size = [abs(s.displacement).max() for s in results.states]
        self.assertGreater(size[first], 2.0 * size[first - 1])
        self.assertGreater(size[-1], 1.5 * size[first])


class StateOfAStaticStep(unittest.TestCase):
    def test_predictor_and_the_velocity_the_material_points_keep(self):
        system, _, states = solved("sh_two_step_dynamic_static")
        first = SMALL["sh_two_step_dynamic_static"][1]
        last_dynamic = states[first - 1]
        self.assertIsNone(last_dynamic.v_material)
        dt = states[first].dt
        for k in range(first, len(states)):
            state, before = states[k], states[k - 1]
            self.assertIsNone(state.a_mass)  # no inertial force in a static step
            # FESolidSolver2::PrepStep with beta 1/4 and gamma 1/2, the
            # defaults of the static step's solver: a = -a_n - 4 v_n / dt, v = -v_n.
            # To the round-off of the largest entry: the formula adds terms
            # of the size of a dt, which cancel.
            scale = abs(before.v.numpy()).max()
            np.testing.assert_allclose(state.v.numpy(), -before.v.numpy(), rtol=0, atol=1e-12 * scale)
            want = -before.a.numpy() - 4.0 * before.v.numpy() / dt
            np.testing.assert_allclose(state.a.numpy(), want, rtol=1e-12, atol=1e-12 * abs(want).max())
            # The velocity a mass damping load reads on a shell: frozen.
            np.testing.assert_array_equal(state.v_material.numpy(), last_dynamic.v.numpy())

    def test_beta_and_gamma_of_the_static_step_are_its_own(self):
        """FESolidSolver2::Init applies the rules of rhoi to a dynamic step
        only: a static step predicts with the `beta` and `gamma` of its own
        solver record, here 1/2 and 1 in place of the defaults."""
        _, model = load("bk_three_field_dynamic_then_static")
        solver = model.steps[1].control.child("solver")
        solver.set("beta", 0.5)
        solver.set("gamma", 1.0)
        system = build_system(model, device=DEVICE)
        _, states = run(system, keep_states=True)
        first = SMALL["bk_three_field_dynamic_then_static"][1]
        state, before = states[first], states[first - 1]
        a = -before.v.numpy() / (0.5 * state.dt)  # (1 - 1/(2 beta)) is zero
        np.testing.assert_allclose(state.a.numpy(), a, rtol=1e-12, atol=1e-12 * abs(a).max())
        v = before.v.numpy() + a * state.dt
        np.testing.assert_allclose(state.v.numpy(), v, rtol=0, atol=1e-12 * abs(before.v.numpy()).max())

    def test_mass_damping_changes_the_static_result(self):
        """Said plainly, since a reader of the input may not expect it: the
        damping load of the static step pushes with the velocity the
        dynamic step left, so the static state is not that of the loads
        alone. Without the load in the static step it is."""
        _, model = load("sh_two_step_dynamic_static")
        with_damping = run(build_system(model, device=DEVICE)).states[-1].displacement
        _, model = load("sh_two_step_dynamic_static")
        damping = next(r for r in model.loads if r.type == "mass damping")
        model.loads.remove(damping)
        model.steps[0].loads.append(damping)  # in the dynamic step only
        without = run(build_system(model, device=DEVICE)).states[-1].displacement
        self.assertGreater(abs(with_damping - without).max(), 1e-4 * abs(without).max())

    def test_restart_within_the_static_step(self):
        system, results, states = solved("sh_two_step_dynamic_static")
        first = SMALL["sh_two_step_dynamic_static"][1]
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "state.npz")
            write_state(path, states[first], system)
            _, model = load("sh_two_step_dynamic_static")
            fresh = build_system(model, device=DEVICE, **FEBIO_4_13)
            start = read_state(path, fresh)
            np.testing.assert_array_equal(start.v_material.numpy(), states[first].v_material.numpy())
            continued = run(fresh, start=start)
        end = results.states[-1]
        self.assertLess(
            abs(continued.states[-1].displacement - end.displacement).max(), 1e-9 * abs(end.displacement).max()
        )
        np.testing.assert_allclose(continued.states[-1].velocity, end.velocity, rtol=1e-12)

    def test_tangent_of_the_static_step(self):
        """The damping force of the static step does not depend on the
        displacement: the exact tangent has nothing of it."""
        system, _, states = solved("bk_three_field_dynamic_then_static", damping_tangent="exact")
        self.assertLess(check_tangent(system, states[-1], exact=True).relative, 1e-6)


@comprehensive_tier("one run and two per parameter entry, about 15 s on CPU")
class Gradients(unittest.TestCase):
    """The reverse sweep through a static step between two dynamic ones
    (sensitivity/over_steps.py): the static states are solved as static, and
    what the dynamic step after them reads of their velocity and
    acceleration, FEBio's predictor of those of the state before, goes back
    through that linear map. `ch_truss_dynamic_static_dynamic` with its
    mass damping taken out (a damping load acting in the static step reads
    the velocity the dynamic step left, which is refused below): J = W . u
    at the last state and at the end of the static step, against central
    differences of whole runs for every parameter. Without the predictor's
    part the gradient is wrong by far more than the tolerance."""

    def test_against_differences(self):
        import re

        text = (CASES / "inputs" / "ch_truss_dynamic_static_dynamic.feb").read_text(encoding="latin-1")
        text, n = re.subn(r"\s*<body_load [^>]*type=\"mass damping\">.*?</body_load>", "", text, flags=re.S)
        self.assertEqual(n, 2)
        from febio_warp.io import read_feb_string

        system = build_system(read_feb_string(text), device=DEVICE, **FEBIO_4_13)
        _, states = run(system, keep_states=True)
        static = [k for k, s in enumerate(states) if s.v_material is not None]
        self.assertTrue(static)
        middle = static[-1]
        weights = np.random.default_rng(0).standard_normal((system.n, 3))
        output = lambda st: float((weights * (st[-1].u.numpy() + 0.5 * st[middle].u.numpy())).sum())
        gradients = run_gradient(system, states, {-1: weights, middle: 0.5 * weights})
        for key, array in system.parameters().items():
            base = array.numpy().copy()
            found = np.asarray(gradients[key], dtype=np.float64).reshape(-1)
            expected = np.zeros_like(found)
            for i in range(found.size):
                value = abs(base.reshape(-1)[i])
                h = 1e-5 * (value if value > 0.0 else 1e-2)
                values = []
                for sign in (1.0, -1.0):
                    moved = base.copy()
                    moved.reshape(-1)[i] += sign * h
                    array.assign(moved)
                    values.append(output(run(system, keep_states=True)[1]))
                array.assign(base)
                expected[i] = (values[0] - values[1]) / (2.0 * h)
            scale = max(abs(expected).max(), abs(found).max())
            if scale == 0.0:
                continue
            np.testing.assert_allclose(found, expected, rtol=0, atol=1e-6 * scale, err_msg=key)


class WhatIsRefused(unittest.TestCase):
    def test_gradients(self):
        """The state of such a static step with a mass damping load acting
        in it reads a velocity that earlier states set; no sweep follows
        that yet."""
        system, _, states = solved("bk_three_field_dynamic_then_static")
        seed = np.zeros((system.n, 3))
        with self.assertRaisesRegex(NotImplementedError, "static step that follows a dynamic one"):
            run_gradient(system, states, {-1: seed})
        with self.assertRaisesRegex(NotImplementedError, "static step that follows a dynamic one"):
            parameter_gradient(system, states[-1], seed)

    def test_coverage_names_it(self):
        _, model = load("sh_two_step_dynamic_static")
        entry = next(e for e in inspect_model(model).entries if e.febio_name == "STATIC after DYNAMIC")
        self.assertEqual((entry.status, entry.where), ("implemented", "step 2"))
        self.assertIn("mass damping", entry.note)


class BeamTests(unittest.TestCase):
    """FEBio's beam in a static step between two dynamic ones:
    `bm_static_after_dynamic` (the cantilevers of bm_cantilever_3d; FEBio
    4.13.0 at e4df3f8 with MKL). FEBio's predictor runs on the nodes in the
    static step, the angular velocity and acceleration of a beam node
    included (FESolidSolver2::PrepStep; in the material frame of the node,
    which for a linear rule is the spatial rule turned and turned back), and
    no inertial force acts; the third step starts from what it left.
    Measured on December 6, 2026, on CPU: 1.8e-12 of the largest
    displacement, FEBio's iterations in every time step."""

    def test_against_febio(self):
        ref = json.loads((CASES / "febio" / "bm_static_after_dynamic.json").read_text())
        deck = CASES / ref["input"]
        self.assertEqual(hashlib.sha256(deck.read_bytes()).hexdigest(), ref["input_sha256"])
        model = read_feb(deck)
        self.assertTrue(inspect_model(model).runnable)
        results = run(build_system(model, device=DEVICE))
        logged = np.array(ref["records"][0]["values"])
        mine = np.stack([s.displacement for s in results.states])
        self.assertEqual(mine.shape, logged.shape)
        np.testing.assert_allclose(mine, logged, rtol=0, atol=1e-10 * abs(logged).max())
        # FEBio 4.13.0's iterations in each time step, from its log.
        febio = [4, 5, 5, 5, 5, 7, 1, 1, 1, 1, 7, 8, 7, 6, 6]
        self.assertEqual([s.iterations for s in results.states[1:]], febio)

    def test_our_beam(self):
        """The line2 part as the invariant-beam: the run goes through, and
        the static step ends in equilibrium where the loads are held (its
        last time steps take one iteration each)."""
        model = read_feb(CASES / "inputs" / "bm_static_after_dynamic.feb")
        self.assertTrue(inspect_model(model, beams="invariant").runnable)
        results = run(build_system(model, device=DEVICE, beams="invariant"))
        self.assertEqual(len(results.states), 16)
        self.assertEqual([s.iterations for s in results.states[7:11]], [1, 1, 1, 1])


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
