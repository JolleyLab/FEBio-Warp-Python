# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Gradients through the steps of a dynamic run (sensitivity/over_steps.py),
against central differences of the whole run.

DRAFT (sensitivity over steps, November 2026). FEBio has no adjoint, so the
reference is this code run twice per parameter. The cases have fixed time
steps, so the perturbed runs take the steps of the base run.

    sh_lee_sacks_pressure   a quad4 shell patch under pressure, from rest.
    bk_mass_damping         a hex8 block with mass damping and a load that
                            acts at time zero (initial accelerations).
    sh_self_contact_fold    a shell folded onto itself, run here as a
                            dynamic step series with the smooth contact tier.
"""

import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, full_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from warp_febio.analysis.steps import build_system, run
from warp_febio.contact.objectives import coaptation_measures
from warp_febio.io import read_feb
from warp_febio.sensitivity.check import check_parameter_gradients
from warp_febio.sensitivity.over_steps import run_gradient

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"


def system_of(case, steps, contact="febio", dynamic=False):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    model = read_feb(CASES / ref["input"])
    control = model.steps[0].control
    control.set("time_steps", steps)
    control.child("solver").set("dtol", 1e-11)
    if dynamic:
        control.set("analysis", "DYNAMIC")
    return build_system(model, device=DEVICE, contact=contact)


def largest_displacement(system, u):
    k = np.unravel_index(np.argmax(abs(u) * system.fields.free), u.shape)

    def output(u, k=k):
        dJ = np.zeros_like(u)
        dJ[k] = 1.0
        return float(u[k]), dJ

    return output


class RunGradientTests(unittest.TestCase):
    def check(self, system, output=None, skip=()):
        """skip: endings of parameter names the output depends on directly,
        not only through the solution. The direct part dJ/dp of an output is
        not wired in the adjoint (sensitivity/adjoint.py, "Limits of this
        template"), so the check does not hold for them."""
        _, states = run(system, keep_states=True)
        output = output or largest_displacement(system, states[-1].u.numpy())
        rows = check_parameter_gradients(system, output, rel_step=1e-4)
        rows = [r for r in rows if not r.parameter.endswith(tuple(skip))] if skip else rows
        self.assertGreater(max(abs(r.finite_difference) for r in rows), 0.0)
        for r in rows:
            self.assertLess(r.relative_error, 1e-6, msg=f"{r.parameter} {r.index}")
        return states, rows

    def test_shell_under_pressure_over_six_steps(self):
        states, rows = self.check(system_of("sh_lee_sacks_pressure", 6))
        self.assertEqual(len(states), 7)
        self.assertEqual({r.parameter for r in rows}, {"Part1.material", "p.pressure", "mass damping.C"})

    def test_load_at_time_zero_and_mass_damping(self):
        """The run starts with FEBio's initial accelerations, M a = F, which
        depend on the load: the sweep ends with that dependence."""
        system = system_of("bk_mass_damping", 5)
        states, _ = self.check(system)
        self.assertGreater(abs(states[0].a.numpy()).max(), 0.0)

    def test_an_output_that_reads_two_states(self):
        """J = u_z of a node at step 3 plus the same at the end, against a
        central difference in the pressure."""
        system = system_of("sh_lee_sacks_pressure", 6)
        _, states = run(system, keep_states=True)
        k = np.unravel_index(np.argmax(abs(states[-1].u.numpy()) * system.fields.free), (system.n, 3))
        seed = np.zeros((system.n, 3))
        seed[k] = 1.0
        gradients = run_gradient(system, states, {3: seed, -1: seed})
        pressure = system.parameters()["p.pressure"]
        base = pressure.numpy().copy()
        values = []
        for sign in (1.0, -1.0):
            pressure.assign(base * (1.0 + sign * 1e-4))
            _, kept = run(system, keep_states=True)
            values.append(kept[3].u.numpy()[k] + kept[-1].u.numpy()[k])
        pressure.assign(base)
        difference = (values[0] - values[1]) / (2e-4 * base[0])
        self.assertLess(abs(gradients["p.pressure"][0] - difference), 1e-6 * abs(difference))
        # A callable in place of the dict gives the same.
        again = run_gradient(system, states, lambda i: seed if i in (3, 6) else None)
        np.testing.assert_allclose(again["p.pressure"], gradients["p.pressure"], rtol=1e-12)

    @full_tier("30 dynamic steps with self-contact, twice per parameter; about 10 s on a GPU")
    def test_soft_contact_area_through_dynamic_steps_with_self_contact(self):
        """What an optimization of coaptation needs, on a small case: the
        gradient of the soft contact area at the end of a dynamic run in
        which contact starts along the way, with respect to the material
        parameters, through every step."""
        system = system_of("sh_self_contact_fold", 30, contact="smooth", dynamic=True)
        _, states = run(system, keep_states=True)
        self.assertIsNotNone(states[-1].v)
        u = states[-1].u.numpy()
        measures = coaptation_measures(system, 1.0)
        self.assertGreater(measures.values(u)["pairs"], 0)
        potential = measures.term.potential
        t = np.linalg.norm(potential.point_forces(), axis=1) / potential.points.weight
        measures.traction_scale = float(np.median(t[t > 0]))
        # Without kc of the interface: the measure reads the contact
        # tractions, which are proportional to kc.
        with self.assertWarnsRegex(UserWarning, "lacks the direct part"):
            output = measures.output("soft contact area")
        self.check(system, output, skip=output.direct_parameters)

    def test_what_is_refused(self):
        system = system_of("sh_lee_sacks_pressure", 3)
        _, states = run(system, keep_states=True)
        seed = np.zeros((system.n, 3))
        with self.assertRaises(ValueError):  # a state of the run is missing
            run_gradient(system, [states[0], states[2], states[3]], {-1: seed})
        static = system_of("sh_self_contact_fold", 2)
        _, states = run(static, keep_states=True)
        with self.assertRaises(ValueError):  # a static run
            run_gradient(static, states, {-1: np.zeros((static.n, 3))})


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
