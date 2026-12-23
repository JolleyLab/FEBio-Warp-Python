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
    ti_blocks               two tied hex8 blocks, dynamic, with a load of zero.
    sh_self_contact_fold    a shell folded onto itself, run here as a
                            dynamic step series with the smooth contact tier.
"""

import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, run
from febio_warp.contact.objectives import coaptation_measures
from febio_warp.io import read_feb, read_feb_string
from febio_warp.sensitivity.check import check_parameter_gradients
from febio_warp.sensitivity.over_steps import run_gradient
from febio_warp.solvers.nonlinear import newton

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"


def system_of(case, steps, contact="febio-4.13", dynamic=None, nonlinear="newton"):
    """dynamic: True or False to set the analysis, None for the input's own
    (sh_lee_sacks_pressure and bk_mass_damping are dynamic)."""
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    model = read_feb(CASES / ref["input"])
    control = model.steps[0].control
    control.set("time_steps", steps)
    control.child("solver").set("dtol", 1e-11)
    if dynamic is not None:
        control.set("analysis", "DYNAMIC" if dynamic else "STATIC")
    if nonlinear == "input":
        # The stored inputs ask for full Newton (max_ups 0). FEBio's default,
        # ten updates between reformations, for the strategy to act.
        control.child("solver").child("qn_method").set("max_ups", 10)
    return build_system(model, device=DEVICE, contact=contact, nonlinear=nonlinear)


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

    def quasi_newton_forward_solve(self, steps, analyses):
        """The adjoint is the transpose of the exact tangent of each
        converged state, whatever path the forward solve took: with FEBio's
        BFGS strategy (nonlinear="input") the gradients pass the same check
        and are those of the full Newton run. The two runs converge to the
        same states within the solver's tolerance (dtol 1e-11 here), so the
        gradients are compared to 1e-6 and not to round-off."""
        for dynamic in analyses:
            with self.subTest(dynamic=dynamic):
                system = system_of("sh_lee_sacks_pressure", steps, dynamic=dynamic, nonlinear="input")
                self.assertEqual(system.nonlinear, "input")
                newton.reset_stats()
                states, rows = self.check(system)
                self.assertGreater(newton.STATS["updates"], 0)  # the strategy did act
                self.assertLess(newton.STATS["reformations"], newton.STATS["iterations"])
                output = largest_displacement(system, states[-1].u.numpy())
                reference = system_of("sh_lee_sacks_pressure", steps, dynamic=dynamic)
                run(reference, keep_states=True)
                want = check_parameter_gradients(reference, output, rel_step=1e-4)
                for r, w in zip(rows, want):
                    self.assertEqual((r.parameter, r.index), (w.parameter, w.index))
                    self.assertLess(abs(r.adjoint - w.adjoint), 1e-6 * max(abs(w.adjoint), 1e-300))

    def test_forward_solve_with_febio_quasi_newton_strategy(self):
        """Static, three steps: the strategy acts and the gradients hold."""
        self.quasi_newton_forward_solve(3, (False,))

    @comprehensive_tier("six steps, static and dynamic, with FEBio's BFGS strategy; about 6 s on CPU, 16 s on a GPU")
    def test_forward_solve_with_febio_quasi_newton_strategy_over_six_steps(self):
        self.quasi_newton_forward_solve(6, (False, True))

    def test_load_at_time_zero_and_mass_damping(self):
        """The run starts with FEBio's initial accelerations, M a = F, which
        depend on the load: the sweep ends with that dependence."""
        system = system_of("bk_mass_damping", 5)
        states, _ = self.check(system)
        self.assertGreater(abs(states[0].a.numpy()).max(), 0.0)

    def test_a_load_of_zero_at_time_zero_on_tied_blocks(self):
        """M a_0 = F(0, p) depends on the load where the load, and with it
        a_0, is zero, also with a tied interface acting at time zero. The
        forward sweep refuses the interface."""
        text = (CASES / "inputs" / "ti_blocks.feb").read_text()
        start, end = text.index('<bc name="move_x"'), text.index("</Boundary>")
        load = (
            '<Loads><nodal_load name="pull" node_set="upper_top" type="nodal_load"><dof>x</dof>'
            '<scale lc="1">1</scale></nodal_load></Loads>'
        )
        text = text[:start] + "</Boundary>" + load + text[end + len("</Boundary>") :]
        model = read_feb_string(text.replace("<pt>0,0</pt>", "<pt>0,1</pt>"))
        control = model.steps[0].control
        control.set("analysis", "DYNAMIC")
        control.set("time_steps", 3)
        control.child("solver").set("dtol", 1e-11)
        # The faces in touch, or the tie pulls at time zero, and the upper
        # nodes at quarters of the facets, where the gap is zero to the last digit.
        mesh = model.mesh
        across = np.arange(4) * 0.5 + 0.25
        mesh.nodes[mesh.node_index(list(range(19, 35)))] = [(x, y, 1.0) for y in across for x in across]
        system = build_system(model, device=DEVICE)
        load = system.parameters()["pull.scale"]
        weights = np.random.default_rng(0).normal(size=(system.n, 3)) * system.fields.free
        values = []
        for value in (1e-4, -1e-4):
            load.fill_(value)
            values.append(float((weights * run(system, keep_states=True)[1][-1].u.numpy()).sum()))
        load.zero_()
        expected = (values[0] - values[1]) / 2e-4
        self.assertNotEqual(expected, 0.0)
        # A second run of the system has the gradient of the first.
        for which in ("first", "second"):
            with self.subTest(run=which):
                states = run(system, keep_states=True)[1]
                self.assertEqual(abs(states[0].a.numpy()).max(), 0.0)
                found = run_gradient(system, states, {-1: weights})["pull.scale"].sum()
                self.assertLess(abs(found - expected), 1e-6 * abs(expected))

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

    @comprehensive_tier("30 dynamic steps with self-contact, twice per parameter; about 10 s on a GPU")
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
