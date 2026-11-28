"""Gradients through dynamic runs with the enforcement terms of FEBio FINESSE.

The reverse sweep over steps (sensitivity/over_steps.py) with the
sliding-elastic interface and the slide-line constraint in the run: the
gradient of an output at the end of a dynamic run with respect to every
parameter of the system (the enforcement penalty and the leaflet material),
against central differences of whole runs.

    patch to target   `se_patch_to_target` as a dynamic run of six steps
    free edge         `sl_moving_curve` as a dynamic run of six steps
    strain            the same patch with the mean first principal Lagrange
                      strain of the leaflet as the output, its derivative with
                      respect to the solution taken from a tape through the
                      strain kernel

    example           examples/finesse/recover_pressure_and_penalty.py

There is no FEBio counterpart: FEBio has no adjoint.
"""

import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from warp_febio.analysis.steps import build_system, run
from warp_febio.io import read_feb
from warp_febio.sensitivity.check import check_parameter_gradients

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"


def dynamic_system(case, steps=6):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    model = read_feb(CASES / ref["input"])
    control = model.steps[0].control
    control.set("time_steps", steps)
    control.set("analysis", "DYNAMIC")
    solver = control.child("solver")
    solver.set("dtol", 1e-11)
    solver.set("etol", 1e-20)
    return model, build_system(model, device=DEVICE)


def mean_height(system, model, part):
    entry = system.fields.entries_of("displacement")
    nodes = entry[np.unique(model.mesh.block(part).connectivity)]

    def output(u):
        dJ = np.zeros_like(u)
        dJ[nodes, 2] = 1.0 / len(nodes)
        return float(u[nodes, 2].mean()), dJ

    return output


class DynamicGradientTests(unittest.TestCase):
    def check(self, system, output, tolerance=1e-6):
        rows = check_parameter_gradients(system, output, rel_step=1e-4)
        self.assertGreater(max(abs(r.finite_difference) for r in rows), 0.0)
        for r in rows:
            if abs(r.finite_difference) > 1e-12:
                self.assertLess(
                    r.relative_error,
                    tolerance,
                    msg=f"{r.parameter} {r.index}: {r.adjoint} against {r.finite_difference}",
                )
        return {r.parameter for r in rows}

    def test_patch_drawn_onto_a_target(self):
        model, system = dynamic_system("se_patch_to_target")
        _, states = run(system, keep_states=True)
        self.assertIsNotNone(states[-1].v)  # a dynamic run
        names = self.check(system, mean_height(system, model, "Leaflet"))
        self.assertEqual(names, {"Leaflet.material", "enforce.penalty"})

    def test_free_edge_drawn_to_a_curve(self):
        model, system = dynamic_system("sl_moving_curve")
        names = self.check(system, mean_height(system, model, "Leaflet"))
        self.assertIn("free_edge_to_curve.penalty", names)

    def test_strain_as_the_output(self):
        model, system = dynamic_system("se_patch_to_target")
        leaflet = next(t for t in system.terms if t.name == "Leaflet")

        def output(u):
            # The mean over all integration points of the first principal
            # Lagrange strain, and its derivative from a tape.
            state = system.state(requires_grad=True)
            state.u.assign(u)
            tape = wp.Tape()
            with tape:
                _, principal = leaflet.lagrange_strain(state)
            values = principal.numpy()[:, :, 0]
            seed = np.zeros(principal.shape + (3,))
            seed[:, :, 0] = 1.0 / values.size
            tape.backward(grads={principal: wp.array(seed, dtype=wp.vec3d, device=system.device)})
            return float(values.mean()), state.u.grad.numpy().copy()

        self.check(system, output, tolerance=1e-5)


class ExampleTests(unittest.TestCase):
    """examples/finesse/recover_pressure_and_penalty.py: an observed shape is
    made with a pressure and an enforcement penalty the fit is not told, and
    both are recovered from the shape with adjoint gradients through the
    solve with contact against a rigid target."""

    def test_pressure_and_penalty_are_recovered(self):
        import importlib.util

        path = pathlib.Path(__file__).resolve().parents[1] / "examples" / "finesse" / "recover_pressure_and_penalty.py"
        spec = importlib.util.spec_from_file_location("recover_pressure_and_penalty", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        true, fitted, true_strain, fitted_strain, evaluations = module.recover(DEVICE, log=lambda *_: None)
        np.testing.assert_allclose(fitted, true, rtol=1e-6)
        self.assertAlmostEqual(fitted_strain, true_strain, delta=1e-8)
        self.assertLess(evaluations, 40)


if __name__ == "__main__":
    unittest.main()
