# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Gradients to the material parameters of a solid or shell part with a load
curve on one of them (elements/material_curves.py; docs/design/sensitivity.md,
section 8).

The parameter array holds the values of the input and the curve is a factor
beside it, so the forward and the reverse sweep both give the gradient to the
value of the input, for the parameter on the curve and for the others of the
part. FEBio has no such gradient. The reference is a central difference of
whole runs of the input with another value, a new system for each, so it
shares neither the parameter array nor a sweep with what it checks.

Cases, with fixed time steps and dtol 1e-12:

    bk_modulus_load_curve   one neo-Hookean hex8 under a pressure, E on a curve
                            that falls from 1 to 0.25 on the way. In a dynamic
                            run no single factor turns the gradient to the
                            multiplied value into this one.
    tp_tri3_relax           one tri3 shell with a prestrain whose `ramp` goes
                            from 0 to 1, dynamic.
    bk_three_field_penalty  three-field hex8, static; the test puts `c` on a
                            curve from 1 to 0.5.

The relative step is 1e-4 and the tolerance 1e-6 of the difference (observed on
CPU: 3e-8 or better).
"""

import unittest
from pathlib import Path

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, run
from febio_warp.io import read_feb
from febio_warp.model.model import LoadController, Record
from febio_warp.sensitivity.adjoint import parameter_gradient
from febio_warp.sensitivity.forward import (
    output_jacobian,
    parameter_sensitivity,
    run_sensitivity,
    unit_directions,
)
from febio_warp.sensitivity.over_steps import run_gradient

INPUTS = Path(__file__).resolve().parents[1] / "references" / "small_problems" / "inputs"
HEX8, SHELL, THREE_FIELD = "bk_modulus_load_curve", "tp_tri3_relax", "bk_three_field_penalty"
MATERIAL = "Part1.material"
STEP, RTOL = 1e-4, 1e-6


def solved(case, dynamic=False, values=None, curve=None, **choices):
    """(system, states) of a case; values: {(tag, ...) under <material>: value of the input};
    curve: the tag of a parameter to put on a curve from 1 to 0.5."""
    model = read_feb(INPUTS / f"{case}.feb")
    control = model.steps[0].control
    control.child("solver").set("dtol", 1e-12)
    if dynamic:
        control.set("analysis", "DYNAMIC")
    if curve is not None:
        record = Record("load_controller", {"id": "99", "type": "loadcurve"})
        record.set("interpolate", "LINEAR")
        model.load_controllers.append(LoadController(99, "loadcurve", record, np.array([[0.0, 1.0], [1.0, 0.5]])))
        model.materials[0].params.child(curve).attrs["lc"] = "99"
    for path, value in (values or {}).items():
        record = model.materials[0].params
        for tag in path:
            record = record.child(tag)
        record.value = value
    system = build_system(model, device=DEVICE, **choices)
    return system, run(system, keep_states=True)[1]


def difference(output, case, path, value, **options):
    """d output(system, state) / d(value of the input), by two runs."""
    ends = [output(*solved(case, values={path: value * (1.0 + s * STEP)}, **options)) for s in (1.0, -1.0)]
    return (ends[0] - ends[1]) / (2.0 * STEP * value)


class ScheduledMaterial(unittest.TestCase):
    def sweeps_against_differences(self, case, parameters, dynamic, **choices):
        """Forward and reverse gradient of the largest free displacement for
        parameters {place in the row: (path in the input, value)}."""
        system, states = solved(case, dynamic, **choices)
        u = states[-1].u.numpy()
        k = np.unravel_index(np.argmax(abs(u) * system.fields.free), u.shape)
        seed = np.zeros_like(u)
        seed[k] = 1.0
        directions, _ = unit_directions(system, [MATERIAL])
        if dynamic:
            forward = run_sensitivity(system, states, directions)[-1]
            reverse = run_gradient(system, states, {-1: seed})[MATERIAL][0]
        else:
            forward = parameter_sensitivity(system, states[-1], directions)
            reverse = parameter_gradient(system, states[-1], seed)[0][MATERIAL][0]
        for place, (path, value) in parameters.items():
            with self.subTest(parameter=path[-1]):
                want = difference(
                    lambda _, states: states[-1].u.numpy()[k], case, path, value, dynamic=dynamic, **choices
                )
                self.assertGreater(abs(want), 1e-4)
                np.testing.assert_allclose(forward[place][k], want, rtol=RTOL, err_msg="forward")
                np.testing.assert_allclose(reverse[place], want, rtol=RTOL, err_msg="reverse")

    def test_modulus_in_a_dynamic_run(self):
        """E, on the curve, and v, which is not."""
        self.sweeps_against_differences(HEX8, {0: (("E",), 1.0), 1: (("v",), 0.3)}, dynamic=True)

    def test_modulus_through_warp_fem(self):
        self.sweeps_against_differences(HEX8, {0: (("E",), 1.0)}, dynamic=False, solids="warp.fem")

    def test_a_three_field_solid(self):
        """It has an update of its own."""
        self.sweeps_against_differences(THREE_FIELD, {0: (("c",), 0.00764)}, dynamic=False, curve="c")

    def test_prestrain_ramp_of_a_shell_in_a_dynamic_run(self):
        """`ramp`, on the curve, and E of the elastic child, which is not."""
        parameters = {0: (("prestrain", "ramp"), 1.0), 1: (("elastic", "E"), 1.0)}
        self.sweeps_against_differences(SHELL, parameters, dynamic=True)

    def test_strain_energy(self):
        """The energy reads the parameters itself, with no update before it:
        `output_jacobian` has its direct part."""

        def energy(system, state):
            return system.terms[0].strain_energy(state)[2].numpy()

        system, states = solved(HEX8)
        directions, _ = unit_directions(system, [MATERIAL])
        mine = output_jacobian(system, states, directions, lambda state: energy(system, state))[0]
        for j, (tag, value) in enumerate((("E", 1.0), ("v", 0.3))):
            with self.subTest(parameter=tag):
                want = difference(lambda s, states: energy(s, states[-1])[0], HEX8, (tag,), value)
                np.testing.assert_allclose(mine[j], want, rtol=RTOL)

    def test_a_value_set_on_the_part_is_a_value_of_the_input(self):
        """A run after `set_parameters` is that of an input with the value,
        and leaves it in the array."""
        system, _ = solved(HEX8)
        system.terms[0].set_parameters([2.0, 0.3])
        u = run(system, keep_states=True)[1][-1].u.numpy()
        want = solved(HEX8, values={("E",): 2.0})[1][-1].u.numpy()
        np.testing.assert_allclose(u, want, rtol=0.0, atol=1e-9 * abs(want).max())
        np.testing.assert_array_equal(system.parameters()[MATERIAL].numpy(), [[2.0, 0.3]])


if __name__ == "__main__":
    unittest.main()
