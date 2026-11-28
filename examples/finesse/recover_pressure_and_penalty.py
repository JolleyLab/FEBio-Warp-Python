# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Recover a pressure and an enforcement penalty from an observed shape.

A small inverse problem on the shape enforcement of FEBio FINESSE (Laurence et
al., "FEBio FINESSE: An Open-Source Finite Element Simulation Approach to
Estimate In Vivo Heart Valve Strains Using Shape Enforcement", Ann Biomed Eng
2025, doi 10.1007/s10439-024-03637-3). In FINESSE a leaflet is closed by a
pressure and then drawn onto an image-derived target by a contact penalty;
both numbers are chosen by the user, valve by valve, from repeated runs.

Here the two are unknowns of a fit. The model is
references/small_problems/inputs/se_patch_to_target.feb (a pinned Lee-Sacks
shell patch below a fixed rigid surface, joined to it by a "sliding-elastic"
interface with the tension flag), with a pressure added on the patch.

    1. An observed shape is made by running the model with a pressure and a
       penalty that the fit is not told.
    2. Starting from other values, the two are fitted so that the nodal
       positions match the observation. Each evaluation is one forward run
       and one adjoint solve, which gives the derivative with respect to
       both at once (sensitivity/adjoint.py).
    3. The recovered values are compared with those of step 1, and so is the
       first principal strain of the patch, which is what FINESSE reports.

The observation is the model's own result, so the fit can be exact. With an
image the misfit would be a distance to a surface and would not reach zero,
and whether two such numbers are identifiable from a real valve is not
examined here. What the example shows is the mechanism: a gradient through
the solve with contact against a rigid target, used by an optimizer.

    uv run examples/finesse/recover_pressure_and_penalty.py [device]
"""

import pathlib
import sys

import numpy as np
import warp as wp
from scipy.optimize import minimize

from warp_febio.analysis.steps import build_system, run
from warp_febio.io import read_feb
from warp_febio.model import Record
from warp_febio.sensitivity.adjoint import parameter_gradient

ROOT = pathlib.Path(__file__).resolve().parents[2]
INPUT = ROOT / "references" / "small_problems" / "inputs" / "se_patch_to_target.feb"
# What made the observation (pressure in kPa, penalty in the units of the
# input), and where the fit starts.
TRUE = np.array([-4.0, 40.0])
START = np.array([-1.0, 15.0])


def model_with_pressure(pressure: float):
    """The reference input with a pressure on the patch, ramped with the penalty."""
    model = read_feb(INPUT)
    model.loads.append(
        Record(
            "surface_load",
            {"name": "p", "surface": "leaflet", "type": "pressure"},
            None,
            [
                Record("pressure", {"lc": "1"}, float(pressure)),
                Record("symmetric_stiffness", {}, 0),
                Record("linear", {}, 0),
                Record("shell_bottom", {}, 0),
            ],
        )
    )
    return model


def recover(device=None, log=print):
    """Returns (true values, fitted values, true strain, fitted strain, evaluations)."""
    wp.config.quiet = True
    system = build_system(model_with_pressure(START[0]), device=device)
    params = system.parameters()
    pressure, penalty = params["p.pressure"], params["enforce.penalty"]
    leaflet = next(t for t in system.terms if t.name == "Leaflet")

    def solve(x):
        pressure.assign(np.full(pressure.shape, x[0]))
        penalty.assign([x[1]])
        _, states = run(system, keep_states=True)
        return states[-1]

    def strain(state):
        return float(leaflet.lagrange_strain(state)[1].numpy()[:, :, 0].mean())

    # 1. The observation, and what the fit should find.
    state = solve(TRUE)
    observed = state.u.numpy().copy()
    true_strain = strain(state)

    # 2. Fit, in units of the start values so that both unknowns are of order one.
    evaluations = [0]

    def misfit(x):
        state = solve(x)
        d = state.u.numpy() - observed
        gradients, _ = parameter_gradient(system, state, d)
        evaluations[0] += 1
        return 0.5 * float((d * d).sum()), np.array(
            [float(gradients["p.pressure"].sum()), float(gradients["enforce.penalty"][0])]
        )

    scale = misfit(START)[0]

    def scaled(z):
        value, gradient = misfit(z * START)
        return value / scale, gradient * START / scale

    result = minimize(
        scaled,
        np.ones(2),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.2, 8.0), (0.2, 8.0)],
        options=dict(ftol=1e-24, gtol=1e-12, maxiter=100),
    )
    fitted = result.x * START
    fitted_strain = strain(solve(fitted))

    log(f"misfit, relative to the start: {result.fun:.2e} after {evaluations[0]} evaluations")
    log("                         observation     start      fitted")
    log(f"  pressure               {TRUE[0]:10.6f}  {START[0]:8.3f}  {fitted[0]:12.8f}")
    log(f"  enforcement penalty    {TRUE[1]:10.6f}  {START[1]:8.3f}  {fitted[1]:12.8f}")
    log(f"  mean first principal strain: observation {true_strain:.8f}, fitted {fitted_strain:.8f}")
    return TRUE, fitted, true_strain, fitted_strain, evaluations[0]


if __name__ == "__main__":
    recover(sys.argv[1] if len(sys.argv) > 1 else None)
