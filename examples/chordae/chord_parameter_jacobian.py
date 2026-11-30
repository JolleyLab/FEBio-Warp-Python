# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Which chord parameters does a loaded shape determine? The Jacobian of the
nodal displacements with respect to the chord parameters, and its singular
values.

The model is references/small_meshes/shell_patch_truss_chords.feb, that of
recover_chord_lengths.py: nine quad4 shells clamped on one edge, the
opposite edge held by four truss chords. The parameters are the four rest
lengths, the four areas and the modulus of the chords: nine numbers. The
outputs are the displacements of every node at the end of the run.

The Jacobian comes from the forward sensitivities (sensitivity/forward.py):
one factorization of the tangent at the converged state and one substitution
per parameter, done together. Each column is scaled by the value of its
parameter, so it is the change of the shape per relative change of the
parameter and the columns can be compared.

It is the Jacobian of a Gauss-Newton or Levenberg-Marquardt fit of the shape
(FEBio's optimization module is Levenberg-Marquardt with a Jacobian from
finite differences of runs, by our reading of FEBioOpt). Its singular values
say what such a fit can find. Here four of the nine are above zero. At one
static state a chord acts on the shape through its axial force alone, and a
change of its area, of its rest length or of the modulus each changes that
one number: du = K^-1 dR/dp dp, and dR/dp dp is a change of the four chord
forces. So one loaded shape determines one combination of the parameters
per chord, four in all, and the other five combinations (for one, the
modulus up and every area down by the same factor) leave it as it is. The
chord tensions at that state do not tell them apart either: a tension
changes with the shape and with the same four force changes, so with the
four tensions added to the outputs (`output_jacobian`, which has the direct
dependence of a tension on its chord's parameters in it) the rank is still
four. Other load states would be needed. That is not examined here.

    uv run examples/chordae/chord_parameter_jacobian.py [device]
"""

import pathlib
import sys

import numpy as np
import warp as wp

from warp_febio.analysis.steps import build_system, run
from warp_febio.io import read_feb
from warp_febio.sensitivity.forward import displacement_jacobian, output_jacobian, unit_directions

ROOT = pathlib.Path(__file__).resolve().parents[2]
INPUT = ROOT / "references" / "small_meshes" / "shell_patch_truss_chords.feb"


def jacobian(device=None, with_tensions=False):
    """Returns (J, labels, singular values, right singular vectors): J has a
    row per displacement component and a column per parameter, scaled to a
    relative change of the parameter. With `with_tensions`, four more rows:
    the chord tensions, each relative to the largest of them."""
    wp.config.quiet = True
    system = build_system(read_feb(INPUT), device=device)
    chords = next(t for t in system.terms if getattr(t, "element_type", "") == "line2")
    _, states = run(system, keep_states=True)
    keys = [f"{chords.name}.rest_length", f"{chords.name}.area", f"{chords.name}.material"]
    directions, labels = unit_directions(system, keys)
    # The first material parameter is the modulus; the law's other numbers
    # do not act on a truss in tension.
    keep = [j for j, (key, index) in enumerate(labels) if not key.endswith(".material") or index[-1] == 0]
    directions, labels = [directions[j] for j in keep], [labels[j] for j in keep]
    values = system.parameters()
    for d, (key, index) in zip(directions, labels):
        d[key] *= values[key].numpy()[index]  # per relative change
    if with_tensions:
        largest = abs(chords.axial_force(states[-1]).numpy()).max()

        def shape_and_tensions(state):
            return np.concatenate([state.u.numpy().reshape(-1), chords.axial_force(state).numpy() / largest])

        J = output_jacobian(system, states, directions, shape_and_tensions)
    else:
        J = displacement_jacobian(system, states, directions)
    _, s, Vt = np.linalg.svd(J, full_matrices=False)
    return J, labels, s, Vt


def main(device=None, log=print):
    J, labels, s, Vt = jacobian(device)
    names = [f"{key.split('.')[-1]}{list(index)}" for key, index in labels]
    log(f"Jacobian: {J.shape[0]} displacement components by {J.shape[1]} chord parameters")
    log("singular values (displacement per relative change of a parameter combination):")
    for value in s:
        log(f"  {value:.4e}   {value / s[0]:.1e} of the largest")
    rank = int((s > 1e-8 * s[0]).sum())
    log(f"{rank} combinations of the {len(s)} parameters are determined by the shape; one that is not:")
    for name, weight in zip(names, Vt[-1]):
        log(f"  {name:16s} {weight: .3f}")
    with_tensions = jacobian(device, with_tensions=True)[2]
    log(f"with the four chord tensions as outputs too: {int((with_tensions > 1e-6 * with_tensions[0]).sum())}")
    return s, Vt


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
