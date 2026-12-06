# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Mass damping on trusses at alpha_f < 1: FEBio's stiffness for Newton, the
derivative for the adjoint.

FEBio's mass damping stiffness since its commit 95263fa is C gamma / (beta
dt) per unit mass, which its solid and shell domains scale with alpha_f and
its truss domain does not (FELinearTrussDomain::BodyForceStiffness). So with
alpha_f < 1 the stiffness of a damped truss is not the derivative of its
damping force. `damping_tangent="febio"`, the default, follows FEBio;
"exact", the preset of this code, is the derivative; the adjoint always
uses the derivative (System.tangent with exact=True). Both reach the same
state (docs/design/deviations.md, row 1; dynamics.md, decision D4).

ch_truss_chords_damped_rhoi05 is the damped block on four chords of
ch_truss_chords_rhoi05 (alpha_f 2/3) with C = 100 on the chords, so that the
truss damping decides the iterations. Against FEBio develop at a2a2bdac
(`febio_dev/`).
"""

import json
import pathlib
import unittest

import numpy as np
from support import (  # noqa: F401  (device for the module)
    DEVICE,
    comprehensive_tier,
    setUpModule,
    tearDownModule,
)

from febio_warp.analysis.choices import FEBIO, FEBIO_WARP
from febio_warp.analysis.steps import build_system, run
from febio_warp.io import read_feb
from febio_warp.output.logdata import log_records, record_values
from febio_warp.sensitivity.over_steps import run_gradient

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
CASE = "ch_truss_chords_damped_rhoi05"
# FEBio develop at a2a2bdac, per time step, from its log (406 in all). The
# derivative ("exact") takes 65 on the same run.
FEBIO_ITERATIONS = [11, 12, 12, 13, 13, 13, 13, 13, 13, 13] + [14] * 20
# Log records against FEBio's, of the largest logged value.
AGAINST_FEBIO = 1e-9
# The two tangents reach states within the convergence tolerance.
OTHER_PATH = 1e-5


def model():
    return read_feb(CASES / "inputs" / f"{CASE}.feb")


class TrussDampingTangent(unittest.TestCase):
    def test_febio_iterations_and_log(self):
        ref = json.loads((CASES / "febio_dev" / f"{CASE}.json").read_text())
        m = model()
        system = build_system(m, device=DEVICE)
        self.assertEqual(system.choices["damping_tangent"], "febio")
        self.assertEqual(FEBIO["damping_tangent"], "febio")
        results = run(system)
        self.assertEqual([s.iterations for s in results.states[1:]], FEBIO_ITERATIONS)
        times = np.array([s.time for s in results.states])
        records = [r for r in log_records(m) if r.file is None and not r.problem]
        self.assertTrue(records)
        for r, theirs in zip(records, ref["records"], strict=True):
            at = [int(np.argmin(abs(times - t))) for t in theirs["times"]]
            np.testing.assert_allclose(times[at], theirs["times"], rtol=0, atol=1e-9)
            mine = np.array([record_values(m, r, results.states[k]) for k in at])
            logged = np.array(theirs["values"])
            with self.subTest(record=";".join(r.names)):
                self.assertLess(abs(mine - logged).max() / abs(logged).max(), AGAINST_FEBIO)

    def test_the_derivative_reaches_the_same_state_in_fewer_iterations(self):
        febio = run(build_system(model(), device=DEVICE))
        exact = run(build_system(model(), device=DEVICE, damping_tangent="exact"))
        self.assertEqual(FEBIO_WARP["damping_tangent"], "exact")
        self.assertLess(sum(s.iterations for s in exact.states[1:]), sum(FEBIO_ITERATIONS) // 3)
        u = febio.states[-1].displacement
        self.assertLess(abs(exact.states[-1].displacement - u).max() / abs(u).max(), OTHER_PATH)

    @comprehensive_tier("five runs of 30 time steps for central differences; about 15 s on CPU")
    def test_adjoint_with_febios_newton_tangent(self):
        """The Newton tangent is FEBio's; the reverse sweep uses the
        derivative, so the gradient of the final displacement agrees with
        central differences, through the chord area and the chords' C."""
        system = build_system(model(), device=DEVICE)
        self.assertEqual(system.damping_tangent, "febio")
        node = int(np.argmax(np.abs(run(system).states[-1].displacement).sum(axis=1)))

        def value():
            return run(system, keep_states=True)[1]

        kept = value()
        dJ = np.zeros((system.n, 3))
        dJ[node, 2] = 1.0
        adjoint = run_gradient(system, kept, {-1: dJ})
        for key, index in (("Chords.area", (0,)), ("damp_chords.C", (0,))):
            array = system.parameters()[key]
            base = array.numpy().copy()
            h = 1e-4 * abs(base[index])
            pair = []
            for sign in (1.0, -1.0):
                trial = base.copy()
                trial[index] += sign * h
                array.assign(trial)
                pair.append(value()[-1].u.numpy()[node, 2])
            array.assign(base)
            fd = (pair[0] - pair[1]) / (2 * h)
            with self.subTest(parameter=key):
                self.assertNotEqual(adjoint[key][index], 0.0)
                self.assertLess(abs(adjoint[key][index] - fd), 1e-6 * max(abs(fd), np.abs(adjoint[key]).max()))


if __name__ == "__main__":
    unittest.main()
