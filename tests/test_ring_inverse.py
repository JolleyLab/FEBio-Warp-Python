# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The inverse problem on the ring in a vessel: the vessel's modulus from
the deployed shape of the ring (docs/design/beams.md, section 13.5).

DRAFT (inverse problem on the ring, December 2026).

FEBio counterpart: none. The model is that of tests/test_ring_in_tube.py;
the fit is `levenberg_marquardt` (sensitivity/fit.py, the method of
tests/test_fit_with_jacobian.py). The target is the model's own deployed
shape, so this holds the fit and its Jacobian, not the mechanics:
unverified against FEBio.

What is tested
    elastic ring       the positions of the 48 nodes of the deployed ring
                       as the measurement, the Jacobian from the forward
                       columns at the last state (`displacement_jacobian`):
                       the vessel's modulus is recovered from a start five
                       times too large. The columns for the vessel's
                       modulus, its Poisson ratio, the contact penalty and
                       the wire's modulus are parallel: the shape of a ring
                       measures one number, its radius
    superelastic ring  (all tier) the mean radius of the deployed ring as
                       the measurement, the Jacobian from the reverse sweep
                       through the history (`run_gradient`; the forward
                       sweep refuses this run, section 13.5): the modulus
                       is recovered from a start half as large

Tolerances. Measured on a Quadro RTX 8000, December 3, 2026: the elastic
fit from 5 returns 1 to 1e-11 in 6 runs; the superelastic fit from 1.5
returns 3 to 1e-14 in 7 runs. Held at 1e-8 and at 10 and 12 runs, since a
count is a decision at a threshold. Cosines were 0.998 to 1.000 in size;
held at 0.99.
"""

import unittest

import numpy as np
from support import DEVICE, all_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)
from test_ring_in_tube import Deployment

from febio_warp.analysis.steps import run
from febio_warp.sensitivity.fit import levenberg_marquardt
from febio_warp.sensitivity.forward import displacement_jacobian
from febio_warp.sensitivity.over_steps import run_gradient

MODULUS = "Vessel.material"


class ModulusOfTheVessel:
    """Runs of one Deployment with the vessel's modulus set to exp(x[0])."""

    def __init__(self, deployment):
        self.d = deployment
        self.array = deployment.system.parameters()[MODULUS]
        self.base = self.array.numpy().copy()

    def run(self, x):
        moved = self.base.copy()
        moved[0, 0] = np.exp(x[0])
        self.array.assign(moved)
        return run(self.d.system, keep_states=True)[1]

    def direction(self):
        """d/d(log E) of the vessel's modulus as it is now."""
        dirn = np.zeros_like(self.base)
        dirn[0, 0] = self.array.numpy()[0, 0]
        return {MODULUS: dirn}

    def restore(self):
        self.array.assign(self.base)


class ElasticRing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.deployed = Deployment(crimp=1.5, tube_E=1.0, steps=30)

    def test_the_modulus_is_recovered_from_the_shape(self):
        d = self.deployed
        vessel = ModulusOfTheVessel(d)
        target = d.positions(d.states[-1]).copy()

        def evaluate(x):
            states = vessel.run(x)
            return (d.positions(states[-1]) - target).ravel(), states

        def jacobian(states):
            return displacement_jacobian(d.system, states, [vessel.direction()], entries=d.entries)

        try:
            result = levenberg_marquardt(evaluate, jacobian, [np.log(5.0)])
        finally:
            vessel.restore()
        np.testing.assert_allclose(np.exp(result.x[0]), 1.0, rtol=1e-8)
        self.assertLessEqual(result.evaluations, 10)

    def test_the_shape_measures_one_number(self):
        """The columns of the Jacobian (per log of each parameter) are
        parallel: every parameter moves the ring by a change of its radius.
        The wire's modulus opens it where the vessel's closes it."""
        d = self.deployed
        P = d.system.parameters()
        cases = ((MODULUS, (0, 0)), (MODULUS, (0, 1)), ("ring_on_vessel.penalty", (0,)), ("Ring.section", (1,)))
        directions = []
        for key, index in cases:
            dirn = np.zeros(P[key].numpy().shape)
            dirn[index] = P[key].numpy()[index]
            directions.append({key: dirn})
        J = displacement_jacobian(d.system, d.states, directions, entries=d.entries)
        J = J / np.linalg.norm(J, axis=0)
        cosines = J[:, 0] @ J
        self.assertTrue((np.abs(cosines) > 0.99).all(), cosines)
        self.assertLess(cosines[3], 0.0)


class SuperelasticRing(unittest.TestCase):
    @all_tier("seven runs of the superelastic deployment and their reverse sweeps; about 50 s on a Quadro RTX 8000")
    def test_the_modulus_is_recovered_from_the_radius(self):
        d = Deployment(crimp=0.8, tube_E=3.0, steps=60, superelastic=True)
        vessel = ModulusOfTheVessel(d)
        measured = d.radius(d.states[-1])

        def evaluate(x):
            states = vessel.run(x)
            return np.array([d.radius(states[-1]) - measured]), states

        def jacobian(states):
            # d(mean radius)/du at the last state of these runs.
            x_last = d.positions(states[-1])
            r = np.hypot(x_last[:, 0], x_last[:, 1])
            w = np.zeros((d.system.n, 3))
            w[d.entries, 0] = x_last[:, 0] / r / d.count
            w[d.entries, 1] = x_last[:, 1] / r / d.count
            g = run_gradient(d.system, states, {-1: w})
            return np.array([[np.asarray(g[MODULUS])[0, 0] * vessel.array.numpy()[0, 0]]])

        try:
            result = levenberg_marquardt(evaluate, jacobian, [np.log(1.5)], bounds=([np.log(0.5)], [np.log(100.0)]))
        finally:
            vessel.restore()
        np.testing.assert_allclose(np.exp(result.x[0]), 3.0, rtol=1e-8)
        self.assertLessEqual(result.evaluations, 12)


if __name__ == "__main__":
    unittest.main()
