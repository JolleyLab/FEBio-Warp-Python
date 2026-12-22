# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A settled state (analysis/settle.py; docs/design/stop_at_rest.md): the
check, the search, and the two inputs it writes, run here and by FEBio.

Inputs and FEBio's results: references/settled_state (made by its make.py).
FEBio develop ran them. The block and the fold, which has contact, both end
while the model still moves.
"""

import pathlib
import unittest
from unittest import mock

import numpy as np
import warp as wp
from support import DEVICE, all_tier, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device)

from febio_warp.analysis import settle
from febio_warp.analysis.steps import build_system, run
from febio_warp.assembly.system import SolveError
from febio_warp.io import read_feb

wp.config.quiet = True

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "settled_state"


def final(path, **choices):
    """The system of an input, and the States and Results of its run."""
    system = build_system(read_feb(path), device=DEVICE, **choices)
    results, states = run(system, keep_states=True)
    return system, states, results


def far(system, a, b):
    """The largest distance of a node between two States."""
    rows = system.fields.entries_of("displacement", np.arange(len(system.model.mesh.nodes)))
    return float(np.linalg.norm((a.u.numpy() - b.u.numpy())[rows[rows >= 0]], axis=1).max())


def equilibrium_of_the_block():
    """The displacement of the corner node (1, 1, 1) at rest: a neo-Hookean
    cube (E 1, v 0.3) with a Cauchy stress of 0.05 along z and none across,
    sigma_i = (mu (l_i^2 - 1) + lam ln J) / J, by bisection on J."""
    mu, lam, pull = 0.5 / 1.3, 0.3 / (1.3 * 0.4), 0.05
    across = lambda J: 1.0 - lam * np.log(J) / mu  # the square of the stretch
    along = lambda J: 1.0 + (pull * J - lam * np.log(J)) / mu
    low, high = 1.0, 1.1
    for _ in range(80):
        J = 0.5 * (low + high)
        low, high = (J, high) if across(J) * np.sqrt(along(J)) > J else (low, J)
    return np.array([np.sqrt(across(J)), np.sqrt(across(J)), np.sqrt(along(J))]) - 1.0


class Check(unittest.TestCase):
    def test_the_distance_against_the_closed_form(self):
        system, states, results = final(CASES / "block.feb")
        root = equilibrium_of_the_block()
        corner = lambda state: state.u.numpy()[system.fields.entries_of("displacement", [7])[0]]
        # Measured: 2e-4 off at the end of the run, 3 % at the first time step.
        for k, tolerance in ((1, 0.05), (20, 1e-3), (-1, 1e-3)):
            true = np.linalg.norm(corner(states[k]) - root)
            found = settle.settled(system, states[k])
            self.assertLess(abs(found.distance - true), tolerance * true, msg=str(found))
            self.assertEqual(found.node, 8)
            self.assertIsNone(found.movement)
        self.assertIn("not looked at", str(found))
        # The system is left as it was: the same run again.
        again = run(system)
        np.testing.assert_allclose(again.states[-1].displacement, results.states[-1].displacement, atol=1e-12)

    def test_a_static_stiffness_that_cannot_be_solved_with(self):
        system, states, _ = final(CASES / "block.feb")
        integration = system.time_integration
        with mock.patch.object(settle, "solve", side_effect=SolveError("singular")):
            found = settle.settled(system, states[-1])
        self.assertTrue(found.singular)
        self.assertFalse(found.within(1e9))
        self.assertIn("singular", str(found))
        self.assertIs(system.time_integration, integration)


if __name__ == "__main__":
    unittest.main()
