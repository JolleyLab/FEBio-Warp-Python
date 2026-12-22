# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A settled state (analysis/settle.py; docs/design/stop_at_rest.md): the
check, the search, and the two inputs it writes, run here and by FEBio.

Inputs and FEBio's results: references/settled_state (made by its make.py).
FEBio develop ran them. The block and the fold, which has contact, both end
while the model still moves.
"""

import pathlib
import re
import tempfile
import unittest
from unittest import mock

import numpy as np
import warp as wp
from support import DEVICE, all_tier, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device)

from febio_warp.analysis import settle
from febio_warp.analysis.steps import build_system, run
from febio_warp.assembly.system import SolveError
from febio_warp.io import read_feb
from febio_warp.io.feb import read_feb_string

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


class Search(unittest.TestCase):
    def write(self, text, **options):
        with tempfile.TemporaryDirectory() as folder:
            source = pathlib.Path(folder) / "in.feb"
            source.write_text(text)
            return settle.write(source, pathlib.Path(folder) / "out.feb", device=DEVICE, **options)

    def test_a_swing_through_the_equilibrium_is_not_settled(self):
        # At time 7.4 the block passes its equilibrium at 1.4e-4 of its
        # displacement, moving; a while later it is farther away again.
        tol = 2e-4
        written = self.write((CASES / "block.feb").read_text(), settle_tol=tol)
        near = [c for c in written.checks if c.relative <= tol]
        self.assertAlmostEqual(near[0].time, 7.4, places=9)
        self.assertGreater(near[0].movement, 1.5 * tol * near[0].displacement)
        self.assertFalse(near[0].within(tol))
        self.assertGreater(max(c.relative for c in written.checks if c.time > near[0].time), tol)
        self.assertAlmostEqual(written.time, 8.9, places=9)
        self.assertTrue(written.checks[-1].within(tol))
        self.assertAlmostEqual(written.checks[-1].time, written.time, places=9)

    def test_an_undamped_model_never_settles(self):
        text = re.sub(r'<body_load elem_set="Part1".*?</body_load>', "", (CASES / "block.feb").read_text(), flags=re.S)
        with self.assertRaises(settle.NotSettled) as caught:
            self.write(text, max_factor=2.0)
        self.assertAlmostEqual(caught.exception.state.time, 9.8, places=6)  # 98 of 100 steps
        self.assertGreater(len(caught.exception.checks), 10)


class Refused(unittest.TestCase):
    """Before any run, with the reason."""

    def refused(self, text, error, reason, kind="static"):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(settle, "run") as never:
            source = pathlib.Path(folder) / "in.feb"
            source.write_text(text)
            with self.assertRaisesRegex(error, reason):
                settle.write(source, pathlib.Path(folder) / "out.feb", settle=kind, device=DEVICE)
            never.assert_not_called()
            self.assertFalse((pathlib.Path(folder) / "out.feb").exists())

    def test_which_controllers_change(self):
        text = (CASES / "block.feb").read_text()

        def changes(points, extend="CONSTANT", interpolate="LINEAR"):
            new = text.replace("<extend>CONSTANT", f"<extend>{extend}").replace("LINEAR", interpolate)
            new = re.sub(r"<points>.*?</points>", f"<points>{points}</points>", new, flags=re.S)
            (controller,) = read_feb_string(new).load_controllers
            return settle._changes_after(controller, 5.0, 25.0)

        ramp = "<pt>0,0</pt><pt>5,1</pt>"
        self.assertFalse(changes(ramp))
        self.assertFalse(changes(ramp, interpolate="SMOOTH"))
        self.assertFalse(changes(ramp + "<pt>9,1</pt>", "EXTRAPOLATE"))
        self.assertTrue(changes(ramp, "EXTRAPOLATE"))
        self.assertTrue(changes(ramp, "REPEAT"))
        self.assertTrue(changes("<pt>0,0</pt><pt>5.1,1</pt>"))
        self.assertTrue(changes(ramp + "<pt>100,1</pt><pt>101,0</pt>"))
        self.assertFalse(changes("<pt>0,1</pt><pt>1,1</pt>", "REPEAT"))

    def test_a_static_last_step(self):
        self.refused((CASES / "block_static.feb").read_text(), ValueError, "is static", "dynamic")


if __name__ == "__main__":
    unittest.main()
