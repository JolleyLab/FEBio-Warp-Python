# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Gradients through a tied or sticky interface, with its anchors held.

Design note: docs/design/sensitivity.md,
section 14.

The anchors of contact/anchored.py are history: which facet a point is held
to, and where on it. A kept State carries them in its restart record, and
the adjoint puts them back before it linearizes at that State
(sensitivity/adjoint.py, `hold_history`), so the reverse pass sees the
attachment as the forward run found it (decision S3).

FEBio has no adjoint. Two references, both this code:

    the equilibrium with the anchors held   the static equations solved
        again from the kept State with a parameter changed (`equilibrate`):
        what the adjoint computes, so the two agree to the accuracy of the
        differences
    the whole run with the parameter changed   which also moves where the
        anchors are placed. For a tied interface they are placed in the
        undeformed mesh and do not move, so the gradient is the derivative
        of the run. For a sticky one they are placed where a node meets
        the surface on the way, and the gradient is not: on the grasp below
        it is 2e-5 to 6e-5 relative away, which is asserted as a band so
        that a reader sees the size.

Cases of references/small_problems:

    ti_blocks        two hex8 blocks tied (tied-node-on-facet), static
    st_grasp_quad4   a quad4 shell leaflet grasped by a sticky interface in
                     20 static time steps: 16 nodes attach in time step 8
                     and 4 more in time step 17; the gradient is taken at
                     the end, three time steps after the last event
"""

import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.restart import equilibrate
from febio_warp.analysis.steps import build_system, run
from febio_warp.contact.anchored import AnchoredPoints
from febio_warp.io import read_feb
from febio_warp.sensitivity.adjoint import equilibrium_gradient, hold_history, parameter_gradient
from febio_warp.sensitivity.check import check_equilibrium_gradients, check_parameter_gradients

INPUTS = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems" / "inputs"


def solved(case, analysis="STATIC"):
    model = read_feb(INPUTS / f"{case}.feb")
    model.steps[0].control.set("analysis", analysis)
    model.steps[0].control.child("solver").set("dtol", 1e-11)
    system = build_system(model, device=DEVICE)
    _, states = run(system, keep_states=True)
    return system, states


def largest_displacement(system, u):
    k = np.unravel_index(np.argmax(abs(u) * system.fields.free), u.shape)

    def output(u, k=k):
        dJ = np.zeros_like(u)
        dJ[k] = 1.0
        return float(u[k]), dJ

    return output


def anchored(system):
    return next(t for t in system.all_terms if isinstance(t, AnchoredPoints))


class HeldAnchors(unittest.TestCase):
    def test_tied_blocks(self):
        """Anchors placed in the undeformed mesh: the gradient with them
        held is the derivative of the equilibrium and of the run."""
        system, states = solved("ti_blocks")
        output = largest_displacement(system, states[-1].u.numpy())
        held = check_equilibrium_gradients(system, states[-1], output, rel_step=1e-4)
        self.assertEqual({r.parameter for r in held}, {"Lower.material", "Upper.material", "tie.penalty"})
        self.assertGreater(
            min(max(abs(r.adjoint) for r in held if r.parameter == key) for key in {r.parameter for r in held}), 0.0
        )
        for r in held:
            self.assertLess(r.relative_error, 1e-6, msg=f"{r.parameter} {r.index}")
        for r in check_parameter_gradients(system, output, rel_step=1e-4):
            self.assertLess(r.relative_error, 1e-6, msg=f"run: {r.parameter} {r.index}")

    def test_sticky_grasp_away_from_an_event(self):
        """Central differences of the equilibrium with the 20 attachments
        of the end state held: 1e-6."""
        system, states = solved("st_grasp_quad4")
        term = anchored(system)
        self.assertEqual(term.attached, 20)
        output = largest_displacement(system, states[-1].u.numpy())
        rows = check_equilibrium_gradients(system, states[-1], output, rel_step=1e-4, entries=2)
        self.assertEqual({r.parameter for r in rows}, {"Leaflet.material", "grasp.penalty"})
        for r in rows:
            self.assertGreater(abs(r.adjoint), 0.0)
            self.assertLess(r.relative_error, 1e-6, msg=f"{r.parameter} {r.index}")
        # The anchors are as the run left them: the check did not move them.
        facet, where = term.attachments()
        record = states[-1].restart.terms[term.name]
        np.testing.assert_array_equal(facet, record["facet"])
        np.testing.assert_array_equal(where, record["where"])

    @comprehensive_tier("the sticky grasp against differences of the whole run: 8 runs of 20 time steps, about 30 s")
    def test_sticky_grasp_is_not_the_derivative_of_the_run(self):
        """Said with a number: the run places the anchors where the nodes
        meet the surface, which moves with the parameter, and the gradient
        with the anchors held does not have that part. Measured 2e-5 to
        6e-5 relative on this case; the band holds it away from zero and
        away from large."""
        system, states = solved("st_grasp_quad4")
        output = largest_displacement(system, states[-1].u.numpy())
        rows = check_parameter_gradients(system, output, rel_step=1e-4, entries=2)
        worst = max(r.relative_error for r in rows)
        self.assertGreater(worst, 5e-6)
        self.assertLess(worst, 1e-3)

    def test_a_state_before_the_last_event(self):
        """The adjoint at an earlier State uses that State's anchors, and
        leaves the term there; the last State's are put back by the next
        call. 16 nodes are attached from time step 8, 20 from 17."""
        system, states = solved("st_grasp_quad4")
        term = anchored(system)
        seed = np.zeros((system.n, 3))
        seed[np.unravel_index(np.argmax(abs(states[10].u.numpy()) * system.fields.free), seed.shape)] = 1.0
        gradients, _ = parameter_gradient(system, states[10], seed)
        self.assertEqual(term.attached, 16)
        self.assertGreater(abs(gradients["grasp.penalty"]).max(), 0.0)
        hold_history(system, states[-1])
        self.assertEqual(term.attached, 20)

    def test_at_rest_after_a_dynamic_step(self):
        """`equilibrium_gradient` at a State of a dynamic step brought to
        rest, on ties and on attachments, against differences of the
        equilibrium with the same anchors."""
        for case, parameters in (
            ("ti_blocks", {"Lower.material", "Upper.material", "tie.penalty"}),
            ("st_grasp_quad4", {"Leaflet.material", "grasp.penalty"}),
        ):
            with self.subTest(case):
                system, states = solved(case, "DYNAMIC")
                self.assertIsNotNone(states[-1].v)
                rest, _ = equilibrate(system, states[-1], method="static")
                output = largest_displacement(system, rest.u.numpy())
                rows = check_equilibrium_gradients(system, rest, output, rel_step=1e-4, entries=2)
                self.assertEqual({r.parameter for r in rows}, parameters)
                for r in rows:
                    self.assertGreater(abs(r.adjoint), 0.0)
                    self.assertLess(r.relative_error, 1e-6, msg=f"{r.parameter} {r.index}")
                # The anchors are read from the State, not found in the system.
                seed = output(rest.u.numpy())[1]
                hold_history(system, states[0])
                self.assertEqual(anchored(system).attached, 16 if case == "ti_blocks" else 0)
                again, _ = equilibrium_gradient(system, rest, seed)
                for r in rows:
                    self.assertLess(abs(again[r.parameter][r.index] - r.adjoint), 1e-9 * abs(r.adjoint))
                bare = type(rest)(rest.time, rest.u, step=rest.step)
                with self.assertRaisesRegex(NotImplementedError, "restart record"):
                    equilibrium_gradient(system, bare, seed)

    def test_what_is_refused(self):
        """A State without its record: the anchors cannot be read."""
        system, states = solved("ti_blocks")
        bare = type(states[-1])(states[-1].time, states[-1].u, dt=states[-1].dt, step=states[-1].step)
        with self.assertRaisesRegex(NotImplementedError, "restart record"):
            parameter_gradient(system, bare, np.zeros((system.n, 3)))

    def test_a_shell_offset_is_refused(self):
        """A tied interface with `offset_shells` holds its points half a
        thickness from the facet along the facet's current normal, and its
        stiffness, FEBio's, leaves out the turning of that normal: not the
        derivative, so no gradient."""
        system, states = solved("ti_shell_on_block")
        self.assertGreater(abs(anchored(system).shell_offset.numpy()).max(), 0.0)
        with self.assertRaisesRegex(NotImplementedError, "offset_shells"):
            parameter_gradient(system, states[-1], np.zeros((system.n, 3)))


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
