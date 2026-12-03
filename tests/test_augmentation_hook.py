# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The augmentation hook of a term, `Term.augment`, in the Newton loop.

DRAFT (Handoff K, December 2026; decision R4 of the rigid bodies note).

FEBio counterpart: FENewtonSolver::DoAugmentations, which FESolidSolver2::Quasin
calls when the iteration of a time step has converged, and FESolver::Augment,
which asks every active contact interface, nonlinear constraint and domain.

The loop itself came with the prestrain constraints (System.augmentations,
tests/test_prestrain.py). What is tested here is that a term takes part by
defining `augment` and nothing else: when it is called and with what, that
the iteration goes on after a refusal, FEBio's rule for a reformation, and
that a term which does not act in the step is not asked.

The term of the test is the smallest one with a multiplier: one component
of one node drawn to a value, with the force -(lambda + eps (u - c)) and the
stiffness eps, augmented by lambda += eps (u - c) until |u - c| is below a
tolerance. It is a fixture, not a FEBio feature. The terms that use the hook
against FEBio are the linear constraint set and the node distance
(tests/test_constraint_terms.py: suite mi01 and mi19).
"""

import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system
from febio_warp.assembly.system import BlockTangent, System, Term
from febio_warp.io import read_feb
from febio_warp.solvers.nonlinear import newton
from febio_warp.solvers.nonlinear.newton import BFGS, Broyden, FullNewton, NewtonSettings, solve_step

SMALL_MESHES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_meshes"

ENTRY, COMPONENT, VALUE, PENALTY, TOLERANCE = 13, 0, 0.02, 2.0, 1e-6


class DrawnComponent(Term):
    """One component of one entry drawn to a value, with a multiplier."""

    name = "drawn"
    block_count = 1

    def __init__(self, n, device):
        self.n, self.device = n, device
        self.multiplier = 0.0
        self.calls = []  # (naug, answer) of every call of `augment`
        self.gap = 0.0

    def update(self, state):
        self.gap = float(state.u.numpy()[ENTRY, COMPONENT]) - VALUE
        return 0

    def residual(self, state, history, out):
        force = np.zeros((self.n, 3))
        force[ENTRY, COMPONENT] = -(self.multiplier + PENALTY * self.gap)
        out.assign(out.numpy() + force)

    def linearize(self, state, history, exact=False):
        block = np.zeros((1, 3, 3))
        block[0, COMPONENT, COMPONENT] = PENALTY
        self.rows.assign(np.array([ENTRY], dtype=np.int32))
        self.cols.assign(np.array([ENTRY], dtype=np.int32))
        self.vals.assign(block)
        return BlockTangent(self.n, self.rows, self.cols, self.vals)

    def augment(self, state, naug):
        converged = abs(self.gap) < TOLERANCE
        if not converged:
            self.multiplier += PENALTY * self.gap
        self.calls.append((naug, converged))
        return converged


def block_with(*extra, steps=None):
    """The small block of references/small_meshes with more terms."""
    model = read_feb(SMALL_MESHES / "hex_block.feb")
    built = build_system(model, device=DEVICE)
    terms = [cls(built.n, built.device) for cls in extra]
    for term in terms:
        term.steps = steps
    system = System(model, built.fields, [*built.all_terms, *terms], built.device)
    system.set_step(0)
    return system, terms


def one_step(system, strategy=None, **changes):
    settings = NewtonSettings(dtol=1e-9, etol=1e-14, lstol=0.0, max_refs=50, **changes)
    newton.reset_stats()
    state, iterations = solve_step(system, system.state(), 1.0, settings, strategy=strategy or FullNewton("direct"))
    return state, iterations, dict(newton.STATS)


class Hook(unittest.TestCase):
    def test_a_term_is_asked_until_it_has_converged(self):
        """`naug` counts from 0, the iteration goes on after every refusal,
        and the step ends at the iterate the last call accepted."""
        system, (term,) = block_with(DrawnComponent)
        self.assertTrue(system.fields.free[ENTRY, COMPONENT])
        state, iterations, _ = one_step(system)
        self.assertEqual([n for n, _ in term.calls], list(range(len(term.calls))))
        self.assertGreater(len(term.calls), 2)
        self.assertEqual([ok for _, ok in term.calls], [False] * (len(term.calls) - 1) + [True])
        self.assertLess(abs(float(state.u.numpy()[ENTRY, COMPONENT]) - VALUE), TOLERANCE)
        self.assertNotEqual(term.multiplier, 0.0)
        # More iterations than the same step without the augmentations.
        plain, _ = block_with()
        _, without, _ = one_step(plain)
        self.assertGreaterEqual(iterations, without + len(term.calls) - 1)

    def test_a_term_without_the_method_is_not_asked(self):
        """Term.augment is the default that has nothing to augment: the loop
        collects only the terms that define their own."""
        system, _ = block_with()
        self.assertFalse(any(newton._augments(t) for t in system.terms))
        system, (term,) = block_with(DrawnComponent)
        self.assertEqual([t.name for t in system.terms if newton._augments(t)], ["drawn"])

    def test_a_term_that_does_not_act_in_the_step_is_not_asked(self):
        """FEBio asks IsActive() before Augment. A term of another analysis
        step is not among `system.terms`."""
        system, (term,) = block_with(DrawnComponent, steps=(3,))
        one_step(system)
        self.assertEqual(term.calls, [])

    def test_reformation_after_an_augmentation(self):
        """FENewtonSolver::DoAugmentations reforms the stiffness only with
        max_ups 0 or reform_augment; otherwise the iteration goes on with
        the factors and the updates at hand. The count of reformations of
        the time step restarts at every augmentation."""

        def run_with(**changes):
            system, (term,) = block_with(DrawnComponent)
            settings = NewtonSettings(dtol=1e-9, etol=1e-14, lstol=0.0, max_refs=50, max_ups=10, **changes)
            _, _, stats = one_step(system, strategy=BFGS(settings, "direct"), max_ups=10, **changes)
            return len(term.calls), stats["reformations"]

        calls, kept = run_with()
        calls_again, reformed = run_with(reform_augment=True)
        self.assertGreater(calls, 2)
        # With reform_augment: the reformation of the start of the time step
        # and one after every augmentation that did not converge, at least.
        self.assertGreaterEqual(reformed, calls_again)
        self.assertGreater(reformed, kept)
        self.assertLess(kept, calls)

    def test_broyden_is_told(self):
        """FEBroydenStrategy::PreSolveUpdate after an augmentation that has
        not converged: the next solve starts from its right-hand side."""
        strategy = Broyden(NewtonSettings(max_ups=10), "direct")
        strategy.new_step = False
        strategy.after_augmentation()
        self.assertTrue(strategy.new_step)
        FullNewton("direct").after_augmentation()  # nothing to do, and no error


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
