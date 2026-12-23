# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The node distance and the linear constraint set, and the augmentation loop.

Design note: docs/design/constraints.md, section 8.

Two nonlinear constraints of FEBio's Constraints section as terms
(constraints/node_distance.py, constraints/linear_constraint_set.py), with
FEBio's augmentation of a converged time step, in which each takes part by
its `augment` (Term.augment; solvers/nonlinear/newton.py;
FENewtonSolver::DoAugmentations).

References, all from FEBio 4.13.0 at e4df3f8:

    suite nl01          four node distance constraints, penalty, absolute
                        target zero, penalty on a load curve, on quad4 shells
    suite mi01, mi19    a linear constraint set with augmented Lagrangian:
                        3 equations on one hex8, and 807 equations of six
                        degrees of freedom on two hex8 parts
    references/small_problems, written by generate_constraints.py:
        bk_node_distance          relative and absolute targets, augmented
                                  Lagrangian and penalty
        bk_linear_constraint_set  augmented Lagrangian and penalty with a
                                  nonzero rhs
        bk_constraints_in_step    both declared in the second of three steps

The comparisons are on FEBio's path: its quasi-Newton strategy and the value
of FEBio 4.13.0 in every area (`**FEBIO_4_13`), since the suite inputs ask
for BFGS and the references are of that version.
"""

import ast
import hashlib
import json
import os
import pathlib
import re
import unittest

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import FEBIO_4_13
from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.assembly.coloring import check_tangent
from febio_warp.constraints.linear_constraint_set import LinearConstraintSet
from febio_warp.constraints.node_distance import NodeDistance
from febio_warp.discretization.fields import FREE
from febio_warp.io import read_feb
from febio_warp.model.model import Record
from febio_warp.sensitivity.adjoint import parameter_gradient
from febio_warp.sensitivity.check import check_parameter_gradients
from febio_warp.solvers.nonlinear.newton import Fault, NewtonSettings

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
# A checkout of https://github.com/febiosoftware/TestSuite; see test_febio_suite.py.
SUITE = os.environ.get("FEBIO_TEST_SUITE")

#: FEBio's equilibrium iterations in each time step of the small inputs (its
#: log, 4.13.0 at e4df3f8). The iterations of a time step include those made
#: after each augmentation that did not converge.
SMALL = {
    "bk_node_distance": [18, 9, 9, 7, 4],
    "bk_linear_constraint_set": [5, 5, 3, 5, 3],
    "bk_constraints_in_step": [3, 3, 3, 3, 6, 1, 1, 1, 3, 1, 1, 1],
}


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def term_of(system, name):
    return next(t for t in system.all_terms if t.name == name)


class FebioAgreement(unittest.TestCase):
    def compare(self, case):
        ref, model = load(case)
        self.assertTrue(inspect_model(model).runnable)
        system = build_system(model, device=DEVICE, **FEBIO_4_13)
        results = run(system)
        self.assertEqual([s.iterations for s in results.states[1:]], SMALL[case])
        for rec in ref["records"]:
            names, logged = rec["data"], np.array(rec["values"])
            self.assertEqual(len(results.states), len(logged))
            if "sx" in names:
                mine = np.stack([s.stress["Part1"] for s in results.states])
            else:
                nodes = model.mesh.node_index(rec["items"])
                self.assertEqual(names, ["ux", "uy", "uz"])
                mine = np.stack([s.displacement[nodes] for s in results.states])
            self.assertEqual(mine.shape, logged.shape)
            # Round-off: FEBio's log has 12 digits; 4e-12 was the largest
            # difference seen, on CPU and on a GPU.
            self.assertLess(abs(mine - logged).max() / abs(logged).max(), 1e-9, msg=str(names))
        return system, results

    def test_node_distance(self):
        """A target relative to the distance at activation with augmented
        Lagrangian, and an absolute target in penalty form."""
        system, _ = self.compare("bk_node_distance")
        drawn, held = term_of(system, "drawn").results(), term_of(system, "held").results()
        # "drawn": the two nodes started 2 apart and are held 0.2 closer, to
        # the tolerance of its augmentation (augtol 0.01 on the multiplier).
        self.assertAlmostEqual(drawn["target"], 1.8, delta=1e-14)
        self.assertLess(abs(drawn["distance"] - 1.8), 2e-3)
        self.assertNotEqual(drawn["multiplier"], 0.0)
        # "held" is a penalty: no multiplier, and a distance short of its target.
        self.assertEqual(held["multiplier"], 0.0)
        self.assertEqual(held["target"], 1.9)

    def test_linear_constraint_set(self):
        """With augmented Lagrangian the set converges to rhs; in penalty
        form FEBio's residual does not read rhs, and neither does this."""
        system, _ = self.compare("bk_linear_constraint_set")
        tied, penalized = term_of(system, "tied"), term_of(system, "penalized")
        # At the end the two equations of "tied" are at 0.0090 and 0.0101,
        # near rhs 0.01 as far as tol 0.05 on the multipliers asks; the
        # equation of "penalized" is at 0.0011, drawn to zero and not to
        # its rhs of 0.02.
        self.assertLess(abs(tied.results()["constraint"] - 0.01).max(), 2e-3)
        self.assertEqual(penalized.rhs, 0.02)
        self.assertLess(abs(penalized.results()["constraint"]).max(), 2e-3)

    def test_constraints_declared_in_a_step(self):
        """Activated at the state the step starts from, and gone after it."""
        system, results = self.compare("bk_constraints_in_step")
        drawn = term_of(system, "drawn")
        self.assertEqual(drawn.steps, (1,))
        self.assertEqual(term_of(system, "level").steps, (1,))
        # The distance at activation is that of the end of step 1, not of the mesh.
        activation = float(drawn.activation_length.numpy()[0])
        self.assertGreater(abs(activation - 2.0), 1e-3)
        # Step 3 ends where step 1 ended: the load alone.
        np.testing.assert_allclose(results.states[12].displacement, results.states[4].displacement, atol=1e-9)


def stored_values():
    """{problem: (steps, iterations, norm)} from the suite's own file."""
    text = (pathlib.Path(SUITE) / "code" / "linuxGoldStandards.py").read_text()
    out = {}
    for match in re.finditer(r"'(\w+)':\s*(\[[^\]]*\])", text):
        row = ast.literal_eval(match.group(2))
        try:
            out[match.group(1)] = (int(row[1]), int(row[2]), float(row[6]))
        except (ValueError, IndexError):
            continue
    return out


@unittest.skipUnless(SUITE, "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite")
class SuiteProblems(unittest.TestCase):
    """nl01: 10 steps and 40 iterations. mi01: 10 and 52. mi19: 4 and 11.
    FEBio's steps and iterations, observed equal on CPU and on a GPU, and
    its solution norm to 1e-12."""

    def check(self, name):
        steps, iterations, febio_norm = stored_values()[name]
        model = read_feb(pathlib.Path(SUITE) / "Verify" / f"{name}.feb")
        self.assertTrue(inspect_model(model).runnable)
        system = build_system(model, device=DEVICE, **FEBIO_4_13)
        results, states = run(system, keep_states=True)
        norm = float(np.linalg.norm(states[-1].u.numpy()[system.fields.bc == FREE]))
        self.assertEqual(len(results.states) - 1, steps)
        # A quasi-Newton path: two iterations of slack, as for the suite
        # problems of test_febio_suite.py that take updates.
        self.assertLessEqual(abs(sum(s.iterations for s in results.states[1:]) - iterations), 2)
        self.assertLess(abs(norm - febio_norm) / febio_norm, 1e-6)

    def test_node_distance_and_a_small_linear_constraint_set(self):
        for name in ("nl01", "mi01"):
            with self.subTest(problem=name):
                self.check(name)

    @comprehensive_tier("mi19: 807 equations between two hex8 parts; about 30 s")
    def test_a_large_linear_constraint_set(self):
        self.check("mi19")


class Terms(unittest.TestCase):
    def system(self, case, steps=2, **chosen):
        _, model = load(case)
        model.steps[0].control.set("time_steps", steps)
        return build_system(model, device=DEVICE, **chosen)

    def test_tangent_of_the_penalty_forms_is_the_derivative(self):
        """Both terms, with no multiplier yet: FEBio's stiffness is the derivative."""
        for case in ("bk_node_distance", "bk_linear_constraint_set"):
            with self.subTest(case=case):
                _, model = load(case)
                for section in model.other_sections:
                    for record in section.children if section.tag == "Constraints" else ():
                        record.set("laugon", 0)
                model.steps[0].control.set("time_steps", 2)
                system = build_system(model, device=DEVICE)
                _, states = run(system, keep_states=True)
                for exact in (True, False):
                    self.assertLess(check_tangent(system, states[-1], exact=exact).relative, 1e-6)

    def test_node_distance_tangent_with_a_multiplier(self):
        """After an augmentation FEBio's stiffness leaves the multiplier out
        of its first part: Newton gets FEBio's, exact=True the derivative."""
        system = self.system("bk_node_distance")
        _, states = run(system, keep_states=True)
        drawn = term_of(system, "drawn")
        self.assertNotEqual(drawn.results()["multiplier"], 0.0)
        self.assertLess(check_tangent(system, states[-1], exact=True).relative, 1e-6)
        self.assertGreater(check_tangent(system, states[-1], exact=False).relative, 1e-4)

    def test_augmentation_rules(self):
        """FEDistanceConstraint::Augment: no convergence before minaug,
        always at maxaug, and the multiplier is replaced only when the
        augmentation has not converged."""
        system = self.system("bk_node_distance")
        _, states = run(system, keep_states=True)
        drawn = term_of(system, "drawn")
        system.update(states[-1])
        before = drawn.results()["multiplier"]
        self.assertTrue(drawn.augment(states[-1], 0))  # converged at this state
        self.assertEqual(drawn.results()["multiplier"], before)
        drawn.minaug = 3
        self.assertFalse(drawn.augment(states[-1], 0))
        self.assertTrue(drawn.augment(states[-1], drawn.maxaug))
        drawn.rollback()
        self.assertEqual(float(drawn.multiplier.numpy()[0]), before)

    def test_reform_augment_is_read(self):
        solver = load("bk_node_distance")[1].steps[0].control.child("solver")
        self.assertFalse(NewtonSettings.from_record(solver).reform_augment)
        solver.set("reform_augment", 1)
        self.assertTrue(NewtonSettings.from_record(solver).reform_augment)

    def test_a_run_continues_with_its_multipliers(self):
        """The multipliers and the distance at activation are in the restart
        record of a State: a run continued from the second time step ends
        where the whole run ends."""
        for case in ("bk_node_distance", "bk_linear_constraint_set"):
            with self.subTest(case=case):
                system = self.system(case, steps=5, **FEBIO_4_13)
                results, states = run(system, keep_states=True)
                self.assertTrue(states[2].restart.terms)
                continued = run(system, start=states[2])
                end = results.states[-1].displacement
                np.testing.assert_allclose(continued.states[-1].displacement, end, rtol=0, atol=1e-9 * abs(end).max())

    def test_rhs_follows_its_load_curve(self):
        """c = rhs times the curve at the time of every converged step: in a
        whole run, in one continued from its second time step, and in one
        whose third attempt fails and is made again with a smaller step."""
        _, model = load("bk_linear_constraint_set")
        records = next(s for s in model.other_sections if s.tag == "Constraints").children
        records[0].child("rhs").attrs["lc"] = "1"  # from 0 to 1 over the run
        records[0].set("tol", 1e-7)
        stepper = Record("time_stepper", {"type": "default"})
        for tag, value in (("max_retries", 5), ("opt_iter", 50), ("dtmin", 0.01), ("dtmax", 0.2)):
            stepper.set(tag, value)
        model.steps[0].control.children.append(stepper)
        system = build_system(model, device=DEVICE)
        tied = term_of(system, "tied")
        _, states = run(system, keep_states=True)
        _, continued = run(system, start=states[2], keep_states=True)
        system.fault = Fault(attempt=3, iteration=1)
        _, retried = run(system, keep_states=True)
        self.assertTrue(system.fault.fired)
        self.assertGreater(len(retried), len(states))
        for state in (*states[1:], *continued[1:], *retried[1:]):
            system.update(state)
            np.testing.assert_allclose(tied.results()["constraint"], 0.01 * state.time, rtol=0, atol=1e-7)

    def test_a_run_can_be_repeated(self):
        """The multipliers return to zero when a system is run again."""
        system = self.system("bk_linear_constraint_set", steps=3, **FEBIO_4_13)
        first = run(system).states[-1].displacement
        np.testing.assert_allclose(run(system).states[-1].displacement, first, rtol=0, atol=1e-13)


class Coverage(unittest.TestCase):
    def rows(self, model):
        return [e for e in inspect_model(model).entries if e.category == "Constraints"]

    def test_reported_by_name(self):
        _, model = load("bk_constraints_in_step")
        rows = self.rows(model)
        self.assertEqual(
            [(e.febio_name, e.status) for e in rows],
            [("node distance", "implemented")] * 1 + [("linear constraint", "implemented")],
        )
        self.assertTrue(all(e.where.startswith("step 2") for e in rows))

    def test_what_is_refused(self):
        _, model = load("bk_linear_constraint_set")
        records = next(s for s in model.other_sections if s.tag == "Constraints").children
        records[0].set("laugon", 2)
        row = self.rows(model)[0]
        self.assertEqual(row.status, "not yet supported")
        self.assertIn("LAGMULT", row.note)
        records[0].set("laugon", 1)
        records[1].child("linear_constraint").children[0].attrs["bc"] = "u"
        self.assertIn("degree(s) of freedom u", self.rows(model)[1].note)
        # A load curve is followed on `rhs` only.
        _, model = load("bk_linear_constraint_set")
        records = next(s for s in model.other_sections if s.tag == "Constraints").children
        records[0].child("rhs").attrs["lc"] = "1"
        self.assertEqual(self.rows(model)[0].status, "implemented")
        records[0].child("penalty").attrs["lc"] = "1"
        records[1].child("linear_constraint").children[0].attrs["lc"] = "1"
        for row, name in zip(self.rows(model), ("penalty", "node")):
            self.assertEqual(row.status, "not yet supported")
            self.assertIn(f"a load curve on {name} is not followed", row.note)
        _, model = load("bk_node_distance")
        records = next(s for s in model.other_sections if s.tag == "Constraints").children
        records[0].set("some_setting", 1)
        self.assertEqual(self.rows(model)[0].note, "setting(s) not read: some_setting")


class Gradients(unittest.TestCase):
    def penalty_model(self, case):
        _, model = load(case)
        for section in model.other_sections:
            for record in section.children if section.tag == "Constraints" else ():
                record.set("laugon", 0)
        control = model.steps[0].control
        control.set("time_steps", 2)
        control.child("solver").set("dtol", 1e-11)
        return model

    def largest_displacement(self, system, u):
        k = np.unravel_index(np.argmax(abs(u) * system.fields.free), u.shape)

        def output(u, k=k):
            dJ = np.zeros_like(u)
            dJ[k] = 1.0
            return float(u[k]), dJ

        return output

    def test_penalty_forms_against_central_differences(self):
        """Material, load, penalty and target: every parameter of the system."""
        for case, expected in (
            ("bk_node_distance", {"drawn.penalty", "drawn.target", "held.penalty", "held.target"}),
            ("bk_linear_constraint_set", {"tied.penalty", "penalized.penalty"}),
        ):
            with self.subTest(case=case):
                system = build_system(self.penalty_model(case), device=DEVICE)
                _, states = run(system, keep_states=True)
                output = self.largest_displacement(system, states[-1].u.numpy())
                rows = check_parameter_gradients(system, output, rel_step=1e-4)
                self.assertTrue(expected <= {r.parameter for r in rows})
                for r in rows:
                    self.assertLess(r.relative_error, 1e-6, msg=f"{r.parameter} {r.index}")
                for key in expected:
                    self.assertGreater(max(abs(r.adjoint) for r in rows if r.parameter == key), 0.0, msg=key)

    def test_augmented_forms_are_refused(self):
        """The multipliers are history the State does not carry."""
        for case, term in (("bk_node_distance", NodeDistance), ("bk_linear_constraint_set", LinearConstraintSet)):
            with self.subTest(case=case):
                _, model = load(case)
                model.steps[0].control.set("time_steps", 2)
                system = build_system(model, device=DEVICE)
                self.assertTrue(any(isinstance(t, term) and not t.adjoint_ready for t in system.all_terms))
                _, states = run(system, keep_states=True)
                with self.assertRaisesRegex(NotImplementedError, "history"):
                    parameter_gradient(system, states[-1], np.zeros((system.n, 3)))


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
