# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The Initial section: `velocity` and `shell velocity` (analysis/initial.py;
Handoff AG, piece AG5).

FEBio counterparts: FEInitialVelocity and FEInitialShellVelocity
(FENodalIC::Activate writes the velocity degrees of freedom of the nodes of
the set before the solver initializes; PrepStep starts the first time step
from them). `prestrain` (FEInitialPreStrain) is refused, with the reason.

Against FEBio develop at a2a2bda (MKL Pardiso), references in
references/small_problems/febio_dev, written by generate_loads_initial.py:

    bk_initial_velocity          a column of two hex8, top nodes started
    bk_initial_velocity_damped   the same with mass damping, which shows that
                                 the velocity does not enter FEBio's initial
                                 accelerations
    sh_initial_shell_velocity    quad4 shells, a velocity and a different
                                 shell velocity

FEBio's iterations in every time step, displacement, velocity and stress at
every state to 1e-9 of the largest value (measured 7.6e-13 to 1.2e-12 on CPU
and on a Quadro RTX 8000). The FEBio test suite has two inputs with an
initial velocity, dy09 and ex02; both need contact interfaces that are not
built here (sliding-facet-on-facet, and the explicit solver for ex02).
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.coverage import IMPLEMENTED, NOT_SUPPORTED
from febio_warp.io import read_feb
from febio_warp.model.model import Record
from febio_warp.sensitivity.check import check_parameter_gradients

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"

# FEBio's iterations per time step (FEBio develop a2a2bda, its log).
FEBIO_ITERATIONS = {
    "bk_initial_velocity": [2] * 20,
    "bk_initial_velocity_damped": [2] * 20,
    "sh_initial_shell_velocity": [3] * 20,
}


def load(case):
    ref = json.loads((CASES / "febio_dev" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def rows(model):
    return {(e.category, e.febio_name, e.where): (e.status, e.note) for e in inspect_model(model).entries}


def initial_rows(model):
    return [(e.febio_name, e.status, e.note) for e in inspect_model(model).entries if e.category == "Initial"]


class AgainstFebio(unittest.TestCase):
    def compare(self, case, tolerance=1e-9):
        ref, model = load(case)
        report = inspect_model(model)
        self.assertTrue(report.runnable, report.table())
        results = run(build_system(model, device=DEVICE))
        parts = [b.name for b in model.mesh.blocks]
        get = {
            "ux": lambda s: np.concatenate([s.displacement, s.velocity], axis=-1),
            "sx": lambda s: np.concatenate([np.asarray(s.stress[p]).reshape(-1, 6) for p in parts]),
        }
        for rec in ref["records"]:
            logged = np.array(rec["values"])
            mine = np.stack([get[rec["data"][0]](s) for s in results.states]).reshape(logged.shape)
            with self.subTest(case=case, record=rec["data"][0]):
                np.testing.assert_allclose(mine, logged, rtol=0, atol=tolerance * abs(logged).max())
        self.assertEqual(results.iterations, FEBIO_ITERATIONS[case])
        return results, ref

    def test_velocity(self):
        """The state at time zero has the velocity of the condition on the
        top nodes and zero elsewhere, as FEBio's log shows."""
        results, ref = self.compare("bk_initial_velocity")
        v0 = results.states[0].velocity
        np.testing.assert_array_equal(v0[8:], np.tile([0.5, 0.0, 0.1], (4, 1)))
        self.assertEqual(abs(v0[:8]).max(), 0.0)

    def test_velocity_with_mass_damping(self):
        self.compare("bk_initial_velocity_damped")

    def test_velocity_and_shell_velocity(self):
        self.compare("sh_initial_shell_velocity")


class CoverageTests(unittest.TestCase):
    def test_both_types_are_reported(self):
        _, model = load("sh_initial_shell_velocity")
        self.assertEqual(
            initial_rows(model),
            [("velocity", IMPLEMENTED, "12 nodes"), ("shell velocity", IMPLEMENTED, "12 nodes")],
        )

    def test_what_is_refused(self):
        _, model = load("bk_initial_velocity")
        condition = next(s for s in model.other_sections if s.tag == "Initial").children[0]
        condition.child("value").attrs["type"] = "map"
        self.assertIn("not a vector of three numbers", initial_rows(model)[0][2])
        del condition.child("value").attrs["type"]
        condition.children.append(Record("other", value=1.0))
        self.assertIn("not read: other", initial_rows(model)[0][2])
        condition.children.pop()
        model.steps[0].control.set("analysis", "STATIC")
        self.assertIn("the first step is not dynamic", initial_rows(model)[0][2])

    def test_prestrain_is_refused_with_the_reason(self):
        _, model = load("bk_initial_velocity")
        section = next(s for s in model.other_sections if s.tag == "Initial")
        section.children.append(Record("ic", attrs={"type": "prestrain"}, children=[Record("init", value=1)]))
        name, status, note = initial_rows(model)[1]
        self.assertEqual((name, status), ("prestrain", NOT_SUPPORTED))
        self.assertIn("change of reference is not built", note)
        self.assertFalse(inspect_model(model).runnable)

    def test_an_initial_section_in_a_step_is_refused(self):
        _, model = load("bk_initial_velocity")
        section = next(s for s in model.other_sections if s.tag == "Initial")
        model.other_sections.remove(section)
        model.steps[0].other.append(section)
        report = inspect_model(model)
        self.assertFalse(report.runnable)
        self.assertTrue(any("declared in a step" in e.note for e in report.missing()))


class GradientTests(unittest.TestCase):
    def test_gradient_through_a_run_that_starts_moving(self):
        """The reverse sweep over the twenty time steps, from a State at
        time zero with the initial velocity, against central differences:
        with respect to the damping coefficient and the material parameters."""
        _, model = load("bk_initial_velocity_damped")
        system = build_system(model, device=DEVICE)
        _, states = run(system, keep_states=True)
        u = states[-1].u.numpy()
        k = np.unravel_index(np.argmax(abs(u) * system.fields.free), u.shape)

        def output(u):
            dJ = np.zeros_like(u)
            dJ[k] = 1.0
            return float(u[k]), dJ

        chosen = ["mass damping.C", "Part1.material"]
        rows = check_parameter_gradients(system, output, rel_step=1e-5, parameters=chosen)
        self.assertEqual({r.parameter for r in rows}, set(chosen))
        for r in rows:
            self.assertLess(r.relative_error, 1e-6, msg=f"{r.parameter} {r.index}")
            self.assertNotEqual(r.adjoint, 0.0)


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
