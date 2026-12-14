"""The slide-line by augmented Lagrangian (handoff AM, part AM3), against FEBio.

FEBio's `slide-line` with `laugon` 1 (constraints/slide_line.py,
SlideLineAugmented): the multiplier of each primary node in the force
(Lm + eps g) along the unit vector to the closest point, augmented after
every converged iteration as FESlideLineConstraint::Augment does, only on a
pass that has not converged. Inputs of references/small_problems
(generate_slide_line_auglag.py), compared with FEBio at e71ed38 (develop,
the commit whose slide-line stiffness is the exact tangent here; its Augment
is that of e4df3f8), built with MKL 2024.2 Pardiso, one thread
(`febio_dev/`; the reports in `febio_dev/sl_al_reports.json`):

    sl_al_fixed_curve   sl_fixed_curve with laugon 1, tolerance 0.01
    sl_al_moving_curve  sl_moving_curve the same way

Compared: every augmentation report of FEBio, in order (`normal force` and
`gap function`, 7 digits); the logged displacement and stress at every time;
FEBio's iterations over the run, within two. Each case has one time
step where FEBio takes one iteration more (t = 0.4 and t = 0.6): there the
residual norm is at round-off beside `min_residual` (1e-19 to 1e-20 against
1e-20), as for sl_smooth_step in the penalty form
(docs/design/shape_enforcement.md, section 7). Here 35 of 96 and 19 of 75
Newton passes end only through `min_residual` (found by running with
`min_residual` 0), on residual norms of 5e-22 to 1e-20, and in each run up
to five iterates land within a factor of 1.5 of 1e-20. On a GPU the order
of the sums moves those norms by tens of percent from one run to the next,
so a step can end an iteration sooner or later. Measured December 14, 2026,
on two Quadro RTX 8000s, 84 runs of each case: 329 to 331 and 283 to 285
(the CPU's 330 and 284, one either side), against FEBio's 331 and 285; an
allowance of one failed 17% and 12% of them. Hence two, as in
test_slide_line.py.

Measured December 8, 2026, CPU and an RTX 6000 Ada: iterations 330 and 284
against FEBio's 331 and 285; all 96 and 75 reports within 4.6e-7 of FEBio's;
displacement and stress within 4.1e-12 of the largest logged value;
the smallest gap reached is 9.2e-3 and 7.2e-3 (the direction of the force is
defined there; it is not at zero gap).
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.assembly.system import State
from febio_warp.constraints.slide_line import SlideLine, SlideLineAugmented
from febio_warp.io import read_feb

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
#: The logged values, as a fraction of the largest value of a record.
TOLERANCE = {"sl_al_fixed_curve": 1e-10, "sl_al_moving_curve": 1e-10}
REPORTS = 1e-5
REPORTS_FLOOR = 1e-9


def load(case):
    ref = json.loads((CASES / "febio_dev" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def febio(case):
    return json.loads((CASES / "febio_dev" / "sl_al_reports.json").read_text())[case]


def constraint(model):
    section = next(s for s in model.other_sections if s.tag == "Constraints")
    return section.children[0]


def term_of(system) -> SlideLineAugmented:
    return next(t for t in system.all_terms if isinstance(t, SlideLineAugmented))


class Coverage(unittest.TestCase):
    def test_runnable(self):
        for case in TOLERANCE:
            _, model = load(case)
            report = inspect_model(model)
            self.assertTrue(report.runnable, report.table())
            self.assertIn("augmented Lagrangian: a multiplier per primary node", report.table())

    def test_without_tolerance_is_refused(self):
        """FESlideLineConstraint's constructor leaves `tolerance` unset."""
        _, model = load("sl_al_fixed_curve")
        record = constraint(model)
        record.children = [c for c in record.children if c.tag != "tolerance"]
        report = inspect_model(model)
        self.assertFalse(report.runnable)
        self.assertIn("augmented Lagrangian without `tolerance`", report.table())


class AgainstFEBio(unittest.TestCase):
    def compare(self, case):
        from febio_warp.output.logdata import log_records, record_values

        ref, model = load(case)
        system = build_system(model, device=DEVICE)
        term = term_of(system)
        results = run(system)
        theirs = febio(case)
        mine = [[e[1], e[2]] for e in term.augment_log]
        self.assertEqual(len(mine), len(theirs["reports"]))
        np.testing.assert_allclose(mine, theirs["reports"], rtol=REPORTS, atol=REPORTS_FLOOR)
        iterations = sum(s.iterations for s in results.states[1:])
        # One step where FEBio ends an iteration later, and one where a GPU
        # run's round-off can (module docstring).
        self.assertLessEqual(abs(iterations - theirs["iterations"]), 2)
        times = np.array([s.time for s in results.states])
        records = [r for r in log_records(model) if r.file is None and not r.problem]
        for r, logged in zip(records, ref["records"], strict=True):
            with self.subTest(record=";".join(r.names)):
                at = [int(np.argmin(abs(times - t))) for t in logged["times"]]
                got = np.array([record_values(model, r, results.states[k]) for k in at])
                want = np.array(logged["values"])
                self.assertLessEqual(abs(got - want).max(), TOLERANCE[case] * abs(want).max())
        return term

    def test_fixed_curve(self):
        self.compare("sl_al_fixed_curve")

    def test_moving_curve(self):
        self.compare("sl_al_moving_curve")


class Multipliers(unittest.TestCase):
    def setUp(self):
        _, self.model = load("sl_al_fixed_curve")
        self.system = build_system(self.model, device=DEVICE)
        self.term = term_of(self.system)
        self.state = State(0.7, wp.zeros(self.term.n, dtype=wp.vec3d, device=DEVICE))

    def test_kept_restored_and_in_the_restart_record(self):
        term = self.term
        lm = np.arange(term.count, dtype=float)
        term.multiplier.assign(lm)
        term.commit(None)
        np.testing.assert_array_equal(term.restart_data()["multiplier"], lm)
        term.multiplier.zero_()
        term.rollback()
        np.testing.assert_array_equal(term.multiplier.numpy(), lm)
        term.multiplier.zero_()
        term.begin_time_step()
        np.testing.assert_array_equal(term.multiplier.numpy(), lm)
        term.set_restart_data(None, self.state)
        self.assertFalse(term.multiplier.numpy().any())

    def test_update_only_when_not_converged(self):
        term = self.term
        term.update(self.state)
        term.residual(self.state, None, wp.zeros(term.n, dtype=wp.vec3d, device=DEVICE))
        g = term.gap.numpy()
        eps = float(term.penalty.numpy()[0] * term.factor.numpy()[0])
        self.assertTrue((g > 0).any())
        term.tolerance = 1e9  # converged: no update
        self.assertTrue(term.augment(self.state, 0))
        self.assertFalse(term.multiplier.numpy().any())
        term.tolerance = 1e-12  # not converged: Lm += eps g
        self.assertFalse(term.augment(self.state, 1))
        np.testing.assert_allclose(term.multiplier.numpy(), eps * g, rtol=1e-14, atol=0)
        # gnorm is the change of the rms gap since the last pass: zero here.
        self.assertEqual(term.augment_log[-1][2], 0.0)
        self.assertIn("slide line # 1", term.report(term.augment_log[-1]))

    def test_penalty_form_has_none(self):
        import copy

        model = copy.deepcopy(self.model)
        constraint(model).set("laugon", "PENALTY")
        system = build_system(model, device=DEVICE)
        term = next(t for t in system.all_terms if isinstance(t, SlideLine))
        self.assertNotIsInstance(term, SlideLineAugmented)
        self.assertIsNone(term.restart_data())


class TangentWithMultipliers(unittest.TestCase):
    """The exact tangent with multipliers that are not zero, against central differences."""

    def test_against_central_differences(self):
        from test_slide_line import dense, perturbed_state, term_residual

        _, model = load("sl_al_moving_curve")
        system = build_system(model, device=DEVICE)
        term = term_of(system)
        state = perturbed_state(system, model)
        term.update(state)
        rng = np.random.default_rng(4)
        term.multiplier.assign(rng.uniform(0.5, 5.0, term.count))
        K = dense(term, exact=True)
        u = state.u.numpy()
        h = 1e-6
        for _ in range(4):
            du = rng.standard_normal(u.shape)
            fd = (term_residual(system, term, u + h * du) - term_residual(system, term, u - h * du)) / (2 * h)
            np.testing.assert_allclose(-(K @ du.ravel()), fd.ravel(), rtol=0, atol=2e-7 * abs(fd).max())


class Gradients(unittest.TestCase):
    def test_adjoint_refuses_by_name(self):
        from febio_warp.sensitivity.check import check_parameter_gradients

        _, model = load("sl_al_fixed_curve")
        system = build_system(model, device=DEVICE)
        with self.assertRaisesRegex(NotImplementedError, "augmented Lagrangian enforcement"):
            check_parameter_gradients(system, lambda u: (0.0, np.zeros_like(u)))


if __name__ == "__main__":
    unittest.main()
