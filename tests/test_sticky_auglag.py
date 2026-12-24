# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Sticky contact by augmented Lagrangian (Handoff AG, piece AG4e), against FEBio develop.

FEBio's `sticky` interface with `laugon` AUGLAG (contact/sticky.py,
StickyAugmented): a Lagrange multiplier per primary node, in the traction
t = Lm + penalty g of the force, the release test and the cap, augmented
after every converged iteration by FEStickyInterface::Augment. Inputs of
references/small_problems (generate_sticky_auglag.py), each run with FEBio's
choices and compared with FEBio develop a2a2bdac (`febio_dev/`):

    sa_block_on_slab    st_block_on_slab (a deformable primary on a face of
                        solid elements) with AUGLAG, `tolerance` 0.01
    sa_block_released   the same with `max_traction` and `snap_tol`: nodes
                        come off on the way back, their multipliers with
                        them
    sa_grasp_quad4      st_grasp_quad4 (a rigid arm grasping a shell patch)
                        with `laugon` 1, the number; many time steps end at
                        `maxaug`
    sa_mc_clip_c        the mini clip through its third step, both grasps
                        AUGLAG (`tolerance` 0.01): 82 time steps, one of them
                        cut and tried again (the multipliers of the last
                        converged state come back with the attachments)

Compared: FEBio's total of equilibrium iterations (the iterations after an
augmentation that has not converged are counted, as FEBio counts them);
every augmentation report of each interface, in order, the change of the
normal force norm and the gap norm FEBio logs (7 digits; within REPORTS of
FEBio's, reports of a failed time step included); the logged values within
a tolerance relative to the largest value of a record.

The mini clip is compared through time 0.0288644 (CLIP_UNTIL). At the next
time step FEBio develop's own runs with 8 and with 4 threads part (18 and 19
iterations, 1.3e-6 apart in the next state), and so do this code's runs on
CPU and on the GPU: the strips are at the convergence floor there (residual
1e-7 of 6e13) and the path of BFGS after an augmentation turns on round-off.
The end of this run depends on the order of summation in FEBio itself: one
and two threads of one build take 1,539 and 1,611 iterations.
After it the run is only required to end at FEBio's end time.
In stage b of the mini clip (times 0.0115 to 0.0175) the values are looser,
as in tests/test_rigid_revolute.py (SNAP), for the same reason.

Measured December 6, 2026, on CPU and a Quadro RTX 8000 (cuda:1): FEBio's
iterations (145, 151, 446; 1288 through CLIP_UNTIL) and augmentation reports
(58, 57, 139; 297 and 297), the reports within 4.7e-7 of FEBio's (its 7 digits); the logged
displacement and stress within 8.3e-13, 8.3e-13 and 1.7e-12 of the largest
value on both; the mini clip within 1.9e-11 (CPU) and 1.1e-9 (GPU) outside
stage b, 7.5e-9 and 5.9e-9 in it.
"""

import json
import pathlib
import unittest

import numpy as np
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"

#: FEBio develop's total of equilibrium iterations, and the tolerance on the
#: logged values, as a fraction of the largest value of a record.
FEBIO = {
    "sa_block_on_slab": (145, 1e-10),
    "sa_block_released": (151, 1e-10),
    "sa_grasp_quad4": (446, 1e-10),
}
#: The mini clip: compared through this time (module docstring).
CLIP_UNTIL = 0.0288644459  # as FEBio logs it
CLIP_ITERATIONS = 1288
CLIP = 1e-8
SNAP = (0.0115 - 1e-9, 0.0175 + 1e-9)
SNAP_TOL = 2e-7
#: The augmentation reports: relative to FEBio's value, which has 7 digits,
#: with a floor for values at zero.
REPORTS = 1e-6
REPORTS_FLOOR = 1e-9

try:
    import warp as wp

    wp.config.quiet = True
    HAVE_WARP = True
except ImportError:
    HAVE_WARP = False


def model_of(case):
    from febio_warp.io import read_feb

    ref = json.loads((CASES / "febio_dev" / f"{case}.json").read_text())
    return read_feb(CASES / ref["input"]), ref


def febio_reports(case):
    return json.loads((CASES / "febio_dev" / "sa_reports.json").read_text())[case]


class Coverage(unittest.TestCase):
    def test_runnable(self):
        from febio_warp.analysis.steps import inspect_model

        for case in (*FEBIO, "sa_mc_clip_c"):
            with self.subTest(case=case):
                model, _ = model_of(case)
                report = inspect_model(model)
                self.assertTrue(report.runnable, report.table())
                row = next(e for e in report.entries if e.febio_name == "sticky")
                self.assertIn("augmented Lagrangian", row.note)


@unittest.skipUnless(HAVE_WARP, "Warp is not installed (pip install 'febio_warp[warp]')")
class AgainstFEBio(unittest.TestCase):
    def run_case(self, case):
        """(model, ref, results, reports by interface): each report (time,
        normal force change, gap norm), in the order of the interfaces."""
        from febio_warp.analysis.choices import FEBIO as FEBIO_CHOICES
        from febio_warp.analysis.steps import build_system, run
        from febio_warp.contact import sticky

        model, ref = model_of(case)
        system = build_system(model, device=DEVICE, **FEBIO_CHOICES)
        terms = [t for t in system.all_terms if isinstance(t, sticky.Sticky)]
        self.assertTrue(terms and all(isinstance(t, sticky.StickyAugmented) for t in terms))
        reports = {}
        for k, term in enumerate(terms):
            augment = term.augment
            found = reports.setdefault(f"interface {k + 1}", [])

            def logged(state, naug, term=term, augment=augment, found=found):
                converged = augment(state, naug)
                _, change, gap, _ = term.augment_log[-1]
                found.append((state.time, change, gap))
                return converged

            term.augment = logged
        results = run(system)
        return model, ref, results, reports

    def compare_reports(self, mine, theirs, until=None):
        self.assertEqual(sorted(mine), sorted(theirs))
        for name, values in theirs.items():
            ours = np.array([r[1:] for r in mine[name] if until is None or r[0] <= until + 1e-9])
            logged = np.array(values)
            with self.subTest(interface=name):
                self.assertEqual(ours.shape, logged.shape)
                np.testing.assert_allclose(ours, logged, rtol=REPORTS, atol=REPORTS_FLOOR)

    def compare_values(self, model, ref, results, tolerance, until=None, snap=None):
        from febio_warp.output.logdata import log_records, record_values

        times = np.array([s.time for s in results.states])
        records = [r for r in log_records(model) if r.file is None and not r.problem]
        for r, theirs in zip(records, ref["records"], strict=True):
            with self.subTest(record=";".join(r.names)):
                t = np.array(theirs["times"])
                keep = t <= until + 1e-9 if until is not None else np.ones(len(t), bool)
                at = [int(np.argmin(abs(times - x))) for x in t[keep]]
                np.testing.assert_allclose(times[at], t[keep], rtol=0, atol=1e-9)
                mine = np.array([record_values(model, r, results.states[k]) for k in at])
                logged = np.array(theirs["values"])[keep]
                error = abs(mine - logged).max(axis=tuple(range(1, mine.ndim)))
                scale = abs(np.array(theirs["values"])).max()
                loose = (t[keep] >= snap[0]) & (t[keep] <= snap[1]) if snap else np.zeros(len(at), bool)
                self.assertLessEqual(error[~loose].max(), tolerance * scale)
                if loose.any():
                    self.assertLessEqual(error[loose].max(), SNAP_TOL * scale)

    def compare(self, case):
        model, ref, results, reports = self.run_case(case)
        iterations, tolerance = FEBIO[case]
        self.assertEqual(sum(s.iterations for s in results.states[1:]), iterations)
        self.compare_reports(reports, febio_reports(case))
        self.compare_values(model, ref, results, tolerance)
        return results

    def test_deformable_primary(self):
        self.compare("sa_block_on_slab")

    def test_release(self):
        results = self.compare("sa_block_released")
        counts = [s.contact["hold"]["attached nodes"] for s in results.states]
        self.assertEqual(max(counts), 9)
        self.assertLess(counts[-1], 9)

    def test_rigid_arm(self):
        self.compare("sa_grasp_quad4")

    @comprehensive_tier("the mini clip through its third step with AUGLAG grasps; 25 seconds on CPU")
    def test_mini_clip_grasps(self):
        model, ref, results, reports = self.run_case("sa_mc_clip_c")
        self.assertAlmostEqual(results.states[-1].time, 0.03, delta=1e-12)
        until = [s for s in results.states[1:] if s.time <= CLIP_UNTIL + 1e-9]
        self.assertEqual(len(until), 82)
        self.assertEqual(sum(s.iterations for s in until), CLIP_ITERATIONS)
        self.compare_reports(reports, febio_reports("sa_mc_clip_c"), until=CLIP_UNTIL)
        self.compare_values(model, ref, results, CLIP, until=CLIP_UNTIL, snap=SNAP)


class Multipliers(unittest.TestCase):
    """The multipliers as history: kept on a converged step, restored with
    the attachments when a time step is tried again, and in the restart
    record; and nothing of them in the penalty form."""

    def test_kept_and_restored(self):
        from febio_warp.analysis.steps import build_system
        from febio_warp.assembly.system import State
        from febio_warp.contact import sticky

        model, _ = model_of("sa_block_on_slab")
        system = build_system(model, device=DEVICE)
        term = next(t for t in system.all_terms if isinstance(t, sticky.StickyAugmented))
        state = State(0.0, wp.zeros(term.n, dtype=wp.vec3d, device=DEVICE))
        term.update(state)
        lm = np.zeros((term.count, 3))
        lm[0] = (1.0, 2.0, 3.0)
        term.multiplier.assign(lm)
        term.commit(None)
        self.assertEqual(term.restart_data()["multiplier"][0].tolist(), [1.0, 2.0, 3.0])
        term.multiplier.zero_()
        term.rollback()
        self.assertEqual(term.multiplier.numpy()[0].tolist(), [1.0, 2.0, 3.0])
        term.set_restart_data({"facet": term.restart_data()["facet"], "where": term.restart_data()["where"]}, state)
        self.assertFalse(term.multiplier.numpy().any())

    def test_penalty_has_none(self):
        from febio_warp.analysis.steps import build_system
        from febio_warp.contact import sticky

        model, _ = model_of("sa_block_on_slab")
        record = model.contact[0]
        record.child("laugon").value = "PENALTY"
        system = build_system(model, device=DEVICE)
        term = next(t for t in system.all_terms if isinstance(t, sticky.Sticky))
        self.assertNotIsInstance(term, sticky.StickyAugmented)
        self.assertNotIn("multiplier", term.restart_data())


if __name__ == "__main__":
    unittest.main()
