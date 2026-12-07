# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The `rigid lock` connector against FEBio 4.13.0 (constraints/rigid_lock.py).

`rl_lock_*` of references/small_problems (generate_clip.py): an arm, a rigid
block on an elastic block, and a base, a rigid block apart. In step 1 the
input turns each about z; in step 2 the arm is let go (its six components
open, a rigid_moment of load_type TARGET down to zero) and a lock declared
in that step joins it to the base, which the input turns on. FEBio's lock
holds the two as they were at time zero, so it pulls the arm toward the
rotation of the base, against the elastic block. The joining of the clip
arms to the base at the last stage of the clip procedure (Handoff T, T2).

    penalty            laugon 0, penalties 1, full Newton
    auglag             augmented Lagrangian, gaptol and angtol 1e-6,
                       auto_penalty: 12 augmentations, and the penalties
                       raised to 7.848107e6 and 1.031819e7 by the end
    auglag_bfgs        the same at penalty 100 without auto_penalty, BFGS
                       with 10 updates: 30 augmentations
    free_pair          the base free in step 2 as well, held by the lock only
    free_pair_swapped  the same with body_a and body_b swapped

In each: FEBio's iterations in every time step and its logged displacement
and stress. Measured December 4, 2026, CPU: within 3.1e-12 of the largest
value. Two choices of the tangent were settled on these runs. FEBio's
symmetric matrix keeps one triangle of the lock's matrix, which is not
symmetric: the lower with MKL Pardiso, which this code follows and the
references are made with (FEBio 4.13.0 with Pardiso, remade December 6,
2026), the upper with the skyline solver; the two builds give the same
answer within 2e-9 and differ by an iteration here and there. With the
matrix whole the iterations of auglag_bfgs differ from either. And the
columns of the lock on the components the input prescribes go to the
right-hand side: without them penalty takes 6 iterations in every time step
of step 2, FEBio 5.
"""

import json
import pathlib
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import FEBIO
from febio_warp.analysis.steps import build_system, run
from febio_warp.constraints.rigid_lock import RigidLockTerm
from febio_warp.constraints.rigid_parts import rigid_locks, rigid_motions, rigid_unknowns
from febio_warp.io import read_feb
from febio_warp.model import Record
from febio_warp.output.logdata import log_records, record_values

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
STEP_1 = [1, 1, 1, 1, 1]
#: FEBio 4.13.0's iterations in each time step (built with MKL Pardiso).
FEBIO_ITERATIONS = {
    "rl_lock_penalty": STEP_1 + [6] + [5] * 6 + [6] * 3,
    "rl_lock_auglag": STEP_1 + [12] + [3] * 9,
    "rl_lock_auglag_bfgs": STEP_1 + [15, 10, 10, 10] + [11] * 6,
    "rl_lock_free_pair": STEP_1 + [11, 9, 8, 7, 6, 6, 5, 5, 4, 3],
    "rl_lock_free_pair_swapped": STEP_1 + [11, 9, 8, 7, 6, 6, 5, 5, 4, 3],
}
#: FEBio's augmentations in the run (its "rigid connector" reports).
FEBIO_AUGMENTATIONS = {"rl_lock_auglag": 12, "rl_lock_auglag_bfgs": 30}


def run_case(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    model = read_feb(CASES / ref["input"])
    system = build_system(model, device=DEVICE, **FEBIO)
    results = run(system)
    times = np.array([s.time for s in results.states])
    records = [r for r in log_records(model) if r.file is None and not r.problem]
    out = []
    for r, theirs in zip(records, ref["records"], strict=True):
        at = [int(np.argmin(abs(times - t))) for t in theirs["times"]]
        np.testing.assert_allclose(times[at], theirs["times"], rtol=0, atol=1e-9)
        mine = np.array([record_values(model, r, results.states[k]) for k in at])
        out.append((r.names, mine, np.array(theirs["values"])))
    (lock,) = [t for t in system.all_terms if isinstance(t, RigidLockTerm)]
    return results, out, lock


class RigidLockAgainstFEBio(unittest.TestCase):
    def check(self, case):
        results, records, lock = run_case(case)
        self.assertEqual([s.iterations for s in results.states[1:]], FEBIO_ITERATIONS[case])
        for names, mine, logged in records:
            with self.subTest(record=";".join(names)):
                self.assertLessEqual(abs(mine - logged).max(), 1e-10 * abs(logged).max())
        return lock

    def test_penalty(self):
        self.check("rl_lock_penalty")

    def test_augmented_lagrangian_with_auto_penalty(self):
        lock = self.check("rl_lock_auglag")
        self.assertEqual(len(lock.augment_log), FEBIO_AUGMENTATIONS["rl_lock_auglag"])
        self.assertAlmostEqual(lock.eps / 7.848107e6, 1.0, places=6)
        self.assertAlmostEqual(lock.ups / 1.031819e7, 1.0, places=6)

    def test_augmented_lagrangian_under_bfgs(self):
        lock = self.check("rl_lock_auglag_bfgs")
        self.assertEqual(len(lock.augment_log), FEBIO_AUGMENTATIONS["rl_lock_auglag_bfgs"])
        self.assertEqual((lock.eps, lock.ups), (100.0, 100.0))

    def test_both_bodies_free(self):
        self.check("rl_lock_free_pair")

    def test_both_bodies_free_swapped(self):
        self.check("rl_lock_free_pair_swapped")


def lock_model():
    return read_feb(CASES / "inputs" / "rl_lock_penalty.feb")


def lock_record(model):
    (step,) = [r for r in model.steps[1].other if r.tag == "Rigid"]
    return next(c for c in step.children if c.tag == "rigid_connector")


class RigidLockReading(unittest.TestCase):
    def test_read(self):
        """Both bodies are solved for, the base too, which the input holds
        in all six components: FEBio moves the lock's stiffness on its
        prescribed components to the right-hand side."""
        model = lock_model()
        (lock,) = rigid_locks(model)
        self.assertEqual((lock.body_a, lock.body_b, lock.laugon, lock.steps), ("base", "arm", 0, (1,)))
        self.assertEqual(set(rigid_unknowns(model)), {"arm", "base"})
        self.assertEqual(rigid_motions(model)[0], {})
        np.testing.assert_array_equal(lock.axes, np.eye(3))

    def test_basis_as_febio_makes_it(self):
        """FERigidLock::Init: e0 a unit vector, e2 = e0 x e1, e1 = e2 x e0;
        without the axes the basis is zero (vec3d::unit leaves zero as it
        is), so the lock holds no rotation, as in FEBio."""
        model = lock_model()
        lock_record(model).set("first_axis", np.array([2.0, 0.0, 0.0]))
        lock_record(model).set("second_axis", np.array([1.0, 3.0, 0.0]))
        np.testing.assert_allclose(rigid_locks(model)[0].axes, np.eye(3), atol=1e-15)
        model = lock_model()
        record = lock_record(model)
        record.children = [c for c in record.children if c.tag not in ("first_axis", "second_axis")]
        np.testing.assert_array_equal(rigid_locks(model)[0].axes, np.zeros((3, 3)))

    def test_lagrange_multipliers_refused(self):
        model = lock_model()
        lock_record(model).set("laugon", "LAGMULT")
        self.assertEqual(rigid_locks(model), [])
        problems = rigid_motions(model)[1]
        for name in ("arm", "base"):
            self.assertIn("LAGMULT", problems[name])
            self.assertNotIn(name, rigid_unknowns(model))

    def test_alpha_f_below_one_refused(self):
        model = lock_model()
        control = model.steps[1].control
        control.set("analysis", "DYNAMIC")
        control.child("solver").children.append(Record("rhoi", {}, 0.5))
        # Refused through its bodies, which have unknowns.
        with self.assertRaisesRegex(Exception, "alpha_f 0.666667 with a rigid body that has open components"):
            build_system(model, device=DEVICE, **FEBIO)


if __name__ == "__main__":
    unittest.main()
