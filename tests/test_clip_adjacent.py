# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Pieces around the clip (Handoff AG, piece AG4), against FEBio develop.

Inputs of references/small_problems (generate_clip_adjacent.py), each run
with FEBio's value in every area and compared with FEBio develop a2a2bdac
(`febio_dev/`):

    cp_patch_laugon         `laugon` 1 on the contact potential (4f): FEBio
                            runs an augmentation pass per time step and the
                            interface has none, so the run is the penalty
                            run, 56 iterations
    rb_lid_static_dynamic   a lid moved in a static step, let go under
                            TARGET loads in a dynamic one (4b): the body's
                            velocity and acceleration from Newmark in the
                            static step start the dynamic one
    rb_lid_dynamic_static   a lid moved in a dynamic step, its x translation
                            and z rotation open in a static step after it
    rb_lid_follow           a lid turned about z in step 1, its x and y open
                            in step 2 under a `rigid_force` of load_type
                            FOLLOW along x (4g): the force turns with the
                            body (FEBio's result with LOAD differs by 1e-2),
                            and FEBio adds no stiffness for it

    rb_spin_initial         the spinning body of rb_spin with
    rb_spin_initial_from_zero
                            `initial_rigid_velocity` and
                            `initial_rigid_angular_velocity` (4h). The
                            body starts with v, w and h = J0 w, and FEBio's
                            initial accelerations see the gyroscopic moment
                            w x h as a force (the inertial forces of the
                            bodies are part of ExternalForces in a dynamic
                            step), so a body spun about an axis that is not
                            principal starts with an angular acceleration

    ap_blocks_lee_sacks     sd_blocks_two_pass (two blocks, sliding-elastic
    ap_blocks_lee_sacks_scaled
    ap_blocks_mooney        with two passes and `auto_penalty`) of
                            isotropic Lee-Sacks, the same with
                            tangent_scale 2, and of Mooney-Rivlin (4d). The
                            auto penalty comes from the material's tangent
                            at F = I, as FEBio's AutoPenalty takes it: the
                            Lee-Sacks tangent with c0 scaled by
                            tangent_scale, and for an uncoupled material the
                            deviatoric tangent plus k I x I

A follower moment stops FEBio ("Follower moments are not supported.") and is
refused with that message.

rb_spin_initial asks for a symmetric stiffness, whose rotational mass block
the solve sees through the triangle FEBio's matrix keeps: the upper one with
the skyline solver, the lower one with Pardiso (CompactSymmMatrix::Assemble).
This code mirrors the upper triangle, so the case is compared with the pinned
FEBio 4.13.0 build, which has the skyline solver (`febio/`); against FEBio
develop with Pardiso it takes 59 iterations to FEBio's 57, within 3e-8.
rb_spin_initial_from_zero is non-symmetric, which the skyline solver does not
take, and is compared with FEBio develop.

Measured December 6, 2026, on CPU and a Quadro RTX 8000: FEBio's iterations
(the totals below), the logged displacement and stress within 3e-12 of the
largest value.
"""

import json
import pathlib
import tempfile
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"

#: FEBio develop's total of equilibrium iterations, and the tolerance on the
#: logged values, as a fraction of the largest value of a record.
FEBIO = {
    "cp_patch_laugon": (56, 1e-10),
    "rb_lid_static_dynamic": (83, 1e-10),
    "rb_lid_dynamic_static": (23, 1e-10),
    "rb_lid_follow": (22, 1e-10),
    "rb_spin_initial": (59, 1e-10),
    "rb_spin_initial_from_zero": (86, 1e-10),
    "ap_blocks_lee_sacks": (139, 1e-10),
    "ap_blocks_lee_sacks_scaled": (403, 1e-10),
    "ap_blocks_mooney": (143, 1e-10),
}

#: The folder of the reference: FEBio develop's, but where noted.
FOLDER = {"rb_spin_initial": "febio"}

try:
    import warp as wp

    wp.config.quiet = True
    HAVE_WARP = True
except ImportError:
    HAVE_WARP = False


def model_of(case):
    from febio_warp.io import read_feb

    ref = json.loads((CASES / FOLDER.get(case, "febio_dev") / f"{case}.json").read_text())
    return read_feb(CASES / ref["input"]), ref


class Laugon(unittest.TestCase):
    """`laugon` on the contact potential: a number is read, a word refused as FEBio does."""

    def status(self, value):
        from febio_warp.analysis.steps import contact_support
        from febio_warp.io import read_feb

        text = (CASES / "inputs" / "cp_patch_laugon.feb").read_text()
        text = text.replace("<laugon>1</laugon>", f"<laugon>{value}</laugon>")
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "case.feb"
            path.write_text(text)
            model = read_feb(path)
        (record,) = model.contact
        return contact_support(record, model)

    def test_number(self):
        from febio_warp.compiled import IMPLEMENTED

        status, note = self.status("1")
        self.assertEqual(status, IMPLEMENTED)
        self.assertIn("laugon 1: no effect", note)

    def test_word(self):
        from febio_warp.compiled import NOT_SUPPORTED

        status, note = self.status("AUGLAG")
        self.assertEqual(status, NOT_SUPPORTED)
        self.assertIn("laugon: invalid value: AUGLAG", note)


class FollowerMoment(unittest.TestCase):
    def test_refused(self):
        from febio_warp.analysis.steps import inspect_model
        from febio_warp.io import read_feb

        text = (CASES / "inputs" / "rb_lid_follow.feb").read_text()
        head, tail = text.split('<rigid_load name="push" type="rigid_force">', 1)
        text = head + '<rigid_load name="push" type="rigid_moment">' + tail.replace("<dof>Rx</dof>", "<dof>Rw</dof>", 1)
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "case.feb"
            path.write_text(text)
            report = inspect_model(read_feb(path))
        self.assertFalse(report.runnable)
        self.assertIn("Follower moments are not supported.", report.table())


@unittest.skipUnless(HAVE_WARP, "Warp is not installed (pip install 'febio_warp[warp]')")
class AgainstFEBio(unittest.TestCase):
    def compare(self, case):
        from febio_warp.analysis.choices import FEBIO as FEBIO_CHOICES
        from febio_warp.analysis.steps import build_system, run
        from febio_warp.output.logdata import log_records, record_values

        model, ref = model_of(case)
        results = run(build_system(model, device=DEVICE, **FEBIO_CHOICES))
        iterations, tolerance = FEBIO[case]
        self.assertEqual(sum(s.iterations for s in results.states[1:]), iterations)
        times = np.array([s.time for s in results.states])
        records = [r for r in log_records(model) if r.file is None and not r.problem]
        for r, theirs in zip(records, ref["records"], strict=True):
            with self.subTest(record=";".join(r.names)):
                at = [int(np.argmin(abs(times - t))) for t in theirs["times"]]
                np.testing.assert_allclose(times[at], theirs["times"], rtol=0, atol=1e-9)
                mine = np.array([record_values(model, r, results.states[k]) for k in at])
                logged = np.array(theirs["values"])
                self.assertLessEqual(abs(mine - logged).max(), tolerance * abs(logged).max())

    def test_laugon(self):
        self.compare("cp_patch_laugon")

    def test_static_then_dynamic(self):
        self.compare("rb_lid_static_dynamic")

    def test_dynamic_then_static(self):
        self.compare("rb_lid_dynamic_static")

    def test_follower_force(self):
        self.compare("rb_lid_follow")

    def test_initial_velocities(self):
        self.compare("rb_spin_initial")

    def test_initial_velocities_from_zero(self):
        self.compare("rb_spin_initial_from_zero")

    def test_auto_penalty_lee_sacks(self):
        self.compare("ap_blocks_lee_sacks")

    def test_auto_penalty_tangent_scale(self):
        self.compare("ap_blocks_lee_sacks_scaled")

    def test_auto_penalty_uncoupled(self):
        self.compare("ap_blocks_mooney")


if __name__ == "__main__":
    unittest.main()
