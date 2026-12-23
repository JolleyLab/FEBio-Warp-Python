# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The `rigid revolute joint` connector and a contact potential on a free rigid body (Handoff T, T3 and T4).

constraints/rigid_revolute.py builds the joint as a term between two bodies
with unknowns, as FEBio has it (FERigidRevoluteJoint); contact/in_run.py
leaves the force of a contact potential off the nodes of such a body, as
FEBio does. Against FEBio develop at a2a2bdac (`febio_dev/` of
references/small_problems), with FEBio's value in every area:

    joined block  `cp_strip_joined_block`: the strip and block of
                  `cp_strip_moved_block` (tests/test_contact_moved_rigid.py)
                  with the block free in all six components, turned and
                  lifted into the strip by a revolute joint (penalty form,
                  prescribed rotation) to a post that the input lifts. The
                  arm of the clip in small, with a contact potential on a
                  body with unknowns. FEBio's iterations in each of the 20
                  time steps, its logged displacement and stress
    mini clip a   `mc_clip_a`: stage a of the mini clip (generate_clip.py,
                  `mini_clip`): two shell strips and a clip of three rigid
                  bodies, a dynamic step with mass damping, the arms turned
                  by two revolute joints (augmented Lagrangian, prescribed
                  rotation, auto_penalty) and three contact potentials, one
                  of them on an arm. FEBio's iterations in each of the 20
                  time steps, its 46 augmentation reports (6 of which raise
                  a penalty), its logged displacements and stress
    turned        `mc_clip_a_turned`: the same with the arms turned by
                  `rigid_rotation`, the reading this code had of the joints
                  before; FEBio's iterations, displacements and stress
    mini clip b   `mc_clip_b` and `mc_clip_b_turned`: stage b, a second
                  dynamic step in which a second pressure reverses the load
                  on the strips and the clip moves toward them, so that the
                  second contact potential acts on the posterior arm.
                  FEBio's iterations in each of the 40 time steps; on
                  `mc_clip_b` its 86 augmentation reports in order, with
                  the same six raised penalties
    mini clip c   `mc_clip_c` and `mc_clip_c_turned`: stage c, a third
                  step in which the arms close and two `sticky` interfaces
                  (declared in the step, gap_offset 0.2, flip_secondary 1)
                  grasp the strips; without them FEBio's strips end 0.96
                  away from where they end with them. FEBio's iterations in
                  each time step (61 with the arms turned, where FEBio cuts
                  one), and on `mc_clip_c` its 130 augmentation reports;
                  the third step within 1e-11 on CPU and on a P100
    mini clip d   `mc_clip_d`: stage d, a fourth step in which every held
                  component of the clip is let go by a TARGET force or
                  moment ramped to zero and each arm is locked to the base
                  (`rigid lock`, augmented Lagrangian, auto_penalty); the
                  joints stay and the sticky grasps are of the model. The
                  clip has density 0.01 in place of the published 1e-7, a
                  setting of this test: at 1e-7 FEBio's fourth step
                  differs from one thread count to another and fails, so
                  its reference is single-threaded. Its own steps 1 to 3
                  differ from the stored stages (the density changes the
                  turning of the arms). FEBio's iterations in each of the
                  81 time steps, its 222 augmentation reports (joints and
                  locks) in order; the fourth step within 4e-12
    preset        `mc_clip_d` with the preset of this code (smooth contact
                  form), against a run of this code stored in
                  `febio_warp/` (make_own_runs.py): counts equal, values
                  to round-off grown in the release (`OnThePreset`)
    chords        `mc_clip_chords`, stage d with leaflet self-contact and
                  chords, on the preset, against its own stored run
                  (`MiniClipWithChords`)
    valve size    `mc_clip_valve_b`, the clip at the size of the G4 NT,
                  through step 2 on the preset, against its own stored run
                  (`ValveSizedClip`, all tier)
    reading       the joint as read: FEBio's basis from rotation_axis and
                  transverse_axis (a transverse axis along the rotation
                  axis leaves e1 and e2 zero, as in the clip input), the
                  load curve of the rotation, the steps

What the cases found. FEContactPotential::LoadVector assembles with
FEGlobalVector::Assemble(lm, fe), which skips the negative equation number
of a rigid node, so the contact force on a body with unknowns never reaches
the body, while StiffnessMatrix carries the stiffness to it. Without that,
`cp_strip_joined_block` leaves FEBio in the second time step, the first with
contact (5.2e-4 of the largest displacement; one iteration apart in four
time steps). And FEBio's symmetric matrix formats keep one triangle of the
joint's matrix, which is not symmetric: the lower with MKL Pardiso
(CompactSymmMatrix::Assemble), which this code follows
(constraints/rigid_lock.py), the upper with the skyline solver. The joined
block is stored with a non-symmetric matrix, as the clip input has, where
the question does not arise.

Stage b. While the reversed pressure carries the strips through their
flat state (times 0.0115 to 0.0175) the logged values move apart from
FEBio's, up to 6.7e-8 (displacement) and 9.3e-7 (stress) at 0.014 to
0.0145, and come back to 7e-13 by the end of the step. Round-off, made
larger where the nearly flat strips are soft: this code's own runs on CPU
and on a P100 differ by as much there (2e-8 and 3e-7) with the same
iterations. Compared there at SNAP_STATES and SNAP_STRESS.

Tolerances. Measured December 4, 2026, relative to the largest logged
value: joined block 1.5e-12 (displacement) and 7.2e-12 (stress) on CPU, 1.5e-12
and 8.5e-12 on a P100; mini clip a 3.2e-12, 2.3e-12 (the arms) and 2.7e-11 on
CPU, 6.0e-12, 2.3e-12 and 5.7e-11 on a P100. Compared at 1e-10, and the
stress of the strips at 1e-9: in the first time steps, where Broyden takes
11 and 17 iterations and the stress is still small, it moves from run to
run and between devices, up to 1.3e-10 (stage a on a P100, stage b with
the arms turned on CPU, December 4). The
augmentation reports: FEBio prints seven digits; gaps and angles within
5e-7 relative, compared at 1e-6. The relative change of the moment norm is
left out: where the multiplier and the penalty term nearly cancel it is a
ratio of order 1e4 and carries round-off (2.5e-6 apart).
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
from support import (  # noqa: F401  (device for the module)
    DEVICE,
    all_tier,
    comprehensive_tier,
    deterministic_on_gpu,
    setUpModule,
    tearDownModule,
)

from febio_warp.analysis.choices import FEBIO, FEBIO_WARP
from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.constraints.rigid_lock import RigidLockTerm
from febio_warp.constraints.rigid_parts import RigidRevoluteJoint, rigid_locks, rigid_unknowns
from febio_warp.constraints.rigid_revolute import RigidRevoluteJointTerm
from febio_warp.io import read_feb
from febio_warp.output.logdata import log_records, record_values

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
STATES = 1e-10
#: The stress of the strips of the mini clip (see the module text).
STRESS = 1e-9
REPORTS = 1e-6
#: Stage b: the times at which the strips pass through flat, and the
#: tolerances there (see above).
SNAP = (0.0115 - 1e-9, 0.0175 + 1e-9)
SNAP_STATES = 2e-7
SNAP_STRESS = 3e-6

#: FEBio develop's iterations in each time step.
FEBIO_ITERATIONS = {
    "cp_strip_joined_block": [4, 21, 7, 7, 6, 7, 7, 7, 9, 9, 9, 9, 8, 8, 8, 8, 8, 10, 9, 10],
    "mc_clip_a": [11, 17, 9, 6, 7, 7, 7, 7, 6, 4, 4, 4, 2, 3, 2, 2, 2, 2, 2, 2],
    "mc_clip_a_turned": [8, 10, 9, 6, 7, 7, 7, 7, 6, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4],
}
#: Stage b: stage a, then the 20 time steps of the second step.
_STEP_2 = [7, 8, 10, 12, 12, 13, 12, 11, 8, 8, 4, 4, 4, 4, 5, 5, 5, 6, 7, 7]
FEBIO_ITERATIONS["mc_clip_b"] = FEBIO_ITERATIONS["mc_clip_a"] + _STEP_2
FEBIO_ITERATIONS["mc_clip_b_turned"] = FEBIO_ITERATIONS["mc_clip_a_turned"] + _STEP_2
MC_CLIP_B_REPORTS = 86
#: Stage c: stage b, then the third step; with the arms turned by the input
#: FEBio cuts one time step (at 0.028) and takes 21.
FEBIO_ITERATIONS["mc_clip_c"] = FEBIO_ITERATIONS["mc_clip_b"] + [
    8, 8, 9, 8, 11, 20, 6, 6, 5, 7, 12, 7, 7, 10, 11, 9, 11, 6, 5, 5]  # fmt: skip
FEBIO_ITERATIONS["mc_clip_c_turned"] = FEBIO_ITERATIONS["mc_clip_b_turned"] + [
    8, 8, 9, 8, 11, 18, 7, 5, 7, 7, 7, 7, 6, 7, 8, 22, 4, 6, 12, 10, 6]  # fmt: skip
MC_CLIP_C_REPORTS = 130
#: Stage d, at clip density 0.01: its own steps 1 to 3 (the density changes
#: the turning of the arms), then the release; FEBio cuts one step in step 1.
FEBIO_ITERATIONS["mc_clip_d"] = [
    16, 9, 2, 9, 8, 7, 7, 7, 7, 6, 4, 4, 3, 2, 3, 2, 2, 2, 2, 2, 2, 9, 8, 10, 12, 12, 13, 12, 11, 8, 8, 4, 4, 4, 4, 5, 5, 5,
    6, 7, 7, 9, 8, 9, 8, 11, 16, 9, 7, 9, 8, 7, 6, 5, 7, 9, 7, 7, 10, 8,
    7, 9, 3, 6, 4, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 7, 7, 7, 7, 4]  # fmt: skip
MC_CLIP_D_REPORTS = 222

#: FEBio develop's augmentation reports on `mc_clip_a` (its log of
#: December 4, 2026): 46, the first eight as (joint, angle, the moment
#: penalty after it). Each joint's moment penalty is raised three times
#: (auto_penalty: reports 0 to 7), to 7.933467e6; the gap stays zero and the
#: force penalty 5.
MC_CLIP_A_REPORTS = 46
MC_CLIP_A_FIRST = [
    ("Revolute Anterior", 1.586693e-02, 7.933467e02),
    ("Revolute Posterior", 1.586693e-02, 7.933467e02),
    ("Revolute Anterior", 3.869883e-05, 7.933467e02),
    ("Revolute Posterior", 3.869883e-05, 7.933467e02),
    ("Revolute Anterior", 1.669699e-04, 7.933467e04),
    ("Revolute Posterior", 1.669699e-04, 7.933467e04),
    ("Revolute Anterior", 1.238845e-04, 7.933467e06),
    ("Revolute Posterior", 1.238845e-04, 7.933467e06),
]


def run_case(case):
    ref = json.loads((CASES / "febio_dev" / f"{case}.json").read_text())
    model = read_feb(CASES / ref["input"])
    system = build_system(model, device=DEVICE, **FEBIO)
    joints = [t for t in system.all_terms if isinstance(t, RigidLockTerm)]  # joints and locks
    reports = []
    for joint in joints:
        augment = joint.augment

        def logged(state, naug, joint=joint, augment=augment):
            before = len(joint.augment_log)
            converged = augment(state, naug)
            if len(joint.augment_log) > before:  # AUGLAG only, as FEBio's reports
                _, _, gap, _, angle, _ = joint.augment_log[-1]
                reports.append((joint.lock.name, gap, angle, joint.eps, joint.ups))
            return converged

        joint.augment = logged
    results = run(system)
    times = np.array([s.time for s in results.states])
    records = [r for r in log_records(model) if r.file is None and not r.problem]
    out = []
    for r, theirs in zip(records, ref["records"], strict=True):
        at = [int(np.argmin(abs(times - t))) for t in theirs["times"]]
        np.testing.assert_allclose(times[at], theirs["times"], rtol=0, atol=1e-9)
        mine = np.array([record_values(model, r, results.states[k]) for k in at])
        out.append((r.names, np.array(theirs["times"]), mine, np.array(theirs["values"])))
    return system, results, out, reports


class AgainstFEBioDevelop(unittest.TestCase):
    def check(self, case):
        system, results, records, reports = run_case(case)
        self.assertEqual(system.choices["contact"], "febio-dev")
        self.assertEqual([s.iterations for s in results.states[1:]], FEBIO_ITERATIONS[case])
        for names, times, mine, logged in records:
            snap = (
                (times >= SNAP[0]) & (times <= SNAP[1])
                if case[:9] in ("mc_clip_b", "mc_clip_c", "mc_clip_d")
                else times < 0
            )
            loose = SNAP_STRESS if names[0] == "sx" else SNAP_STATES
            with self.subTest(record=";".join(names)):
                scale = abs(logged).max()
                tight = STRESS if names[0] == "sx" and case.startswith("mc_clip") else STATES
                self.assertLessEqual(abs(mine - logged)[~snap].max(), tight * scale)
                if snap.any():
                    self.assertLessEqual(abs(mine - logged)[snap].max(), loose * scale)
        return reports

    @comprehensive_tier("a static run of 20 time steps with contact on a free body; seconds on CPU")
    def test_joined_block(self):
        reports = self.check("cp_strip_joined_block")
        self.assertEqual(reports, [])  # penalty form: no augmentations, as in FEBio's log

    @comprehensive_tier("a dynamic run of 20 time steps, two joints, three contact potentials; seconds on CPU")
    def test_mini_clip_stage_a(self):
        reports = self.check("mc_clip_a")
        self.assertEqual(len(reports), MC_CLIP_A_REPORTS)
        for (name, gap, angle, _eps, ups), (their_name, their_angle, their_ups) in zip(reports, MC_CLIP_A_FIRST):
            with self.subTest(joint=name, angle=their_angle):
                self.assertEqual(name, their_name)
                self.assertEqual(gap, 0.0)
                self.assertLessEqual(abs(angle - their_angle), REPORTS * their_angle)
                self.assertLessEqual(abs(ups - their_ups), REPORTS * their_ups)
        self.assertTrue(all(r[1] < 1e-12 and r[3] == 5.0 for r in reports))
        self.assertTrue(all(abs(r[4] - 7.933467e06) <= REPORTS * 7.933467e06 for r in reports[6:]))

    @comprehensive_tier("the mini clip with the arms turned by the input; seconds on CPU")
    def test_mini_clip_stage_a_turned(self):
        self.check("mc_clip_a_turned")

    @comprehensive_tier("the mini clip through its second step; seconds on CPU")
    def test_mini_clip_stage_b(self):
        reports = self.check("mc_clip_b")
        self.assertEqual(len(reports), MC_CLIP_B_REPORTS)
        self.assertEqual([r[0] for r in reports[:2]], ["Revolute Anterior", "Revolute Posterior"])
        self.assertTrue(all(r[1] < 1e-12 and r[3] == 5.0 for r in reports))
        self.assertTrue(all(abs(r[4] - 7.933467e06) <= REPORTS * 7.933467e06 for r in reports[6:]))

    @comprehensive_tier("the mini clip through its second step, arms turned by the input; seconds on CPU")
    def test_mini_clip_stage_b_turned(self):
        self.check("mc_clip_b_turned")

    @comprehensive_tier("the mini clip through its third step, the grasps; seconds on CPU")
    def test_mini_clip_stage_c(self):
        reports = self.check("mc_clip_c")
        self.assertEqual(len(reports), MC_CLIP_C_REPORTS)
        self.assertTrue(all(r[1] < 1e-12 and r[3] == 5.0 for r in reports))

    @comprehensive_tier("the mini clip through its third step, arms turned by the input; seconds on CPU")
    def test_mini_clip_stage_c_turned(self):
        self.check("mc_clip_c_turned")

    @comprehensive_tier("the mini clip through its fourth step, the release; seconds on CPU")
    def test_mini_clip_stage_d(self):
        reports = self.check("mc_clip_d")
        self.assertEqual(len(reports), MC_CLIP_D_REPORTS)
        self.assertEqual(
            {r[0] for r in reports}, {"Revolute Anterior", "Revolute Posterior", "Lock Anterior", "Lock Posterior"}
        )


#: The stored run of `mc_clip_d` on the preset (make_own_runs.py): the
#: steps before the release, and the release (time above 0.03), and the
#: tolerances in each, relative to the largest value of the record. See the
#: class text.
RELEASE = 0.03 + 1e-9
OWN_BEFORE = 1e-7
OWN_RELEASE = 2e-4


class OnThePreset(unittest.TestCase):
    """`mc_clip_d` with the preset of this code, FEBIO_WARP (the smooth
    contact form, the exact material tangent), against a run of this code
    stored in `febio_warp/mc_clip_d.json` (make_own_runs.py; a Tesla P100,
    cuDSS, December 4, 2026). There is no FEBio reference for the smooth
    form; this holds what it does on the clip (Handoff AA, rung 1).

    What it does. It completes: 83 time steps (FEBio's law: 81), 634
    iterations (533), 230 augmentation reports (222). Both arms grasp, at
    the times of FEBio's law (0.0205 and 0.0225); the anterior arm holds 4
    nodes as on FEBio's law, the posterior 2 against 6. The strips end 20
    percent of the largest displacement away from FEBio's law, a different
    contact model where the strips are soft. At the published clip density,
    1e-7, the smooth form fails early in the release (time 0.0316: a node
    moves more than R_out in one iterate), where FEBio develop fails too;
    this code on FEBio's law completes it there (124 time steps).

    Tolerances. Two P100s took the same counts and agreed to 6e-11 before
    the release and 8e-8 in it; a CPU run took the same counts and agreed
    to 6e-9 before the release and 8.5e-5 in it, where the clip is let go on
    a soft grasp and round-off grows. Compared at 1e-7 and 2e-4, counts
    equal. The release is at a branch point (docs/design/restart.md, section
    13): on a GPU round-off now and then took one time step to 41 iterations
    for 19, so there the test runs with both deterministic modes."""

    @comprehensive_tier("the mini clip through its release on the preset; about 25 s on CPU, 35 s on a GPU")
    @deterministic_on_gpu
    def test_mini_clip_stage_d(self):
        stored = json.loads((CASES / "febio_warp" / "mc_clip_d.json").read_text())
        path = CASES / stored["input"]
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), stored["input_sha256"])
        model = read_feb(path)
        system = build_system(model, device=DEVICE, **FEBIO_WARP)
        self.assertEqual(system.choices["contact"], "smooth")
        # No edge contact in the clip: the preset keeps FEBio's line search.
        self.assertEqual(system.line_search, "febio")
        joints = [t for t in system.all_terms if isinstance(t, RigidLockTerm)]
        results = run(system)
        states = results.states
        self.assertEqual([s.iterations for s in states[1:]], stored["iterations"])
        self.assertEqual(sum(len(j.augment_log) for j in joints), stored["augmentation_reports"])
        for name, counts in stored["attached"].items():
            with self.subTest(interface=name):
                self.assertEqual([s.contact.get(name, {}).get("attached nodes", 0) for s in states], counts)
                self.assertGreater(counts[-1], 0)  # each arm holds its strip
        times = np.array([s.time for s in states])
        np.testing.assert_allclose(times, stored["records"][0]["times"], rtol=0, atol=1e-12)
        release = times > RELEASE
        records = [r for r in log_records(model) if r.file is None and not r.problem]
        for r, theirs in zip(records, stored["records"], strict=True):
            mine = np.array([record_values(model, r, s) for s in states])
            logged = np.array(theirs["values"])
            scale = abs(logged).max()
            with self.subTest(record=";".join(r.names)):
                self.assertLessEqual(abs(mine - logged)[~release].max(), OWN_BEFORE * scale)
                self.assertLessEqual(abs(mine - logged)[release].max(), OWN_RELEASE * scale)


#: The stored run of `mc_clip_chords`, every logged state.
CHORDS_STATES = 1e-8


class MiniClipWithChords(unittest.TestCase):
    """`mc_clip_chords` (generate_clip.py, `chords_clip`): stage d of the mini
    clip (`mc_clip_d`'s procedure, density 0.01) with each strip in contact
    with itself and two chords (linear trusses) from each strip's free edge
    to a fixed papillary tip below the clip, with the preset of this code,
    against a run of this code stored in `febio_warp/mc_clip_chords.json`
    (make_own_runs.py; a Tesla P100, cuDSS, December 4, 2026): counts equal
    (time steps, iterations, augmentation reports, attached nodes per arm in
    every state, each arm holding at the end), every logged value within
    1e-8 of the largest of its record. No FEBio reference (Handoff AA, rung
    2b): leaflet self-contact and chords beside the grasp and the release.

    Two P100s took the same counts and agreed to 3e-11, a CPU run to 5e-10,
    the release included. The chords hang beside the clamped end, where the
    strips move little, and carry little (|sx| below 0.21 kPa over the run,
    in compression as well, which FEBio's linear truss carries)."""

    @comprehensive_tier("the mini clip with chords through its release on the preset; about 15 s on a P100")
    def test_stage_d(self):
        stored = json.loads((CASES / "febio_warp" / "mc_clip_chords.json").read_text())
        path = CASES / stored["input"]
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), stored["input_sha256"])
        model = read_feb(path)
        system = build_system(model, device=DEVICE, **FEBIO_WARP)
        joints = [t for t in system.all_terms if isinstance(t, RigidLockTerm)]
        results = run(system)
        states = results.states
        self.assertEqual([s.iterations for s in states[1:]], stored["iterations"])
        self.assertEqual(sum(len(j.augment_log) for j in joints), stored["augmentation_reports"])
        for name, counts in stored["attached"].items():
            with self.subTest(interface=name):
                self.assertEqual([s.contact.get(name, {}).get("attached nodes", 0) for s in states], counts)
                self.assertGreater(counts[-1], 0)
        np.testing.assert_allclose([s.time for s in states], stored["times"], rtol=0, atol=1e-12)
        records = [r for r in log_records(model) if r.file is None and not r.problem]
        self.assertIn(["sx", "sy", "sz", "sxy", "syz", "sxz"], [r.names for r in records[3:]])  # the chords
        for r, theirs in zip(records, stored["records"], strict=True):
            mine = np.array([record_values(model, r, s) for s in states])
            logged = np.array(theirs["values"])
            with self.subTest(record=";".join(r.names)):
                self.assertLessEqual(abs(mine - logged).max(), CHORDS_STATES * abs(logged).max())


#: The stored run of `mc_clip_valve_b`: its end state, at round-off.
VALVE_END = 1e-10


class ValveSizedClip(unittest.TestCase):
    """`mc_clip_valve_b` (generate_clip.py, `valve_clip`): the mini clip's
    procedure with the clip at the size of the MitraClip G4 NT and strips of
    12 x 12 mm in cells of 0.5 mm, through step 2 (the strips pass the open
    arms), with the preset of this code, against a run of this code stored
    in `febio_warp/mc_clip_valve_b.json` (make_own_runs.py --end-only; a
    Tesla P100, cuDSS, December 4, 2026): the iterations of every time step
    and the augmentation reports equal, the logged records at the end
    within 1e-10 of the largest value. No FEBio reference (Handoff AA, rung 2).

    Two P100s and a CPU run took the same 60 time steps and 474 iterations
    and agreed to 1.3e-15 (displacement) and 1.8e-13 (stress). The anterior
    strip passes into the anterior arm in this step: the published contact
    acts on the inner face of the posterior arm only.

    Why not the later stages. With the grasp (step 3) and the release (step
    4) the run does not reproduce: from one run to the next on one card,
    between cards and on CPU, stage d took 127 to 136 time steps, and once in
    five failed (a node moved more than R_out in one iterate); stage c took
    113 to 115. The strips are inside the arms when the sticky grasps attach,
    and the arms then sweep on through them (gaps of the grasp up to 8 mm),
    a path that round-off decides. With contact on both arms' inner faces
    (clip_contact="arms") stage d failed twice in three runs. Those stages
    are regenerated from generate_clip.py, not stored."""

    @all_tier("a valve-sized clip input of 2,300 shells and rigid parts through two steps; about 20 s on a P100")
    def test_stage_b(self):
        stored = json.loads((CASES / "febio_warp" / "mc_clip_valve_b.json").read_text())
        path = CASES / stored["input"]
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), stored["input_sha256"])
        model = read_feb(path)
        system = build_system(model, device=DEVICE, **FEBIO_WARP)
        joints = [t for t in system.all_terms if isinstance(t, RigidLockTerm)]
        results = run(system)
        states = results.states
        self.assertEqual([s.iterations for s in states[1:]], stored["iterations"])
        self.assertEqual(sum(len(j.augment_log) for j in joints), stored["augmentation_reports"])
        np.testing.assert_allclose([s.time for s in states], stored["times"], rtol=0, atol=1e-12)
        records = [r for r in log_records(model) if r.file is None and not r.problem]
        for r, theirs in zip(records, stored["records"], strict=True):
            mine = np.array(record_values(model, r, states[-1]))
            logged = np.array(theirs["values"][-1])
            with self.subTest(record=";".join(r.names)):
                self.assertLessEqual(abs(mine - logged).max(), VALVE_END * abs(logged).max())


class Reading(unittest.TestCase):
    def test_the_joints_of_the_mini_clip(self):
        model = read_feb(CASES / "inputs" / "mc_clip_a.feb")
        joints = rigid_locks(model)
        self.assertEqual([j.name for j in joints], ["Revolute Anterior", "Revolute Posterior"])
        self.assertTrue(all(isinstance(j, RigidRevoluteJoint) for j in joints))
        anterior, posterior = joints
        self.assertEqual((anterior.body_a, anterior.body_b), ("Clip-Anterior", "Clip-Base"))
        self.assertTrue(anterior.prescribed_rotation)
        self.assertEqual((anterior.rotation, posterior.rotation), (1.22173, -1.22173))
        self.assertEqual(anterior.rotation_lc, 1)
        self.assertEqual((anterior.laugon, anterior.force_penalty, anterior.auto_penalty), (1, 5.0, True))
        self.assertIsNone(anterior.steps)
        # rotation_axis and transverse_axis are both x in the input: FEBio's
        # e2 = unit(e0 x e1) is zero (vec3d::unit leaves it), and so is e1.
        np.testing.assert_array_equal(anterior.axes, [[1, 0, 0], [0, 0, 0], [0, 0, 0]])
        np.testing.assert_array_equal(anterior.origin, [-1.0, 0.4, -3.0])
        self.assertEqual(set(rigid_unknowns(model)), {"Clip-Anterior", "Clip-Posterior", "Clip-Base"})

    def test_defaults_and_basis(self):
        """FERigidRevoluteJoint's defaults: AUGLAG, rotation_axis (0, 0, 1),
        transverse_axis (1, 0, 0), penalties 1, no prescribed rotation."""
        model = read_feb(CASES / "inputs" / "bk_rigid_lid_joint.feb")
        hinge = next(
            c for r in model.other_sections if r.tag == "Rigid" for c in r.children if c.tag == "rigid_connector"
        )
        hinge.children = [c for c in hinge.children if c.tag in ("body_a", "body_b")]
        (joint,) = rigid_locks(model)
        self.assertEqual((joint.laugon, joint.force_penalty, joint.moment_penalty), (1, 1.0, 1.0))
        self.assertFalse(joint.prescribed_rotation)
        np.testing.assert_allclose(joint.axes, [[0, 0, 1], [1, 0, 0], [0, 1, 0]], atol=0)
        report = inspect_model(model)
        self.assertIn("augmented Lagrangian: holds the axis,", report.table())

    def test_the_rotation_on_its_load_curve(self):
        """theta(t) = rotation times its curve: 0 to 1 by 0.01, held."""
        model = read_feb(CASES / "inputs" / "mc_clip_a.feb")
        system = build_system(model, device="cpu", **FEBIO)
        anterior = next(t for t in system.all_terms if isinstance(t, RigidRevoluteJointTerm))
        self.assertAlmostEqual(anterior.angle(0.005), 0.5 * 1.22173, places=12)
        self.assertAlmostEqual(anterior.angle(0.02), 1.22173, places=12)


if __name__ == "__main__":
    unittest.main()
