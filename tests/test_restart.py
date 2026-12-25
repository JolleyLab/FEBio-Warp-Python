# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Starting a run from a given state (docs/design/restart.md).

DRAFT (restart, November 2026).

    A run stopped at a kept State and continued
        The states that follow must be those of the uninterrupted run. No
        FEBio reference is needed for that: the agreement of the
        uninterrupted run with FEBio is held by the tests of each case.
        Continued on the system that made the State (which has run to the
        end since, so its terms are at the end state) and, through a state
        file, on a system that has not run.
    The cases (references/small_problems, generated inputs)
        bk_two_step_contact    two static steps, a contact potential declared
                               in the second
        bk_rigid_lid_moved     four static steps, a rigid body the input moves
        sh_two_step_pressure   a static step, then a dynamic one
        bk_mass_damping        a dynamic step with mass damping
        sh_self_contact_fold   self-contact
        st_block_snap_in_step  sticky contact declared in the second step: the
                               term with history
        ch_truss_chords        trusses
        ch_spring_chords       springs
        bm_cantilever_3d       beams: history at the integration points
        bm_spun_arm            beams in a dynamic step
        bk_normal_displacement_tube  a `relative` condition declared in step 2
        vl_fold_truss_chords   dynamic: a shell, truss chords, contact, pressure
    With full Newton, which these inputs ask for (max_ups 0), a continued run
    makes the calls of the uninterrupted one in the same order, so the two
    agree to round-off; the tolerance leaves room for sums taken in another
    order on a device.
"""

import copy
import pathlib
import tempfile
import unittest

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, run
from febio_warp.assembly.system import State
from febio_warp.io import read_feb
from febio_warp.io.state_file import read_state, write_state
from febio_warp.model import Record

wp.config.quiet = True

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems" / "inputs"
CUDA = DEVICE.startswith("cuda")

# A continued run against the uninterrupted one, each quantity relative to
# its largest value over the run. The same calls are made in the same order,
# so the difference is round-off; on a device sums over elements are
# accumulated atomically, so the last bits can move from run to run.
SAME = 1e-9
# Newton iterations of a continued run against those of the same time steps
# of the uninterrupted run: the same on the CPU; on a device an iteration
# count can move by one where a convergence test is met by a small margin.
COUNT = 1 if CUDA else 0


def read(case, steps=None):
    model = read_feb(CASES / f"{case}.feb")
    for step, n in zip(model.steps, steps or []):
        step.control.set("time_steps", n)
    return model


def with_time_stepper(model, must_points=None, extend="CONSTANT"):
    """An automatic time stepper on every step, with step sizes that follow
    the iteration counts; with must points, a load curve on dtmax and states
    kept at must points only."""
    for step in model.steps:
        dt = float(step.control.get("step_size"))
        stepper = Record("time_stepper", {"type": "default"})
        stepper.set("max_retries", 5)
        stepper.set("opt_iter", 4)
        stepper.set("dtmin", dt / 4)
        stepper.set("dtmax", 3 * dt)
        if must_points is not None:
            curve = copy.deepcopy(model.load_controllers[0])
            curve.id = 1 + max(lc.id for lc in model.load_controllers)
            curve.points = np.array([[t, 3 * dt] for t in must_points])
            curve.params.set("extend", extend)
            model.load_controllers.append(curve)
            stepper.child("dtmax").attrs["lc"] = str(curve.id)
            step.control.set("plot_level", "PLOT_MUST_POINTS")
        step.control.children.append(stepper)
    return model


class Continued(unittest.TestCase):
    def compare(self, full, continued, k, msg, adaptive=False):
        """The Results of a run continued from kept state k against those of
        the uninterrupted run. Each quantity is compared relative to its
        largest value over the run.

        adaptive: the step sizes follow the iteration counts. On a device a
        count can move by one from run to run, and the time steps after it
        are then other time steps; the comparison stops at the first state
        whose count differs (its own time and values were decided before).
        """
        expected = full.states[k + 1 :]
        follow = adaptive and CUDA
        if not follow:
            self.assertEqual(len(continued.states), len(expected), msg=msg)

        def largest(values):
            return max(max((np.abs(v).max() for v in values if v is not None), default=0.0), 1e-300)

        scale = {
            "displacement": largest(s.displacement for s in full.states),
            "reaction_force": largest(s.reaction_force for s in full.states),
            "velocity": largest(s.velocity for s in full.states),
            "stress": largest(v for s in full.states for v in s.stress.values()),
        }
        for a, b in zip(continued.states, expected):
            self.assertAlmostEqual(a.time, b.time, delta=1e-12 * max(abs(b.time), 1.0), msg=msg)
            if not follow:
                self.assertEqual(a.time_step, b.time_step, msg=msg)
            self.assertLessEqual(abs(a.iterations - b.iterations), COUNT, msg=msg)
            for name in ("displacement", "reaction_force", "velocity"):
                if getattr(b, name) is not None:
                    np.testing.assert_allclose(
                        getattr(a, name), getattr(b, name), atol=SAME * scale[name], rtol=0.0, err_msg=f"{msg}: {name}"
                    )
            for name, stress in b.stress.items():
                np.testing.assert_allclose(a.stress[name], stress, atol=SAME * scale["stress"], rtol=0.0, err_msg=msg)
            if follow and a.iterations != b.iterations:
                break

    def check(self, model, starts=None, adaptive=False, **choices):
        """Run, then continue from kept states: on the same system, and
        through a file on a system that has not run."""
        system = build_system(copy.deepcopy(model), device=DEVICE, **choices)
        full, states = run(system, keep_states=True)
        self.assertEqual(len(states), len(full.states))
        last = len(states) - 1
        for k in starts if starts is not None else sorted({0, 1, last // 2, last - 1}):
            continued, kept = run(system, keep_states=True, start=states[k])
            self.compare(full, continued, k, f"from state {k}, the same system", adaptive)
            self.assertEqual(len(kept), len(continued.states))
            with tempfile.TemporaryDirectory() as folder:
                path = pathlib.Path(folder) / "state.npz"
                write_state(path, states[k], system)
                fresh = build_system(copy.deepcopy(model), device=DEVICE, **choices)
                again = run(fresh, start=read_state(path, fresh))
                self.compare(full, again, k, f"from state {k}, through a file", adaptive)
        # From the last state there is nothing left to do.
        self.assertEqual(run(system, start=states[last]).states, [])
        return system, full, states

    def test_static_steps_with_contact_in_the_second(self):
        # State 8 is the end of step 1: the continuation enters step 2,
        # which activates the interface.
        self.check(read("bk_two_step_contact"), starts=(0, 3, 8, 9, 15))

    def test_static_steps_with_a_rigid_body_the_input_moves(self):
        self.check(read("bk_rigid_lid_moved"), starts=(0, 2, 5, 12))

    def test_a_dynamic_step_after_a_static_one(self):
        # State 5 ends the static step: the dynamic step then starts from
        # rest (enter_step), as in the run. State 9 is inside it.
        self.check(read("sh_two_step_pressure", steps=(5, 8)), starts=(2, 5, 9))

    def test_a_dynamic_step_with_mass_damping(self):
        _, _, states = self.check(read("bk_mass_damping", steps=(12,)), starts=(0, 1, 7))
        self.assertIsNotNone(states[7].v)

    def test_self_contact(self):
        self.check(read("sh_self_contact_fold"), starts=(20,))

    def test_sticky_contact_declared_in_a_step(self):
        # The term with history. From state 4 the interface is not active
        # yet and must attach in step 2 as it did in the run, although the
        # system has since run to the end with nodes attached; from state
        # 14 the attachments of that state are put back.
        system, _, states = self.check(read("st_block_snap_in_step"), starts=(4, 10, 14))
        (sticky,) = [t for t in system.all_terms if type(t).__name__ == "Sticky"]
        self.assertNotIn(sticky.name, states[4].restart.terms)
        self.assertGreater(int((states[14].restart.terms[sticky.name]["facet"] >= 0).sum()), 0)

    def test_a_second_run_of_a_system_with_sticky_contact(self):
        # A run from the start does not begin with the attachments the last
        # run of the system ended with: after a parameter change, a second
        # run of a system equals the run of a new system with that change.
        # (Without the reset in `run` the two end 2e-3 apart.)
        system = build_system(read("st_block_on_slab"), device=DEVICE)
        run(system)
        fresh = build_system(read("st_block_on_slab"), device=DEVICE)
        for each in (system, fresh):
            penalty = each.parameters()["hold.penalty"]
            penalty.assign(0.5 * penalty.numpy())
        self.compare(run(fresh), run(system), -1, "the second run")

    def test_trusses(self):
        self.check(read("ch_truss_chords"), starts=(4,))

    def test_springs(self):
        self.check(read("ch_spring_chords"), starts=(4,))

    def test_beams(self):
        # The rotation of a cross section is history at the integration
        # points, and a node that has turned past 2 pi starts a time step
        # from its folded total (State.rotation_total): both must come
        # with the state.
        self.check(read("bm_cantilever_3d"), starts=(0, 4, 8))

    def test_beams_in_a_dynamic_step(self):
        # And the rotation a node has turned by in the time step, from
        # which its angular velocity follows.
        self.check(read("bm_spun_arm", steps=(24,)), starts=(1, 11))

    def test_a_relative_condition_declared_in_a_step(self):
        # The `normal displacement` of step 2 has `relative`: it adds to
        # the displacements its nodes had where step 2 started. State 5 is
        # the end of step 1, so a run from it enters step 2 and takes the
        # offsets itself; from states 6 and 8 they must come with the state.
        self.check(read("bk_normal_displacement_tube"), starts=(2, 5, 6, 8))

    def test_a_dynamic_fold_with_truss_chords_and_contact(self):
        self.check(read("vl_fold_truss_chords", steps=(16,)), starts=(9,))

    def test_an_automatic_time_stepper(self):
        # The step sizes follow the iteration counts, so the times of the
        # continued run are right only if the controller's values and the
        # iterations of the last time step are carried.
        model = with_time_stepper(read("sh_two_step_pressure", steps=(5, 8)))
        _, full, _ = self.check(model, adaptive=True)
        steps = np.diff([s.time for s in full.states])
        self.assertGreater(steps.max() / steps.min(), 1.5, msg="the case must vary its step size")

    def test_must_points(self):
        model = with_time_stepper(read("bk_two_step_contact"), must_points=(0.15, 0.4, 0.55, 0.8, 1.0))
        _, full, _ = self.check(model, starts=(0, 1, 2, 3), adaptive=True)
        np.testing.assert_allclose([s.time for s in full.states], [0.0, 0.15, 0.4, 0.55, 0.8, 1.0], rtol=1e-12)

    def test_must_points_that_repeat(self):
        # 0.4, 0.55, then the second pass from 0.8 on: its offset is carried.
        model = with_time_stepper(read("bk_two_step_contact"), must_points=(0.25, 0.4), extend="REPEAT")
        _, full, _ = self.check(model, starts=(0, 1, 2, 3), adaptive=True)
        np.testing.assert_allclose([s.time for s in full.states], [0.0, 0.25, 0.4, 0.65, 0.8], rtol=1e-12)

    def test_the_strategy_of_the_input(self):
        # With BFGS the continued run reforms at its first time step, where
        # the run may have kept its factors and updates (FEBio's restart
        # does the same by our reading). The states agree within the
        # convergence tolerance of the input, not to round-off.
        model = read("sh_two_step_pressure", steps=(5, 8))
        system = build_system(model, device=DEVICE, nonlinear="input")
        full, states = run(system, keep_states=True)
        continued = run(system, start=states[9])
        self.assertEqual(len(continued.states), len(full.states) - 10)
        dtol = float(model.steps[1].control.child("solver").get("dtol", 1e-3))
        a, b = continued.states[-1].displacement, full.states[-1].displacement
        self.assertLess(np.linalg.norm(a - b), 10 * dtol * np.linalg.norm(b))


class Refused(unittest.TestCase):
    def test_a_state_that_cannot_start_a_run(self):
        system = build_system(read("ch_truss_chords"), device=DEVICE)
        _, states = run(system, keep_states=True)
        with self.assertRaisesRegex(ValueError, "no restart record"):
            run(system, start=State(states[3].time, states[3].u))
        other = build_system(read("ch_spring_chords"), device=DEVICE)
        _, others = run(build_system(read("bk_two_step_contact"), device=DEVICE), keep_states=True)
        with self.assertRaisesRegex(ValueError, "entries"):
            run(other, start=others[2])
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "state.npz"
            write_state(path, others[2])
            with self.assertRaisesRegex(ValueError, "entries"):
                read_state(path, other)
            np.savez(path, u=np.zeros((3, 3)))
            with self.assertRaisesRegex(ValueError, "not a febio-warp state file"):
                read_state(path, other)


if __name__ == "__main__":
    unittest.main()
