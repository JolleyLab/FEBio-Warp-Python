# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The rigid outputs that lean on the time step before (output/rigid_data.py):
velocities, accelerations, Euler angles, and the last force of a connector.

They advance at every converged time step, output or not, start afresh with
each run, and go on over a restart, whatever the output levels.

The right values are worked out here from the load curve. FEBio updates a body
by Newmark's rule in every time step, also one the input moves
(FERigidSolverNew::UpdateRigidBodies), from rest at its center; with beta 1/4
and gamma 1/2, v_n = 2 (x_n - x_(n-1)) / dt - v_(n-1). So a lid moved at 0.1
per unit time has the reported velocity 0.2, 0, 0.2, 0, ... FEBio develop
(a2a2bdac) logs these values for `rn_grab_moved_dynamic`, whose lid the tests
use, and the center of the body at time zero under a curve that is not zero
there. tests/test_clip_outputs.py compares whole runs with FEBio's files.
"""

import json
import pathlib
import tempfile
import unittest
import warnings

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

try:
    import warp as wp

    wp.config.quiet = True
    HAVE_WARP = True
except ImportError:
    HAVE_WARP = False

INPUTS = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems" / "inputs"
#: An output that asks for the velocity of a rigid body, and for its reaction.
ASKED = '<var type="rigid velocity"/><var type="rigid force"/></plotfile>'
LAST_ONLY = "<plot_level>PLOT_FINAL</plot_level><output_level>OUTPUT_FINAL</output_level>"


def build(case, *changes):
    """The system of an input, each (old, new) of `changes` made wherever it stands."""
    from febio_warp.analysis.steps import build_system
    from febio_warp.io import read_feb_string

    text = (INPUTS / f"{case}.feb").read_text()
    for old, new in changes:
        assert old in text, old
        text = text.replace(old, new)
    return build_system(read_feb_string(text), device=DEVICE)


def lid(*changes):
    """A lid that the input moves by 0.1 t in x and turns by 0.15 t about z,
    in ten dynamic time steps of 0.2."""
    return build("rn_grab_moved_dynamic", ("</plotfile>", ASKED), *changes)


def newmark(x, times, v=0.0, a=0.0):
    """[(velocity, acceleration)] at `times`, from v and a at the first, of a body at x[n]."""
    out = [(v, a)]
    for n in range(1, len(times)):
        dt = times[n] - times[n - 1]
        new = 2.0 * (x[n] - x[n - 1]) / dt - v
        a = 2.0 * (new - v) / dt - a
        v = new
        out.append((v, a))
    return out


@unittest.skipUnless(HAVE_WARP, "Warp is not installed (pip install 'febio_warp[warp]')")
class RigidOutputEveryStep(unittest.TestCase):
    TIMES = np.linspace(0.0, 2.0, 11)

    def check(self, results, times=TIMES, x=None):
        """Every state of `results` against Newmark's rule over the time steps `times`."""
        right = newmark(0.1 * times if x is None else x, times)
        self.assertTrue(results.states)
        for s in results.states:
            v, a = right[int(np.argmin(abs(times - s.time)))]
            values = s.rigid["lid"]
            self.assertAlmostEqual(values["velocity"][0], v, delta=1e-10, msg=f"velocity, time {s.time:g}")
            self.assertAlmostEqual(values["acceleration"][0], a, delta=1e-9, msg=f"acceleration, time {s.time:g}")

    def test_every_time_step_and_its_record(self):
        """One run of a moved body, all states or the last alone in the output;
        the record of each State is that of its own time step."""
        from febio_warp.analysis.steps import run

        right = newmark(0.1 * self.TIMES, self.TIMES)
        for levels, count in (("", 11), (LAST_ONLY, 2)):
            with self.subTest(levels=levels):
                results, states = run(lid(("<time_steps>", levels + "<time_steps>")), keep_states=True)
                self.assertEqual(len(results.states), count)  # time zero is always plotted
                self.check(results)
                for state, (v, a) in zip(states, right, strict=True):
                    kept = state.restart.rigid_outputs["body lid"]
                    self.assertAlmostEqual(kept[7], v, delta=1e-10, msg=f"velocity, time {state.time:g}")
                    self.assertAlmostEqual(kept[10], a, delta=1e-9, msg=f"acceleration, time {state.time:g}")

    def test_continued_and_run_again(self):
        """Continued on the system that ran and from a file; then a second run."""
        from febio_warp.analysis.steps import run
        from febio_warp.io.state_file import read_state, write_state

        system, other = lid(), lid()
        _, states = run(system, keep_states=True)
        self.check(run(system, start=states[3]))
        with tempfile.TemporaryDirectory() as tmp:
            path = write_state(pathlib.Path(tmp) / "state.npz", states[3], system)
            self.check(run(other, start=read_state(path, other)))
        self.check(run(system))

    def test_a_failed_attempt_does_not_count(self):
        from febio_warp.analysis.steps import run
        from febio_warp.solvers.nonlinear.newton import Fault

        stepper = (
            '<time_stepper type="default"><max_retries>5</max_retries><opt_iter>100</opt_iter><dtmin>0.01</dtmin>'
            "<dtmax>0.2</dtmax><aggressiveness>0</aggressiveness><cutback>0.5</cutback></time_stepper>"
        )
        # The nodes the lid takes in step 2 give Newton iterations to fail after.
        system = lid(('<solver type="solid">', stepper + '<solver type="solid">'))
        system.fault = Fault(attempt=7, iteration=1)
        results = run(system)
        self.assertTrue(system.fault.fired)
        self.assertEqual(sum(c.retries for c in results.counts), 1)
        times = np.array([s.time for s in results.states])
        self.assertLess(np.diff(times).min(), 0.15)
        self.check(results, times)

    def test_a_load_curve_edited_between_two_runs(self):
        """The body goes on from where it was, not from where the new curve would have had it."""
        from febio_warp.analysis.steps import run

        system = lid()
        _, states = run(system, keep_states=True)
        system.model.load_controller(1).points = np.array([[0.0, 0.0], [2.0, 1.6]])
        x = np.where(self.TIMES < 0.7, 0.1, 0.08) * self.TIMES
        self.check(run(system, start=states[3]), x=x)

    def test_a_load_curve_that_is_not_zero_at_time_zero(self):
        """At time zero the body is at its center, as its nodes are (m_rt = m_r0)."""
        from febio_warp.analysis.steps import run

        results = run(lid(("<pt>0,0</pt>\n\t\t\t\t<pt>2,2</pt>", "<pt>0,1</pt>\n\t\t\t\t<pt>2,2</pt>")))
        first, second = (s.rigid["lid"]["position"][0] for s in results.states[:2])
        self.assertAlmostEqual(second - first, 0.11, delta=1e-12)
        x = 0.1 + 0.05 * self.TIMES
        x[0] = 0.0
        self.check(results, x=x)

    def test_euler_angles_keep_their_turns(self):
        """The lid alone, turned by 2.2 t: past pi at 1.43, continued on a new system from 1.6."""
        from febio_warp.analysis.steps import run

        tie = '<bc name="tie" node_set="top" type="rigid">\n\t\t\t<rb>lid</rb>\n\t\t</bc>'
        changes = (('<value lc="1">0.15</value>', '<value lc="1">2.2</value>'), (tie, ""))
        _, states = run(lid(*changes), keep_states=True)
        for s in run(lid(*changes), start=states[8]).states:
            self.assertAlmostEqual(s.rigid["lid"]["Euler angle"][2], 2.2 * s.time, delta=1e-10)

    def test_equilibrate_dynamic(self):
        """`equilibrate` takes time steps, which count: the lid, then a run from the State it returns."""
        from febio_warp.analysis.restart import equilibrate
        from febio_warp.analysis.steps import run

        system = lid()
        _, states = run(system, keep_states=True)
        # A large tolerance, for two time steps: the run goes on after them.
        after, info = equilibrate(system, states[2], method="dynamic", rest_tol=0.5)
        self.assertEqual(info["time_steps"], 2)
        self.check(run(system, start=after))

    def test_equilibrate_static_is_no_time_step(self):
        """A softer block: the lid, which has unknowns, moves at the same time.
        The next time step starts at its new place, with the velocity it had."""
        from febio_warp.analysis.restart import equilibrate
        from febio_warp.analysis.steps import run

        static = ("<analysis>DYNAMIC</analysis>", "<analysis>STATIC</analysis>")
        system = build("rb_lid_static_dynamic", ("</plotfile>", ASKED), static)
        results, states = run(system, keep_states=True)
        before = results.states[7].rigid["lid"]
        system.parameters()["Part1.material"].assign(np.array([[0.8, 0.3]]))  # E, v
        after, _ = equilibrate(system, states[7])
        kept = after.restart.rigid_outputs["body lid"]
        self.assertGreater(abs(kept[0] - before["position"][0]), 1e-3)
        np.testing.assert_allclose(kept[7:10], before["velocity"], rtol=0, atol=1e-12)
        first = run(system, start=after).states[0]
        moved = first.rigid["lid"]["position"][0] - kept[0]
        v = 2.0 * moved / (first.time - after.time) - before["velocity"][0]
        self.assertAlmostEqual(first.rigid["lid"]["velocity"][0], v, delta=1e-10)

    def test_a_state_without_the_values(self):
        """An older file is read; the run warns, starts the lid from rest, and
        has the velocity of a body with unknowns in a dynamic step from the State."""
        from febio_warp.analysis.steps import run
        from febio_warp.io.state_file import read_state, write_state

        for system, name in ((lid(), "lid"), (build("rb_spin_initial", ("</plotfile>", ASKED)), "body")):
            with self.subTest(body=name), tempfile.TemporaryDirectory() as tmp:
                full, states = run(system, keep_states=True)
                path = write_state(pathlib.Path(tmp) / "state.npz", states[3], system)
                with np.load(path) as file:
                    arrays = {k: file[k] for k in file.files if not k.startswith("rigid_output")}
                meta = json.loads(str(arrays.pop("meta")))
                del meta["restart"]["rigid_outputs"]
                np.savez(path, meta=np.array(json.dumps(meta)), **arrays)
                with self.assertWarnsRegex(UserWarning, f"no rigid outputs of '{name}'"):
                    part = run(system, start=read_state(path, system))
                one, other = full.states[4], part.states[0]
                np.testing.assert_allclose(other.displacement, one.displacement, rtol=0, atol=1e-9)
                right = one.rigid[name]["velocity"] if name == "body" else [2.0 * 0.02 / 0.2, 0.0, 0.0]
                np.testing.assert_allclose(other.rigid[name]["velocity"], right, rtol=0, atol=1e-9)

    def test_output_that_asks_after_a_run(self):
        """The output may be edited between two runs; the reaction is then taken too."""
        from febio_warp.analysis.steps import run

        case = "rb_lid_static_dynamic"
        asks = build(case, ("</plotfile>", ASKED))
        system = build(case)
        self.assertFalse(run(system).states[3].rigid)
        system.model.output = asks.model.output
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            for one, other in zip(run(asks).states, run(system).states, strict=True):
                for key in ("velocity", "force"):
                    np.testing.assert_allclose(other.rigid["lid"][key], one.rigid["lid"][key], rtol=0, atol=1e-9)

    def test_the_last_force_of_a_connector(self):
        """A lock of step 2 has no force in step 1, in a second run too
        (FERigidLock::Reset), and keeps its last one after its step, over a
        restart too (FERigidConnector::Serialize)."""
        from febio_warp.analysis.steps import run

        text = (INPUTS / "ou_rigid_lock.feb").read_text()
        control = text[text.rindex("<Control>") : text.rindex("</Control>")].replace(">10<", ">2<") + "</Control>"
        dofs = "".join(f"<{c}_dof>1</{c}_dof>" for c in ("Rx", "Ry", "Rz", "Ru", "Rv", "Rw"))
        fixed = lambda name: f'<rigid_bc name="{name} fixed" type="rigid_fixed"><rb>{name}</rb>{dofs}</rigid_bc>'
        third = f'<step id="3" name="after">{control}<Rigid>{fixed("arm")}{fixed("base")}</Rigid></step></Step>'
        system = build("ou_rigid_lock", ("</Step>", third))
        full, states = run(system, keep_states=True)
        last = full.states[15].connectors[0]
        self.assertGreater(abs(last["force"]).max(), 0.1)
        part = run(system, start=states[16])
        for key in ("force", "moment"):
            np.testing.assert_array_equal(part.states[0].connectors[0][key], last[key])
        again = run(system)
        for key in ("force", "moment"):
            self.assertFalse(again.states[2].connectors[0][key].any(), key)


if __name__ == "__main__":
    unittest.main()
