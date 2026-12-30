# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""What a run hands back (docs/design/run_path.md, section 3; docs/design/
restart.md, section 11): the counts of every analysis step, each converged
State through a callback, and on every exit that is not a normal end the
last converged State, so that nothing downstream reads a traceback or the
log's text.

    Counts                 `Results.counts` against the log of the same run
    OnState                the callback's States against the kept ones, and
                           a restart record at every converged time step
                           with PLOT_MUST_POINTS (D5 of Handoff BG)
    NoStateList            without keep_states the run holds the last
                           converged State and no list of them (D6)
    HandBack               a run failed in its second step, and one
                           interrupted by the callback: the State handed
                           back equals the same run's kept State, and a run
                           started from it reaches the end
    CommandLine            D10: on any exit that is not a normal end the
                           command line writes the plot file, the log data
                           and `<output stem>.failed.npz`, and says so in
                           one line; a termination signal is an interrupt
    AtRest                 the message for a time step at rest whose
                           relative tests cannot be met

The failures are made on request (solvers/nonlinear/newton.py, `Fault`), or
by a callback that raises.
"""

import copy
import gc
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
import weakref
from unittest import mock

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis import steps
from febio_warp.analysis.steps import build_system, run
from febio_warp.assembly.system import SolveError
from febio_warp.io import read_feb, read_feb_string
from febio_warp.model import Record
from febio_warp.solvers.nonlinear.newton import Fault

wp.config.quiet = True

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems" / "inputs"
#: A static step of 5 time steps, then a dynamic one of 20.
CASE = "bk_two_step_fix"
#: A State handed back against the kept State of the same run.
SAME = 1e-12
CUDA = DEVICE.startswith("cuda")


def with_time_stepper(model):
    """A time stepper with five retries on every step, as tests/test_retry_path.py
    gives one."""
    for step in model.steps:
        dt = float(step.control.get("step_size", 0.1))
        stepper = Record("time_stepper", {"type": "default"})
        stepper.set("max_retries", 5)
        stepper.set("opt_iter", 10)
        stepper.set("dtmin", dt / 100)
        stepper.set("dtmax", dt)
        step.control.children.append(stepper)
    return model


#: Must points of the case of tests/test_restart.py, `test_must_points`.
MUST = (0.15, 0.4, 0.55, 0.8, 1.0)


def model(must_points=False):
    if must_points:
        from test_restart import read
        from test_restart import with_time_stepper as stepper

        return stepper(read("bk_two_step_contact"), must_points=MUST)
    return with_time_stepper(read_feb(CASES / f"{CASE}.feb"))


def system_of(m, fault=None):
    system = build_system(copy.deepcopy(m), device=DEVICE)
    system.fault = fault
    return system


def allclose(a, b, scale):
    np.testing.assert_allclose(a, b, rtol=0, atol=SAME * max(scale, 1.0))


def first_attempt_of_step(m, index):
    """The attempt (counted over the run) of the first time step of step `index`."""
    messages = []
    run(system_of(m), log=messages.append)
    attempts = 0
    for line in messages:
        if line.startswith(f"step {m.steps[index].id} starts"):
            return attempts + 1
        if line.startswith("converged at") or "retrying" in line:
            attempts += 1
    raise AssertionError("no such step")


class Counts(unittest.TestCase):
    """`Results.counts`: per analysis step, the time steps, the Newton
    iterations of every attempt (FEBio's total, FEAnalysis::Solve) and the
    retried time steps, against the log of the same run."""

    def test_counts_against_the_log(self):
        m = model()
        messages = []
        # A failed attempt in the first step, after two iterations: one retry.
        results = run(system_of(m, Fault(attempt=3, iteration=2)), log=messages.append)
        per_step = []
        for line in messages:
            if not per_step or re.match(r"step \S+ starts", line):
                per_step.append({"time_steps": 0, "iterations": 0, "retries": 0})
            if line.startswith("converged at"):
                per_step[-1]["time_steps"] += 1
            elif re.match(r"\s+time \S+ iteration \d+:", line):
                per_step[-1]["iterations"] += 1
            elif "retrying with dt" in line:
                per_step[-1]["retries"] += 1
        counted = [
            {"time_steps": c.time_steps, "iterations": c.iterations, "retries": c.retries} for c in results.counts
        ]
        self.assertEqual(counted, per_step)
        self.assertEqual([c.step for c in results.counts], [s.id for s in m.steps])
        self.assertEqual(per_step[0]["retries"], 1)
        self.assertEqual(sum(c.time_steps for c in results.counts), len(results.iterations))


class OnState(unittest.TestCase):
    def test_the_callback_sees_the_kept_states(self):
        m = model()
        seen = []
        _, kept = run(system_of(m), keep_states=True, on_state=seen.append)
        self.assertEqual(len(seen), len(kept))
        for a, b in zip(seen, kept):
            self.assertIs(a, b)
            self.assertIsNotNone(a.restart)

    def test_every_converged_time_step_has_a_record_at_must_points(self):
        """D5: with PLOT_MUST_POINTS the record was made at must points only."""
        m = model(must_points=True)
        seen = []
        results, kept = run(system_of(m), keep_states=True, on_state=seen.append)
        # One call for the state at time zero and one per converged time step.
        self.assertEqual(len(seen), 1 + len(results.iterations))
        self.assertTrue(all(s.restart is not None for s in seen))
        # The kept list is as before: the state at time zero and the must points.
        self.assertLess(len(kept), len(seen))
        self.assertTrue(all(any(k is s for s in seen) for k in kept))

    def test_the_last_state_of_a_failed_run_has_a_record_at_must_points(self):
        """D5: a failure just after a time step that is not a must point."""
        m = model(must_points=True)
        messages, times = [], []
        run(system_of(m), log=messages.append, on_state=lambda s: times.append(s.time))
        # The first converged time step that is not a must point, and the
        # attempt after it.
        attempts, after = 0, None
        for line in messages:
            if line.startswith("converged at") or "retrying" in line:
                attempts += 1
            if line.startswith("converged at"):
                time = float(line.split()[3])
                if min(abs(time - t) for t in MUST) > 1e-9:
                    after = time
                    break
        self.assertIsNotNone(after)
        for step in m.steps:
            step.control.child("time_stepper").set("max_retries", 0)
        with self.assertRaises(SolveError) as caught:
            run(system_of(m, Fault(attempt=attempts + 1)))
        state = caught.exception.state
        self.assertAlmostEqual(state.time, after, delta=1e-12)
        self.assertIsNotNone(state.restart)


class NoStateList(unittest.TestCase):
    """D6: every converged State was appended to a list whether or not
    keep_states was set. Counted by the States alive at each time step,
    found through weak references to what each attempt returns."""

    def alive_during(self, keep_states):
        alive, counts = [], []
        real = steps.solve_step

        def solve_step(*args, **kwargs):
            gc.collect()
            counts.append(sum(r() is not None for r in alive))
            state, iterations = real(*args, **kwargs)
            alive.append(weakref.ref(state))
            return state, iterations

        with mock.patch.object(steps, "solve_step", solve_step):
            out = run(system_of(model()), keep_states=keep_states)
        return counts, out

    def test_without_keep_states_no_list_is_held(self):
        counts, _ = self.alive_during(False)
        self.assertGreater(len(counts), 20)
        # The last converged State, and the one before it that the record of
        # a dynamic step's first State may still reach.
        self.assertLessEqual(max(counts), 2)

    def test_with_keep_states_every_state_is_held(self):
        counts, (_, kept) = self.alive_during(True)
        self.assertEqual(counts[-1], len(counts) - 1)
        self.assertEqual(len(kept), len(counts) + 1)

    @unittest.skipUnless(CUDA, "device memory is measured on a CUDA device")
    def test_device_memory_of_a_long_run(self):
        """The memory a run holds at its end, with and without keep_states,
        on `bk_mass_damping` (200 dynamic time steps of one hex8)."""
        m = read_feb(CASES / "bk_mass_damping.feb")
        used = {}
        for keep in (False, True):
            gc.collect()
            device = wp.get_device(DEVICE)
            before = wp.get_mempool_used_mem_current(device)
            seen = []

            def at(state, seen=seen, before=before, device=device):
                seen.append(wp.get_mempool_used_mem_current(device) - before)

            out = run(build_system(copy.deepcopy(m), device=DEVICE), keep_states=keep, on_state=at)
            used[keep] = seen
            del out
        # Without keep_states the memory stays where the first time steps
        # left it; with them it grows with the time steps.
        self.assertLess(used[False][-1], used[False][10] + (used[True][-1] - used[True][10]) / 10)


class HandBack(unittest.TestCase):
    """Every exit hands back the last converged State, with the failing time,
    the last converged time, the counts and the Results so far."""

    @classmethod
    def setUpClass(cls):
        cls.model = model()
        cls.full, cls.kept = run(system_of(cls.model), keep_states=True)
        cls.scale = max(float(np.abs(s.u.numpy()).max()) for s in cls.kept)
        cls.second = first_attempt_of_step(cls.model, 1)

    def kept_at(self, time):
        return next(s for s in self.kept if abs(s.time - time) <= 1e-12 * max(time, 1.0))

    def check(self, err, failed_time):
        state = err.state
        kept = self.kept_at(state.time)
        allclose(state.u.numpy(), kept.u.numpy(), self.scale)
        if kept.v is not None:
            allclose(state.v.numpy(), kept.v.numpy(), self.scale)
        self.assertEqual(err.converged_time, state.time)
        if failed_time is not None:
            self.assertGreater(err.failed_time, state.time)
        self.assertEqual(err.counts, err.results.counts)
        self.assertEqual(len(err.results.iterations), sum(c.time_steps for c in err.counts))
        # A run started from it reaches the end, and agrees with the run
        # that did not stop.
        system = system_of(self.model)
        rest, states = run(system, keep_states=True, start=state)
        self.assertAlmostEqual(states[-1].time, self.kept[-1].time, delta=1e-12)
        allclose(states[-1].u.numpy(), self.kept[-1].u.numpy(), self.scale)

    def test_a_run_failed_in_its_second_step(self):
        m = copy.deepcopy(self.model)
        for step in m.steps:
            step.control.child("time_stepper").set("max_retries", 0)
        # The third time step of step 2 fails.
        with self.assertRaises(SolveError) as caught:
            run(system_of(m, Fault(attempt=self.second + 2)))
        err = caught.exception
        self.assertEqual(err.state.step, 1)
        self.assertEqual(len(err.counts), 2)
        self.assertEqual(err.counts[1].time_steps, 2)
        self.check(err, err.failed_time)

    def test_a_run_interrupted_by_the_callback(self):
        calls = []

        def on_state(state):
            calls.append(state)
            if len(calls) == 9:
                raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt) as caught:
            run(system_of(self.model), on_state=on_state)
        err = caught.exception
        self.assertIs(err.state, calls[-1])
        self.assertIsNone(err.failed_time)
        self.check(err, None)

    def test_an_interrupt_inside_a_time_step(self):
        """An interrupt while a time step is being solved: the terms return
        to the last converged state, and the State handed back is that one."""
        real = steps.solve_step
        calls = []

        def solve_step(*args, **kwargs):
            calls.append(1)
            if len(calls) == self.second + 3:
                raise KeyboardInterrupt
            return real(*args, **kwargs)

        with mock.patch.object(steps, "solve_step", solve_step), self.assertRaises(KeyboardInterrupt) as caught:
            run(system_of(self.model))
        self.check(caught.exception, caught.exception.failed_time)

    def test_another_error_is_not_swallowed(self):
        def on_state(state):
            if state.time > 0.5:
                raise ValueError("made to fail")

        with self.assertRaises(ValueError) as caught:
            run(system_of(self.model), on_state=on_state)
        self.assertEqual(str(caught.exception), "made to fail")
        self.assertIsNotNone(caught.exception.state.restart)


#: The command line run in a process of its own, with a failure made in it.
DRIVER = textwrap.dedent(
    """
    import os, signal, sys
    from unittest import mock
    from febio_warp.__main__ import main
    from febio_warp.analysis import steps
    from febio_warp.assembly.system import SolveError

    how, after = sys.argv[1], int(sys.argv[2])
    real = steps.solve_step
    calls = []

    def solve_step(*args, **kwargs):
        calls.append(1)
        if len(calls) > after:
            if how == "fail":
                raise SolveError("made to fail")
            if how == "interrupt":
                raise KeyboardInterrupt
            if how == "sigterm":
                signal.raise_signal(signal.SIGTERM)  # on Windows os.kill would end the process
            if how == "error":
                raise MemoryError("made to fail")
        return real(*args, **kwargs)

    with mock.patch.object(steps, "solve_step", solve_step):
        sys.exit(main(sys.argv[3:]))
    """
)


class CommandLine(unittest.TestCase):
    """D10: the command line caught a SolveError only; an interrupt, a
    termination signal or any other error lost every result."""

    def call(self, how):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        feb = os.path.join(tmp, f"{CASE}.feb")
        shutil.copy(CASES / f"{CASE}.feb", feb)
        driver = os.path.join(tmp, "driver.py")
        pathlib.Path(driver).write_text(DRIVER)
        out = os.path.join(tmp, "out", "result.xplt")
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
        done = subprocess.run(
            [sys.executable, driver, how, "7", "run", feb, "-o", out, "--device", DEVICE],
            capture_output=True,
            text=True,
            env=env,
            timeout=600,
            check=False,
        )
        return done, pathlib.Path(out)

    def check(self, how, exception):
        from febio_warp.io.state_file import read_state
        from febio_warp.io.xplt import read_xplt

        done, out = self.call(how)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn(exception, done.stderr)
        failed = out.with_name("result.failed.npz")
        self.assertTrue(out.exists(), done.stdout + done.stderr)
        self.assertTrue(failed.exists(), done.stdout + done.stderr)
        self.assertTrue(out.with_suffix(".log").exists())
        plot = read_xplt(str(out))
        # The state at time zero and the seven time steps before the failure.
        self.assertEqual(len(plot.states), 8)
        said = [line for line in done.stdout.splitlines() if "failed.npz" in line]
        self.assertEqual(len(said), 1, done.stdout)
        self.assertIn(str(out), said[0])
        state = read_state(str(failed), system_of(model()))
        # The plot file holds times in single precision.
        self.assertAlmostEqual(state.time, plot.states[-1].time, delta=1e-6)

    def test_a_failed_run(self):
        self.check("fail", "SolveError: made to fail")

    def test_an_interrupt(self):
        self.check("interrupt", "KeyboardInterrupt")

    def test_a_termination_signal(self):
        self.check("sigterm", "KeyboardInterrupt")

    def test_another_error(self):
        self.check("error", "MemoryError: made to fail")


#: Ten hex8 elements in a row, clamped at one end: a load at the tip ramped
#: on in a static step, then held in a dynamic step, which starts at rest.
#: E is large, so that the round-off of the residual at rest is above the
#: default min_residual and the relative tests decide.
CANTILEVER_SOLVER = (
    '<solver type="solid"><symmetric_stiffness>symmetric</symmetric_stiffness>'
    "<max_refs>{refs}</max_refs><dtol>{dtol}</dtol><etol>{etol}</etol><rtol>0</rtol><lstol>0.9</lstol>"
    '<qn_method type="BFGS"><max_ups>10</max_ups></qn_method></solver>'
)


def cantilever(n=10, held_load=1.0, refs=3):
    """The cantilever; `held_load` scales the load in the dynamic step (1:
    held, so the step starts at rest)."""
    nodes = "".join(
        f'<node id="{4 * i + k + 1}">{i},{y},{z}</node>'
        for i in range(n + 1)
        for k, (y, z) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1)))
    )
    elements = "".join(f'<elem id="{i + 1}">{",".join(str(4 * i + j) for j in range(1, 9))}</elem>' for i in range(n))
    tip = ",".join(str(4 * n + k) for k in range(1, 5))
    tight = CANTILEVER_SOLVER.format(refs=25, dtol="1e-12", etol="1e-16")
    loose = CANTILEVER_SOLVER.format(refs=refs, dtol="0.001", etol="0.01")
    return f"""<?xml version="1.0" encoding="ISO-8859-1"?>
<febio_spec version="4.0">
	<Module type="solid"/>
	<Material><material id="1" name="m" type="neo-Hookean"><density>1</density><E>1e6</E><v>0.3</v></material></Material>
	<Mesh>
		<Nodes name="beam">{nodes}</Nodes>
		<Elements type="hex8" name="beam">{elements}</Elements>
		<NodeSet name="root">1,2,3,4</NodeSet>
		<NodeSet name="tip">{tip}</NodeSet>
	</Mesh>
	<MeshDomains><SolidDomain name="beam" mat="m"/></MeshDomains>
	<Boundary>
		<bc name="root" node_set="root" type="zero displacement"><x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof></bc>
	</Boundary>
	<Loads>
		<nodal_load name="down" node_set="tip" type="nodal_load"><dof>z</dof><scale lc="1">-500</scale></nodal_load>
	</Loads>
	<Step>
		<step id="1" name="bend"><Control><analysis>STATIC</analysis><time_steps>5</time_steps><step_size>0.2</step_size>{tight}</Control></step>
		<step id="2" name="hold"><Control><analysis>DYNAMIC</analysis><time_steps>5</time_steps><step_size>0.2</step_size>{loose}</Control></step>
	</Step>
	<LoadData><load_controller id="1" type="loadcurve"><interpolate>LINEAR</interpolate><extend>CONSTANT</extend>
		<points><pt>0,0</pt><pt>1,1</pt><pt>2,{held_load}</pt></points></load_controller></LoadData>
	<Output><plotfile type="febio"><var type="displacement"/></plotfile></Output>
</febio_spec>
"""


class AtRest(unittest.TestCase):
    """A time step that ends in max_refs with the first increment at
    round-off in every attempt: the error says the model was at rest and
    what to do. The convergence tests are FEBio's, unchanged."""

    def run_case(self, text, stepper=False):
        m = read_feb_string(text)
        if stepper:
            with_time_stepper(m)
        with self.assertRaises(SolveError) as caught:
            run(build_system(m, device=DEVICE))
        return caught.exception

    def test_the_cantilever_at_rest(self):
        err = self.run_case(cantilever())
        self.assertIn("no convergence", str(err))
        self.assertIn("at rest", str(err))
        self.assertIn("min_residual", str(err))
        self.assertAlmostEqual(err.failed_time, 1.2)

    def test_with_retries(self):
        err = self.run_case(cantilever(), stepper=True)
        self.assertIn("at rest", str(err))

    def test_not_at_rest(self):
        """The same failure in a step that moves gets no such message."""
        err = self.run_case(cantilever(held_load=10, refs=1))
        self.assertIn("no convergence", str(err))
        self.assertNotIn("at rest", str(err))


if __name__ == "__main__":
    unittest.main()
