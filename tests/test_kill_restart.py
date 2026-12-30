# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A run killed outright and restarted from the command line
(docs/design/restart.md, section 12; Handoff BG, part BG3).

`python -m febio_warp run INPUT --dump` runs in a child process, which is
sent SIGKILL (on Windows, ended by TerminateProcess) after a chosen dump:
nothing of the run can react to that.
Then `run INPUT --restart <stem>.dump.npz --dump` continues from the last
State written whole. Held:

- the plot file written at the last dump reads, and ends at the dumped time;
- the continued run ends at the State of the uninterrupted run (in this
  process), to 1e-9 of the largest displacement, read from the restarted
  run's own last dump (the plot file holds single precision);
- its time steps are those of the uninterrupted run after the dump, with
  the same iteration counts on the CPU.

On a static case with a contact potential, a dynamic case with an automatic
time stepper, a case with sticky contact and a case with beams.
"""

import io
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, run
from febio_warp.io import read_feb, write_xplt
from febio_warp.io.state_file import read_state
from febio_warp.io.xplt import read_xplt
from febio_warp.output.logdata import write_logfile
from febio_warp.results import Results

wp.config.quiet = True

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems" / "inputs"
CLOSE = 1e-9 if not DEVICE.startswith("cuda") else 1e-6
#: The exit code of a child ended by `Popen.kill`: SIGKILL, or on Windows
#: TerminateProcess, which has no signals and ends the process with code 1.
KILLED = 1 if sys.platform == "win32" else -signal.SIGKILL
CONVERGED = re.compile(r"^converged at time (\S+) in (\d+) iterations")

#: A time stepper whose step sizes follow the iteration counts, so that the
#: times of the continued run are right only if the controller is carried.
STEPPER = (
    '<time_stepper type="default"><max_retries>5</max_retries><opt_iter>4</opt_iter>'
    "<dtmin>0.01</dtmin><dtmax>0.3</dtmax></time_stepper>"
)


def dynamic_with_a_time_stepper():
    text = (CASES / "bk_mass_damping.feb").read_text()
    text = text.replace("<time_steps>200</time_steps>", "<time_steps>40</time_steps>", 1)
    return text.replace("</solver>", "</solver>" + STEPPER, 1)


def command(*args):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    return [sys.executable, "-u", "-m", "febio_warp", "run", *map(str, args), "--device", DEVICE], env


class KilledAndRestarted(unittest.TestCase):
    def check(self, name, text, kill_after):
        where = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, where)
        feb = where / f"{name}.feb"
        feb.write_text(text)
        # The uninterrupted run, in this process.
        full, kept = run(build_system(read_feb(feb), device=DEVICE), keep_states=True)
        times = [s.time for s in kept[1:]]
        self.assertEqual(len(times), len(full.iterations))

        # The run with --dump, killed after its `kill_after`-th dump.
        argv, env = command(feb, "--dump")
        child = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        dumps = 0
        for line in child.stdout:
            if line.startswith("dump: wrote"):
                dumps += 1
                if dumps == kill_after:
                    self.assertIsNone(child.poll(), "the child ended before it was killed")
                    child.kill()
                    break
        child.stdout.close()
        child.wait(timeout=600)
        self.assertEqual(child.returncode, KILLED, "the child ended before it was killed")
        dump = where / f"{name}.dump.npz"
        # The time of the State written whole last (the line says it to six digits).
        killed_at = read_state(dump, build_system(read_feb(feb), device=DEVICE)).time
        plot = read_xplt(str(where / f"{name}.xplt"))
        self.assertAlmostEqual(plot.states[-1].time, killed_at, delta=1e-6 * max(killed_at, 1.0))

        # The restart, with a dump of its own at every time step.
        argv, env = command(feb, "--restart", dump, "--dump")
        done = subprocess.run(argv, capture_output=True, text=True, env=env, timeout=600, check=False)
        self.assertEqual(done.returncode, 0, done.stdout[-3000:] + done.stderr[-3000:])
        said = [line for line in done.stdout.splitlines() if line.startswith("continuing from")]
        self.assertEqual(len(said), 1)
        self.assertIn(f"the states before it are in {where / name}.xplt", said[0])
        steps = [(float(m.group(1)), int(m.group(2))) for m in map(CONVERGED.match, done.stdout.splitlines()) if m]
        after = [(t, n) for t, n in zip(times, full.iterations) if t > killed_at + 1e-12]
        self.assertEqual(len(steps), len(after))
        # The log gives the times to six digits.
        np.testing.assert_allclose([t for t, _ in steps], [t for t, _ in after], rtol=1e-5)
        if not DEVICE.startswith("cuda"):
            self.assertEqual([n for _, n in steps], [n for _, n in after])
        end = read_state(where / f"{name}.restarted.dump.npz", build_system(read_feb(feb), device=DEVICE))
        scale = max(float(np.abs(s.u.numpy()).max()) for s in kept)
        self.assertAlmostEqual(end.time, kept[-1].time, delta=1e-12 * max(kept[-1].time, 1.0))
        np.testing.assert_allclose(end.u.numpy(), kept[-1].u.numpy(), rtol=0, atol=CLOSE * scale)
        if kept[-1].v is not None:
            np.testing.assert_allclose(end.v.numpy(), kept[-1].v.numpy(), rtol=0, atol=CLOSE * scale)
        # And the plot file of the restarted run holds the states after the dump.
        again = read_xplt(str(where / f"{name}.restarted.xplt"))
        self.assertEqual(len(again.states), len(after))

    def test_a_static_case_with_a_contact_potential(self):
        self.check("static", (CASES / "bk_two_step_contact.feb").read_text(), kill_after=11)

    @comprehensive_tier("three more cases of the kill and restart, each three processes")
    def test_a_dynamic_case_with_an_automatic_time_stepper(self):
        self.check("dynamic", dynamic_with_a_time_stepper(), kill_after=12)

    @comprehensive_tier("three more cases of the kill and restart, each three processes")
    def test_sticky_contact(self):
        self.check("sticky", (CASES / "st_block_on_slab.feb").read_text(), kill_after=9)

    @comprehensive_tier("three more cases of the kill and restart, each three processes")
    def test_beams(self):
        self.check("beams", (CASES / "bm_cantilever_3d.feb").read_text(), kill_after=5)


class _Halfway:
    """A file that takes half of what is written to it and is then stopped,
    as a process killed in the middle of the write."""

    def __init__(self, file):
        self.file = file

    def write(self, data):
        self.file.write(data[: len(data) // 2])
        self.file.flush()
        raise KeyboardInterrupt

    def __getattr__(self, name):
        return getattr(self.file, name)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.file.close()


class KilledInTheMiddleOfAWrite(unittest.TestCase):
    """The plot file and log data a dump writes beside the State (the review
    of BG3): a write stopped half way leaves the file as it was before. Both
    the plain write of a file and the temporary file of io/atomic.py open it
    through `io.open`, which is stopped here after half of the bytes; a kill
    by a signal at that moment cannot be timed from a test."""

    @classmethod
    def setUpClass(cls):
        cls.model = read_feb(CASES / "bk_two_step_fix.feb")
        cls.results = run(build_system(cls.model, device=DEVICE))

    def stopped(self, write, path):
        real = io.open

        def opening(file, mode="r", *args, **kwargs):
            opened = real(file, mode, *args, **kwargs)
            return _Halfway(opened) if "w" in mode else opened

        with mock.patch("io.open", opening), self.assertRaises(KeyboardInterrupt):
            write()
        self.assertEqual(sorted(p.name for p in path.parent.iterdir() if p.name.endswith(".tmp")), [])

    def test_the_plot_file(self):
        where = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, where)
        path = where / "run.xplt"
        before = Results(states=self.results.states[:3])
        write_xplt(self.model, before, path)
        self.stopped(lambda: write_xplt(self.model, self.results, path), path)
        self.assertEqual(len(read_xplt(str(path)).states), 3)

    def test_the_log_data(self):
        where = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, where)
        path = where / "run.log"
        before = Results(states=self.results.states[:3], log_states=self.results.log_states[:3])
        written = write_logfile(self.model, before, path, overwrite=True)
        texts = {p: p.read_text() for p in written}
        self.stopped(lambda: write_logfile(self.model, self.results, path, overwrite=True), path)
        for p, text in texts.items():
            self.assertEqual(p.read_text(), text, p.name)


if __name__ == "__main__":
    unittest.main()
