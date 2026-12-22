# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Where a run file starts and the States it keeps: `restart_sha256` and
`keep` (src/febio_warp/runfile.py; docs/design/run_path.md, section 2)."""

import pathlib
import tempfile
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401
from three_step_case import JUMP, command, edit_by_hand, three_steps

from febio_warp.io.state_file import read_provenance
from febio_warp.runfile import KeptStates, RunFileError, load, sha256

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "examples" / "tpvr" / "small_deploy.toml"


class Folder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.dir = pathlib.Path(folder.name)
        cls.feb = cls.dir / "three.feb"
        cls.feb.write_text(three_steps())

    def write(self, name, text="", feb=None):
        path = self.dir / f"{name}.toml"
        path.write_text(f'input = "{feb or self.feb}"\npreset = "febio_warp"\ndevice = "{DEVICE}"\n{text}')
        return path


class Keys(Folder):
    def test_restart_sha256(self):
        start = self.dir / "s.npz"
        start.write_bytes(b"a State")
        digest = sha256(start)
        run = load(self.write("good", f'restart = "s.npz"\nrestart_sha256 = "{digest.upper()}"\n'))
        self.assertEqual(run.restart, start.resolve())
        for text, said in {
            f'restart = "s.npz"\nrestart_sha256 = "{"0" * 64}"\n': "another State",
            f'restart_sha256 = "{digest}"\n': "without restart",
            f'restart = "none.npz"\nrestart_sha256 = "{digest}"\n': "not found",
            'restart = "s.npz"\nrestart_sha256 = 3\n': "must be a string",
        }.items():
            with self.subTest(text=text), self.assertRaisesRegex(RunFileError, said):
                load(self.write("bad", text))

    def test_another_state_stops_before_the_model_is_built(self):
        from unittest import mock

        from febio_warp.analysis import steps

        (self.dir / "s.npz").write_bytes(b"a State")
        path = self.write("other", f'restart = "s.npz"\nrestart_sha256 = "{"0" * 64}"\n')
        with mock.patch.object(steps, "build_system", side_effect=AssertionError("built")):
            ran = command(["run", path])
        self.assertEqual((ran.code, ran.arguments), (2, None))
        self.assertIn("another State", ran.text)

    def test_keep(self):
        self.assertEqual(load(self.write("k", "keep = [1, 1.5]\n")).keep, [1.0, 1.5])
        self.assertEqual(load(self.write("k")).keep, [])
        self.assertEqual(load(DEPLOY).keep, [])
        for text, said in {
            "keep = 1.0\n": "a list of times",
            "keep = [-1.0]\n": "0 or more",
            'keep = ["1"]\n': "0 or more",
            "keep = [true]\n": "0 or more",
            "keep = [nan]\n": "0 or more",
            "keep = [1.0, 1.0000001]\n": "one name",
        }.items():
            with self.subTest(text=text), self.assertRaisesRegex(RunFileError, said):
                load(self.write("bad", text))

    def test_a_time_is_met_to_round_off(self):
        """Ten time steps of 0.1 end at 1 less a round-off; a State near by is another."""
        reached = 0.0
        for _ in range(10):
            reached += 0.1
        self.assertNotEqual(reached, 1.0)

        class At:
            def __init__(self, time):
                self.time = time

        got = []
        kept = KeptStates([1.0], "a.xplt", lambda path, state: got.append((path.name, state.time)), say=lambda _: None)
        for time in (0.9999, reached, 1.0001):
            kept(At(time))
        self.assertEqual(got, [("a_state_t1.npz", reached)])


class Kept(Folder):
    """Whole runs of the generated input, one of which keeps States."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.whole = command(["run", cls.write(cls, "whole")])
        cls.path = cls.write(cls, "kept", "keep = [0.0, 1.0, 1.1]\ndump = 7\n")
        cls.ran = command(["run", cls.path])

    def u(self, name):
        with np.load(self.dir / name) as file:
            return np.asarray(file["u"])

    def state_at(self, ran, time):
        return min(ran.states, key=lambda s: abs(s[0] - time))[1]

    def assert_near(self, a, b, tol=1e-12):
        np.testing.assert_allclose(a, b, rtol=0, atol=tol * max(np.abs(b).max(), 1e-300))

    def test_the_states_and_an_unchanged_run(self):
        """Each file holds the State of its time, with the input's digest,
        and the run is the one without `keep`; `dump` stays beside it."""
        self.assertEqual((self.whole.code, self.ran.code), (0, 0), self.ran.text)
        self.assertEqual(self.ran.counts, self.whole.counts)
        self.assert_near(self.ran.states[-1][1], self.whole.states[-1][1])
        for time, name in ((0.0, "kept_state_t0.npz"), (1.0, "kept_state_t1.npz"), (1.1, "kept_state_t1.1.npz")):
            self.assertIn(f"keep: wrote {self.dir.resolve() / name}", self.ran.text)
            self.assert_near(self.u(name), self.state_at(self.ran, time), 1e-15)
        provenance = read_provenance(self.dir / "kept_state_t1.npz")
        self.assertEqual((provenance["input_sha256"], provenance["failed"]), (sha256(self.feb), False))
        self.assertTrue((self.dir / "kept.dump.npz").is_file())
        self.assertEqual(list(self.dir.glob("whole*_state_t*")), [])

    def test_a_run_from_a_kept_state_ends_where_the_whole_run_does(self):
        for name, steps in (("kept_state_t1.npz", 40), ("kept_state_t1.1.npz", 30)):
            with self.subTest(name):
                digest = sha256(self.dir / name)
                text = f'restart = "{name}"\nrestart_sha256 = "{digest}"\noutput = "from.xplt"\n'
                ran = command(["run", self.write("from", text)])
                self.assertEqual(ran.code, 0, ran.text)
                self.assertEqual(sum(c[1] for c in ran.counts), steps)
                # The tolerances of steps 2 and 3 are loose; the quasi-Newton updates start afresh.
                self.assert_near(ran.states[-1][1], self.whole.states[-1][1], 1e-6)

    def test_a_start_of_the_command_line_is_not_checked_and_said(self):
        """restart_sha256 is of the run file's `restart`; `--restart` takes its place."""
        digest = sha256(self.dir / "kept_state_t1.npz")
        text = f'restart = "kept_state_t1.npz"\nrestart_sha256 = "{digest}"\noutput = "over.xplt"\n'
        other = self.dir / "kept_state_t1.1.npz"
        ran = command(["run", self.write("over", text), "--restart", other])
        self.assertEqual(ran.code, 0, ran.text)
        self.assertAlmostEqual(ran.arguments["start"].time, 1.1)
        self.assertIn(
            f"--restart {other} takes the place of restart {(self.dir / 'kept_state_t1.npz').resolve()}", ran.text
        )
        self.assertIn("is not checked", ran.text)
        self.assertNotIn("is not checked", command(["run", self.write("over", text)]).text)

    def test_a_time_with_no_state(self):
        """Refused after the output is written: a time between two States,
        one past the end, and one before the start."""
        text = 'keep = [1.0, 1.105, 9.0]\noutput = "no.xplt"\n'
        ran = command(["run", self.write("no", text)])
        self.assertEqual(ran.code, 2)
        self.assertTrue((self.dir / "no.xplt").is_file())
        self.assertTrue((self.dir / "no_state_t1.npz").is_file())
        lines = [line for line in ran.text.splitlines() if "no converged State" in line]
        self.assertEqual(lines, [f"keep: no converged State at time {t} in this run" for t in ("1.105", "9")])
        text = 'restart = "kept_state_t1.1.npz"\nkeep = [1.0]\noutput = "late.xplt"\n'
        ran = command(["run", self.write("late", text)])
        self.assertEqual(ran.code, 2)
        self.assertIn("no converged State at time 1 in this run", ran.text)

    def test_a_run_that_fails(self):
        """What it reached is kept, and the rest is listed: the error goes on."""
        from febio_warp.assembly.system import SolveError

        feb = self.dir / "jump.feb"
        text = edit_by_hand(three_steps(), {2: [("max_retries", "10", "0")]})
        self.assertIn(JUMP[0], text)
        feb.write_text(text.replace(*JUMP))
        path = self.write("jump", "keep = [1.0, 1.035, 1.05, 1.3]\n", feb=feb)
        with self.assertRaises(SolveError):
            command(["run", path])
        ran = command(["run", path], fails=SolveError)
        self.assertAlmostEqual(ran.states[-1][0], 1.05)
        self.assertEqual(
            sorted(p.name for p in self.dir.glob("jump_state_t*")), ["jump_state_t1.05.npz", "jump_state_t1.npz"]
        )
        self.assertIn("keep: no converged State at time 1.035 in this run", ran.text)
        self.assertIn("keep: time 1.3 was not reached", ran.text)
        self.assertFalse(read_provenance(self.dir / "jump_state_t1.05.npz")["failed"])
        self.assertTrue(read_provenance(self.dir / "jump.failed.npz")["failed"])
        self.assert_near(self.u("jump_state_t1.05.npz"), self.u("jump.failed.npz"), 1e-15)


if __name__ == "__main__":
    unittest.main()
