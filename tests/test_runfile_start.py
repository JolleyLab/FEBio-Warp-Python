# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Where a run file starts and the States it keeps: `restart_sha256` and
`keep` (src/febio_warp/runfile.py; docs/design/run_path.md, section 2)."""

import contextlib
import io
import pathlib
import re
import tempfile
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401
from three_step_case import JUMP, command, edit_by_hand, three_steps

from febio_warp import febio_command
from febio_warp.exit_codes import COMPLETED, FILE_MISSING, NOT_RUN
from febio_warp.io import read_feb
from febio_warp.io.state_file import read_provenance
from febio_warp.output.logdata import read_data_file
from febio_warp.run_files import axial_force_files, files_of, plot_file_before
from febio_warp.runfile import KeptStates, RunFileError, load, sha256

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "examples" / "tpvr" / "small_deploy.toml"


class Folder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        # As the run gives its paths: Windows may name the folder by a short name (RUNNER~1).
        cls.dir = pathlib.Path(folder.name).resolve()
        cls.feb = cls.dir / "three.feb"
        cls.feb.write_text(three_steps())

    def write(self, name, text="", feb=None):
        path = self.dir / f"{name}.toml"
        path.write_text(
            f'input = "{pathlib.Path(feb or self.feb).as_posix()}"\npreset = "febio_warp"\ndevice = "{DEVICE}"\n{text}'
        )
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
        """Said after the output is written, with an exit code that is not
        that of a run refused: a time between two States and one past the end.
        One at or before the start is known, and refused, before the run."""
        text = 'keep = [1.0, 1.105, 9.0]\noutput = "no.xplt"\n'
        ran = command(["run", self.write("no", text)])
        self.assertEqual(ran.code, FILE_MISSING)
        self.assertNotIn(FILE_MISSING, (COMPLETED, NOT_RUN))
        self.assertTrue((self.dir / "no.xplt").is_file())
        self.assertTrue((self.dir / "no_state_t1.npz").is_file())
        lines = [line for line in ran.text.splitlines() if "no converged State" in line]
        self.assertEqual(lines, [f"keep: no converged State at time {t} in this run" for t in ("1.105", "9")])
        for times, listed in (("[1.0, 1.2]", "1"), ("[1.1, 1.2]", "1.1")):
            text = f'restart = "kept_state_t1.1.npz"\nkeep = {times}\noutput = "late.xplt"\n'
            ran = command(["run", self.write("late", text)])
            self.assertEqual((ran.code, ran.arguments), (NOT_RUN, None))
            self.assertIn(f"starts at time 1.1, and has no State at or before it to keep ({listed})", ran.text)
        self.assertFalse((self.dir / "late.xplt").exists())

    def test_the_files_of_the_run_before_are_kept(self):
        """A start from a State of `keep`: neither the plot file, log and
        record of the run that wrote it, nor the start, is written over."""
        record = self.dir / "kept.run.json"
        record.write_text("{}")
        self.addCleanup(record.unlink)
        before = {p: p.read_bytes() for p in self.dir.glob("kept*") if p.suffix != ".toml"}
        self.assertIn(self.dir / "kept.xplt", before)
        start = 'restart = "kept_state_t1.npz"\n'
        for text, said in (
            (start + 'output = "kept.xplt"\n', "the plot file would be written over the plot file of the run before"),
            (start + 'output = "kept.log"\n', "the plot file would be written over the log of the run before"),
            (f'output = "{self.feb.name}"\n', "the plot file would be written over the input"),
        ):
            with self.subTest(said):
                ran = command(["run", self.write("over_before", text)])
                self.assertEqual((ran.code, ran.arguments), (NOT_RUN, None), ran.text)
                self.assertIn(said, ran.text)
        ran = command(["run", self.write("no_folder", 'output = "kept.xplt/a.xplt"\n')])
        self.assertEqual((ran.code, ran.arguments), (NOT_RUN, None))
        self.assertIn("the folder of the output cannot be made", ran.text)
        # The febio-warp command knows the State of `keep` too.
        printed = io.StringIO()
        start = self.dir / "kept_state_t1.npz"
        with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
            code = febio_command.main(["-i", str(self.feb), "--restart", str(start), "-p", str(self.dir / "kept.xplt")])
        self.assertEqual(code, 1)
        self.assertIn("the plot file would be written over the plot file of the run before", printed.getvalue())
        self.assertEqual({p: p.read_bytes() for p in before}, before)
        self.assertEqual(self.feb.read_text(), three_steps())

    def test_the_data_files_of_the_run_before_are_kept(self):
        """The input's <logfile> names two data files, which a restart in the
        same folder writes under names of its own, with the default output
        name and with one given; in a folder of its own it uses the input's.
        A VTKHDF file that is there is not written over by a restart."""
        folder = self.dir / "data"
        folder.mkdir()
        feb = folder / "three.feb"
        feb.write_text(three_steps())
        names = ("hex_block_elements.txt", "hex_block_nodes.txt")
        first = ["run", feb, "--device", DEVICE, "--vtkhdf", folder / "three.vtkhdf"]
        self.assertEqual(command([*first, "--dump", 10]).code, COMPLETED)
        before = {p: p.read_bytes() for p in folder.iterdir()}
        self.assertLessEqual({folder / name for name in names}, set(before))
        again = ["run", feb, "--device", DEVICE, "--restart", folder / "three.dump.npz"]
        for more, stem in (((), "three.restarted"), (("-o", folder / "b.xplt"), "b")):
            with self.subTest(stem):
                ran = command([*again, *more])
                self.assertEqual(ran.code, COMPLETED, ran.text)
                self.assertNotIn("written over", ran.text)
                for name in names:
                    self.assertIn(f"{folder / name} is of the run before and is kept", ran.text)
                    times = [entry[1] for entry in read_data_file(folder / f"{stem}_{name}")]
                    self.assertGreater(min(times), 1.0)
                # Once more the same: over its own files, and it says so.
                self.assertRegex(command([*again, *more]).text, rf"there already, and written over: .*{stem}_hex")
        self.assertEqual(command([*again, "-o", folder / "new" / "b.xplt"]).code, COMPLETED)
        self.assertTrue((folder / "new" / names[0]).is_file())
        ran = command([*again, "--vtkhdf", folder / "three.vtkhdf"])
        self.assertEqual((ran.code, ran.arguments), (NOT_RUN, None))
        self.assertIn("three.vtkhdf is there, maybe of the run before", ran.text)
        self.assertEqual({p: p.read_bytes() for p in before}, before)

    def test_a_state_that_is_there(self):
        """A restart names the States it writes over, `.failed.npz` too, and
        is refused for one of the run that wrote its start, whatever the
        ending of the plot file is."""
        folder = self.dir / "states"
        folder.mkdir()
        feb = folder / "three.feb"
        feb.write_text(re.sub(r"\t\t<logfile>.*?</logfile>\n", "", three_steps(), flags=re.S))
        run = lambda name, text: command(["run", self.write(f"states/{name}", text, feb)])
        self.assertEqual(run("p", 'output = "p.plt"\nkeep = [1.0, 1.2]\n').code, COMPLETED)
        again = 'restart = "p_state_t1.npz"\nkeep = [1.2]\n'
        before = {p: p.read_bytes() for p in folder.glob("p*") if p.suffix in (".plt", ".npz")}
        self.assertEqual(len(before), 3)
        ran = run("over", again + 'output = "p.plt"\n')
        self.assertEqual((ran.code, ran.arguments), (NOT_RUN, None))
        self.assertIn("would be written over the State p_state_t1.2.npz of the run before", ran.text)
        ran = run("over", 'restart = "p_state_t1.npz"\noutput = "p.plt"\n')
        self.assertEqual((ran.code, ran.arguments), (NOT_RUN, None))
        self.assertIn("the record would be written over the record of the run before", ran.text)
        self.assertEqual({p: p.read_bytes() for p in before}, before)

        self.assertNotIn("there already", run("q", again + 'output = "q.xplt"\n').text)
        (folder / "q.failed.npz").write_text("")
        ran = run("q", again + 'output = "q.xplt"\n')
        self.assertEqual(ran.code, COMPLETED)
        there = next(line for line in ran.text.splitlines() if "there already" in line)
        self.assertIn("q_state_t1.2.npz", there)
        self.assertIn("q.run.json", there)
        self.assertIn("q.failed.npz (if the run fails)", there)

    def test_a_link_to_a_start(self):
        """`--restart latest.npz`, a link to a State of `keep`: the files of
        the run that wrote that State are kept."""
        link = self.dir / "latest.npz"
        try:
            link.symlink_to("kept_state_t1.npz")
        except OSError as error:  # Windows: only with Developer Mode or as an administrator
            self.skipTest(f"no symbolic link can be made here: {error}")
        self.addCleanup(link.unlink)
        ran = command(["run", self.write("linked", 'output = "kept.xplt"\n'), "--restart", link])
        self.assertEqual((ran.code, ran.arguments), (NOT_RUN, None), ran.text)
        self.assertIn("the plot file would be written over the plot file of the run before", ran.text)

    def test_the_names_of_the_run_before(self):
        for name in ("s.dump.npz", "s.failed.npz", "s_state_t1e-05.npz", "s_state_t0.25.npz"):
            self.assertEqual(plot_file_before(self.dir / name), self.dir / "s.xplt")
        self.assertIsNone(plot_file_before(self.dir / "s.npz"))
        # With truss parts, the files of --axial-force too.
        model = read_feb(str(ROOT / "references" / "small_problems" / "inputs" / "ch_truss_dynamic_static_dynamic.feb"))
        (path,) = axial_force_files(model, self.dir / "truss.xplt").values()
        path.write_text("")
        self.assertEqual(list(files_of(model, self.dir / "truss.xplt").values()), [path])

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
