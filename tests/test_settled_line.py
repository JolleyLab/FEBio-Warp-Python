# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The line of the command on how settled the end of a run is
(analysis/settled_line.py; docs/design/stop_at_rest.md, SR8)."""

import contextlib
import io
import json
import pathlib
import shutil
import tempfile
import unittest
from unittest import mock

from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)
from three_step_case import command

from febio_warp import febio_command
from febio_warp.analysis import settle, settled_line
from febio_warp.analysis.steps import build_system, run
from febio_warp.io import read_feb

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "settled_state"
ASK = "febio_warp.analysis.settle.write"


class OfARun(unittest.TestCase):
    def setUp(self):
        self.folder = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))

    def run_file(self, source):
        """The run of a run file for the input: what `command` gives, its
        settled lines, and its record."""
        feb = pathlib.Path(shutil.copy(source, self.folder))
        path = feb.with_suffix(".toml")
        path.write_text(f'input = "{feb.name}"\ndevice = "{DEVICE}"\n')
        ran = command(["run", path])
        self.assertEqual(ran.code, 0, ran.text)
        self.assertTrue(feb.with_suffix(".xplt").is_file())
        lines = [text for text in ran.text.splitlines() if text.startswith("settled:")]
        return ran, lines, json.loads(feb.with_suffix(".run.json").read_text())

    def test_an_end_that_is_not_settled(self):
        ran, (line,), record = self.run_file(CASES / "block.feb")
        self.assertRegex(
            line, r"^settled: no\. .*time 5, .* about 0\.00017 .*0\.32 % of the largest .* part 'Part1' \(limit"
        )
        self.assertIn(ASK, line)
        self.assertEqual(ran.text.splitlines()[-1], line)  # after every file
        self.assertEqual((record["settled"]["within"], record["settled"]["distance_is_rough"]), (False, False))
        # As the check with every State of the run, the movement included.
        system = build_system(read_feb(CASES / "block.feb"), device=DEVICE)
        _, states = run(system, keep_states=True)
        whole = settle.settled(system, states[-1], states=states)
        for name in ("distance", "displacement", "movement"):
            self.assertAlmostEqual(record["settled"][name], getattr(whole, name), delta=1e-9)
        # The run is that without the line.
        with mock.patch.object(settled_line, "ends_dynamic", return_value=False):
            without, lines, _ = self.run_file(CASES / "block.feb")
        self.assertEqual((lines, without.counts), ([], ran.counts))

    def test_a_settled_end(self):
        _, (line,), record = self.run_file(CASES / "block_dynamic.feb")
        self.assertRegex(line, r"^settled: yes\. .*\(limit 0\.01 %\)\.$")
        self.assertTrue(record["settled"]["within"])

    def test_an_end_far_from_equilibrium(self):
        _, (line,), record = self.run_file(CASES / "fold.feb")
        self.assertRegex(
            line, r"^settled: no\. .* too far to say how far\. Part 'Chords' moved \S+ in the last \d+ % of"
        )
        self.assertNotIn("about", line)
        self.assertTrue(record["settled"]["distance_is_rough"])
        self.assertGreater(record["settled"]["distance"], 0.0)

    def test_the_length_of_the_interval_is_the_real_one(self):
        # 10 time steps: one is longer than INTERVAL, and the movement is over it.
        text = (CASES / "block.feb").read_text()
        source = self.folder / "ten" / "block.feb"
        source.parent.mkdir()
        source.write_text(text.replace("<time_steps>50</time_steps>", "<time_steps>10</time_steps>"))
        _, (line,), _ = self.run_file(source)
        self.assertRegex(line, r"moved \S+ in the last 10 % of the step")

    def test_a_static_last_step_has_no_line(self):
        _, lines, record = self.run_file(CASES / "block_static.feb")
        self.assertEqual(lines, [])
        self.assertNotIn("settled", record)

    def test_a_check_that_fails(self):
        for error in (RuntimeError("Failed to allocate 9 bytes on\ndevice"), MemoryError(), KeyboardInterrupt()):
            with mock.patch.object(settle, "solve", side_effect=error):
                _, (line,), record = self.run_file(CASES / "block.feb")
            self.assertIn("not checked, the run itself is complete", line)
            self.assertTrue(record["completed"])
            self.assertTrue(record["settled"]["not_checked"])
        with mock.patch.object(settle, "solve", side_effect=settle.SolveError("singular")):
            self.assertIn("cannot be solved with", self.run_file(CASES / "block.feb")[1][0])
        spin = ROOT / "references" / "small_problems" / "inputs" / "rb_spin.feb"
        self.assertIn("rigid body with unknowns", self.run_file(spin)[1][0])

    def test_the_febio_style_command_has_none(self):
        feb = pathlib.Path(shutil.copy(CASES / "block.feb", self.folder))
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            self.assertEqual(febio_command.main(["-i", str(feb), "--device", str(DEVICE)]), 0)
        self.assertNotIn("settled:", out.getvalue() + feb.with_suffix(".log").read_text())


class Words(unittest.TestCase):
    def line(self, distance, movement, displacement=1.0, span=0.05):
        still = settle.PartMoves("still", 0.0, 1.0, None if movement is None else 0.0)
        part = settle.PartMoves("leaflet", distance, displacement, movement)
        check = settle.SettledCheck(2.0, distance, 1.0, 1, False, movement, [still, part], nothing=1e-12)
        return settled_line.line(check, span)

    def test_a_swing_through_the_equilibrium_is_not_called_settled(self):
        line = self.line(1e-6, 0.03)
        self.assertTrue(line.startswith("settled: no."), line)
        self.assertIn("(limit 0.01 %), but part 'leaflet' moved 0.03 in the last 5 % of the step. ", line)
        self.assertIn(ASK, line)

    def test_a_movement_that_is_not_known(self):
        near, far = self.line(1e-6, None), self.line(0.3, None)
        self.assertTrue(near.startswith("settled: not known."), near)
        self.assertTrue(far.startswith("settled: no."), far)
        for line in (near, far):
            self.assertRegex(line, "[Ww]hether it still moves is not known")

    def test_no_figure_from_far_away(self):
        self.assertIn("about 0.04 ", self.line(0.04, 0.0))
        for line in (self.line(0.0612, 0.02), self.line(0.0612, 0.02, displacement=0.0)):
            self.assertTrue(line.startswith("settled: no."), line)
            self.assertNotIn("0.061", line)
            self.assertIn("art 'leaflet' moved 0.02", line)
        self.assertIn("no displacement of its own", line)


if __name__ == "__main__":
    unittest.main()
