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
        self.assertRegex(line, r"time 5, is about 0\.00017 .*0\.32 % of the largest .* part 'Part1'\), over the limit")
        self.assertIn(ASK, line)
        self.assertEqual(ran.text.splitlines()[-1], line)  # after every file
        self.assertFalse(record["settled"]["within"])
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
        self.assertTrue(line.endswith("within the limit of 0.01 %"), line)
        self.assertTrue(record["settled"]["within"])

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
    def line(self, distance, movement, displacement=1.0):
        still = settle.PartMoves("still", 0.0, 1.0, None if movement is None else 0.0)
        part = settle.PartMoves("leaflet", distance, displacement, movement)
        return settled_line.line(
            settle.SettledCheck(2.0, distance, 1.0, 1, False, movement, [still, part], nothing=1e-12)
        )

    def test_a_swing_through_the_equilibrium_is_not_called_settled(self):
        line = self.line(1e-6, 0.03)
        self.assertIn("within the limit of 0.01 %, but it moved 0.03 just before, so it is not at rest", line)
        self.assertIn("leaflet", line)
        self.assertIn(ASK, line)
        self.assertIn("whether it still moves is not known", self.line(1e-6, None))

    def test_a_distance_from_far_away_is_called_rough(self):
        self.assertIn("rough figure), over", self.line(0.26, 0.0))
        self.assertNotIn("rough", self.line(0.01, 0.0))

    def test_a_part_with_no_displacement(self):
        self.assertIn("no displacement to compare with), over", self.line(1e-3, 0.0, displacement=0.0))


if __name__ == "__main__":
    unittest.main()
