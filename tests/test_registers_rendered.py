"""The generated table of docs/design/deviations.md is current.

Section 0 of deviations.md is rendered from `analysis/choices.py` by
`tools/render_registers.py`. These tests fail when the file differs from
what the script would write (edit `choices.py`, then run the script), when a
`Choice` lacks a clause for one of its other values, and when a row id a
`Choice` cites is not a row of its register (an A id of beyond_febio.md,
any other of deviations.md).
"""

import importlib.util
import io
import pathlib
import re
import unittest
from contextlib import redirect_stdout

from febio_warp.analysis.choices import CHOICES

ROOT = pathlib.Path(__file__).resolve().parents[1]
DESIGN = ROOT / "docs" / "design"


def _tool():
    spec = importlib.util.spec_from_file_location("render_registers", ROOT / "tools" / "render_registers.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RenderedTests(unittest.TestCase):
    def test_section_0_is_current(self):
        out = io.StringIO()
        with redirect_stdout(out):
            status = _tool().main(["--check"])
        self.assertEqual(status, 0, out.getvalue())

    def test_every_choice_has_a_row(self):
        tool = _tool()
        block = tool.render_choices()
        for c in CHOICES:
            with self.subTest(argument=c.argument):
                self.assertIn(f"| {c.area} | `{c.argument}`, `{tool._flag(c.argument)}` |", block)

    def test_every_other_value_has_a_short_clause(self):
        for c in CHOICES:
            with self.subTest(argument=c.argument):
                self.assertEqual(set(c.brief or {}), set(c.values) - {c.default})
                for clause in (c.brief or {}).values():
                    self.assertNotIn(";", clause, "the table separates the clauses with semicolons")
                    self.assertNotIn("|", clause)
                self.assertLessEqual(sum(len(t.split()) for t in (c.brief or {}).values()), 40)

    def test_every_row_cited_exists(self):
        """An A id is a row of beyond_febio.md; any other id is a row of deviations.md."""
        additions = set(re.findall(r"^\| (A\d+) \|", (DESIGN / "beyond_febio.md").read_text(), re.M))
        deviations = set(re.findall(r"^\| (\d+[a-z]?) \|", (DESIGN / "deviations.md").read_text(), re.M))
        for c in CHOICES:
            for row in c.rows:
                with self.subTest(argument=c.argument, row=row):
                    self.assertIn(row, additions if row.startswith("A") else deviations)


if __name__ == "__main__":
    unittest.main()
