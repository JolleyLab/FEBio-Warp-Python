"""The table of the solver options, docs/solver_options.md, is in step with the code.

The page lists every key of the linear solve, every linear preset and the
settings every cuDSS solve runs with, and says of each whether it is cuDSS's
or ours. This test fails when a key, a preset or a value is added to the code
and not to the page, when a row names a flag the command line does not have
or a test file that does not exist, and when a cuDSS parameter it names is
not one this package pins. The presets table is the one
`choices.presets_table()` renders from the registry, so a page left stale
fails here, with the command that renders it again.

Plain Python: the constants of solvers/linear/cudss.py and warp_linear.py are
read from their source, so that the test runs without Warp.
"""

import argparse
import ast
import contextlib
import pathlib
import re
import unittest
from unittest import mock

from febio_warp.analysis.choices import (
    LINEAR_KEYS,
    LINEAR_PRESET_ALIASES,
    LINEAR_PRESETS,
    choice,
    presets_table,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "solver_options.md"
LINEAR = ROOT / "src" / "febio_warp" / "solvers" / "linear"
KEY_COLUMNS = [
    "Key (flag)",
    "Values (default first)",
    "In cuDSS, or ours",
    "What it does",
    "When to use",
    "Accuracy",
    "Status",
    "Refused when",
    "Test",
]
ALWAYS_COLUMNS = ["What", "In cuDSS, or ours", "Note"]
PRESET_COLUMNS = ["Preset", "Expands to", "Status", "When to use", "Old name"]
STATUSES = ("default", "supported", "exploration only")
OWNERS = ("cuDSS", "ours", "both")
#: The terms of the matrix type a cell may name beside a parameter:
#: nvmath-python's DirectSolverMatrixType and its view, as `make_solver` sets them.
MATRIX_TYPE = ("GENERAL", "SYMMETRIC", "LOWER")
#: Parameters pinned outside SETTINGS (`_pinned_values`): the matching, the deterministic mode and the levels of a run.
PINNED_OUTSIDE_SETTINGS = ("MATCHING_ALG", "DETERMINISTIC_MODE", "ND_NLEVELS")
TEST_FILE = re.compile(r"`(tests/[\w/]+\.py)`")
CODE = re.compile(r"`([^`]+)`")


def cells(line):
    parts = re.split(r"(?<!\\)\|", line.strip())
    return [c.strip() for c in parts[1:-1]]


def table_lines(text, heading):
    """The lines of the tables under `## heading`."""
    section = text.split(f"\n## {heading}\n", 1)[1].split("\n## ", 1)[0]
    return [line for line in section.splitlines() if line.startswith("|")]


def table(text, heading):
    """The header and rows of the first table under `## heading`."""
    lines = table_lines(text, heading)
    return cells(lines[0]), [cells(line) for line in lines[2:]]


def source_constants(path, *names):
    """The literal values of module-level assignments `names` in `path`."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in names:
                found[node.targets[0].id] = ast.literal_eval(node.value)
    return [found[name] for name in names]


def function_source(path, name):
    text = path.read_text(encoding="utf-8")
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.get_source_segment(text, node)


def toml(value):
    """A value as a run file writes it."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return f'"{value}"' if isinstance(value, str) else str(value)


def run_options():
    """The option strings of `febio_warp run`, from the parser `main` builds."""
    from febio_warp.__main__ import main

    seen = {}

    class Built(Exception):
        pass

    def capture(self, *args, **kwargs):
        seen["parser"] = self
        raise Built

    with mock.patch.object(argparse.ArgumentParser, "parse_args", capture):
        with contextlib.suppress(Built):
            main(["run", "x.feb"])
    sub = next(a for a in seen["parser"]._actions if isinstance(a, argparse._SubParsersAction))
    return set(sub.choices["run"]._option_string_actions)


class SolverOptionsPage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = PAGE.read_text(encoding="utf-8")
        cls.key_header, key_rows = table(cls.text, "Keys")
        cls.always_header, cls.always = table(cls.text, "Always on")
        cls.preset_header, preset_rows = table(cls.text, "Presets")
        cls.keys = {CODE.match(row[0]).group(1): row for row in key_rows}
        cls.presets = {CODE.match(row[0]).group(1): row for row in preset_rows}
        cudss = LINEAR / "cudss.py"
        cls.settings, cls.factor_dtypes, cls.refines, cls.pivots = source_constants(
            cudss, "SETTINGS", "FACTOR_DTYPES", "REFINES", "PIVOTS"
        )
        (cls.methods,) = source_constants(LINEAR / "warp_linear.py", "METHODS")
        cls.pinned_source = function_source(cudss, "_pinned_values")
        cls.make_solver_source = function_source(cudss, "make_solver")

    def column(self, row, name):
        return row[KEY_COLUMNS.index(name)]

    def test_the_tables_have_their_columns(self):
        self.assertEqual(self.key_header, KEY_COLUMNS)
        self.assertEqual(self.always_header, ALWAYS_COLUMNS)
        self.assertEqual(self.preset_header, PRESET_COLUMNS)

    def test_every_key_has_a_row(self):
        for key in ("linear_preset", *LINEAR_KEYS):
            with self.subTest(key=key):
                self.assertIn(key, self.keys, "no row in the keys table of docs/solver_options.md")
        self.assertEqual(set(self.keys), {"linear_preset", *LINEAR_KEYS}, "a row names a key the code does not have")

    def test_every_preset_has_a_row_with_its_keys(self):
        self.assertEqual(set(self.presets), set(LINEAR_PRESETS), "the presets table and LINEAR_PRESETS differ")
        for name, values in LINEAR_PRESETS.items():
            expands = self.presets[name][PRESET_COLUMNS.index("Expands to")]
            for key, value in values.items():
                with self.subTest(preset=name, key=key):
                    self.assertIn(f"`{key}={toml(value)}`", expands)

    def test_the_presets_table_is_rendered_from_the_registry(self):
        self.assertEqual(
            "\n".join(table_lines(self.text, "Presets")),
            presets_table(),
            "the presets table of docs/solver_options.md is not the one LINEAR_PRESETS and LINEAR_PRESET_INFO "
            "give: run `uv run tools/render_registers.py`",
        )

    def test_the_old_names_are_in_the_table(self):
        column = PRESET_COLUMNS.index("Old name")
        for old, new in LINEAR_PRESET_ALIASES.items():
            with self.subTest(old=old):
                self.assertEqual(self.presets[new][column], f"`{old}`")

    def test_every_value_is_in_its_row(self):
        values = {
            "linear_preset": list(LINEAR_PRESETS),
            "linear_solver": self.methods,
            "contact_pattern": list(choice("contact_pattern").values),
            "factor_dtype": self.factor_dtypes,
            "refine": self.refines,
            "pivot": self.pivots,
            "symmetric": (False, True),
        }
        self.assertIn("AUTO", self.pivots)
        self.assertIn("NONE", self.pivots)
        for key, listed in values.items():
            cell = self.column(self.keys[key], "Values (default first)")
            for value in listed:
                with self.subTest(key=key, value=value):
                    shown = toml(value) if isinstance(value, bool) else value
                    self.assertIn(f"`{shown}`", cell)

    def test_every_flag_exists(self):
        options = run_options()
        for key, row in self.keys.items():
            flags = re.findall(r"`(--[\w-]+)`", row[0])
            with self.subTest(key=key):
                self.assertTrue(flags, "the Key cell names no flag")
                for flag in flags:
                    self.assertIn(flag, options, f"{flag} is not an option of febio_warp run")

    def test_every_test_cell_names_files_that_exist(self):
        for key, row in self.keys.items():
            with self.subTest(key=key):
                files = TEST_FILE.findall(self.column(row, "Test"))
                self.assertTrue(files, "the Test cell names no file under tests/")
                for name in files:
                    self.assertTrue((ROOT / name).is_file(), f"{name} does not exist")

    def test_every_status_is_one_of_three(self):
        cells_ = [self.column(row, "Status") for row in self.keys.values()]
        cells_ += [row[PRESET_COLUMNS.index("Status")] for row in self.presets.values()]
        for cell in cells_:
            with self.subTest(cell=cell):
                self.assertTrue(
                    cell.startswith(STATUSES), "a Status starts with default, supported or exploration only"
                )

    def test_every_owner_cell_names_pinned_parameters(self):
        known = set(self.settings) | set(PINNED_OUTSIDE_SETTINGS) | set(MATRIX_TYPE)
        for name in PINNED_OUTSIDE_SETTINGS:
            self.assertIn(name, self.pinned_source, f"cudss._pinned_values does not set {name}")
        for term in MATRIX_TYPE:
            self.assertIn(f".{term}", self.make_solver_source, f"cudss.make_solver does not use {term}")
        owners = [self.column(row, "In cuDSS, or ours") for row in self.keys.values()]
        owners += [row[ALWAYS_COLUMNS.index("In cuDSS, or ours")] for row in self.always]
        for cell in owners:
            with self.subTest(cell=cell):
                self.assertTrue(cell.startswith(OWNERS), "the cell starts with cuDSS, ours or both")
                for name in re.findall(r"`([A-Z][A-Z0-9_]+)`", cell):
                    self.assertIn(name, known, f"{name} is not a cuDSS parameter this package pins")

    def test_every_pinned_setting_is_named(self):
        for name in [*self.settings, *PINNED_OUTSIDE_SETTINGS]:
            with self.subTest(parameter=name):
                self.assertIn(f"`{name}`", self.text)

    def test_the_readme_links_the_page(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertTrue("(docs/solver_options.md)" in readme, "README.md does not link docs/solver_options.md")


if __name__ == "__main__":
    unittest.main()
