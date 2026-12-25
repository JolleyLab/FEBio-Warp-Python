"""The register of what runs here and is not in FEBio is complete.

docs/design/beyond_febio.md lists every addition that FEBio does not have.
This test reads the code for the three ways an addition can be asked for and
fails when the page does not name one, so a commit that adds a feature past
FEBio cannot leave the register behind:

    a value of a `build_system` choice that is not FEBio's value
    an argument of `build_system` that is not a choice
    a material type marked FEBio-Warp only
    a linear preset (a named set of the linear solve)

Each name must be in a row of the register's table, and each row must have
its six cells, a unique id and a Test cell that names a file under tests/
that exists. It checks the form of a row, not what the row says.
"""

import inspect
import pathlib
import re
import unittest

from febio_warp.analysis.choices import CHOICES
from febio_warp.analysis.steps import build_system
from febio_warp.materials.discrete import FEBIO_WARP_ONLY_TYPES, TRUSS_LAWS
from febio_warp.output.truss_force import AXIAL_FORCE

ROOT = pathlib.Path(__file__).resolve().parents[1]
REGISTER = ROOT / "docs" / "design" / "beyond_febio.md"

#: Values of a choice that are not FEBio's and are not additions either:
#: another form of something FEBio has or had (the stiffness of 4.13.0 for
#: mass damping and the slide-line), listed in the table of
#: docs/design/deviations.md, section 0, which tools/render_registers.py
#: generates. A new entry here needs its clause there (`Choice.brief`).
OTHER_FORMS = {
    ("contact", "febio-4.13"),
    ("damping_tangent", "febio-4.13"),
    ("damping_tangent", "consistent"),
    ("damping_tangent", "exact"),
    ("slide_line_tangent", "febio-4.13"),
    ("nonlinear", "newton"),
    ("nonlinear", "reuse"),
    ("material_tangent", "exact"),
    ("solids", "warp.fem"),
    ("beam_retry", "restored"),
    ("line_search", "bracket"),
    ("line_search", "edge-contact"),
    ("contact_pattern", "neighbours"),
    ("contact_pattern", "near"),
}
#: Arguments of `build_system` that are neither a choice nor an addition.
PLAIN_ARGUMENTS = {"model", "device"}
MISSING = "not named in a row of docs/design/beyond_febio.md: add its row (AGENTS.md, Mechanics conventions)"
#: The columns of the register's table, in order.
COLUMNS = ["Id", "Addition (how it is asked for)", "Nearest in FEBio", "How it reduces to FEBio", "Test", "Status"]
TEST_FILE = re.compile(r"`(tests/[\w/]+\.py)`")


def cells(line):
    """The cells of a Markdown table row, with escaped pipes kept inside a cell."""
    parts = re.split(r"(?<!\\)\|", line.strip())
    return [c.strip() for c in parts[1:-1]]


def register_rows(text):
    """The header and the rows of the register's table (section 2)."""
    section = text.split("## 2. The register", 1)[1].split("\n## ", 1)[0]
    lines = [line for line in section.splitlines() if line.startswith("|")]
    return cells(lines[0]), [cells(line) for line in lines[2:]]


class RegisterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        page = REGISTER.read_text()
        cls.header, cls.rows = register_rows(page)
        # Names are looked for in the rows of the table, not anywhere on the page.
        cls.text = "\n".join(" | ".join(row) for row in cls.rows)
        cls.deviations = (ROOT / "docs" / "design" / "deviations.md").read_text()
        # The rows of the generated table of deviations.md, section 0, by argument.
        cls.defaults = {
            m.group(1): m.group(0) for m in re.finditer(r"^\| [^|]+ \| `(\w+)`, `--[\w-]+` \|.*$", cls.deviations, re.M)
        }

    def test_the_table_has_its_columns(self):
        self.assertEqual(self.header, COLUMNS)
        self.assertGreater(len(self.rows), 0)

    def test_every_row_is_complete_with_a_unique_id(self):
        ids = []
        for row in self.rows:
            with self.subTest(row=row[0] if row else ""):
                self.assertEqual(len(row), len(COLUMNS), "a row of the register has the wrong number of cells")
                self.assertRegex(row[0], r"^A\d+$")
                self.assertTrue(all(row), "a cell of the register is empty")
                ids.append(row[0])
        self.assertEqual(len(ids), len(set(ids)), "an id of the register is used twice")

    def test_every_row_names_a_test_file_that_exists(self):
        for row in self.rows:
            with self.subTest(row=row[0]):
                files = TEST_FILE.findall(row[COLUMNS.index("Test")])
                self.assertTrue(files, "the Test cell names no file under tests/")
                for name in files:
                    self.assertTrue((ROOT / name).is_file(), f"{name} does not exist")

    def test_deviations_does_not_list_additions(self):
        """One home per fact: deviations.md, section 2, points here and has no table."""
        section = self.deviations.split("## 2. Additions that FEBio does not have", 1)[1].split("\n## ", 1)[0]
        self.assertIn("beyond_febio.md", section)
        self.assertNotIn("\n|", section)

    def test_every_choice_value_that_is_not_febio_is_named(self):
        for c in CHOICES:
            for value in c.values:
                if value == c.febio:
                    continue
                with self.subTest(argument=c.argument, value=value):
                    if (c.argument, value) in OTHER_FORMS:
                        row = self.defaults.get(c.argument, "")
                        self.assertTrue(f'`"{value}"`:' in row, "no clause in deviations.md, section 0")
                    else:
                        self.assertTrue(f'`{c.argument}="{value}"`' in self.text, MISSING)

    def test_every_other_argument_of_build_system_is_named(self):
        choices = {c.argument for c in CHOICES}
        for name in inspect.signature(build_system).parameters:
            if name in choices or name in PLAIN_ARGUMENTS:
                continue
            with self.subTest(argument=name):
                self.assertTrue(f"`{name}`" in self.text, MISSING)

    def test_every_material_type_febio_does_not_have_is_named(self):
        for febio_type in FEBIO_WARP_ONLY_TYPES:
            with self.subTest(type=febio_type):
                self.assertTrue(f"`{febio_type}`" in self.text, MISSING)
        # Every truss type string but FEBio's own is in that list.
        self.assertEqual(set(TRUSS_LAWS) - {"linear truss"}, set(FEBIO_WARP_ONLY_TYPES) & set(TRUSS_LAWS))

    def test_every_linear_preset_is_named(self):
        from febio_warp.analysis.choices import LINEAR_PRESETS

        for name in LINEAR_PRESETS:
            with self.subTest(linear_preset=name):
                self.assertTrue(f"`{name}`" in self.text, MISSING)

    def test_the_output_of_our_own_is_named(self):
        self.assertTrue(f"`{AXIAL_FORCE}`" in self.text, MISSING)

    def test_solving_again_from_a_state_is_named(self):
        from febio_warp.analysis import restart

        self.assertTrue(f"`{restart.equilibrate.__name__}(system, state)`" in self.text, MISSING)

    def test_the_agents_file_points_here(self):
        self.assertTrue("docs/design/beyond_febio.md" in (ROOT / "AGENTS.md").read_text())


if __name__ == "__main__":
    unittest.main()
