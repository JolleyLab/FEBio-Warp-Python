"""The manifest of the test suites, tests/unittest_suites.py, is whole and consistent.

Every test file is in an area, every file the manifest names exists, every
name in the ci list loads and is a quick-tier test, and every area has a ci
test. Without this check a new test file would run in no area's run, and a
renamed test would drop out of what GitHub Actions runs with nothing said.

Plain Python; this module is itself in the ci list.
"""

import os
import unittest

import unittest_suites
from support import TIER_ATTRIBUTE, tier_of

TESTS = os.path.dirname(os.path.abspath(__file__))


def tests_of(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from tests_of(item)
        else:
            yield item


class Manifest(unittest.TestCase):
    def test_every_test_file_is_in_an_area(self):
        files = {f for f in os.listdir(TESTS) if f.startswith("test_") and f.endswith(".py")}
        placed = {f for names in unittest_suites.DOMAINS.values() for f in names}
        self.assertEqual(sorted(files - placed), [], "test files in no area of tests/unittest_suites.py, DOMAINS")

    def test_every_file_named_exists(self):
        missing = sorted(
            f"{area}: {f}"
            for area, files in unittest_suites.DOMAINS.items()
            for f in files
            if not os.path.isfile(os.path.join(TESTS, f))
        )
        self.assertEqual(missing, [], "files named in tests/unittest_suites.py, DOMAINS, that do not exist")

    def test_every_ci_name_loads_a_quick_test(self):
        self.assertEqual(len(set(unittest_suites.CI)), len(unittest_suites.CI), "a name is repeated in CI")
        for name in unittest_suites.CI:
            with self.subTest(name=name):
                loader = unittest.TestLoader()
                tests = list(tests_of(loader.loadTestsFromName(name)))
                self.assertEqual(loader.errors, [], f"{name} does not load")
                self.assertTrue(tests, f"{name} names no test")
                above = [t.id() for t in tests if tier_of(t) != "quick"]
                self.assertEqual(above, [], f"{name} names tests above the quick tier ({TIER_ATTRIBUTE})")

    def test_every_area_has_a_ci_test(self):
        modules = {name.split(".")[0] for name in unittest_suites.CI}
        empty = sorted(
            area
            for area, files in unittest_suites.DOMAINS.items()
            if not any(f.removesuffix(".py") in modules for f in files)
        )
        self.assertEqual(empty, [], "areas with no test in tests/unittest_suites.py, CI")


if __name__ == "__main__":
    unittest.main()
