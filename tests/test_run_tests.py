"""tools/run_tests.py says what a run had (docs/design/testing.md, TT8).

The header line names the commit and each optional input, found or missing;
--require-data stops before any test runs when an input a run needs to count
is missing; and the skips are counted under a few reasons.

Standard library only, as the runner is; in the ci list.
"""

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNNER = os.path.join(ROOT, "tools", "run_tests.py")

_spec = importlib.util.spec_from_file_location("run_tests", RUNNER)
run_tests = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_tests)


def run(*args, **environ):
    """The runner in a child process, with these variables set (an empty value removes one)."""
    env = dict(os.environ)
    for name, value in environ.items():
        if value:
            env[name] = value
        else:
            env.pop(name, None)
    return subprocess.run([sys.executable, RUNNER, *args], capture_output=True, text=True, env=env, cwd=ROOT)


class Header(unittest.TestCase):
    def test_the_line_names_the_commit_and_each_input(self):
        line = run_tests.header(
            "comprehensive",
            ["contact"],
            "cuda:0",
            120,
            3,
            "abc1234",
            True,
            {"FEBIO_TEST_SUITE": True, "FEBIO_MODEL_REPOSITORY": False, "FEBIO_WARP_FBS_MODULE": False, "cudss": True},
        )
        self.assertEqual(
            line,
            "tier comprehensive, areas contact, device cuda:0, 120 tests selected (3 more above the tier, skipped); "
            "commit abc1234 clean; test suite found, model repository missing, fbs reader missing, cuDSS found",
        )

    def test_a_cpu_run_names_no_cudss_and_a_dirty_tree_says_so(self):
        found = {"FEBIO_TEST_SUITE": True, "FEBIO_MODEL_REPOSITORY": True, "FEBIO_WARP_FBS_MODULE": False}
        line = run_tests.header("quick", [], "cpu", 5, 0, "abc1234", False, found)
        self.assertIn("areas all, device cpu", line)
        self.assertIn("commit abc1234 uncommitted changes;", line)
        self.assertNotIn("cuDSS", line)

    def test_a_folder_is_found_only_when_it_exists(self):
        with tempfile.TemporaryDirectory() as folder:
            environ = {"FEBIO_TEST_SUITE": folder, "FEBIO_MODEL_REPOSITORY": os.path.join(folder, "absent")}
            found = run_tests.inputs_found("cpu", environ)
        self.assertTrue(found["FEBIO_TEST_SUITE"])
        self.assertFalse(found["FEBIO_MODEL_REPOSITORY"])
        self.assertNotIn("cudss", found)

    def test_the_fbs_folder_needs_the_module_in_it(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertFalse(run_tests.inputs_found("cpu", {"FEBIO_WARP_FBS_MODULE": folder})["FEBIO_WARP_FBS_MODULE"])
            open(os.path.join(folder, "fbs.cpython-312-x86_64-linux-gnu.so"), "w").close()
            self.assertTrue(run_tests.inputs_found("cpu", {"FEBIO_WARP_FBS_MODULE": folder})["FEBIO_WARP_FBS_MODULE"])

    def test_a_listed_run_prints_the_header(self):
        with tempfile.TemporaryDirectory() as folder:
            done = run(
                "--tier", "ci", "--domain", "tooling", "--list", FEBIO_TEST_SUITE=folder, FEBIO_MODEL_REPOSITORY=""
            )
        self.assertEqual(done.returncode, 0, done.stderr)
        line = next(line for line in done.stdout.splitlines() if line.startswith("tier ci"))
        self.assertRegex(
            line,
            r"; commit ([0-9a-f]{7,} (clean|uncommitted changes)|unknown unknown tree); test suite found, model repository missing",
        )


class RequireData(unittest.TestCase):
    def test_a_variable_that_points_nowhere_stops_the_run(self):
        with tempfile.TemporaryDirectory() as folder:
            done = run(
                "--tier",
                "ci",
                "--require-data",
                "--list",
                FEBIO_TEST_SUITE=os.path.join(folder, "absent"),
                FEBIO_MODEL_REPOSITORY=folder,
            )
        self.assertEqual(done.returncode, 2)
        self.assertIn("test suite missing: set FEBIO_TEST_SUITE", done.stderr)
        self.assertNotIn("model repository missing", done.stderr)
        self.assertNotIn("tests selected", done.stdout)

    def test_on_cpu_cudss_is_not_required(self):
        with tempfile.TemporaryDirectory() as folder:
            done = run(
                "--tier",
                "ci",
                "--domain",
                "tooling",
                "--list",
                "--require-data",
                "--device",
                "cpu",
                FEBIO_TEST_SUITE=folder,
                FEBIO_MODEL_REPOSITORY=folder,
            )
        self.assertEqual(done.returncode, 0, done.stderr)


class Skips(unittest.TestCase):
    def test_messages_are_grouped_by_reason(self):
        messages = [
            "comprehensive tier (every FEBio suite parameter set); set FEBIO_WARP_TEST_LEVEL=comprehensive",
            "all tier (a whole application run, about 3 minutes); set FEBIO_WARP_TEST_LEVEL=all",
            "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite",
            "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite",
            "set FEBIO_MODEL_REPOSITORY to a folder with the inputs of the FEBio model repository",
            "needs nvmath-python, CuPy and FEBIO_WARP_TEST_DEVICE=cuda:N",
            "nvmath-python is installed and the device is a GPU",
            "CUDA graph capture needs a GPU",
            "h5py is not installed",
            "the NumPy check is written for triangles",
        ]
        self.assertEqual(
            run_tests.group_skips(messages),
            {
                "above the tier": 2,
                "no FEBio test suite": 2,
                "not for this device": 2,
                "no model repository": 1,
                "needs cuDSS on a GPU": 1,
                "a package missing": 1,
                "other": 1,
            },
        )


if __name__ == "__main__":
    unittest.main()
