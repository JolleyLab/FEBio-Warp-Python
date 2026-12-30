"""tools/run_tests.py says what a run had (docs/design/testing.md, TT8).

The header line names the commit and each optional input, found or missing;
--require-data stops before any test runs when an input a run needs to count
is missing; and the skips are counted under a few reasons. --devices splits
one run between devices by module (testing.md, TT10): every test here that
reaches it lists the split (--list) and runs nothing, but one: a real run on
the CPU alone of one small module, which shows that a device's process is
started and reports, and that it starts no further one.

Standard library only, as the runner is; in the ci list.
"""

import importlib.util
import io
import json
import os
import re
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


class Outcomes(unittest.TestCase):
    def test_a_class_set_up_that_fails_first(self):
        """An error before any test has started is reported, and the tests
        after it run and are recorded."""

        class Broken(unittest.TestCase):
            @classmethod
            def setUpClass(cls):
                raise ValueError("made to fail")

            def test_a(self):
                pass

        class Sound(unittest.TestCase):
            def test_b(self):
                pass

        load = unittest.defaultTestLoader.loadTestsFromTestCase
        runner = unittest.TextTestRunner(stream=io.StringIO(), resultclass=run_tests.TimedResult)
        result = runner.run(unittest.TestSuite([load(Broken), load(Sound)]))
        self.assertEqual((len(result.errors), result.testsRun), (1, 1))
        self.assertEqual([r["outcome"] for r in result.records], ["passed"])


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


def split_of(*args, **environ):
    """The header and {device: [modules]} of a --devices --list run of the ci tier's tooling area."""
    done = run("--tier", "ci", "--domain", "tooling", "--list", *args, **environ)
    if done.returncode != 0:
        raise AssertionError(done.stdout + done.stderr)
    lines = done.stdout.splitlines()
    head = next(line for line in lines if line.startswith("devices "))
    split = {}
    for line in lines:
        parts = line.split()
        if len(parts) == 3 and parts[0] in ("cpu", "cuda:0", "cuda:1") and parts[1].startswith("test"):
            split.setdefault(parts[0], []).append(parts[1])
    return head, split


class Devices(unittest.TestCase):
    """--devices: the CPU runs every module, the CUDA devices share them out, by seconds when told them."""

    @classmethod
    def setUpClass(cls):
        done = run("--tier", "ci", "--domain", "tooling", "--list")
        assert done.returncode == 0, done.stdout + done.stderr
        cls.modules = sorted(
            {line.split()[1].split(".")[0] for line in done.stdout.splitlines() if re.match(r"ci +test\w*\.", line)}
        )
        cls.head, cls.split = split_of("--devices", "cpu,cuda:0,cuda:1")

    def test_the_cuda_shares_are_disjoint_and_cover_every_module(self):
        a, b = set(self.split.get("cuda:0", [])), set(self.split.get("cuda:1", []))
        self.assertTrue(a and b, self.head)
        self.assertEqual(a & b, set())
        self.assertEqual(sorted(a | b), self.modules)
        self.assertEqual(sorted(self.split["cpu"]), self.modules)

    def test_without_times_the_split_is_by_test_count_and_says_so(self):
        self.assertIn("balance: by test count (no times file)", self.head)

    def test_the_balance_follows_the_times(self):
        # One module timed far longer than all the rest: it has a device to itself.
        heavy = self.modules[0]
        records = [{"test": f"{m}.T.test_a", "seconds": 1000.0 if m == heavy else 1.0} for m in self.modules]
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "times.json")
            with open(path, "w") as f:
                json.dump({"device": "cuda:0", "tests": records}, f)
            head, split = split_of("--devices", "cpu,cuda:0,cuda:1", "--balance", path)
        self.assertIn("balance: by the seconds of times.json", head)
        alone = [d for d in ("cuda:0", "cuda:1") if heavy in split.get(d, [])]
        self.assertEqual(len(alone), 1)
        self.assertEqual(split[alone[0]], [heavy])

    def test_the_split_weighs_untimed_modules_by_the_mean(self):
        shares, load = run_tests.split_modules({"a": 10, "b": 10, "c": 1}, ["cuda:0", "cuda:1"], {"a": 100.0})
        # "b" is not timed: 10 tests at a's 10 s each, so a and b go to different devices, and c (10 s)
        # to the first of the two, which tie.
        self.assertEqual(shares, {"cuda:0": ["a", "c"], "cuda:1": ["b"]})
        self.assertEqual(sorted(load.values()), [100.0, 110.0])

    def test_times_that_name_no_selected_module_fall_back_to_test_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "times.json")
            with open(path, "w") as f:
                json.dump({"device": "cuda:0", "tests": [{"test": "test_not_here.T.test_a", "seconds": 5.0}]}, f)
            head, split = split_of("--devices", "cpu,cuda:0,cuda:1", "--balance", path)
        self.assertIn("balance: by test count (the times files time none of the selected modules)", head)
        self.assertTrue(split.get("cuda:0") and split.get("cuda:1"), head)

    def test_a_device_runs_in_a_process_of_its_own(self):
        done = run("--tier", "ci", "--devices", "cpu", "--modules", "test_suites")
        self.assertEqual(done.returncode, 0, done.stdout[-2000:] + done.stderr)
        lines = done.stdout.splitlines()
        # One plan, from this process; one header, from the device's; no --devices below it.
        self.assertEqual(sum(line.startswith("devices cpu, split by module") for line in lines), 1)
        self.assertEqual(sum(line.startswith("tier ci, areas all, device cpu, ") for line in lines), 1)
        self.assertRegex(lines[-1], r"^devices: cpu \d+ tests OK in \d+ s; wall \d+ s")

    def test_a_share_with_only_tests_above_the_tier_runs_them_as_skips(self):
        # The valve area holds a module whose one test is comprehensive (test_valve_closure); if that
        # changes, the test is skipped rather than made to load every module to look for another.
        done = run("--tier", "quick", "--domain", "valve", "--list")
        tiers = {}
        for line in done.stdout.splitlines():
            match = re.match(r"(quick|comprehensive|all) +(test\w*)\.", line)
            if match:
                tiers.setdefault(match.group(2), set()).add(match.group(1))
        above = sorted(m for m, ts in tiers.items() if "quick" not in ts)
        if not above:
            self.skipTest("every module of the valve area has a quick test")
        done = run("--tier", "quick", "--modules", above[0])
        self.assertEqual(done.returncode, 0, done.stdout[-2000:] + done.stderr)
        self.assertIn(", 0 tests selected (", done.stdout)

    def test_balance_goes_with_devices(self):
        done = run("--tier", "ci", "--list", "--balance", "times.json")
        self.assertEqual(done.returncode, 2)
        self.assertIn("--balance goes with --devices", done.stderr)


if __name__ == "__main__":
    unittest.main()
