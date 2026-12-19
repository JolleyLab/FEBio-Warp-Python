"""Run the tests of one tier, optionally of some areas only.

    uv run tools/run_tests.py --tier ci                        # what GitHub Actions runs
    uv run tools/run_tests.py                                  # quick, CPU
    uv run tools/run_tests.py --tier comprehensive --device cuda:0
    uv run tools/run_tests.py --tier quick --domain contact --domain rigid
    uv run tools/run_tests.py --tier ci --list                 # names only, nothing run
    uv run tools/run_tests.py --tier all --times times.json    # per-test seconds and outcome
    uv run tools/run_tests.py --tier comprehensive --device cuda:0 --require-data   # a run that counts

The tiers are nested (ci within quick within comprehensive within all) and are
described in tests/support.py; the areas and the ci list are in
tests/unittest_suites.py. The tests run in this one process, serially, with
unittest. `uv run -m unittest discover -s tests` keeps working for quick,
comprehensive and all, with FEBIO_WARP_TEST_LEVEL naming the tier.

The header line names what the run had: the commit and whether the tree was
clean, and each optional input, found or missing (INPUTS). At the end the
skips are counted by reason (SKIP_REASONS). A comprehensive run counts toward
a merge only with the inputs in REQUIRED (docs/design/testing.md, section 8.2);
--require-data stops before any test runs when one of them is missing.

Standard library only. The exit status is not zero on a failure, an error,
when no test is selected, or (2) when --require-data finds an input missing.
"""

import argparse
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS = os.path.join(ROOT, "tests")
TIERS = ("ci", "quick", "comprehensive", "all")

# The optional inputs a run may lack, with the words the header uses. Each is
# found as the tests look for it: the two folders by the variable naming an
# existing folder, FEBio Studio's reader as tests/studio_support.py finds it,
# and cuDSS (on a CUDA device only) by its Python modules importing.
INPUTS = (
    ("FEBIO_TEST_SUITE", "test suite"),
    ("FEBIO_MODEL_REPOSITORY", "model repository"),
    ("FEBIO_WARP_FBS_MODULE", "fbs reader"),
    ("cudss", "cuDSS"),
)
# What a run needs to count (testing.md, section 8.2). The fbs reader is
# reported but not required: few tests read it and it is built from source.
REQUIRED = ("FEBIO_TEST_SUITE", "FEBIO_MODEL_REPOSITORY", "cudss")

# The skip messages, collapsed into a few reasons: the first pattern that
# matches names the reason, and a message no pattern matches is "other".
SKIP_REASONS = (
    (r"^(comprehensive|all) tier \(", "above the tier"),
    (r"FEBIO_TEST_SUITE", "no FEBio test suite"),
    (r"FEBIO_MODEL_REPOSITORY|model repository", "no model repository"),
    (r"FEBIO_WARP_FBS_MODULE|fbs module", "no fbs reader"),
    (r"is installed and the device is a GPU", "not for this device"),
    (r"nvmath|cuDSS|CuPy", "needs cuDSS on a GPU"),
    (r"CUDA|GPU|device", "not for this device"),
    (r"not installed|are needed|needs Warp|not present", "a package missing"),
)


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--tier", choices=TIERS, default="quick", help="the tier to run (default: quick)")
    p.add_argument("--domain", action="append", default=[], metavar="AREA", help="only this area; may repeat")
    p.add_argument("--device", default=os.environ.get("FEBIO_WARP_TEST_DEVICE", "cpu"), help="cpu, cuda:0, ...")
    p.add_argument("--list", action="store_true", help="print the selected tests with their tier and run nothing")
    p.add_argument("--times", metavar="FILE", help="write each test's seconds and outcome to FILE as JSON")
    p.add_argument("-v", "--verbose", action="store_true", help="one line per test")
    p.add_argument("-k", action="append", default=[], metavar="PATTERN", help="as unittest -k; may repeat")
    p.add_argument("--durations", type=int, metavar="N", help="as unittest --durations")
    p.add_argument(
        "--require-data",
        action="store_true",
        help="stop before any test runs if an input a run needs to count is missing\n"
        "(the FEBio test suite, the model repository, and cuDSS on a CUDA device)",
    )
    return p.parse_args(argv)


def commit_state(root=ROOT):
    """The short commit of the checkout and whether its tree is clean, or ("unknown", None) without git."""
    try:
        commit = subprocess.run(
            ["git", "-C", root, "rev-parse", "--short=7", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        changes = subprocess.run(
            ["git", "-C", root, "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return "unknown", None
    return commit, not changes.strip()


def _fbs_found(environ):
    # As tests/studio_support.py, fbs_folder(), without importing it (it needs NumPy).
    path = environ.get("FEBIO_WARP_FBS_MODULE", "")
    if not path:
        spec = importlib.util.find_spec("fbs")
        if spec is None or not spec.origin:
            return False
        path = spec.origin
    if os.path.isfile(path):
        path = os.path.dirname(path)
    return os.path.isdir(path) and any(name.startswith("fbs.") for name in os.listdir(path))


def _cudss_found():
    # The modules febio_warp.solvers.linear.cudss imports; their import is what a test needs.
    try:
        import cupy  # noqa: F401
        import nvmath.sparse.advanced  # noqa: F401
    except Exception:  # an ImportError, or a CUDA library that fails to load
        return False
    return True


def inputs_found(device, environ=None):
    """Each optional input of INPUTS for this device, found (True) or missing (False). cuDSS only on CUDA."""
    environ = os.environ if environ is None else environ
    found = {}
    for name in ("FEBIO_TEST_SUITE", "FEBIO_MODEL_REPOSITORY"):
        path = environ.get(name, "")
        found[name] = bool(path) and os.path.isdir(path)
    found["FEBIO_WARP_FBS_MODULE"] = _fbs_found(environ)
    if device.startswith("cuda"):
        found["cudss"] = _cudss_found()
    return found


def header(tier, areas, device, selected, above, commit, clean, found):
    """The first line of a run: what was selected, the commit, and the optional inputs found or missing."""
    tree = "clean" if clean else "unknown tree" if clean is None else "uncommitted changes"
    data = ", ".join(f"{words} {'found' if found[name] else 'missing'}" for name, words in INPUTS if name in found)
    return (
        f"tier {tier}, areas {', '.join(areas) or 'all'}, device {device}, "
        f"{selected} tests selected ({above} more above the tier, skipped); "
        f"commit {commit} {tree}; {data}"
    )


def skip_reason(message):
    """The reason of SKIP_REASONS a skip message falls under."""
    for pattern, reason in SKIP_REASONS:
        if re.search(pattern, message):
            return reason
    return "other"


def group_skips(messages):
    """Counts of skips by reason, most first; ties in the order of SKIP_REASONS, "other" last."""
    counts = {}
    for message in messages:
        reason = skip_reason(message)
        counts[reason] = counts.get(reason, 0) + 1
    order = [reason for _, reason in SKIP_REASONS] + ["other"]
    return dict(sorted(counts.items(), key=lambda item: (-item[1], order.index(item[0]))))


def tests_of(suite):
    """The tests of a suite, flattened, in run order."""
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from tests_of(item)
        else:
            yield item


def module_of(name):
    return name.split(".")[0]


class TimedResult(unittest.TextTestResult):
    """Records each test's wall time, its outcome and how many kernel modules Warp added to its cache meanwhile."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records = []
        self._start = None
        self._cache_before = None

    @staticmethod
    def _cache_count():
        warp = sys.modules.get("warp")
        directory = getattr(getattr(warp, "config", None), "kernel_cache_dir", None)
        if not directory or not os.path.isdir(directory):
            return 0
        return sum(1 for _ in os.scandir(directory))

    def startTest(self, test):
        self._outcome = "passed"
        self._cache_before = self._cache_count()
        self._start = time.perf_counter()
        super().startTest(test)

    def _set(self, outcome):
        # A test's first non-pass outcome stands (a subtest failure is not undone by the test passing).
        if self._outcome == "passed":
            self._outcome = outcome

    def addFailure(self, test, err):
        self._set("failed")
        super().addFailure(test, err)

    def addError(self, test, err):
        self._set("error")
        super().addError(test, err)

    def addSkip(self, test, reason):
        self._set("skipped")
        super().addSkip(test, reason)

    def addExpectedFailure(self, test, err):
        self._set("expected failure")
        super().addExpectedFailure(test, err)

    def addUnexpectedSuccess(self, test):
        self._set("unexpected success")
        super().addUnexpectedSuccess(test)

    def addSubTest(self, test, subtest, err):
        if err is not None:
            self._set("failed" if issubclass(err[0], test.failureException) else "error")
        super().addSubTest(test, subtest, err)

    def stopTest(self, test):
        seconds = time.perf_counter() - (self._start or time.perf_counter())
        super().stopTest(test)
        self.records.append(
            {
                "test": test.id(),
                "seconds": round(seconds, 3),
                "outcome": self._outcome,
                "kernel_modules_added": self._cache_count() - (self._cache_before or 0),
            }
        )


def main(argv=None):
    args = parse(argv)

    commit, clean = commit_state()
    found = inputs_found(args.device)
    missing = [name for name in REQUIRED if found.get(name) is False]
    if args.require_data and missing:
        words = dict(INPUTS)
        how = {name: f"set {name} to its folder" for name in REQUIRED}
        how["cudss"] = 'install the "gpu" extra'
        for name in missing:
            print(f"run_tests: --require-data: {words[name]} missing: {how[name]}", file=sys.stderr)
        print(
            "run_tests: no test run; without it the run would not count (docs/design/testing.md, 8.2)", file=sys.stderr
        )
        return 2

    # Before any test module, or support.py, is imported.
    os.environ["FEBIO_WARP_TEST_LEVEL"] = "quick" if args.tier == "ci" else args.tier
    os.environ["FEBIO_WARP_TEST_DEVICE"] = args.device
    sys.path.insert(0, TESTS)
    import support
    import unittest_suites

    every_file = sorted(f for f in os.listdir(TESTS) if f.startswith("test") and f.endswith(".py"))
    unknown = [d for d in args.domain if d not in unittest_suites.DOMAINS]
    if unknown:
        known = ", ".join(sorted(unittest_suites.DOMAINS))
        sys.exit(f"run_tests: no area named {', '.join(unknown)}; the areas are {known}")
    if args.domain:
        files = sorted({f for d in args.domain for f in unittest_suites.DOMAINS[d]})
    else:
        files = every_file
    modules = [f[:-3] for f in files]

    loader = unittest.TestLoader()
    if args.k:
        loader.testNamePatterns = [p if "*" in p else f"*{p}*" for p in args.k]
    if args.tier == "ci":
        names = [n for n in unittest_suites.CI if module_of(n) in modules]
    else:
        names = modules
    suite = loader.loadTestsFromNames(names) if names else unittest.TestSuite()
    if loader.errors:
        for error in loader.errors:
            print(error, file=sys.stderr)

    tests = list(tests_of(suite))
    rank = support.LEVELS.index(os.environ["FEBIO_WARP_TEST_LEVEL"])
    tiers = {t.id(): support.tier_of(t) for t in tests}
    in_tier = [t for t in tests if support.LEVELS.index(tiers[t.id()]) <= rank]
    if args.tier == "ci":
        for t in in_tier:
            tiers[t.id()] = "ci"

    print(
        header(args.tier, args.domain, args.device, len(in_tier), len(tests) - len(in_tier), commit, clean, found),
        flush=True,
    )

    if args.list:
        counts = {}
        for t in tests:
            counts[tiers[t.id()]] = counts.get(tiers[t.id()], 0) + 1
            print(f"{tiers[t.id()]:<14} {t.id()}")
        order = ("ci",) + support.LEVELS
        print(", ".join(f"{tier} {counts[tier]}" for tier in order if tier in counts) + f"; total {len(tests)}")
        return 0 if in_tier else 1

    if not in_tier:
        print("run_tests: no test selected", file=sys.stderr)
        return 1

    runner = unittest.TextTestRunner(
        verbosity=2 if args.verbose else 1,
        resultclass=TimedResult,
        durations=args.durations,
    )
    started = time.perf_counter()
    result = runner.run(suite)
    elapsed = time.perf_counter() - started

    skipped = group_skips(reason for _, reason in result.skipped)
    if skipped:
        print("skipped: " + ", ".join(f"{reason} {count}" for reason, count in skipped.items()), flush=True)

    if args.times:
        try:
            import warp

            warp_version = warp.config.version
        except ImportError:
            warp_version = None
        with open(args.times, "w") as f:
            json.dump(
                {
                    "tier": args.tier,
                    "areas": args.domain,
                    "device": args.device,
                    "host": platform.node(),
                    "commit": commit,
                    "clean": clean,
                    "inputs": found,
                    "skipped": skipped,
                    "python": platform.python_version(),
                    "warp": warp_version,
                    "kernel_cache": os.environ.get("WARP_CACHE_PATH"),
                    "deterministic": support.DETERMINISTIC,
                    "seconds": round(elapsed, 1),
                    "tests": result.records,
                },
                f,
                indent=1,
            )
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
