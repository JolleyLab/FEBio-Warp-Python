"""Run the tests of one tier, optionally of some areas only.

    uv run tools/run_tests.py --tier ci                        # what GitHub Actions runs
    uv run tools/run_tests.py                                  # quick, CPU
    uv run tools/run_tests.py --tier comprehensive --device cuda:0
    uv run tools/run_tests.py --tier quick --domain contact --domain rigid
    uv run tools/run_tests.py --tier ci --list                 # names only, nothing run
    uv run tools/run_tests.py --tier all --times times.json    # per-test seconds and outcome
    uv run tools/run_tests.py --tier comprehensive --device cuda:0 --require-data   # a run that counts
    uv run tools/run_tests.py --tier comprehensive --require-data --devices cpu,cuda:0,cuda:1 --balance times.json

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

--devices runs one tier on several devices at once, each in a process of its
own (this script with --device and --modules), and splits the work by test
module, so that each module's setUpModule and kernels stay in one process. The
CPU gets every selected module; the modules are divided between the CUDA
devices so that their seconds balance, from the per-test seconds of earlier
--times files (--balance), or by the number of tests without one. Each device
prints its own header line; a line at the end gives each device's tests,
result and wall time, and the skips of all of them. --times then writes one
file, each test with its device.

Standard library only. The exit status is not zero on a failure, an error,
when no test is selected, or (2) when --require-data finds an input missing;
with --devices, when any device's run is not zero.
"""

import argparse
import importlib.util
import json
import os
import platform
import re
import signal
import subprocess
import sys
import tempfile
import threading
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
    p.add_argument(
        "--devices",
        metavar="LIST",
        help="run on these devices at once, split by module (cpu,cuda:0,cuda:1): the CPU runs every\n"
        "selected module and the CUDA devices share them out",
    )
    p.add_argument(
        "--balance",
        action="append",
        default=[],
        metavar="FILE",
        help="with --devices: balance the CUDA devices by the seconds of this --times file; may repeat",
    )
    p.add_argument("--modules", metavar="LIST", help="only these test modules (comma-separated); used by --devices")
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
    args = p.parse_args(argv)
    if args.devices:
        args.devices = [d.strip() for d in args.devices.split(",") if d.strip()]
        if len(set(args.devices)) != len(args.devices):
            p.error("--devices names a device twice")
    elif args.balance:
        p.error("--balance goes with --devices")
    return args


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
        self._outcome = "passed"  # a class or module set-up can fail before any test starts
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


def module_seconds(paths):
    """Seconds per test module on a CUDA device, from --times files (a file of one device, or of --devices).

    A module that several files time (the halves of one round overlap) takes its largest total."""
    best = {}
    for path in paths:
        with open(path) as f:
            data = json.load(f)
        per_file = {}
        for record in data.get("tests", []):
            if not str(record.get("device", data.get("device", ""))).startswith("cuda"):
                continue
            module = module_of(record["test"])
            per_file[module] = per_file.get(module, 0.0) + float(record.get("seconds", 0.0))
        for module, seconds in per_file.items():
            best[module] = max(best.get(module, 0.0), seconds)
    return best


def split_modules(counts, gpus, seconds=None):
    """Share the modules out between the CUDA devices `gpus`, longest first to the least loaded.

    Args:
        counts: the number of tests of each module.
        gpus: the CUDA devices.
        seconds: each module's seconds, from module_seconds; None to weigh by the number of tests.
            A module the times do not name is weighed at the mean seconds per test of those they do.

    Returns:
        ({device: [modules]}, {device: weight}).
    """
    if seconds:
        timed = [m for m in counts if m in seconds]
        per_test = sum(seconds[m] for m in timed) / max(1, sum(counts[m] for m in timed))
        weight = {m: seconds[m] if m in seconds else counts[m] * per_test for m in counts}
    else:
        weight = {m: float(counts[m]) for m in counts}
    shares = {d: [] for d in gpus}
    load = dict.fromkeys(gpus, 0.0)
    for module in sorted(counts, key=lambda m: (-weight[m], m)):
        device = min(gpus, key=lambda d: (load[d], gpus.index(d)))
        shares[device].append(module)
        load[device] += weight[module]
    return {d: sorted(ms) for d, ms in shares.items()}, load


def plan_devices(devices, counts, balance):
    """Each device's modules: the CPU every module, the CUDA devices a share each; and how they were balanced."""
    gpus = [d for d in devices if d.startswith("cuda")]
    seconds = module_seconds(balance) if balance else None
    untimed = seconds is not None and not any(m in seconds for m in counts)
    if untimed:
        # Every weight would be 0 and every module would go to the first device.
        seconds = None
    shares, load = split_modules(counts, gpus, seconds) if gpus else ({}, {})
    plan = {d: (sorted(counts) if not d.startswith("cuda") else shares[d]) for d in devices}
    if not gpus:
        how = "balance: none (no CUDA device)"
    elif seconds:
        how = f"balance: by the seconds of {', '.join(os.path.basename(b) for b in balance)}"
    elif untimed:
        how = "balance: by test count (the times files time none of the selected modules)"
    else:
        how = "balance: by test count (no times file)"
    return plan, load, how


def _pipe(process, device, out, ended):
    # A device's lines as they come, its header and its skip line as they are, the rest marked with the device;
    # then the time its process ended.
    for raw in process.stdout:
        line = raw.rstrip("\n")
        if line.startswith("skipped: "):
            line = f"skipped on {device}: {line.removeprefix('skipped: ')}"
        elif not line.startswith("tier "):
            line = f"[{device}] {line}"
        print(line, file=out, flush=True)
    process.wait()
    ended[device] = time.perf_counter()


def run_devices(args, tests, in_tier):
    """Run the selected modules on each device of --devices at once; see the module docstring."""
    counts = {}
    for t in tests:
        counts[module_of(t.id())] = counts.get(module_of(t.id()), 0) + 1
    # Every module loaded goes to a device, its tests above the tier too, so that the skips are counted as in
    # one run; the CUDA devices are balanced by the tests in the tier.
    in_count = dict.fromkeys(counts, 0)
    for t in in_tier:
        in_count[module_of(t.id())] += 1
    plan, load, how = plan_devices(args.devices, in_count, args.balance)
    print(
        f"devices {', '.join(args.devices)}, split by module; {how}; "
        + ", ".join(
            f"{d} {len(plan[d])} modules, {sum(in_count[m] for m in plan[d])} tests in the tier"
            + (f", {load[d]:.0f} s" if d in load and args.balance else "")
            for d in args.devices
        ),
        flush=True,
    )

    if args.list:
        for d in args.devices:
            for m in plan[d]:
                print(f"{d:<10} {m} {in_count[m]}")
        return 0

    passed = []
    if args.require_data:
        passed.append("--require-data")
    if args.verbose:
        passed.append("-v")
    for d in args.domain:
        passed += ["--domain", d]
    for pattern in args.k:
        passed += ["-k", pattern]
    if args.durations is not None:
        passed += ["--durations", str(args.durations)]

    def stop(signum, frame):
        # SIGTERM ends Python without unwinding; as an exit, it runs the finally below.
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, stop)
    with tempfile.TemporaryDirectory() as tmp:
        runs, ended = {}, {}
        started = time.perf_counter()
        try:
            for d in args.devices:
                if not plan[d]:
                    continue
                times = os.path.join(tmp, f"times_{d.replace(':', '')}.json")
                # -u: each device's lines arrive as they are written, the progress dots too.
                command = [sys.executable, "-u", os.path.abspath(__file__), "--tier", args.tier, "--device", d]
                command += ["--modules", ",".join(plan[d]), "--times", times, *passed]
                process = subprocess.Popen(
                    command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=ROOT
                )
                reader = threading.Thread(target=_pipe, args=(process, d, sys.stdout, ended), daemon=True)
                reader.start()
                runs[d] = (process, reader, times, time.perf_counter())
            results = {d: (0, 0.0, None) for d in args.devices if not plan[d]}
            for d, (process, reader, times, start) in runs.items():
                code = process.wait()
                reader.join()
                wall = ended[d] - start
                data = None
                if os.path.isfile(times):
                    with open(times) as f:
                        data = json.load(f)
                results[d] = (code, wall, data)
        finally:
            # Ctrl-C or SIGTERM to this process: end the devices' processes too, none left running alone.
            for process, *_ in runs.values():
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
            signal.signal(signal.SIGTERM, previous)
        elapsed = time.perf_counter() - started

    skipped = {}
    parts = []
    for d in args.devices:
        code, wall, data = results[d]
        records = data["tests"] if data else []
        for reason, count in (data or {}).get("skipped", {}).items():
            skipped[reason] = skipped.get(reason, 0) + count
        if not plan[d]:
            parts.append(f"{d} no module")
            continue
        if not sum(in_count[m] for m in plan[d]):
            parts.append(f"{d} nothing to run ({len(records)} above the tier)")
            continue
        result = "OK" if code == 0 else f"FAILED (exit {code})"
        parts.append(f"{d} {len(records)} tests {result} in {wall:.0f} s")
    order = [reason for _, reason in SKIP_REASONS] + ["other"]
    skipped = dict(sorted(skipped.items(), key=lambda item: (-item[1], order.index(item[0]))))
    line = f"devices: {'; '.join(parts)}; wall {elapsed:.0f} s"
    if skipped:
        line += "; skipped: " + ", ".join(f"{reason} {count}" for reason, count in skipped.items())
    print(line, flush=True)

    if args.times:
        first = next((data for _, _, data in results.values() if data), {})
        with open(args.times, "w") as f:
            json.dump(
                {
                    "tier": args.tier,
                    "areas": args.domain,
                    "devices": args.devices,
                    "split": plan,
                    "balance": how,
                    "host": platform.node(),
                    "commit": first.get("commit"),
                    "clean": first.get("clean"),
                    "inputs": {d: (results[d][2] or {}).get("inputs") for d in args.devices},
                    "skipped": skipped,
                    "python": platform.python_version(),
                    "warp": first.get("warp"),
                    "kernel_cache": os.environ.get("WARP_CACHE_PATH"),
                    "deterministic": first.get("deterministic"),
                    "seconds": round(elapsed, 1),
                    "device_seconds": {d: round(results[d][1], 1) for d in args.devices},
                    "tests": [
                        {**record, "device": d}
                        for d in args.devices
                        for record in (results[d][2] or {}).get("tests", [])
                    ],
                },
                f,
                indent=1,
            )
    return 0 if all(results[d][0] == 0 for d in args.devices) else 1


def main(argv=None):
    args = parse(argv)

    commit, clean = commit_state()
    found = inputs_found(args.device)
    for device in args.devices or ():
        found.update({k: v for k, v in inputs_found(device).items() if k not in found or not v})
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
    if args.modules is not None:
        chosen = set(filter(None, args.modules.split(",")))
        modules = [m for m in modules if m in chosen]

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

    if args.devices:
        if not in_tier and not args.list:
            print("run_tests: no test selected", file=sys.stderr)
            return 1
        return run_devices(args, tests, in_tier)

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

    # A share of --devices (--modules) may hold only tests above the tier: they run as skips, and the parent
    # says the device had nothing to run.
    if not in_tier and args.modules is None:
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
