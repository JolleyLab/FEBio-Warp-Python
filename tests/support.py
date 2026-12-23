"""Settings shared by the tests: the device they run on and the tier.

Three environment variables, read once:

    FEBIO_WARP_TEST_DEVICE          "cpu" (the default), "cuda:0", "cuda:1", ...
    FEBIO_WARP_TEST_LEVEL           "quick" (the default), "comprehensive" or "all"
    FEBIO_WARP_TEST_DETERMINISTIC   "1" to compile every kernel of the package in
                                    Warp's deterministic mode (run to run); unset or
                                    "0", the default, leaves the mode off

The third is applied when this file is imported, which is before any kernel of
the package is compiled: Warp takes a module's options when the module is first
created, and every test module imports this file before it imports the package.
It sets wp.config.deterministic = wp.DeterministicMode.RUN_TO_RUN and
wp.config.deterministic_max_records = 8, the bound that the contact search's
scatter to the nodes of a facet needs (docs/design/linear_solve.md, "Repeatability
from run to run"), as tools/measure_newton.py --deterministic does. The mode acts
on CUDA; on CPU, kernels run in one thread and it changes nothing that is summed.

A test module that uses Warp imports DEVICE, setUpModule and tearDownModule
from here. While the module's tests run, DEVICE is Warp's current device, so
calls that name no device follow it; calls that name one pass device=DEVICE.
A test that compares CUDA with CPU on purpose names both devices.

A test whose GPU run sits at a branch point, where round-off picks the counts,
is decorated with deterministic_on_gpu: on CUDA it then runs in a process of
its own with Warp's and cuDSS's deterministic modes (tests/deterministic_runs.py).

The tiers are nested, each including the one before it:

    quick           one representative case per area; what to run while working
    comprehensive   adds every FEBio suite parameter set, every linear solver on
                    every case and the larger problems; run before a merge
    all             adds the slow workflow tests (whole application runs, cases
                    that need the model repository or cuDSS to be practical)

Tests above quick carry the comprehensive_tier or all_tier decorator, so in a
lower run they show in the skip count with the reason (tests/README.md).
A fourth tier, ci, is not a value of the variable: it is the list of quick
tests named in tests/unittest_suites.py, selected by tools/run_tests.py.

This file is not a test module: unittest discovery looks for test*.py.
"""

import functools
import os
import pathlib
import subprocess
import sys
import unittest

DEVICE = os.environ.get("FEBIO_WARP_TEST_DEVICE", "cpu")

LEVELS = ("quick", "comprehensive", "all")
LEVEL = os.environ.get("FEBIO_WARP_TEST_LEVEL", "quick")
if LEVEL == "full":
    raise ValueError(
        'FEBIO_WARP_TEST_LEVEL="full" was renamed: use "comprehensive" (what "full" ran, less the slow '
        'workflow tests) or "all" (everything)'
    )
if LEVEL not in LEVELS:
    raise ValueError(f"FEBIO_WARP_TEST_LEVEL must be one of {', '.join(map(repr, LEVELS))}, not {LEVEL!r}")
RANK = LEVELS.index(LEVEL)

_DETERMINISTIC = os.environ.get("FEBIO_WARP_TEST_DETERMINISTIC", "0")
if _DETERMINISTIC not in ("0", "1"):
    raise ValueError(f'FEBIO_WARP_TEST_DETERMINISTIC must be "0" or "1", not {_DETERMINISTIC!r}')
DETERMINISTIC = _DETERMINISTIC == "1"

if DETERMINISTIC:
    import warp as wp  # the mode needs Warp; without it nothing could be compiled in it

    wp.config.deterministic = wp.DeterministicMode.RUN_TO_RUN
    wp.config.deterministic_max_records = 8

# The attribute that records a test's tier on the function or class, whatever the
# tier of the run. tools/run_tests.py and tests/test_suites.py read it.
TIER_ATTRIBUTE = "__febio_warp_tier__"


def _tier(name: str, reason: str):
    skip = unittest.skipUnless(RANK >= LEVELS.index(name), f"{name} tier ({reason}); set FEBIO_WARP_TEST_LEVEL={name}")

    def decorate(obj):
        setattr(obj, TIER_ATTRIBUTE, name)
        return skip(obj)

    return decorate


def tier_of(test: unittest.TestCase) -> str:
    """The lowest tier that runs this test: from the decorator on its method or its class, else quick."""
    method = getattr(type(test), getattr(test, "_testMethodName", ""), None)
    return getattr(method, TIER_ATTRIBUTE, None) or getattr(type(test), TIER_ATTRIBUTE, None) or "quick"


def comprehensive_tier(reason: str):
    """Run this test or class only in the comprehensive tier and above. The reason says what it adds."""
    return _tier("comprehensive", reason)


def all_tier(reason: str):
    """Run this test or class only in the all tier. The reason says what it adds, and about how long."""
    return _tier("all", reason)


def deterministic_on_gpu(test):
    """On CUDA, run this test method in a new process with both deterministic
    modes, Warp's and cuDSS's, and pass or fail with it; on CPU, run it as it is.

    A new process because Warp takes a module's options when the module is
    first created. For a run whose counts round-off decides
    (docs/design/linear_solve.md, "Repeatability from run to run"). A tier
    decorator goes above this one."""

    @functools.wraps(test)
    def run(self):
        if not DEVICE.startswith("cuda"):
            return test(self)
        from febio_warp.solvers.linear import cudss

        if os.environ.get("FEBIO_WARP_TEST_OWN_PROCESS"):  # the new process, which starts no other
            self.assertTrue(DETERMINISTIC and cudss.DETERMINISTIC, "a deterministic mode is off in the new process")
            return test(self)
        module = pathlib.Path(sys.modules[type(self).__module__].__file__).stem
        name = f"{module}.{type(self).__qualname__}.{self._testMethodName}"
        script = pathlib.Path(__file__).with_name("deterministic_runs.py")
        env = dict(
            os.environ, FEBIO_WARP_TEST_DEVICE=DEVICE, FEBIO_WARP_TEST_LEVEL=LEVEL, FEBIO_WARP_TEST_OWN_PROCESS="1"
        )
        done = subprocess.run(
            [sys.executable, str(script), "--test", name],
            env=env,
            capture_output=True,
            text=True,
            timeout=1800,
            check=False,
        )
        said = done.stdout[-1000:] + done.stderr[-4000:]
        self.assertEqual(done.returncode, 0, f"{name} in a process of its own:\n{said}")

    return run


_scopes = []


def setUpModule():
    """Make DEVICE Warp's current device for the importing module, if Warp is installed."""
    try:
        import warp as wp
    except ImportError:  # the model and file layers are tested without Warp too
        return
    _scopes.append(wp.ScopedDevice(DEVICE))
    _scopes[-1].__enter__()


def tearDownModule():
    while _scopes:
        _scopes.pop().__exit__(None, None, None)
