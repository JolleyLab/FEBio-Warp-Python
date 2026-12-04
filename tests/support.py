"""Settings shared by the tests: the device they run on and the tier.

Two environment variables, read once:

    FEBIO_WARP_TEST_DEVICE   "cpu" (the default), "cuda:0", "cuda:1", ...
    FEBIO_WARP_TEST_LEVEL    "quick" (the default), "comprehensive" or "all"

A test module that uses Warp imports DEVICE, setUpModule and tearDownModule
from here. While the module's tests run, DEVICE is Warp's current device, so
calls that name no device follow it; calls that name one pass device=DEVICE.
A test that compares CUDA with CPU on purpose names both devices.

The tiers are nested, each including the one before it:

    quick           one representative case per area; what to run while working
    comprehensive   adds every FEBio suite parameter set, every linear solver on
                    every case and the larger problems; run before a merge
    all             adds the slow workflow tests (whole application runs, cases
                    that need the model repository or cuDSS to be practical)

Tests above quick carry the comprehensive_tier or all_tier decorator, so in a
lower run they show in the skip count with the reason, as CONTRIBUTING asks.
A fourth tier, ci, is not a value of the variable: it is the list of quick
tests named in tests/unittest_suites.py, selected by tools/run_tests.py.

This file is not a test module: unittest discovery looks for test*.py.
"""

import os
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
