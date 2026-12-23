"""Runs in a process of their own with the deterministic modes on: small
inputs twice, for tests/test_deterministic_kernels.py, or one test, for
support.deterministic_on_gpu.

    python tests/deterministic_runs.py OUT.npz NAME [NAME ...]
    python tests/deterministic_runs.py --test MODULE.CLASS.TEST

The second form turns on cuDSS's mode (cudss.DETERMINISTIC) beside Warp's and
exits 0 if the test ran and passed; a skip is a failure.

In the first, NAME is an input of references/small_problems/inputs, without
".feb". Each is built and run to its end twice; the displacement of every converged state
of each run is saved in OUT.npz as NAME/1 and NAME/2, with the module options
the package's kernels were compiled with.

Warp's mode is turned on as the tests turn it on, by FEBIO_WARP_TEST_DETERMINISTIC
read in support.py, which is imported here before the package. It runs in a
process of its own because Warp takes a module's options when the module is
first created: a test process that has already imported the package has
compiled its kernels without the mode. The device is FEBIO_WARP_TEST_DEVICE.

This file is not a test module: unittest discovery looks for test*.py.
"""

import os
import pathlib
import sys
import unittest

os.environ["FEBIO_WARP_TEST_DETERMINISTIC"] = "1"

import numpy as np
import support
import warp as wp

from febio_warp.analysis.steps import build_system, run
from febio_warp.io import read_feb

INPUTS = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems" / "inputs"


def run_test(name):
    """Run one test with both modes; 0 if it ran and passed."""
    from febio_warp.solvers.linear import cudss

    cudss.DETERMINISTIC = True
    result = unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromName(name))
    return 0 if result.wasSuccessful() and result.testsRun == 1 and not result.skipped else 1


def main(argv):
    if argv[0] == "--test":
        return run_test(argv[1])
    out, names = argv[0], argv[1:]
    wp.config.quiet = True
    saved = {}
    with wp.ScopedDevice(support.DEVICE):
        for name in names:
            for k in (1, 2):
                system = build_system(read_feb(INPUTS / f"{name}.feb"), device=support.DEVICE)
                # On the host: cuDSS has a deterministic mode of its own
                # (cudss.DETERMINISTIC), which this check leaves out.
                _, states = run(system, linear_solver="direct", keep_states=True)
                saved[f"{name}/{k}"] = np.array([s.u.numpy() for s in states])
    import febio_warp.elements.beam_domain as beam_domain

    options = wp.get_module_options(beam_domain)
    saved["deterministic"] = np.array(str(options["deterministic"]))
    saved["deterministic_max_records"] = np.array(options["deterministic_max_records"])
    np.savez(out, **saved)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
