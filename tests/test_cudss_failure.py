# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A cuDSS solver that has failed is not used again (solvers/linear/cudss.py,
cudss_reuse.py). Needs nvmath-python, CuPy and a CUDA device; skipped
otherwise.

The cuDSS solvers are kept per device and size of system, for the whole
process, and their analysis (reordering, symbolic factorization) reads the
values of the matrix it is made with, not only its pattern. An analysis made
on a singular matrix can leave the solver unable to factor a regular matrix
of the same pattern: every later solve on it returns a non-finite solution
(Handoff BH1, December 2026: `ch_truss_rest_length` with every chord slack,
then the same model with its chords taut). A solver whose factorization or
solve fails is therefore dropped, and the next call makes a new one.

    after a singular model   the singular model of `ch_truss_rest_length`
             (every chord slack: SolveError), then the regular model of the
             same size in the same process, with each cuDSS method: the
             same displacements, to 1e-10 relative, as a run with no solver
             kept from before (a fresh process has none)
    retry    in one System, a first attempt whose matrix is singular, then
             the retry with a shorter time step: the same states, to 1e-10
             relative, as a run whose first attempt fails on request before
             it touches anything (`Fault`)
"""

import importlib.util
import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, run
from febio_warp.assembly.system import SolveError
from febio_warp.io import read_feb
from febio_warp.model import Record
from febio_warp.solvers.nonlinear.newton import Fault

wp.config.quiet = True

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
HAVE = importlib.util.find_spec("nvmath") is not None and importlib.util.find_spec("cupy") is not None
needs_cudss = unittest.skipUnless(
    HAVE and DEVICE.startswith("cuda"), "needs nvmath-python, CuPy and FEBIO_WARP_TEST_DEVICE=cuda:N"
)
METHODS = ("cudss", "cudss-padded", "cudss-lazy", "cudss-reuse")
#: Relative to the largest displacement.
TOLERANCE = 1e-10


def model(time_stepper=False):
    ref = json.loads((CASES / "febio" / "ch_truss_rest_length.json").read_text())
    m = read_feb(CASES / ref["input"])
    if time_stepper:
        # Five retries; the first attempt is at 0.1, a retry at a shorter
        # step (FEBio's cutback).
        stepper = Record("time_stepper", {"type": "default"})
        for name, value in (("max_retries", 5), ("opt_iter", 10), ("dtmin", 0.001), ("dtmax", 0.1)):
            stepper.set(name, value)
        m.steps[0].control.children.append(stepper)
    return m


def forget_solvers():
    """No cuDSS solver kept from before: as in a new process."""
    from febio_warp.solvers.linear import cudss, cudss_reuse

    cudss.reset()
    cudss_reuse.reset()


def displacements(results):
    return np.stack([s.displacement for s in results.states])


def close(test, value, reference, what):
    scale = np.abs(reference).max()
    test.assertGreater(scale, 0.0)
    np.testing.assert_allclose(value, reference, rtol=0.0, atol=TOLERANCE * scale, err_msg=what)


@needs_cudss
class AfterASingularModel(unittest.TestCase):
    def test_a_regular_model_after_a_singular_one_of_the_same_size(self):
        for method in METHODS:
            with self.subTest(method=method):
                forget_solvers()
                singular = build_system(model(), device=DEVICE, trusses="tension-only", rest_length={"Chords": 100.0})
                with self.assertRaises(SolveError):
                    run(singular, linear_solver=method)
                after = displacements(
                    run(build_system(model(), device=DEVICE, trusses="tension-only"), linear_solver=method)
                )
                forget_solvers()
                fresh = displacements(
                    run(build_system(model(), device=DEVICE, trusses="tension-only"), linear_solver=method)
                )
                close(self, after, fresh, method)
        forget_solvers()


def singular_first_matrix(system):
    """The first matrix the system hands out is made singular: the blocks of
    the junction's row are zeroed, as when every chord there is slack."""
    junction = int(system.model.mesh.node_index([4])[0])
    plain = system.constrained_matrix
    calls = []

    def constrained_matrix():
        A = plain()
        if not calls:
            offsets = A.offsets.numpy()
            values = A.values.numpy()
            values[offsets[junction] : offsets[junction + 1]] = 0.0
            A.values.assign(values)
        calls.append(1)
        return A

    system.constrained_matrix = constrained_matrix


@needs_cudss
class RetryAfterASingularAttempt(unittest.TestCase):
    def test_the_retry_gives_the_answer_of_a_retry_after_a_plain_failure(self):
        for method in METHODS:
            with self.subTest(method=method):
                forget_solvers()
                system = build_system(model(time_stepper=True), device=DEVICE, trusses="tension-only")
                singular_first_matrix(system)
                results = run(system, linear_solver=method)
                forget_solvers()
                reference = build_system(model(time_stepper=True), device=DEVICE, trusses="tension-only")
                reference.fault = Fault(1)  # the first attempt fails before it touches anything
                expected = run(reference, linear_solver=method)
                self.assertTrue(reference.fault.fired)
                times = [s.time for s in results.states]
                self.assertEqual(times, [s.time for s in expected.states])
                self.assertLess(times[1], 0.1)  # the retry, at a shorter step than the first attempt
                close(self, displacements(results), displacements(expected), method)
        forget_solvers()


if __name__ == "__main__":
    unittest.main()
