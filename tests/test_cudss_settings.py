# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The settings every cuDSS solver of this package is made with
(cudss.pin_settings, solvers/linear/cudss.py). Needs nvmath-python, CuPy and
a CUDA device; skipped otherwise.

A fresh solver of each cuDSS method is factored and solved once, and its
whole configuration, every parameter of cuDSS's ConfigParam read back
through cudssConfigGet (_cudss_backend.read_config), is compared with the
table below: integers exactly, floats to a relative 1e-12. The table was
read back on December 19, 2026, from cuDSS 1.0.0 (nvidia-cudss-cu13
1.0.0.35, the release both GPU extras pin) through nvmath-python 1.1.0; it
holds cuDSS's own defaults but for the matching. A new cuDSS or
nvmath-python release that changes a default, or adds a parameter, fails
here until the table and docs/design/linear_solve.md say what it is.
"""

import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)
from test_cudss_failure import METHODS, Matrices, close, forget_solvers, kept, needs_cudss
from test_cudss_guard import DIRECT, matching, shell_matrix

from febio_warp.solvers.linear.warp_linear import factor

#: The configuration read back from a factored solver. DEVICE_INDICES reads
#: 0 on either card (measured on cuda:0 and cuda:1): one device, the one the
#: solver runs on, not its ordinal. PIVOT_EPSILON is set to 1e-13 before
#: the analysis (cuDSS's default reads -1 until the factorization resolves
#: it to 1e-13).
TABLE = {
    "DETERMINISTIC_MODE": 0,
    "DEVICE_COUNT": 1,
    "DEVICE_INDICES": 0,
    "DOWNCAST_FACTORS": 0,
    "EMULATION_MANTISSA_BIT_COUNT": 0,
    "FACTORIZATION_ALG": 0,
    "FORCE_NONSYMMETRIC_MATCHING": 0,
    "HOST_NTHREADS": -1,
    "HYBRID_DEVICE_MEMORY_LIMIT": -1,
    "HYBRID_EXECUTE_MODE": 0,
    "HYBRID_MEMORY_MODE": 0,
    "IR_N_STEPS": 0,
    "IR_TOL": 0.0,
    "MATCHING_ALG": 0,
    "MAX_LU_NNZ": -1,
    "MEMORY_OPTIMIZATION_SETTING": 0,
    "ND_NLEVELS": 10,
    "ND_UBFACTOR": 20,
    "PIVOT_EPSILON": 1.0e-13,
    "PIVOT_EPSILON_ALG": 0,
    "PIVOT_THRESHOLD": 1.0,
    "PIVOT_TYPE": 0,
    "REORDERING_ALG": 0,
    "SCHUR_MODE": 0,
    "SOLVE_ALG": 0,
    "SOLVE_MODE": 0,
    "UBATCH_INDEX": -1,
    "UBATCH_SIZE": 1,
    "USE_CUDA_REGISTER_MEMORY": 1,
    "USE_SUPERPANELS": 1,
}


def expected(**changes):
    return dict(TABLE, **changes)


@needs_cudss
class PinnedSettings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.A, cls.system = shell_matrix()
        cls.b = wp.array(np.ones((cls.system.n, 3)), dtype=wp.vec3d, device=DEVICE)

    def setUp(self):
        forget_solvers()

    def tearDown(self):
        forget_solvers()

    def read(self, method):
        from febio_warp.solvers.linear import _cudss_backend

        held = factor(self.A, method)
        held.back_solve(self.b)
        return _cudss_backend.read_config(held.solver.solver)

    def compare(self, got, table):
        self.assertEqual(sorted(got), sorted(table), "the parameters cuDSS has")
        for name, value in table.items():
            if isinstance(value, float):
                np.testing.assert_allclose(got[name], value, rtol=1e-12, atol=0.0, err_msg=name)
            else:
                self.assertEqual(got[name], value, name)

    def test_a_fresh_solver_reads_back_the_table(self):
        for method in DIRECT:
            with self.subTest(method=method):
                forget_solvers()
                self.compare(self.read(method), expected())

    def test_a_matching_of_another_name_is_refused_by_name(self):
        from febio_warp.solvers.linear import cudss

        with matching("OFF"), self.assertRaisesRegex(ValueError, r"'OFF'; it is one of NONE, .*AUTO"):
            cudss.pin_settings(None)

    def test_the_matching_and_the_reordering_change_only_themselves(self):
        from febio_warp.solvers.linear import cudss_reuse

        for method in DIRECT:
            with self.subTest(method=method, matching="AUTO"):
                forget_solvers()
                with matching("AUTO"):
                    self.compare(self.read(method), expected(MATCHING_ALG=6))
        before = cudss_reuse.REORDERING
        cudss_reuse.REORDERING = "AMD"
        try:
            with self.subTest(method="cudss-padded", reordering="AMD"):
                forget_solvers()
                self.compare(self.read("cudss-padded"), expected(REORDERING_ALG=3))
        finally:
            cudss_reuse.REORDERING = before

    def test_a_solver_of_other_settings_is_not_handed_out(self):
        """A solver is kept per matching and deterministic mode as well as
        per device and size (cudss.solver_for, cudss_reuse.solver_for):
        changing either gives a new solver, made with the new setting, and
        changing it back gives the first again."""
        from febio_warp.solvers.linear import _cudss_backend, cudss

        settings = (
            ("MATCHING", "NONE", "AUTO", "MATCHING_ALG", 6),
            ("DETERMINISTIC", False, True, "DETERMINISTIC_MODE", 1),
        )
        for method in DIRECT:
            for name, first, other, parameter, value in settings:
                with self.subTest(method=method, setting=name):
                    forget_solvers()
                    self.assertEqual(getattr(cudss, name), first)
                    held = factor(self.A, method).solver
                    setattr(cudss, name, other)
                    try:
                        changed = factor(self.A, method).solver
                    finally:
                        setattr(cudss, name, first)
                    self.assertIsNot(changed, held)
                    self.assertEqual(_cudss_backend.read_config(changed.solver)[parameter], value)
                    self.assertIs(factor(self.A, method).solver, held)


@needs_cudss
class DropOneSize(Matrices):
    """warp_linear.drop_cudss_solvers, for a reference that starts its
    linear solver anew: it drops the solvers of one device and size, in both
    caches and whatever their settings, refuses the factors they handed out,
    and leaves the solvers of other sizes and the counters."""

    def test_only_the_solvers_of_that_size_are_dropped(self):
        from febio_warp.solvers.linear import cudss, cudss_reuse
        from febio_warp.solvers.linear.warp_linear import drop_cudss_solvers

        small = shell_matrix()[0]
        self.assertNotEqual(small.nrow, self.n)
        held = [factor(self.regular, method) for method in METHODS]
        with matching("AUTO"):
            held.append(factor(self.regular, "cudss"))
        other = factor(small, "cudss")
        # "cudss" with each matching, the padded solver (which "cudss-reuse"
        # shares) and the lazy one.
        self.assertEqual(len(kept(self.n)), 4)
        counts = (dict(cudss.STATS), dict(cudss_reuse.STATS))
        drop_cudss_solvers(DEVICE, self.n)
        self.assertEqual(kept(self.n), [])
        self.assertEqual(len(kept(small.nrow)), 1)
        self.assertEqual((dict(cudss.STATS), dict(cudss_reuse.STATS)), counts)
        for factors in held:
            with self.assertRaisesRegex(RuntimeError, "replaced"):
                factors.back_solve(self.b)
        other.back_solve(wp.array(np.ones((small.nrow, 3)), dtype=wp.vec3d, device=DEVICE))
        for method in METHODS:
            close(self, factor(self.regular, method).back_solve(self.b).numpy(), self.host, method)


if __name__ == "__main__":
    unittest.main()
