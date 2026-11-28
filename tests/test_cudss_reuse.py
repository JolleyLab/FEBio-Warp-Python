"""cuDSS on a grow-only pattern, and factors reused across solves
(solvers/linear/cudss_reuse.py). Needs nvmath-python, CuPy and a CUDA device;
skipped otherwise.

    padded   a matrix whose blocks lie in the union pattern is solved without
             a new analysis, and to the answer of a fresh solve
    reuse    with factors of an earlier matrix, GMRES preconditioned by them
             gives the same solution; a matrix far from the factored one
             falls back to a factorization
    run      two contact cases with each method against the same run with
             the host direct solve; on the fold, where the contact pattern
             changes, far fewer analyses than solves
    non-symmetric   `se_patch_to_target`, whose tangent is not symmetric
             (sliding-elastic against a fixed target), with each method
             against FEBio 4.13.0, as tightly as with the host direct solve
"""

import hashlib
import importlib.util
import json
import pathlib
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from warp_febio.analysis.steps import build_system, run
from warp_febio.io import read_feb
from warp_febio.solvers.linear.warp_linear import solve

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
HAVE = importlib.util.find_spec("nvmath") is not None and importlib.util.find_spec("cupy") is not None
needs_cudss = unittest.skipUnless(
    HAVE and DEVICE.startswith("cuda"), "needs nvmath-python, CuPy and WARP_FEBIO_TEST_DEVICE=cuda:N"
)


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def tangent_at(system, time, scale, seed):
    state = system.state()
    state.time = time
    rng = np.random.default_rng(seed)
    state.u.assign(scale * rng.standard_normal((system.n, 3)) * system.fields.free)
    system.update(state)
    system.tangent(state)
    A = system.constrained_matrix()
    R = system.residual(state)
    system.mask(R)
    return A, R


@needs_cudss
class SolverTests(unittest.TestCase):
    def setUp(self):
        from warp_febio.solvers.linear import cudss_reuse

        self.module = cudss_reuse
        cudss_reuse.reset()
        _, model = load("bk_contact_potential_patch")
        self.system = build_system(model, device=DEVICE)

    def tearDown(self):
        self.module.reset()

    def check(self, A, R, method):
        x, _ = solve(A, R, method)
        want, _ = solve(A, R, "sparse")
        a, b = x.numpy(), want.numpy()
        self.assertLess(abs(a - b).max(), 1e-8 * abs(b).max())

    def test_padded_solves_without_a_new_analysis(self):
        for k in range(3):
            A, R = tangent_at(self.system, 0.5, 0.002 * (k + 1), seed=k)
            self.check(A, R, "cudss-padded")
        self.assertEqual(self.module.STATS["analyses"], 1)
        self.assertEqual(self.module.STATS["factorizations"], 3)

    def test_reuse_gives_the_same_solution_with_older_factors(self):
        A, R = tangent_at(self.system, 0.5, 0.002, seed=0)
        self.check(A, R, "cudss-reuse")  # the first solve factors
        A, R = tangent_at(self.system, 0.5, 0.0021, seed=0)  # a nearby matrix
        self.check(A, R, "cudss-reuse")
        self.assertEqual(self.module.STATS["factorizations"], 1)
        self.assertEqual(self.module.STATS["reused"], 1)
        self.assertGreater(self.module.STATS["krylov_iterations"], 0)

    def test_reuse_falls_back_to_a_factorization(self):
        # With one Krylov iteration allowed, factors of a matrix at an
        # earlier time and a much smaller displacement are not good enough:
        # the solve factors the new matrix and is still right.
        allowed, self.module.MAX_INNER = self.module.MAX_INNER, 1
        try:
            A, R = tangent_at(self.system, 0.05, 0.002, seed=0)
            self.check(A, R, "cudss-reuse")
            A, R = tangent_at(self.system, 1.0, 0.05, seed=3)
            self.check(A, R, "cudss-reuse")
        finally:
            self.module.MAX_INNER = allowed
        self.assertEqual(self.module.STATS["factorizations"], 2)
        self.assertEqual(self.module.STATS["reused"], 0)


@needs_cudss
class RunTests(unittest.TestCase):
    def test_contact_cases_against_the_host_direct_solve(self):
        from warp_febio.solvers.linear import cudss_reuse

        for case in ("bk_contact_potential_patch", "sh_self_contact_fold"):
            _, model = load(case)
            want = run(build_system(model, device=DEVICE), linear_solver="sparse")
            u_want = np.stack([s.displacement for s in want.states])
            for method in ("cudss-padded", "cudss-reuse"):
                with self.subTest(case=case, method=method):
                    cudss_reuse.reset()
                    results = run(build_system(model, device=DEVICE), linear_solver=method)
                    u = np.stack([s.displacement for s in results.states])
                    self.assertEqual(u.shape, u_want.shape)
                    self.assertLess(abs(u - u_want).max() / abs(u_want).max(), 1e-8)
                    stats = cudss_reuse.STATS
                    # The union pattern: a handful of analyses for a run of
                    # many solves, although contact pairs come and go.
                    self.assertLessEqual(stats["analyses"], 5)
                    self.assertGreater(stats["solves"], 10 * stats["analyses"])
                    if method == "cudss-reuse":
                        self.assertGreater(stats["reused"], 0)
                        self.assertLess(stats["factorizations"], stats["solves"])
        cudss_reuse.reset()

    def test_non_symmetric_tangent_against_febio(self):
        from warp_febio.solvers.linear import cudss_reuse

        ref, model = load("se_patch_to_target")
        rec = next(r for r in ref["records"] if "ux" in r["data"])
        logged = np.array(rec["values"])
        nodes = model.mesh.node_index(rec["items"])
        for method in ("cudss-padded", "cudss-reuse"):
            with self.subTest(method=method):
                cudss_reuse.reset()
                results = run(build_system(model, device=DEVICE), linear_solver=method)
                u = np.stack([s.displacement[nodes] for s in results.states])
                self.assertLess(abs(u - logged).max() / abs(logged).max(), 1e-8)
        self.assertGreater(cudss_reuse.STATS["reused"], 0)
        cudss_reuse.reset()


if __name__ == "__main__":
    unittest.main()
