"""Run path template: field table, terms, Newton step, step driver, adjoint.

The inputs and the stored FEBio results are those of the single-element and
small-mesh references (see references/single_element/README.md). FEBio is not
needed to run these.
"""

import os
import unittest
import unittest.mock

import numpy as np
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.io import read_feb

ROOT = os.path.join(os.path.dirname(__file__), "..")
SINGLE = os.path.join(ROOT, "references", "single_element")
SMALL = os.path.join(ROOT, "references", "small_meshes")
CASES = (
    (SINGLE, "hex8_neo_hookean"),
    (SINGLE, "quad4_shell_neo_hookean"),
    (SMALL, "hex_block"),
    (SMALL, "shell_patch"),
)

try:
    import warp as wp

    wp.config.quiet = True
    HAVE_WARP = True
except ImportError:
    HAVE_WARP = False


def febio_log(path, states, columns):
    with open(path) as f:
        rows = [line.split() for line in f if not line.startswith("*")]
    return np.array(rows, dtype=float)[:, 1:].reshape(states, -1, columns)


def build(folder, name):
    from febio_warp.analysis.steps import build_system

    return build_system(read_feb(os.path.join(folder, name + ".feb")), device=DEVICE)


@unittest.skipUnless(HAVE_WARP, "Warp is not installed (pip install 'febio_warp[warp]')")
class RunPath(unittest.TestCase):
    def test_field_table(self):
        """One 3-vector entry per (node, variable); FEBio's three states."""
        from febio_warp.discretization.fields import FIXED, FREE, PRESCRIBED

        f = build(SINGLE, "hex8_neo_hookean").fields
        self.assertEqual(f.count, 8)  # 8 nodes, displacement only
        self.assertEqual((f.bc == FIXED).sum(), 12)  # bottom face, x y z
        self.assertEqual((f.bc == PRESCRIBED).sum(), 4)  # top face, z
        self.assertEqual((f.bc == FREE).sum(), 8)  # top face, x y
        f = build(SINGLE, "quad4_shell_neo_hookean").fields
        self.assertEqual(f.count, 8)  # 4 nodes, displacement and shell displacement
        self.assertEqual((f.bc == FREE).sum(), 8)

    def test_agrees_with_febio(self):
        from febio_warp.analysis.steps import run

        for folder, name in CASES:
            with self.subTest(name):
                results = run(build(folder, name))
                n = len(results.states)
                u_ref = febio_log(os.path.join(folder, "febio", name + "_nodes.txt"), n, 3)
                s_ref = febio_log(os.path.join(folder, "febio", name + "_elements.txt"), n, 6)
                u = np.stack([s.displacement for s in results.states])
                s = np.stack([s.stress["Part1"] for s in results.states])
                # FEBio prints 12 significant digits; 1e-10 leaves margin.
                self.assertLess(abs(u - u_ref).max() / abs(u_ref).max(), 1e-10)
                self.assertLess(abs(s - s_ref).max() / abs(s_ref).max(), 1e-10)

    def test_agrees_with_febio_using_cg(self):
        """Quick tier: Warp's CG on the device for one case. The comprehensive tier runs
        the other iterative solvers and the other cases."""
        from febio_warp.analysis.steps import run

        folder, name = CASES[0]
        results = run(build(folder, name), linear_solver="cg")
        n = len(results.states)
        u_ref = febio_log(os.path.join(folder, "febio", name + "_nodes.txt"), n, 3)
        u = np.stack([s.displacement for s in results.states])
        self.assertLess(abs(u - u_ref).max() / abs(u_ref).max(), 1e-9)

    def test_agrees_with_febio_using_sparse_direct_solvers(self):
        """The sparse LU on the host ("sparse", SciPy) and, where nvmath-python
        is installed and the device is a GPU, cuDSS on the device ("cudss")."""
        import importlib.util

        from febio_warp.analysis.steps import run

        methods = ["sparse"]
        if wp.get_device(DEVICE).is_cuda and importlib.util.find_spec("nvmath") and importlib.util.find_spec("cupy"):
            methods.append("cudss")
        for method in methods:
            for folder, name in CASES:
                with self.subTest(method=method, name=name):
                    results = run(build(folder, name), linear_solver=method)
                    n = len(results.states)
                    u_ref = febio_log(os.path.join(folder, "febio", name + "_nodes.txt"), n, 3)
                    u = np.stack([s.displacement for s in results.states])
                    self.assertLess(abs(u - u_ref).max() / abs(u_ref).max(), 1e-10)

    def test_cudss_says_what_is_missing(self):
        import importlib.util

        from febio_warp.analysis.steps import run
        from febio_warp.assembly.system import SolveError
        from febio_warp.solvers.linear.cudss import CudssUnavailable

        if importlib.util.find_spec("nvmath") and wp.get_device(DEVICE).is_cuda:
            self.skipTest("nvmath-python is installed and the device is a GPU")
        folder, name = CASES[0]
        # Not a SolveError: a method that is not installed is not a failed
        # step, and must not be retried with a smaller one.
        with self.assertRaises(CudssUnavailable) as caught:
            run(build(folder, name), linear_solver="cudss")
        self.assertNotIsInstance(caught.exception, SolveError)
        self.assertRegex(str(caught.exception), "nvmath-python|CUDA device")

    @comprehensive_tier("Warp's iterative solvers through the run path against FEBio")
    def test_agrees_with_febio_using_warp_linear_solvers(self):
        """CG, BiCGSTAB and GMRES on the two single elements, and CG, the
        method for a symmetric tangent, on the two small meshes as well. The
        methods themselves are tested on a matrix in test_linear_solvers.py;
        this checks that a run with one of them ends where FEBio does."""
        from febio_warp.analysis.steps import run

        pairs = [(method, case) for method in ("cg", "bicgstab", "gmres") for case in CASES[:2]]
        pairs += [("cg", case) for case in CASES[2:]]
        for method, (folder, name) in pairs:
            with self.subTest(method=method, name=name):
                results = run(build(folder, name), linear_solver=method)
                n = len(results.states)
                u_ref = febio_log(os.path.join(folder, "febio", name + "_nodes.txt"), n, 3)
                u = np.stack([s.displacement for s in results.states])
                self.assertLess(abs(u - u_ref).max() / abs(u_ref).max(), 1e-9)

    def test_same_states_and_iterations_as_the_fixture(self):
        """The template reproduces the fixture of pull request 5."""
        from febio_warp.analysis.static import run as fixture_run
        from febio_warp.analysis.steps import run
        from febio_warp.compiled import compile

        for folder, name in CASES:
            with self.subTest(name):
                model = read_feb(os.path.join(folder, name + ".feb"))
                old = fixture_run(compile(model, device=DEVICE), linear_solver="direct")
                new = run(build(folder, name))
                self.assertEqual(
                    [s.iterations for s in old.states],
                    [s.iterations for s in new.states],
                )
                for a, b in zip(old.states, new.states):
                    self.assertEqual(a.time, b.time)
                    scale = max(abs(a.displacement).max(), 1e-30)
                    self.assertLess(abs(a.displacement - b.displacement).max() / scale, 1e-11)

    def test_tangent_is_minus_the_derivative_of_the_residual(self):
        from febio_warp.assembly.system import State
        from febio_warp.solvers.linear.warp_linear import dense

        rng = np.random.default_rng(0)
        for folder, name in CASES[:2]:
            with self.subTest(name):
                system = build(folder, name)
                u0 = 0.05 * rng.standard_normal((system.n, 3))

                def residual(u):
                    state = State(0.0, wp.array(u, dtype=wp.vec3d, device=DEVICE))
                    system.update(state)
                    return state, system.residual(state).numpy().reshape(-1)

                state, _ = residual(u0)
                system.tangent(state)
                K = dense(system.matrix())
                h, fd = 1e-6, np.zeros_like(K)
                for j in range(3 * system.n):
                    e = np.zeros(3 * system.n)
                    e[j] = h
                    e = e.reshape(-1, 3)
                    fd[:, j] = -(residual(u0 + e)[1] - residual(u0 - e)[1]) / (2 * h)
                self.assertLess(abs(K - fd).max() / abs(K).max(), 1e-8)
                self.assertLess(abs(K - K.T).max() / abs(K).max(), 1e-12)

    def test_adjoint_gradient_matches_finite_differences(self):
        """dJ/d(material parameters) from one transpose solve and one tape
        pass, against central differences of complete runs."""
        from febio_warp.analysis.steps import run
        from febio_warp.sensitivity.adjoint import parameter_gradient

        for folder, name in CASES[:3]:
            with self.subTest(name):
                system = build(folder, name)
                domain = system.terms[0]
                free = system.fields.free
                p0 = np.array(domain.material.param_values(0.0))

                def output(p):
                    domain.set_parameters(p)
                    _, states = run(system, keep_states=True)
                    u = states[-1].u.numpy()
                    return 0.5 * (u * u * free).sum(), states[-1]

                _, state = output(p0)
                gradients, _ = parameter_gradient(system, state, state.u.numpy() * free)
                adjoint = gradients[domain.name + ".material"][0]
                fd = np.zeros(len(p0))
                for k in range(len(p0)):
                    h = 1e-5 * max(abs(p0[k]), 1e-3)
                    dp = np.zeros(len(p0))
                    dp[k] = h
                    fd[k] = (output(p0 + dp)[0] - output(p0 - dp)[0]) / (2 * h)
                domain.set_parameters(p0)
                self.assertEqual(domain.parameter_names, ("E", "v"))
                # The displacements are prescribed, so the modulus has no
                # effect on them and Poisson's ratio does.
                self.assertLess(abs(adjoint[0]), 1e-10)
                self.assertLess(abs(fd[0]), 1e-10)
                self.assertGreater(abs(fd[1]), 1e-3)
                self.assertLess(abs(adjoint[1] - fd[1]) / abs(fd[1]), 1e-6)

    def test_open_mitral_input_is_reported_runnable(self):
        """With springs, a pressure in the step, dynamics, mass damping and
        the contact potential templated, the coverage report accepts the open
        mitral input. That is a statement about features; the run itself is
        examples/valve/mitral_closure.py, and its start, through the first
        leaflet contact, is tests/test_valve_closure.py."""
        from febio_warp.analysis.steps import inspect_model

        path = os.path.join(
            ROOT, "references", "febio", "originals", "cardiofem", "valve_pressurization", "mitral_p2prolapse.feb"
        )
        report = inspect_model(read_feb(path))
        self.assertTrue(report.runnable)
        notes = " ".join(e.note for e in report.entries)
        self.assertIn("w_tol and R0_min decide which element pairs are active", notes)
        self.assertIn("scales the Newton tangent only", notes)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(HAVE_WARP, "Warp is not installed (pip install 'febio_warp[warp]')")
class FailedRun(unittest.TestCase):
    """A run that fails keeps the states converged before the failure, as
    FEBio's plot file of a failed run holds them (docs/design/output.md,
    section 3.8). The failure is made by a step solve that raises from the
    fourth call on, retries included."""

    def failing(self, after=3):
        from febio_warp.analysis import steps
        from febio_warp.assembly.system import SolveError

        real = steps.solve_step
        calls = []

        def solve_step(*args, **kwargs):
            calls.append(1)
            if len(calls) > after:
                raise SolveError("made to fail")
            return real(*args, **kwargs)

        return unittest.mock.patch.object(steps, "solve_step", solve_step)

    def test_error_carries_the_converged_states(self):
        from febio_warp.analysis.steps import run
        from febio_warp.assembly.system import SolveError

        with self.failing(), self.assertRaises(SolveError) as caught:
            run(build(SINGLE, "hex8_neo_hookean"))
        states = caught.exception.results.states
        # The initial state and the three time steps before the failure.
        np.testing.assert_allclose([s.time for s in states], [0.0, 0.1, 0.2, 0.3], atol=1e-12)

    def test_command_line_writes_them_then_raises(self):
        import shutil
        import tempfile

        from febio_warp.__main__ import main
        from febio_warp.assembly.system import SolveError
        from febio_warp.io.xplt import read_xplt

        with tempfile.TemporaryDirectory() as tmp:
            feb = os.path.join(tmp, "hex8_neo_hookean.feb")
            shutil.copy(os.path.join(SINGLE, "hex8_neo_hookean.feb"), feb)
            with self.failing(), self.assertRaises(SolveError):
                main(["run", feb, "--device", DEVICE])
            plot = read_xplt(os.path.join(tmp, "hex8_neo_hookean.xplt"))
            self.assertEqual(len(plot.states), 4)
            self.assertTrue(os.path.exists(os.path.join(tmp, "hex8_neo_hookean.log")))
