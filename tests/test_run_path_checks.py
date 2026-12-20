"""Checks a reviewer would ask for beyond the single-domain cases: two
materials in two domains with reaction forces, FEBio's automatic time
stepper (step sequence, must points, iteration counts), and what happens when
a step does not converge. All against FEBio results for the same inputs."""

import os
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.io import read_feb
from febio_warp.materials.status import NEGATIVE_JACOBIAN, NON_FINITE, OK, DeferredStatus

ROOT = os.path.join(os.path.dirname(__file__), "..")
SINGLE = os.path.join(ROOT, "references", "single_element")
SMALL = os.path.join(ROOT, "references", "small_meshes")

try:
    import warp as wp

    wp.config.quiet = True
    from febio_warp.assembly.system import System
    from febio_warp.solvers.nonlinear.newton import SolveError

    HAVE_WARP = True
except ImportError:
    HAVE_WARP = False


def febio_log(path, states, columns):
    with open(path) as f:
        rows = [line.split() for line in f if not line.startswith("*")]
    return np.array(rows, dtype=float)[:, 1:].reshape(states, -1, columns)


class _Deferred(DeferredStatus):
    """A domain that reports through status arrays (one per point)."""

    def __init__(self, name, codes, calls):
        self.name, self.codes, self.calls = name, codes, calls

    def update_launch(self, state):
        self.calls.append(self.name)
        return [wp.array(np.array(c, dtype=np.int32), dtype=wp.int32, device=DEVICE) for c in self.codes]


class _Plain:
    """A term of another kind: reads its own status."""

    def __init__(self, name, code, calls):
        self.name, self.code, self.calls = name, code, calls

    def update(self, state):
        self.calls.append(self.name)
        return self.code


class _Overridden(_Deferred):
    """A subclass with its own update is not batched."""

    def update(self, state):
        self.calls.append(self.name + ".update")
        return super().update(state)


@unittest.skipUnless(HAVE_WARP, "Warp is not installed (pip install 'febio_warp[warp]')")
class StatusReadTests(unittest.TestCase):
    """System.update reads the statuses of a run of DeferredStatus terms in
    one copy and raises for the first failing term in order, as when each
    term read its own; no term of another kind runs after a failure."""

    def update(self, terms):
        system = System.__new__(System)
        system.terms = system.all_terms = terms
        system.device, system.damping_loads, system._status_slots = DEVICE, [], None
        system.refresh_mass = lambda: None
        system.update(None)

    def test_the_first_failure_in_order_is_raised(self):
        calls = []
        terms = [
            _Deferred("a", [[OK, OK]], calls),
            _Deferred("b", [[[OK, NEGATIVE_JACOBIAN], [OK, OK]]], calls),  # (elements, points)
            _Deferred("c", [[NON_FINITE]], calls),
            _Plain("d", OK, calls),
        ]
        with self.assertRaisesRegex(SolveError, "negative Jacobian in 'b'"):
            self.update(terms)
        self.assertEqual(calls, ["a", "b", "c"])  # c, of the same run, is updated; d is not

    def test_a_term_of_another_kind_reads_first(self):
        calls = []
        terms = [_Deferred("a", [[OK]], calls), _Plain("p", NON_FINITE, calls), _Deferred("z", [[OK]], calls)]
        with self.assertRaisesRegex(SolveError, "non-finite stress in 'p'"):
            self.update(terms)
        self.assertEqual(calls, ["a", "p"])
        calls.clear()
        terms[0] = _Deferred("a", [[OK], [NON_FINITE]], calls)  # two arrays, the second failing
        with self.assertRaisesRegex(SolveError, "non-finite stress in 'a'"):
            self.update(terms)
        self.assertEqual(calls, ["a"])

    def test_a_real_inverted_element_names_its_domain(self):
        """Two hex8 domains, Lower and Upper. The nodes of Upper alone are
        moved below Lower, so Upper's elements invert and Lower's do not:
        `System.update` names Upper, and Upper's own `update` reads its
        status as before."""
        from febio_warp.analysis.steps import build_system

        model = read_feb(os.path.join(SMALL, "two_material_pressure.feb"))
        system = build_system(model, device=DEVICE, solids="dedicated")
        self.assertEqual(system.n, len(model.mesh.nodes))  # one row of u per node
        blocks = {b.name: set(b.connectivity.ravel()) for b in model.mesh.blocks}
        upper_only = sorted(blocks["Upper"] - blocks["Lower"])
        X = model.mesh.nodes
        u = np.zeros((system.n, 3))
        u[upper_only, 2] = -3.0 * (X[:, 2].max() - X[:, 2].min())
        state = system.state()
        state.u.assign(wp.array(u, dtype=state.u.dtype, device=DEVICE))
        with self.assertRaisesRegex(SolveError, "negative Jacobian in 'Upper'"):
            system.update(state)
        domains = {t.name: t for t in system.terms}
        self.assertEqual(domains["Lower"].update(state), OK)
        self.assertEqual(domains["Upper"].update(state), NEGATIVE_JACOBIAN)

    def test_all_good_and_the_term_update_is_unchanged(self):
        calls = []
        terms = [_Deferred("a", [[OK]], calls), _Overridden("o", [[OK]], calls), _Plain("p", OK, calls)]
        self.update(terms)
        self.assertEqual(calls, ["a", "o.update", "o", "p"])
        # A term's own update gives its worst code, as its read did.
        self.assertEqual(_Deferred("x", [[OK, NON_FINITE], [NEGATIVE_JACOBIAN]], []).update(None), NEGATIVE_JACOBIAN)
        self.assertEqual(_Deferred("x", [], []).update(None), OK)


@unittest.skipUnless(HAVE_WARP, "Warp is not installed (pip install 'febio_warp[warp]')")
class TwoMaterialTests(unittest.TestCase):
    """references/small_meshes/two_material_pressure.feb: two hex8 domains
    (neo-Hookean and isotropic elastic), pressure on the top."""

    def check(self, solids):
        from febio_warp.analysis.steps import build_system, run

        model = read_feb(os.path.join(SMALL, "two_material_pressure.feb"))
        results = run(build_system(model, device=DEVICE, solids=solids))
        n = len(results.states)
        ref = os.path.join(SMALL, "febio", "two_material_pressure_")
        u_ref = febio_log(ref + "nodes.txt", n, 3)
        r_ref = febio_log(ref + "reactions.txt", n, 3)
        s_ref = febio_log(ref + "elements.txt", n, 6)
        u = np.stack([s.displacement for s in results.states])
        r = np.stack([s.reaction_force for s in results.states])
        s = np.stack([np.concatenate([s.stress[d.name] for d in model.domains]) for s in results.states])
        self.assertLess(abs(u - u_ref).max() / abs(u_ref).max(), 1e-9)
        self.assertLess(abs(s - s_ref).max() / abs(s_ref).max(), 1e-9)
        # FEBio's nodal R: minus the internal force, zero at fixed components.
        self.assertLess(abs(r - r_ref).max() / abs(r_ref).max(), 1e-9)
        self.assertEqual([s.iterations for s in results.states[1:]], [7, 9, 12, 15])

    def test_dedicated_domain(self):
        self.check("dedicated")

    def test_warp_fem_domain(self):
        # Two materials on warp.fem: each material needs its own integrands,
        # because warp.fem caches generated kernels by integrand name.
        self.check("warp.fem")


@unittest.skipUnless(HAVE_WARP, "Warp is not installed (pip install 'febio_warp[warp]')")
class AutoStepTests(unittest.TestCase):
    """references/single_element/hex8_pressure_autostep.feb."""

    CASE = os.path.join(SINGLE, "hex8_pressure_autostep.feb")

    def test_step_sequence_matches_febio(self):
        from febio_warp.analysis.steps import build_system, run

        results = run(build_system(read_feb(self.CASE), device=DEVICE))
        ref = np.loadtxt(os.path.join(SINGLE, "febio", "hex8_pressure_autostep_steps.txt"))
        states = results.states[1:]
        self.assertEqual(len(states), len(ref))
        np.testing.assert_allclose([s.time for s in states], ref[:, 0], rtol=2e-6)
        self.assertEqual([s.iterations for s in states], list(ref[:, 1].astype(int)))
        n = len(results.states)
        u_ref = febio_log(os.path.join(SINGLE, "febio", "hex8_pressure_autostep_nodes.txt"), n, 3)
        u = np.stack([s.displacement for s in results.states])
        self.assertLess(abs(u - u_ref).max() / abs(u_ref).max(), 1e-6)

    def test_failed_steps_cut_back_and_stop_like_febio(self):
        # With max_refs 8 this input needs more iterations than allowed late
        # in the step. FEBio 4 (commit e4df3f8) converges the ten steps below,
        # fails 13 attempts in total and stops after five retries in a row.
        from febio_warp.analysis.steps import build_system, run
        from febio_warp.assembly.system import SolveError

        model = read_feb(self.CASE)
        model.steps[0].control.child("solver").set("max_refs", 8)
        log = []
        with self.assertRaises(SolveError):
            run(build_system(model, device=DEVICE), log=log.append)
        times = [float(line.split()[3]) for line in log if line.startswith("converged")]
        febio = [
            0.1,
            0.24,
            0.35,
            0.505271,
            0.649024,
            0.782114,
            0.8,
            0.899817,
            0.943039,
            0.955516,
        ]
        np.testing.assert_allclose(times, febio, rtol=2e-6)
        retried = sum("retrying" in line for line in log)
        self.assertEqual(retried + 1, 13)


if __name__ == "__main__":
    unittest.main()
