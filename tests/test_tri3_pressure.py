# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Pressure on tri3 facets (loads/pressure.py).

FEBio counterpart: FEPressureLoad on a surface whose facets are tri3,
integrated by FESurface with the facet's own rule (FETri3G3, three points;
the default of FEBio's reader). The quad4 facets of tests/
test_run_path_pressure.py are the same term with another row of the shape
tables, and a surface may hold both.

Against FEBio (4.13.0 at e4df3f8) on four inputs of references/small_problems:

    sh_tri3_pressure         18 tri3 shells, the front face loaded
    sh_tri3_pressure_bottom  the same with shell_bottom = 1
    sh_mixed_pressure        3 quad4 and 12 tri3 shells, one surface of both
    bk_tet4_pressure         six tet4 solids, two tri3 faces loaded

Without FEBio: the load of one flat triangle against the closed form, the
two stiffness forms against central differences of the load, the gradient
with respect to the pressure, and the coverage report.
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.assembly.system import State
from febio_warp.io import read_feb
from febio_warp.loads.pressure import PressureLoad, _shape_tables
from febio_warp.sensitivity.check import check_parameter_gradients

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def pressure_term(system):
    return next(t for t in system.terms if isinstance(t, PressureLoad))


class ShapeTableTests(unittest.TestCase):
    def test_tables_of_both_facet_types(self):
        H, Gr, Gs, w = _shape_tables()
        # Partition of unity at every real point, and derivatives that sum to zero.
        np.testing.assert_allclose(H[0].sum(axis=1), 1.0, atol=1e-15)
        np.testing.assert_allclose(H[1, :3].sum(axis=1), 1.0, atol=1e-15)
        np.testing.assert_allclose(Gr.sum(axis=2), 0.0, atol=1e-15)
        np.testing.assert_allclose(Gs.sum(axis=2), 0.0, atol=1e-15)
        # The areas of the two parent domains: 4 and 1/2.
        np.testing.assert_allclose(w.sum(axis=1), [4.0, 0.5], atol=1e-15)
        # The padding of a tri3: its fourth node and its fourth point.
        self.assertEqual(abs(H[1, :, 3]).max(), 0.0)
        self.assertEqual(abs(H[1, 3]).max(), 0.0)
        self.assertEqual(w[1, 3], 0.0)
        # FETri3G3 integrates the tri3 shape functions exactly: 1/6 each.
        np.testing.assert_allclose((w[1][:, None] * H[1]).sum(axis=0)[:3], 1.0 / 6.0, atol=1e-15)


class LoadOfTheFacetsTests(unittest.TestCase):
    """The term on the tet4 block, where the loaded facets are two triangles."""

    def setUp(self):
        _, self.model = load("bk_tet4_pressure")
        self.system = build_system(self.model, device=DEVICE)
        self.term = pressure_term(self.system)

    def state(self, u, time=1.0):
        state = State(time, wp.array(u, dtype=wp.vec3d, device=DEVICE))
        self.system.update(state)
        return state

    def load(self, u, time=1.0):
        out = wp.zeros(self.system.n, dtype=wp.vec3d, device=DEVICE)
        self.term.residual(self.state(u, time), None, out)
        return out.numpy()

    def test_closed_form_on_the_reference_and_the_current_facets(self):
        """Each node of a flat triangle carries a third of -p A n. On the
        current geometry (a follower load) A n is that of the moved facet."""
        p = float(self.term.pressure.numpy()[0])
        facets = np.stack(self.model.mesh.surfaces["top"].facets)
        entries = self.system.fields.entries_of("displacement", facets)
        rng = np.random.default_rng(3)
        for u in (np.zeros((self.system.n, 3)), 0.05 * rng.normal(size=(self.system.n, 3))):
            expected = np.zeros((self.system.n, 3))
            for facet, entry in zip(facets, entries):
                x = self.model.mesh.nodes[facet] + u[entry]
                area_normal = 0.5 * np.cross(x[1] - x[0], x[2] - x[0])
                expected[entry] += -p * area_normal / 3.0
            np.testing.assert_allclose(self.load(u), expected, atol=1e-16)
            # The load curve scales it: half the load at half the time.
            np.testing.assert_allclose(self.load(u, 0.5), 0.5 * expected, atol=1e-16)
        # The facets were given with the outward normal up, so the load pushes down.
        self.assertLess(self.load(np.zeros((self.system.n, 3)))[:, 2].sum(), 0.0)

    def test_stiffness_forms_against_differences_of_the_load(self):
        """FEBio's non-symmetric form is minus the derivative of the load
        (it is what exact=True returns); its symmetric form, the default,
        is the symmetric part of that summed over a closed patch only, so
        here it is checked for symmetry and for having the same sum."""
        rng = np.random.default_rng(4)
        u0 = 0.05 * rng.normal(size=(self.system.n, 3))
        n = self.system.n

        def blocks(exact):
            tangent = self.term.linearize(self.state(u0), None, exact=exact)
            K = np.zeros((3 * n, 3 * n))
            rows, cols, vals = tangent.rows.numpy(), tangent.cols.numpy(), tangent.vals.numpy()
            for r, c, v in zip(rows, cols, vals):
                K[3 * r : 3 * r + 3, 3 * c : 3 * c + 3] += v
            return K

        K = blocks(exact=True)
        h = 1e-6
        for entry in np.unique(self.term.emap.numpy()):
            for c in range(3):
                du = np.zeros_like(u0)
                du[entry, c] = h
                column = -(self.load(u0 + du) - self.load(u0 - du)).reshape(-1) / (2 * h)
                np.testing.assert_allclose(K[:, 3 * entry + c], column, atol=1e-9 * abs(K).max())
        self.assertGreater(abs(K).max(), 1e-3)
        Ks = blocks(exact=False)
        self.assertEqual(self.term.symmetric, 1)
        np.testing.assert_allclose(Ks, Ks.T, atol=1e-16)
        self.assertGreater(abs(Ks - K).max(), 1e-4)


class CoverageTests(unittest.TestCase):
    def test_tri3_and_mixed_surfaces_are_supported(self):
        for case in ("sh_tri3_pressure", "sh_tri3_pressure_bottom", "sh_mixed_pressure", "bk_tet4_pressure"):
            with self.subTest(case):
                report = inspect_model(load(case)[1])
                self.assertTrue(report.runnable, msg=report.table())

    def test_another_facet_type_is_refused_by_name(self):
        _, model = load("bk_tet4_pressure")
        model.mesh.surfaces["top"].facet_types[0] = "tri6"
        report = inspect_model(model)
        self.assertFalse(report.runnable)
        self.assertTrue(any("tri6" in e.note for e in report.missing()))

    def test_a_mixed_surface_keeps_its_facets_in_order(self):
        _, model = load("sh_mixed_pressure")
        term = pressure_term(build_system(model, device=DEVICE))
        types = term.ftype.numpy()
        self.assertEqual((int((types == 0).sum()), int((types == 1).sum())), (3, 12))
        emap = term.emap.numpy()
        # A tri3 facet repeats its first node in the fourth slot.
        np.testing.assert_array_equal(emap[types == 1][:, 3], emap[types == 1][:, 0])


class FebioAgreementTests(unittest.TestCase):
    def compare(self, case, tolerance=1e-9):
        """Displacement of every node and stress of every element at every
        state against FEBio's log, to `tolerance` of the largest value."""
        ref, model = load(case)
        results = run(build_system(model, device=DEVICE))
        parts = [b.name for b in model.mesh.blocks]
        get = {
            "ux": lambda s: s.displacement,
            "sx": lambda s: np.concatenate([np.asarray(s.stress[part]).reshape(-1, 6) for part in parts]),
        }
        for rec in ref["records"]:
            logged = np.array(rec["values"])
            mine = np.stack([get[rec["data"][0]](s) for s in results.states]).reshape(logged.shape)
            with self.subTest(case=case, record=rec["data"][0]):
                self.assertGreater(abs(logged).max(), 0.01)
                np.testing.assert_allclose(mine, logged, rtol=0, atol=tolerance * abs(logged).max())
        return results

    def test_tet4_block_under_pressure_on_its_tri3_faces(self):
        self.compare("bk_tet4_pressure")

    def test_tri3_shells_under_pressure(self):
        self.compare("sh_tri3_pressure")

    @comprehensive_tier("the back face of tri3 shells, and a surface of quad4 and tri3 facets; a few seconds each")
    def test_shell_bottom_and_mixed_surface(self):
        self.compare("sh_tri3_pressure_bottom")
        self.compare("sh_mixed_pressure")


class GradientTests(unittest.TestCase):
    def test_gradient_with_respect_to_the_pressure(self):
        """The adjoint against central differences of the run, for the
        pressure on tri3 facets and for the material of the block."""
        _, model = load("bk_tet4_pressure")
        system = build_system(model, device=DEVICE)
        _, states = run(system, keep_states=True)
        u = states[-1].u.numpy()
        k = np.unravel_index(np.argmax(abs(u) * system.fields.free), u.shape)

        def output(u):
            dJ = np.zeros_like(u)
            dJ[k] = 1.0
            return float(u[k]), dJ

        rows = check_parameter_gradients(system, output, rel_step=1e-5)
        self.assertIn("press.pressure", {r.parameter for r in rows})
        for r in rows:
            self.assertLess(r.relative_error, 1e-6, msg=f"{r.parameter} {r.index}")
            self.assertNotEqual(r.adjoint, 0.0)


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
