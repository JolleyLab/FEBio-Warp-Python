# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The surface load "traction" (loads/traction.py) and a pressure that varies
over the surface, from a map or a math expression (loads/pressure.py);
Handoff AG, piece AG5.

FEBio counterparts: FETractionLoad, which has no stiffness; FEPressureLoad
with FEMappedValue (a SurfaceData, FESurfaceMap in FMT_MULT, interpolated
to the point by the facet's shape functions) or FEMathValue (X, Y, Z the
reference position of the point, t the time).

Against FEBio develop at a2a2bda (MKL Pardiso), references in
references/small_problems/febio_dev, written by generate_loads_initial.py:

    bk_traction_hex8          one hex8, traction on a face
    bk_traction_tet4          six tet4, traction on two tri3 facets
    bk_traction_linear_patch  2 x 2 x 2 distorted hex8, linear = 1
    sh_traction_bottom        tri3 shells, traction on the back face
    bk_pressure_map_hex8      one hex8, a map with a value per facet node
    bk_pressure_map_patch     2 x 2 x 1 hex8, a map with a value per facet
    bk_pressure_math_tet4     six tet4, a math expression of X, Y and t
    bk_pressure_math_untyped  2 x 2 x 1 hex8, an expression without a type

FEBio's iterations in every time step, displacement and stress at every
state to 1e-9 of the largest value (measured 5e-13 to 3.4e-12 on CPU and
on a Quadro RTX 8000). With the suite (FEBIO_TEST_SUITE): ma14 (traction)
and mi36 (a math pressure), FEBio's steps, iterations and norm.
"""

import ast
import hashlib
import json
import os
import pathlib
import re
import tempfile
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import FEBIO_4_13
from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.assembly.system import State
from febio_warp.coverage import IMPLEMENTED, NOT_SUPPORTED
from febio_warp.discretization.fields import FREE
from febio_warp.io import read_feb, read_feb_string, write_feb
from febio_warp.loads.pressure import PressureLoad
from febio_warp.loads.traction import TractionLoad
from febio_warp.sensitivity.check import check_parameter_gradients

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
SUITE = os.environ.get("FEBIO_TEST_SUITE")

# FEBio's iterations per time step (FEBio develop a2a2bda, its log).
FEBIO_ITERATIONS = {
    "bk_traction_hex8": [6, 6, 8, 9, 9, 10, 11, 12, 12, 13],
    "bk_traction_tet4": [5, 5, 6, 6, 7, 7, 8, 8, 8, 9],
    "bk_traction_linear_patch": [4, 4, 4, 4, 4, 4, 4, 3, 3, 3],
    "sh_traction_bottom": [4, 3, 4, 4, 4, 4, 4, 4, 4, 4],
    "bk_pressure_map_hex8": [4, 6, 6, 7, 8, 8, 9, 9, 10, 11],
    "bk_pressure_map_patch": [4, 5, 5, 6, 6, 7, 7, 7, 8, 8],
    "bk_pressure_math_tet4": [4, 5, 5, 6, 6, 7, 7, 8, 8, 9],
    "bk_pressure_math_untyped": [4, 5, 5, 6, 6, 6, 6, 7, 7, 8],
}


def load(case):
    ref = json.loads((CASES / "febio_dev" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def term_of(system, kind):
    return next(t for t in system.terms if isinstance(t, kind))


def compare(test, case, tolerance=1e-9):
    """Iterations, and displacement and stress at every state, against FEBio."""
    ref, model = load(case)
    report = inspect_model(model)
    test.assertTrue(report.runnable, report.table())
    results = run(build_system(model, device=DEVICE))
    parts = [b.name for b in model.mesh.blocks]
    get = {
        "ux": lambda s: s.displacement,
        "sx": lambda s: np.concatenate([np.asarray(s.stress[p]).reshape(-1, 6) for p in parts]),
    }
    for rec in ref["records"]:
        logged = np.array(rec["values"])
        mine = np.stack([get[rec["data"][0]](s) for s in results.states]).reshape(logged.shape)
        with test.subTest(case=case, record=rec["data"][0]):
            test.assertGreater(abs(logged).max(), 1e-3)
            np.testing.assert_allclose(mine, logged, rtol=0, atol=tolerance * abs(logged).max())
    test.assertEqual(results.iterations, FEBIO_ITERATIONS[case])
    return results


class TractionAgainstFebio(unittest.TestCase):
    def test_one_hex8(self):
        """No stiffness from the load, so Newton converges more slowly as
        the face shrinks: 6 to 13 iterations, as FEBio's."""
        compare(self, "bk_traction_hex8")

    def test_tri3_facets_of_tet4(self):
        compare(self, "bk_traction_tet4")

    def test_reference_area(self):
        """linear = 1: the load does not change with the solution."""
        compare(self, "bk_traction_linear_patch")

    def test_back_face_of_shells(self):
        """shell_bottom = 1: on the shell displacement, the traction reversed."""
        compare(self, "sh_traction_bottom")


class PressureMapAgainstFebio(unittest.TestCase):
    def test_a_value_per_facet_node(self):
        compare(self, "bk_pressure_map_hex8")

    def test_a_value_per_facet(self):
        compare(self, "bk_pressure_map_patch")

    def test_math_of_position_and_time(self):
        compare(self, "bk_pressure_math_tet4")

    def test_math_without_a_type(self):
        compare(self, "bk_pressure_math_untyped")


class TractionTermTests(unittest.TestCase):
    """The term on the tet4 block, whose loaded facets are two triangles."""

    def setUp(self):
        _, self.model = load("bk_traction_tet4")
        self.system = build_system(self.model, device=DEVICE)
        self.term = term_of(self.system, TractionLoad)

    def state(self, u, time=1.0):
        state = State(time, wp.array(u, dtype=wp.vec3d, device=DEVICE))
        self.system.update(state)
        return state

    def load(self, u, time=1.0):
        out = wp.zeros(self.system.n, dtype=wp.vec3d, device=DEVICE)
        self.term.residual(self.state(u, time), None, out)
        return out.numpy()

    def test_closed_form(self):
        """Each node of a flat triangle carries a third of (scale lc) t A,
        with A the area of the current triangle."""
        t = self.term.traction.numpy()[0] * self.term.scale.numpy()[0]
        facets = np.stack(self.model.mesh.surfaces["top"].facets)
        entries = self.system.fields.entries_of("displacement", facets)
        rng = np.random.default_rng(3)
        for u in (np.zeros((self.system.n, 3)), 0.05 * rng.normal(size=(self.system.n, 3))):
            expected = np.zeros((self.system.n, 3))
            for facet, entry in zip(facets, entries):
                x = self.model.mesh.nodes[facet] + u[entry]
                area = 0.5 * np.linalg.norm(np.cross(x[1] - x[0], x[2] - x[0]))
                expected[entry] += t * area / 3.0
            np.testing.assert_allclose(self.load(u), expected, atol=1e-15)
            np.testing.assert_allclose(self.load(u, 0.5), 0.5 * expected, atol=1e-15)

    def test_newton_has_no_stiffness_and_the_exact_tangent_is_the_derivative(self):
        """FEBio's StiffnessMatrix is empty: zero blocks for Newton. The
        exact tangent is minus the derivative of the load (central
        differences)."""
        rng = np.random.default_rng(4)
        u0 = 0.05 * rng.normal(size=(self.system.n, 3))
        n = self.system.n

        def blocks(exact):
            tangent = self.term.linearize(self.state(u0), None, exact=exact)
            K = np.zeros((3 * n, 3 * n))
            for r, c, v in zip(tangent.rows.numpy(), tangent.cols.numpy(), tangent.vals.numpy()):
                K[3 * r : 3 * r + 3, 3 * c : 3 * c + 3] += v
            return K

        self.assertEqual(abs(blocks(exact=False)).max(), 0.0)
        K = blocks(exact=True)
        h = 1e-6
        for entry in np.unique(self.term.emap.numpy()):
            for c in range(3):
                du = np.zeros_like(u0)
                du[entry, c] = h
                column = -(self.load(u0 + du) - self.load(u0 - du)).reshape(-1) / (2 * h)
                np.testing.assert_allclose(K[:, 3 * entry + c], column, atol=1e-9 * abs(K).max())
        self.assertGreater(abs(K).max(), 1e-3)

    def test_gradient_with_respect_to_traction_and_scale(self):
        """The static adjoint, which uses the exact tangent above, against
        central differences of the run."""
        system = self.system
        _, states = run(system, keep_states=True)
        u = states[-1].u.numpy()
        k = np.unravel_index(np.argmax(abs(u) * system.fields.free), u.shape)

        def output(u):
            dJ = np.zeros_like(u)
            dJ[k] = 1.0
            return float(u[k]), dJ

        rows = check_parameter_gradients(system, output, rel_step=1e-5, parameters=["pull.traction", "pull.scale"])
        self.assertEqual(len(rows), 4)
        for r in rows:
            self.assertLess(r.relative_error, 1e-6, msg=f"{r.parameter} {r.index}")
            self.assertNotEqual(r.adjoint, 0.0)


class PressureMapTests(unittest.TestCase):
    def test_map_values_per_facet_node(self):
        """A row of one value fills the four slots of its facet; the scale
        is 1 and the map is a parameter of its own."""
        _, model = load("bk_pressure_map_patch")
        term = term_of(build_system(model, device=DEVICE), PressureLoad)
        values = term.values.numpy()
        np.testing.assert_array_equal(values, np.repeat([[0.04], [0.08], [0.06], [0.1]], 4, axis=1))
        self.assertEqual(float(term.pressure.numpy()[0]), 1.0)
        self.assertEqual(set(term.parameters()), {"pressure", "values"})
        _, model = load("bk_pressure_map_hex8")
        term = term_of(build_system(model, device=DEVICE), PressureLoad)
        np.testing.assert_array_equal(term.values.numpy(), [[0.05, 0.1, 0.15, 0.08]])

    def test_a_number_and_a_math_expression_have_no_map_parameter(self):
        _, model = load("bk_pressure_math_tet4")
        term = term_of(build_system(model, device=DEVICE), PressureLoad)
        self.assertEqual(set(term.parameters()), {"pressure"})
        # 0.05 (1 + X)(1 - 0.3 Y) + 0.02 t at the reference points, again at each time.
        P = term._points
        expected = 0.05 * (1 + P[..., 0]) * (1 - 0.3 * P[..., 1]) + 0.02 * 0.7
        np.testing.assert_allclose(term._values_at(0.7).numpy(), expected, rtol=1e-15)

    def test_gradient_with_respect_to_the_map(self):
        """The adjoint against central differences, for the values of the
        map at the nodes of two facets."""
        _, model = load("bk_pressure_map_patch")
        system = build_system(model, device=DEVICE)
        _, states = run(system, keep_states=True)
        u = states[-1].u.numpy()
        k = np.unravel_index(np.argmax(abs(u) * system.fields.free), u.shape)

        def output(u):
            dJ = np.zeros_like(u)
            dJ[k] = 1.0
            return float(u[k]), dJ

        rows = check_parameter_gradients(system, output, rel_step=1e-5, parameters=["press.values"], entries=8)
        self.assertEqual(len(rows), 8)
        for r in rows:
            self.assertLess(r.relative_error, 1e-6, msg=f"{r.parameter} {r.index}")
            self.assertNotEqual(r.adjoint, 0.0)


class CoverageTests(unittest.TestCase):
    def rows(self, model):
        return {(e.category, e.febio_name): (e.status, e.note) for e in inspect_model(model).entries}

    def test_the_map_is_reported(self):
        _, model = load("bk_pressure_map_patch")
        rows = self.rows(model)
        self.assertEqual(rows[("mesh data", "SurfaceData, scalar")][0], IMPLEMENTED)
        self.assertIn("surface map 'pmap'", rows[("load", "pressure")][1])

    def test_what_is_refused(self):
        _, model = load("bk_pressure_map_patch")
        load_record = model.loads[0]
        surface_map = model.mesh_data[0]
        surface_map.attrs["surface"] = "other"
        self.assertIn("not the load's", self.rows(model)[("load", "pressure")][1])
        surface_map.attrs["surface"] = "loaded"
        surface_map.value = surface_map.value[:3]
        self.assertIn("one row per facet", self.rows(model)[("load", "pressure")][1])
        load_record.child("pressure").value = "nomap"
        self.assertIn("no SurfaceData named", self.rows(model)[("load", "pressure")][1])
        load_record.child("pressure").attrs["type"] = "math"
        load_record.child("pressure").value = "2*pmap"
        status, note = self.rows(model)[("load", "pressure")]
        self.assertEqual(status, NOT_SUPPORTED)
        self.assertIn("'pmap' is not read", note)

        _, model = load("bk_traction_hex8")
        traction = model.loads[0].child("traction")
        traction.attrs["type"] = "map"
        self.assertIn("a traction that is not a vector", self.rows(model)[("load", "traction")][1])

    def test_surface_data_rows_of_any_tag(self):
        """FEBio reads the rows of a SurfaceData by `lid` and not by tag;
        FEBio Studio writes <face>. Written back as <face>, read the same."""
        _, model = load("bk_pressure_map_hex8")
        rows = model.mesh_data[0].value
        np.testing.assert_array_equal(rows, [[0.05, 0.1, 0.15, 0.08]])
        text = (CASES / "inputs" / "bk_pressure_map_hex8.feb").read_text().replace("<face ", "<f ")
        text = text.replace("</face>", "</f>")
        np.testing.assert_array_equal(read_feb_string(text).mesh_data[0].value, rows)
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "written.feb"
            write_feb(model, path)
            self.assertIn('<face lid="1">', path.read_text())
            np.testing.assert_array_equal(read_feb(path).mesh_data[0].value, rows)


@unittest.skipUnless(SUITE, "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite")
class SuiteTests(unittest.TestCase):
    def check(self, name, norm=None):
        """Against the suite's stored steps, iterations and solution norm,
        with the value of FEBio 4.13.0 in every area; or against another
        norm, where the suite's is of a fault FEBio corrected since."""
        text = (pathlib.Path(SUITE) / "code" / "linuxGoldStandards.py").read_text()
        row = ast.literal_eval(re.search(rf"'{name}':\s*(\[[^\]]*\])", text).group(1))
        steps, iterations, norm = int(row[1]), int(row[2]), norm or float(row[6])
        model = read_feb(pathlib.Path(SUITE) / "Verify" / f"{name}.feb")
        report = inspect_model(model)
        self.assertTrue(report.runnable, report.table())
        system = build_system(model, device=DEVICE, **FEBIO_4_13)
        results, states = run(system, keep_states=True)
        self.assertEqual(len(results.states) - 1, steps)
        self.assertEqual(sum(results.iterations), iterations)
        mine = float(np.linalg.norm(states[-1].u.numpy()[system.fields.bc == FREE]))
        self.assertLess(abs(mine - norm) / norm, 1e-9)

    def test_ma14_traction(self):
        """ma14: a traction with a load curve on a block (measured: 10 steps,
        60 iterations). Its material is Arruda-Boyce, whose coefficients FEBio
        corrected after the suite's norm was stored (9.16527754186;
        docs/design/deviations.md, row 8ab). The norm here is of FEBio develop
        at 2be6e71 (12 digits of its log; same steps and iterations)."""
        self.check("ma14", norm=9.3705727116)

    def test_mi36_math_pressure(self):
        """mi36: the pressure 1.4142*(0.7071 - X*X - (Z-0.5)*(Z-0.5))
        (measured: 10 steps, 20 iterations, norm 7e-13 from the stored one)."""
        self.check("mi36")


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
