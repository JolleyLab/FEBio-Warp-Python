# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The prestrain route on curved tri3 shells: stage 3 of X3.

docs/design/patch_planning.md, section 6, X3 (the restart plan): the mesh is
the planned surface, each tri3 `elastic-shell` element carries F0 from a flat
template (materials/template_prestrain.py) in "prestrain elastic" around
neo-Hookean, and these cases show whether that holds on a curved surface.
Inputs from references/small_problems/generate_template_prestrain.py:

    tp_fold_free         3a: two tri3 folded by 20 degrees, the template
                         their unfolding, `ramp` 1, rigid motions held: no
                         displacement, no stress
    tp_fold_scaled       3a: the template scaled by 0.95, both faces held:
                         neo-Hookean at each element's F0
    tp_fold_scaled_ramp  3a: the same with `ramp` from 0 to 1, for the
                         stress of the ramp's middle
    tp_cyl_strip_free    3b: a 90 degree strip of a cylinder (R = 10 mm,
                         256 tri3), its chord-length unfolding, free: no
                         displacement, no stress
    tp_cyl_strip_30mmHg  3c: the strip at 30 mmHg, symmetry at the arc's
                         ends, held axially: hoop stress p r / h

and the cap, case 1 (the line after 3a to 3c):

    tp_cap_iso       the quarter cap (320 tri3, h = 0.3 mm), the rim pinned
                     on the midsurface by elimination, on its template as
                     close to isometric as a radial map allows, F0 on the
                     front face: 0, 10 and 30 mmHg
    tp_cap_iso_mid   the same with F0 on the midsurface (front face or midsurface)

Against FEBio 4.13.0 at e4df3f8 with MKL Pardiso, one thread: every logged
displacement and stress to 1e-10 of the largest value of the record
(FEBio's log has twelve significant digits), with a floor for records that
are round-off throughout, and FEBio's Newton iterations within 2 (as in
tests/test_template_prestrain.py). Each case is also held to its closed
form. And the central differences of the fold's solved displacement with
respect to the template, stored in tests/data/tp_fold_free_template_cd.json
as a target for a later adjoint (X5), recomputed in two directions.

The state at time zero: where `ramp` is 1 from the start, FEBio writes zero
stress there (it has not yet evaluated its material points) and this code
the stress of the prestrain at the initial state. The stress of those cases
is compared from the first time step on.
"""

import json
import pathlib
import sys
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)
from test_template_prestrain import neo_hookean, reference

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.compiled import shell_directors
from febio_warp.io import read_feb, read_feb_string
from febio_warp.materials import template_prestrain as tp

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
CD_DATA = pathlib.Path(__file__).resolve().parent / "data" / "tp_fold_free_template_cd.json"

#: FEBio 4.13.0's Newton iterations over all time steps, from its log of the
#: run that made each reference. Allowed difference: 2.
FEBIO_ITERATIONS = {
    "tp_fold_free": 1,
    "tp_fold_scaled": 1,
    "tp_fold_scaled_ramp": 10,
    "tp_cyl_strip_free": 1,
    "tp_cyl_strip_30mmHg": 21,
    "tp_cap_iso": 97,
    "tp_cap_iso_mid": 97,
}
COUNT = 2


def generator():
    """generate_template_prestrain.py, for the geometry of the cases."""
    sys.path.insert(0, str(CASES))
    try:
        import generate_template_prestrain
    finally:
        sys.path.remove(str(CASES))
    return generate_template_prestrain


def solve(model):
    report = inspect_model(model)
    assert report.runnable, report.table()
    return run(build_system(model, device=DEVICE))


class StageThreeTests(unittest.TestCase):
    def run_case(self, case, first=0, floor=1e-3):
        """FEBio-Warp against FEBio's reference, from state `first` on."""
        ref = reference(case)
        results = solve(read_feb(CASES / "inputs" / f"{case}.feb"))
        mine = {
            "ux": np.stack([s.displacement for s in results.states]),
            "sx": np.stack([np.asarray(s.stress["Part1"]).reshape(-1, 6) for s in results.states]),
        }
        logged = {rec["data"][0]: np.array(rec["values"]) for rec in ref["records"]}
        for key, values in logged.items():
            with self.subTest(case=case, record=key):
                got = mine[key].reshape(values.shape)
                np.testing.assert_allclose(
                    got[first:], values[first:], rtol=0, atol=1e-10 * max(abs(values).max(), floor)
                )
        counts = [s.iterations for s in results.states[1:]]
        self.assertLessEqual(abs(sum(counts) - FEBIO_ITERATIONS[case]), COUNT, msg=f"{case}: {counts}")
        return logged, mine, results

    def test_fold_free(self):
        """3a: the fold with its exact unfolding as the template and only
        the rigid motions held stays where it is, without stress, front and
        back faces, in FEBio and here, although the nodal directors on the
        shared edge differ from the facet normals in F0 by 10 degrees."""
        logged, mine, results = self.run_case("tp_fold_free")
        for values in (*logged.values(), mine["ux"], mine["sx"], results.states[-1].shell_displacement):
            self.assertLess(abs(values).max(), 1e-14)
        # The directors are nodal: on the shared edge they are the average
        # of the two facet normals, 10 degrees from each.
        g = generator()
        F0 = tp.template_prestrain_numpy(g.fold_surface(), g.FOLD_TEMPLATE, g.FOLD_TRIANGLES)
        d = shell_directors(read_feb(CASES / "inputs" / "tp_fold_free.feb"))[0]
        for F in F0:
            angle = np.degrees(np.arccos(F[:, 2] @ d / np.linalg.norm(d)))
            np.testing.assert_allclose(angle, g.FOLD_ANGLE / 2, atol=1e-12)

    def test_fold_scaled(self):
        """3a: the fold on a template scaled by 0.95, held on both faces:
        neo-Hookean at each element's F0, in FEBio and here."""
        logged, mine, _ = self.run_case("tp_fold_scaled", first=1)
        g = generator()
        F0 = tp.template_prestrain_numpy(g.fold_surface(), g.FOLD_SCALE * g.FOLD_TEMPLATE, g.FOLD_TRIANGLES)
        closed = np.array([neo_hookean(F) for F in F0])
        np.testing.assert_allclose(logged["sx"][-1], closed, rtol=0, atol=1e-12)
        np.testing.assert_allclose(mine["sx"][-1], closed, rtol=0, atol=1e-14)
        self.assertGreater(abs(closed).max(), 0.09)
        np.testing.assert_array_equal(mine["ux"], 0.0)
        # FEBio writes zero stress at time zero; this code the prestrain's.
        np.testing.assert_array_equal(logged["sx"][0], 0.0)

    def test_fold_scaled_ramp(self):
        """3a: the same with `ramp` from 0 to 1: neo-Hookean at Fp =
        (1 - ramp) I + ramp F0 at every state, in FEBio and here. In the
        ramp's middle Fp mixes I with the 10 degree rotation in F0, so its
        stress is not that of the rotation-free path (the trap of
        materials/template_prestrain.py); the numbers are recorded here."""
        logged, mine, _ = self.run_case("tp_fold_scaled_ramp")
        g = generator()
        F0 = tp.template_prestrain_numpy(g.fold_surface(), g.FOLD_SCALE * g.FOLD_TEMPLATE, g.FOLD_TRIANGLES)
        times = np.linspace(0.0, 1.0, 11)
        closed = np.array([[neo_hookean(np.eye(3) + t * (F - np.eye(3))) for F in F0] for t in times])
        np.testing.assert_allclose(logged["sx"].reshape(closed.shape), closed, rtol=0, atol=1e-12)
        np.testing.assert_allclose(mine["sx"], closed, rtol=0, atol=1e-14)
        # The stress at ramp = 1/2, element 1, as FEBio logged it.
        mid = np.array([0.0408422035439, 0.044083866407, 0.0219685718906, 0.0, 0.0, -0.00254008276867])
        np.testing.assert_allclose(mine["sx"][5, 0], mid, rtol=0, atol=1e-12)
        # The rotation-free path, Fp = I + (V - I) / 2 with V = F0 R^T,
        # gives 16 percent more sx (across the fold) and 9 percent more sy
        # (along it) at ramp = 1/2.
        U, s, _ = np.linalg.svd(F0[0])
        V = U @ np.diag(s) @ U.T
        free = neo_hookean(np.eye(3) + 0.5 * (V - np.eye(3)))
        np.testing.assert_allclose(free[1] / mid[1], 1.087, atol=1e-3)
        np.testing.assert_allclose(free[0] / mid[0], 1.159, atol=1e-3)

    def test_fold_template_central_differences(self):
        """3a: the stored central differences of the fold's solved
        displacement with respect to the template (a target for X5): two
        directions recomputed here, and the template's rigid motions in its
        plane, which leave F0 F0^T and so the solution unchanged, give zero."""
        data = json.loads(CD_DATA.read_text())
        stored = np.array(data["du_dT"])
        self.assertEqual(stored.shape, (24, 8))
        self.assertGreater(abs(stored).max(), 1.0)
        g = generator()
        T0, h = g.FOLD_TEMPLATE, data["h"]

        def displacement(T):
            state = solve(read_feb_string(g.fold_free(T))).states[-1]
            return np.concatenate([state.displacement.ravel(), state.shell_displacement.ravel()])

        for k in (4, 7):  # node 3 in x, node 4 in y
            plus, minus = T0.copy(), T0.copy()
            plus.flat[k] += h
            minus.flat[k] -= h
            fd = (displacement(plus) - displacement(minus)) / (2 * h)
            np.testing.assert_allclose(fd, stored[:, k], rtol=0, atol=1e-8)
        rotation = np.column_stack([-T0[:, 1], T0[:, 0]]).ravel()
        for v in (np.tile([1.0, 0.0], 4), np.tile([0.0, 1.0], 4), rotation):
            self.assertLess(abs(stored @ v).max(), 1e-7)

    def test_strip_free(self):
        """3b: the strip of a cylinder on its chord-length unfolding, free,
        stays where it is without stress, in FEBio and here."""
        logged, mine, results = self.run_case("tp_cyl_strip_free", floor=1e-2)
        for values in (*logged.values(), mine["ux"], mine["sx"], results.states[-1].shell_displacement):
            self.assertLess(abs(values).max(), 1e-12)

    def test_strip_pressure(self):
        """3c: the strip at 30 mmHg on its inner face: FEBio and this code
        agree, and the mean hoop stress is p r / h with r the deformed radius
        of the loaded face (the front face, the mesh's nodes) and h the
        deformed thickness, within 0.05 percent; with the reference radius
        and thickness it is 1.9 percent above p R / h, and the midsurface's
        radius would give 1.5 percent more than it does."""
        logged, mine, results = self.run_case("tp_cyl_strip_30mmHg")
        g = generator()
        X, _, triangles, _ = g.strip_mesh()
        p, R, h = g.STRIP_PRESSURE, g.STRIP_RADIUS, g.STRIP_THICKNESS
        state = results.states[-1]
        D = shell_directors(read_feb(CASES / "inputs" / "tp_cyl_strip_30mmHg.feb"))[: len(X)]
        front = X + state.displacement
        back = X - D + state.shell_displacement
        r_front = np.hypot(front[:, 0], front[:, 1]).mean()
        r_back = np.hypot(back[:, 0], back[:, 1]).mean()
        thickness = r_back - r_front
        # The front face is the inner one: the directors point to the axis.
        self.assertLess(r_front, r_back)
        centre = X[triangles].mean(axis=1)
        tangent = np.column_stack([-centre[:, 1], centre[:, 0], np.zeros(len(centre))])
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        for s in (logged["sx"].reshape(mine["sx"].shape)[-1], mine["sx"][-1]):
            S = np.stack(
                [s[:, [0, 3, 5]], s[:, [3, 1, 4]], s[:, [5, 4, 2]]],
                axis=1,
            )
            hoop = np.einsum("ei,eij,ej->e", tangent, S, tangent)
            # Uniform along the arc to 0.15 percent.
            self.assertLess(np.ptp(hoop) / hoop.mean(), 1.5e-3)
            np.testing.assert_allclose(hoop.mean(), p * r_front / thickness, rtol=5e-4)
            np.testing.assert_allclose(hoop.mean() / (p * R / h), 1.0185, atol=1e-3)
            self.assertGreater(p * 0.5 * (r_front + r_back) / thickness / hoop.mean(), 1.014)


class CapCaseOneTests(unittest.TestCase):
    """The cap on its nearly isometric template, F0 on the front face and on
    the midsurface: FEBio and this code, and the front face against the midsurface measured."""

    #: At 0 mmHg, from FEBio's references: the rim's meridional force N (the
    #: mean of t sigma_mm over the elements that touch the rim, N/mm), the
    #: largest midsurface |u| (mm) and the area mean of trace(sigma) / 3
    #: (MPa), to the nine digits written here.
    AT_0_MMHG = {
        "tp_cap_iso": (-0.00341820418, 0.46534215, -0.012328621),
        "tp_cap_iso_mid": (-0.00252246567, 0.6812392, -0.009531764),
    }

    @classmethod
    def setUpClass(cls):
        g = generator()
        cls.g = g
        cls.X, cls.T, cls.rim, _, _, cls.R = g.cap_geometry()
        X, T = cls.X, cls.T
        rim = {n - 1 for n in cls.rim}
        cls.rim_e = [e for e, t in enumerate(T) if rim.intersection(t)]
        cls.area = 0.5 * np.linalg.norm(np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]), axis=1)
        c = X[T].mean(axis=1)
        r = np.hypot(c[:, 0], c[:, 1])
        z = np.sqrt(cls.R**2 - r**2)
        # The meridian's tangent at each centroid (outward and down) and the
        # circle of latitude's.
        cls.meridian = np.column_stack([z * c[:, 0] / r, z * c[:, 1] / r, -r]) / cls.R
        cls.hoop = np.column_stack([-c[:, 1] / r, c[:, 0] / r, np.zeros(len(r))])

    def quantities(self, u6, s):
        """(N, largest midsurface |u|, mean stress, smallest hoop stress)."""
        S = np.stack([s[:, [0, 3, 5]], s[:, [3, 1, 4]], s[:, [5, 4, 2]]], axis=1)
        smm = np.einsum("ei,eij,ej->e", self.meridian, S, self.meridian)
        shh = np.einsum("ei,eij,ej->e", self.hoop, S, self.hoop)
        mid = np.linalg.norm((u6[:, :3] + u6[:, 3:]) / 2, axis=1)
        mean = (self.area * s[:, :3].sum(axis=1) / 3).sum() / self.area.sum()
        return np.array([self.g.CAP_THICKNESS * smm[self.rim_e].mean(), mid.max(), mean, shh.min()]), mid

    def run_cap(self, case):
        """Every logged state (0, 10 and 30 mmHg) to 1e-10 of the record's
        largest value; FEBio's Newton iterations within 2."""
        ref = reference(case)
        results = solve(read_feb(CASES / "inputs" / f"{case}.feb"))
        states = {round(s.time, 9): s for s in results.states}
        disp, stress = ref["records"]
        self.assertEqual(disp["data"], ["ux", "uy", "uz", "sx", "sy", "sz"])
        self.assertEqual(stress["data"], ["sx", "sy", "sz", "sxy", "syz", "sxz"])
        self.assertEqual(disp["times"], [1.0, 11.0, 31.0])
        out = []
        for k, time in enumerate(disp["times"]):
            state = states[round(time, 9)]
            u_ref, s_ref = np.array(disp["values"][k]), np.array(stress["values"][k])
            u = np.hstack([state.displacement, state.shell_displacement])
            s = np.asarray(state.stress["Part1"]).reshape(-1, 6)
            with self.subTest(case=case, time=time):
                np.testing.assert_allclose(u, u_ref, rtol=0, atol=1e-10 * abs(u_ref).max())
                np.testing.assert_allclose(s, s_ref, rtol=0, atol=1e-10 * abs(s_ref).max())
            out.append((u_ref, s_ref, u, s))
        counts = sum(s.iterations for s in results.states[1:])
        self.assertLessEqual(abs(counts - FEBIO_ITERATIONS[case]), COUNT, msg=f"{case}: {counts}")
        return out

    def test_cap_iso(self):
        """Case 1, F0 on the front face: FEBio and this code agree at 0, 10
        and 30 mmHg. The template stretches F0 by at most 2 percent in area;
        the rim's midsurface stays put; at 0 mmHg the dome sinks by 0.47 mm
        at the apex and the circles of latitude near the rim are in
        compression (-0.158 MPa), which remains at 30 mmHg (-0.126 MPa)."""
        g = self.g
        k = g.cap_isometric_scale(self.R, np.arcsin(10.0 / self.R))
        np.testing.assert_allclose(k, 0.990061100208, rtol=1e-11)
        F0 = tp.template_prestrain_numpy(self.X, g.cap_template(self.X, self.R), self.T)
        det = np.linalg.det(F0)
        self.assertGreater(det.min(), 0.979)
        self.assertLess(det.max(), 1.021)
        states = self.run_cap("tp_cap_iso")
        rim = [n - 1 for n in self.rim]
        for u_ref, s_ref, u, s in states:
            q_ref, mid = self.quantities(u_ref, s_ref)
            q, _ = self.quantities(u, s)
            np.testing.assert_allclose(q, q_ref, rtol=1e-9, atol=1e-12)
            self.assertLess(mid[rim].max(), 1e-12)
        zero, _, peak = (self.quantities(u_ref, s_ref)[0] for u_ref, s_ref, _, _ in states)
        np.testing.assert_allclose(zero[:3], self.AT_0_MMHG["tp_cap_iso"], rtol=1e-8)
        np.testing.assert_allclose([zero[3], peak[3]], [-0.15819218, -0.125907237], rtol=1e-7)

    def test_cap_iso_midsurface(self):
        """Case 1, F0 on the midsurface: FEBio and this code agree; and
        at 0 mmHg the choice changes the rim force by 26 percent, the largest
        midsurface displacement by 46 percent and the mean stress by 23
        percent, far beyond the 1 percent of the plan, although F0 differs by
        only 0.66 percent (about h / 2R) in length."""
        g = self.g
        tpl = g.cap_template(self.X, self.R)
        front = tp.template_prestrain_numpy(self.X, tpl, self.T)
        mid = tp.template_prestrain_numpy(g.cap_midsurface(self.X, self.T), tpl, self.T)
        stretch = np.sqrt(np.linalg.det(mid) / np.linalg.det(front))
        np.testing.assert_allclose(stretch.mean(), 1.0066, atol=1e-4)
        states = self.run_cap("tp_cap_iso_mid")
        u_ref, s_ref, u, s = states[0]
        q_ref, _ = self.quantities(u_ref, s_ref)
        np.testing.assert_allclose(self.quantities(u, s)[0], q_ref, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(q_ref[:3], self.AT_0_MMHG["tp_cap_iso_mid"], rtol=1e-8)
        a, b = np.array(self.AT_0_MMHG["tp_cap_iso"]), np.array(self.AT_0_MMHG["tp_cap_iso_mid"])
        np.testing.assert_allclose(abs(b - a) / abs(a), [0.262, 0.464, 0.227], atol=1e-3)


if __name__ == "__main__":
    unittest.main()
