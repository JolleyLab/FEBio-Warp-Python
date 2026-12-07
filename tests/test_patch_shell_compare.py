# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FEBio's four shell formulations on a pressurised cap (decision P2): the references and their table.

FEBio counterpart: FEElasticShellDomain on tri3 and quad4, FEElasticEASShellDomain
and FEElasticANSShellDomain on quad4, at e4df3f8 (FEBio 4.13.0, the pinned
build). FEBio-Warp is not run here: the comparison is between FEBio's own
formulations, to inform decision P2 of docs/design/patch_planning.md.

The inputs are written by references/small_problems/generate_patch_shell_compare.py:
a quarter of a spherical cap (base radius 10 mm, rise 2.5 mm) with symmetry on its
cut edges, `isotropic elastic` E = 5 MPa,
v = 0.3 (and 0.45), the rim pinned on the midsurface, a follower pressure to
30 mmHg, thickness 0.1, 0.3 and 1.0 mm, mesh edge about 1.0 and 0.5 mm.
patch_shell_compare.json holds the quantities the note prints (the apex
displacement, the largest midsurface displacement, the largest principal and
effective stress, the rim's meridional force) at 1, 10 and 30 mmHg, with
FEBio's iterations and time from its log.

The test recomputes each quantity from the stored reference, independently
of the generator (the node coordinates read from the input), and holds the
JSON to it (relative 1e-9; FEBio logs 12 digits), and holds the readings of
the note to the JSON.
"""

import hashlib
import json
import math
import pathlib
import re
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
TABLE = json.loads((CASES / "patch_shell_compare.json").read_text())
RADIUS, RISE = 10.0, 2.5
SPHERE = (RADIUS**2 + RISE**2) / (2 * RISE)
FORMS = (("tri3", "shell"), ("quad4", "shell"), ("quad4", "eas"), ("quad4", "ans"))
PRESSURES = ("1", "10", "30")

#: The cases FEBio does not finish, even with the step made finer once.
FAILED: tuple[str, ...] = ()


def reference(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref


def mesh(case):
    """Node coordinates {id: (x, y, z)}, elements {id: nodes}, and the thickness, from the input."""
    text = (CASES / "inputs" / f"{case}.feb").read_text()
    nodes = {
        int(i): tuple(map(float, xyz.split(","))) for i, xyz in re.findall(r'<node id="(\d+)">([^<]+)</node>', text)
    }
    elems = {int(i): list(map(int, c.split(","))) for i, c in re.findall(r'<elem id="(\d+)">([^<]+)</elem>', text)}
    thickness = float(re.search(r"<shell_thickness>([^<]+)</shell_thickness>", text).group(1))
    return nodes, elems, thickness


def recompute(case):
    """{mmHg: {quantity: value}} from the reference, as the module docstring says."""
    nodes, elems, t = mesh(case)
    records = {tuple(r["data"]): r for r in reference(case)["records"]}
    disp = records[("ux", "uy", "uz", "sx", "sy", "sz")]
    peak = records[("effective stress", "s1")]
    rim = records[("sx", "sy", "sz", "sxy", "syz", "sxz")]
    apex = next(i for i, (x, y, _) in nodes.items() if math.hypot(x, y) < 1e-9)
    out = {}
    for k, time in enumerate(disp["times"]):
        u = np.array(disp["values"][k])
        mid = (u[:, :3] + u[:, 3:]) / 2
        stress = np.array(peak["values"][k])
        forces = []
        for e, row in zip(rim["items"], rim["values"][k], strict=True):
            cx, cy = np.mean([nodes[n][:2] for n in elems[e]], axis=0)
            r = math.hypot(cx, cy)
            z = math.sqrt(SPHERE**2 - r * r)
            m = np.array([z * cx / r, z * cy / r, -r]) / SPHERE
            sx, sy, sz, sxy, syz, sxz = row
            s = np.array([[sx, sxy, sxz], [sxy, sy, syz], [sxz, syz, sz]])
            forces.append(t * m @ s @ m)
        out[str(round(time))] = {
            "apex": float(np.linalg.norm(u[disp["items"].index(apex), :3])),
            "mid_max": float(np.max(np.linalg.norm(mid, axis=1))),
            "s1_max": float(np.max(stress[:, 1])),
            "seff_max": float(np.max(stress[:, 0])),
            "rim_N": float(np.mean(forces)),
        }
    return out


def value(case, p, key):
    return TABLE[case]["states"][p][key]


def spread(tk, hk, vk, p, key):
    """(max - min) over the four formulations at one mesh, over the refined EAS value."""
    values = [value(f"sh_cap_{e}_{s}_{tk}_{hk}{vk}", p, key) for e, s in FORMS]
    return (max(values) - min(values)) / abs(value(f"sh_cap_quad4_eas_{tk}_h05{vk}", p, key))


class References(unittest.TestCase):
    def test_every_case_has_its_reference(self):
        """Each case of the table has its input and a FEBio 4.13.0 reference for it (by hash)."""
        self.assertEqual(len(TABLE), 48)
        for case in TABLE:
            with self.subTest(case):
                self.assertEqual((CASES / "febio" / f"{case}.json").exists(), case not in FAILED)
                if case not in FAILED:
                    self.assertEqual(reference(case)["febio"]["version"], "4.13.0")
                    self.assertTrue(TABLE[case]["normal"])

    def test_the_table_is_what_the_references_give(self):
        for case, entry in TABLE.items():
            if case in FAILED:
                continue
            with self.subTest(case):
                got = recompute(case)
                self.assertEqual(sorted(got), sorted(entry["states"], key=int))
                for p, row in entry["states"].items():
                    for key, stored in row.items():
                        np.testing.assert_allclose(got[p][key], stored, rtol=1e-9, err_msg=f"{p} mmHg {key}")

    def test_the_rim_reaction_is_not_logged_at_the_pin(self):
        """FEBio logs zero reaction at the nodes of the midsurface pin (patch_planning.md, X2),
        so the note reads the rim force from the stress."""
        rec = next(r for r in reference("sh_cap_quad4_eas_t03_h10")["records"] if r["data"] == ["Rx", "Ry", "Rz"])
        np.testing.assert_array_equal(np.array(rec["values"]), 0.0)


class Readings(unittest.TestCase):
    """What docs/design/patch_planning.md (P2) reads from the table, held on the data."""

    THICK = ("t01", "t03", "t10")
    DISPLACEMENTS = ("apex", "mid_max")
    FORCES = ("s1_max", "seff_max", "rim_N")

    def test_every_run_finished_without_a_cut_step(self):
        for case, entry in TABLE.items():
            with self.subTest(case):
                self.assertEqual(entry["retries"], 0)
                self.assertEqual(entry["steps"], 30)
                self.assertLessEqual(entry["iterations"], 121)

    def test_at_10_and_30_mmhg_the_refined_formulations_agree_within_3_percent(self):
        """v = 0.3, mesh edge 0.5: every quantity, every thickness."""
        for tk in self.THICK:
            for p in ("10", "30"):
                for key in self.DISPLACEMENTS + self.FORCES:
                    with self.subTest(t=tk, p=p, key=key):
                        self.assertLess(spread(tk, "h05", "", p, key), 0.03)

    def test_at_1_mmhg_the_thin_displacements_spread_past_6_percent(self):
        """v = 0.3: past the edge-condition spread of X1 at t = 0.1 and 0.3 on both
        meshes (and past 10 percent on the coarse one), inside it at t = 1."""
        for tk in ("t01", "t03"):
            with self.subTest(t=tk):
                self.assertGreater(max(spread(tk, "h05", "", "1", k) for k in self.DISPLACEMENTS), 0.06)
                self.assertGreater(min(spread(tk, "h10", "", "1", k) for k in self.DISPLACEMENTS), 0.10)
        self.assertLess(max(spread("t10", "h05", "", "1", k) for k in self.DISPLACEMENTS), 0.03)

    def test_at_v_045_the_refined_spread_passes_the_edge_condition_spread(self):
        """v = 0.45, mesh edge 0.5: 7.4 percent in displacement at t = 0.3 and 10 mmHg; at t = 1,
        4.7 to 5.3 percent in displacement and 6.4 to 7.1 percent in rim force at every pressure."""
        disp = max(spread("t03", "h05", "_v45", "10", k) for k in self.DISPLACEMENTS)
        np.testing.assert_allclose(disp, 0.074, atol=5e-4)
        for p in PRESSURES:
            with self.subTest(p=p):
                disp = max(spread("t10", "h05", "_v45", p, k) for k in self.DISPLACEMENTS)
                self.assertTrue(0.0465 < disp < 0.0535, disp)
                rim = spread("t10", "h05", "_v45", p, "rim_N")
                self.assertTrue(0.0635 < rim < 0.0715, rim)

    def test_stress_and_rim_force_agree_within_5_percent_at_v_03(self):
        for tk in self.THICK:
            for hk in ("h10", "h05"):
                for p in PRESSURES:
                    for key in self.FORCES:
                        with self.subTest(t=tk, h=hk, p=p, key=key):
                            self.assertLess(spread(tk, hk, "", p, key), 0.05)

    def test_eas_and_ans_displacements_hardly_move_with_the_mesh(self):
        """v = 0.3: within 1 percent from h 1 to h 0.5, where elastic-shell moves by up to 10.6 percent."""
        for e, s in FORMS:
            worst = max(
                abs(value(f"sh_cap_{e}_{s}_{tk}_h10", p, k) / value(f"sh_cap_{e}_{s}_{tk}_h05", p, k) - 1)
                for tk in self.THICK
                for p in PRESSURES
                for k in self.DISPLACEMENTS
            )
            with self.subTest(form=(e, s)):
                if s in ("eas", "ans"):
                    self.assertLess(worst, 0.01)
                else:
                    self.assertGreater(worst, 0.06)
                    self.assertLess(worst, 0.11)

    def test_at_v_045_and_t_1_eas_is_the_outlier(self):
        """EAS has the smallest displacement and the largest rim force, by 4.3 to 7.3 percent;
        the other three agree within 1 percent."""
        for hk in ("h10", "h05"):
            for p in PRESSURES:
                with self.subTest(h=hk, p=p):
                    others = [value(f"sh_cap_{e}_{s}_t10_{hk}_v45", p, "rim_N") for e, s in FORMS if s != "eas"]
                    eas = value(f"sh_cap_quad4_eas_t10_{hk}_v45", p, "rim_N")
                    self.assertGreater(eas / max(others) - 1, 0.06)
                    self.assertLess(max(others) / min(others) - 1, 0.01)
                    apex = [value(f"sh_cap_{e}_{s}_t10_{hk}_v45", p, "apex") for e, s in FORMS if s != "eas"]
                    self.assertGreater(min(apex) / value(f"sh_cap_quad4_eas_t10_{hk}_v45", p, "apex") - 1, 0.04)
                    self.assertLess(max(apex) / min(apex) - 1, 0.01)


if __name__ == "__main__":
    unittest.main()
