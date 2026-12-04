# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Materials on shells, tri3 and quad4 (step X4 of the patch work).

Inputs written by references/small_problems/generate_shell_materials.py,
references from FEBio 4.13.0 at e4df3f8 (the pinned build).

Uncoupled materials (docs/design/elements.md, section 5, "Uncoupled
materials on shells"). FEBio runs them on `elastic-shell` with the
material's own pointwise pressure, and by default puts them on
`three-field-shell` for quad4 and on `elastic-shell` for tri3. The
pointwise form locks as the bulk modulus grows. Not built here: the
refusal stays, and the tests hold it and hold the stored references to
what the note says they show (decision E7 of the note).

Coupled patch materials on tri3 `elastic-shell`: isotropic Lee-Sacks, HGO
unconstrained with axes per element (<ElementData type="mat_axis">),
Fung-ortho-compressible and Ogden unconstrained, on one tri3 element
(pulled and bent) and on the 18 tri3 of the sh_tri3_patch sheet under a
follower pressure. Compared with FEBio on the displacement of every node
and the stress of every element at every state; gradients with respect to
the material parameters through the shell solve against central
differences.
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.io import read_feb
from febio_warp.materials.febio import bind_material, element_axes
from febio_warp.materials.geometry import axes_from_element_vectors
from febio_warp.sensitivity.check import check_parameter_gradients

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"

COUPLED = ("lee_sacks", "hgo_unconstrained", "fung_ortho_compressible", "ogden_unconstrained")
UNCOUPLED = ("mooney_rivlin", "ogden_uncoupled", "veronda_westmann", "hgo_uncoupled", "trans_iso_mooney_rivlin",
             "fung_orthotropic")  # fmt: skip


def reference(case):
    """FEBio's reference of a case, checked against the hash of its input."""
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    assert hashlib.sha256((CASES / ref["input"]).read_bytes()).hexdigest() == ref["input_sha256"], case
    return ref


def final(case):
    """Displacement (nodes x 3) and element stress (elements x 6) of the last state."""
    records = reference(case)["records"]
    return np.array(records[0]["values"][-1]), np.array(records[1]["values"][-1])


def free_deflection(case):
    u, _ = final(case)
    moved = np.abs(u).max(axis=1) > 0
    return u[moved, 2]


class UncoupledOnShellsTests(unittest.TestCase):
    def test_refused_on_tri3_and_quad4(self):
        """The coverage report refuses every uncoupled material on both
        shapes, with or without the domain's type."""
        cases = [f"sm_{shape}_{m}" for shape in ("tri3", "quad4") for m in UNCOUPLED]
        cases += ["sm_tri3_mooney_rivlin_default", "sm_quad4_mooney_rivlin_default"]
        for case in cases:
            with self.subTest(case):
                report = inspect_model(read_feb(CASES / "inputs" / f"{case}.feb"))
                self.assertFalse(report.runnable)
                notes = [e.note for e in report.missing()]
                self.assertIn("uncoupled; needs a multi-field element", notes, msg=report.table())

    def test_febio_default_domain_by_shape(self):
        """Without a type FEBio runs tri3 on `elastic-shell` (the reference
        is that of the explicit type) and quad4 on `three-field-shell` (it
        is not)."""
        for got, want in zip(final("sm_tri3_mooney_rivlin_default"), final("sm_tri3_mooney_rivlin")):
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-12 * abs(want).max())
        u3, s3 = final("sm_quad4_mooney_rivlin_default")
        u1, s1 = final("sm_quad4_mooney_rivlin")
        self.assertGreater(abs(u1 - u3).max(), 0.1)
        self.assertGreater(s1[0, 2], 5 * s3[0, 2])  # through-thickness stress

    def test_pointwise_form_locks_and_three_field_does_not(self):
        """The bending series: on `elastic-shell` the deflection falls as k
        grows, on `three-field-shell` it moves by less than three percent
        (from k / mu of 1 to 1600)."""
        for shape, keep in (("tri3", 0.9), ("quad4", 0.25)):
            with self.subTest(shape):
                soft = free_deflection(f"sm_{shape}_bend_three_k310")
                for k in (5000, 500000):
                    np.testing.assert_allclose(free_deflection(f"sm_{shape}_bend_three_k{k}"), soft, rtol=0.03)
                pointwise = free_deflection(f"sm_{shape}_bend_elastic_k500000") / soft
                self.assertTrue(np.all(pointwise < keep), msg=f"{pointwise}")
                np.testing.assert_allclose(free_deflection(f"sm_{shape}_bend_elastic_k310"), soft, rtol=0.01)

    def test_sheet_locks_at_the_patch_bulk_modulus(self):
        """The 18 tri3 of the sheet under pressure, Mooney-Rivlin: on
        `three-field-shell` the largest displacement moves by 1.1 percent
        from k / mu of 1 to 160; on `elastic-shell` it is 0.89 of
        that at k / mu of 1, 0.41 at 16 (the k of the patch materials here)
        and 0.15 at 160."""

        def largest(case):
            return abs(final(case)[0]).max()

        three = largest("sm_patch_mooney_rivlin_three_k310")
        for k in (5000, 50000):
            np.testing.assert_allclose(largest(f"sm_patch_mooney_rivlin_three_k{k}"), three, rtol=0.02)
        for k, low, high in ((310, 0.85, 0.95), (5000, 0.35, 0.45), (50000, 0.1, 0.2)):
            ratio = largest(f"sm_patch_mooney_rivlin_elastic_k{k}") / three
            self.assertTrue(low < ratio < high, msg=f"k {k}: {ratio}")


def model_of(case):
    reference(case)  # the input is the one the reference came from
    return read_feb(CASES / "inputs" / f"{case}.feb")


def compare(test, case, tolerance):
    """Displacement of every node and stress of every element at every
    state against FEBio's log, to `tolerance` of the largest value."""
    ref, model = reference(case), model_of(case)
    report = inspect_model(model)
    test.assertTrue(report.runnable, msg=report.table())
    results = run(build_system(model, device=DEVICE))
    parts = [b.name for b in model.mesh.blocks]
    get = {
        "ux": lambda s: s.displacement,
        "sx": lambda s: np.concatenate([np.asarray(s.stress[part]).reshape(-1, 6) for part in parts]),
    }
    for rec in ref["records"]:
        logged = np.array(rec["values"])
        mine = np.stack([get[rec["data"][0]](s) for s in results.states]).reshape(logged.shape)
        with test.subTest(case=case, record=rec["data"][0]):
            test.assertGreater(abs(logged).max(), 1e-3)
            np.testing.assert_allclose(mine, logged, rtol=0, atol=tolerance * abs(logged).max())


class CoupledOnTri3Tests(unittest.TestCase):
    """Measured on CPU (December 4, 2026), largest difference over all states
    as a fraction of the largest value: the single elements 4e-11 or less
    (HGO; the others 4e-12 or less), the sheets 6e-11 or less (HGO; the
    others 4e-12 or less). The HGO sheet sets min_residual to 1e-40: with
    FEBio's default of 1e-20 its small residual ends the iterations early in
    both codes, and the two then agree to 1.2e-8 only."""

    def test_single_tri3_element(self):
        for key in COUPLED:
            compare(self, f"sm_tri3_{key}", 1e-9)

    def test_sheet_with_axes_per_element(self):
        compare(self, "sm_patch_hgo_unconstrained", 1e-9)

    @comprehensive_tier(
        "three more sheets of 18 tri3 under pressure; under a second each warm, a few seconds each to compile"
    )
    def test_sheets_under_pressure(self):
        for key in ("lee_sacks", "fung_ortho_compressible", "ogden_unconstrained"):
            compare(self, f"sm_patch_{key}", 1e-9)


class AxesOnTri3Tests(unittest.TestCase):
    def test_frames_are_febios_from_a_and_d(self):
        """FEBio reads the frame of each tri3 shell element as it does for a
        solid, mat3d(a, d), and uses it at every integration point of both
        faces as it is: neither FEElasticShellDomain nor FESSIShellDomain
        turns it into the plane of the shell (read at e4df3f8). The vectors
        here tip out of the sheet, so a frame turned into the sheet would
        change the stress (CoupledOnTri3Tests holds the agreement)."""
        model = model_of("sm_patch_hgo_unconstrained")
        block = model.mesh.blocks[0]
        bound, _ = bind_material(model.material(model.domain_of(block.name).material), model)
        axes, issues = element_axes(model, block, bound)
        self.assertEqual(axes.shape, (18, 3, 3))
        self.assertEqual([i.status for i in issues], ["implemented"])
        record = next(r for r in model.mesh_data if r.attrs.get("type") == "mat_axis")
        tipped = 0
        for row in record.children:
            lid = int(row.attrs["lid"])
            a = np.asarray(row.child("a").value, dtype=float)
            d = np.asarray(row.child("d").value, dtype=float)
            np.testing.assert_allclose(axes[lid - 1], axes_from_element_vectors(a[None], d[None])[0], atol=1e-15)
            tipped += abs(a[2]) > 0.1
        self.assertGreater(tipped, 6)
        self.assertGreater(abs(axes[0] - axes[1]).max(), 0.1)

    def test_the_reference_tells_the_frames(self):
        """Without its frames the sheet runs on the material's own mat_axis
        and is far from FEBio (79 percent of the largest displacement,
        measured on CPU), so CoupledOnTri3Tests holds the frames."""
        ref, model = reference("sm_patch_hgo_unconstrained"), model_of("sm_patch_hgo_unconstrained")
        model.mesh_data[:] = [r for r in model.mesh_data if r.attrs.get("type") != "mat_axis"]
        results = run(build_system(model, device=DEVICE))
        logged = np.array(ref["records"][0]["values"])
        mine = np.stack([s.displacement for s in results.states]).reshape(logged.shape)
        self.assertGreater(abs(mine - logged).max(), 0.3 * abs(logged).max())


def deflection_output(system, states):
    """The displacement entry that moves most, as the scalar output."""
    u = states[-1].u.numpy()
    k = np.unravel_index(np.argmax(abs(u) * system.fields.free), u.shape)

    def output(u):
        dJ = np.zeros_like(u)
        dJ[k] = 1.0
        return float(u[k]), dJ

    return output


class GradientTests(unittest.TestCase):
    def check(self, case, tolerance):
        system = build_system(model_of(case), device=DEVICE)
        _, states = run(system, keep_states=True)
        rows = check_parameter_gradients(
            system, deflection_output(system, states), rel_step=1e-5, parameters=["Part1.material"]
        )
        self.assertGreater(len(rows), 3)
        for r in rows:
            self.assertNotEqual(r.adjoint, 0.0, msg=f"{r.index}")
            self.assertLess(r.relative_error, tolerance, msg=f"{case} {r.index}")
        return rows

    def test_lee_sacks_parameters_through_one_tri3(self):
        """c0, c1, c2 and k of isotropic Lee-Sacks: the adjoint through the
        shell solve against central differences. Measured on CPU: 1.6e-9
        relative or less."""
        self.check("sm_tri3_lee_sacks", 1e-7)

    def test_hgo_parameters_on_the_sheet(self):
        """The six HGO parameters on the sheet with axes per element, under
        the pressure. Measured on CPU: 3.4e-8 relative or less. With FEBio's
        default min_residual (1e-20) Newton stopped at that bound before
        the state had converged (the pressure stiffness is FEBio's symmetric
        form, so convergence is linear) and the check gave 5e-6 for every
        step size; the input now sets 1e-40 (generate_shell_materials.py)."""
        self.check("sm_patch_hgo_unconstrained", 1e-6)


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
