# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Materials on shells, tri3 and quad4 (step X4 of the patch work).

Inputs written by references/small_problems/generate_shell_materials.py,
references from FEBio 4.13.0 at e4df3f8 (the pinned build).

Uncoupled materials (docs/design/elements.md, section 5, "Uncoupled
materials on shells", decision E7). FEBio runs them on `elastic-shell` with
the material's own pressure at each point, and on `three-field-shell` with
one pressure per element; without a type it takes `three-field-shell` for
quad4 and `elastic-shell` for tri3. The pointwise form locks as the bulk
modulus grows, which the references show and the tests hold. Built:
`three-field-shell`, by name or as FEBio's default for quad4, in static
steps; compared with FEBio on a bending series in the bulk modulus on both
shapes, on the tri3 sheet and on a quad4 sheet. Refused, with a message
that names `three-field-shell`: an uncoupled material on `elastic-shell`,
by name or as FEBio's default for tri3.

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
from febio_warp.compiled import SHELL_POINTWISE_NOTE
from febio_warp.io import read_feb, read_feb_string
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
            test.assertGreater(abs(logged).max(), 1e-4)  # the record is not near zero
            np.testing.assert_allclose(mine, logged, rtol=0, atol=tolerance * abs(logged).max())


class UncoupledReferenceTests(unittest.TestCase):
    """What FEBio's references show, on their own (no run here)."""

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


class UncoupledOnShellsTests(unittest.TestCase):
    """Measured on CPU (December 4, 2026), largest difference over all states
    as a fraction of the largest value: one element stretched or under a
    pressure 2e-11 or less; one quad4 without a type 4e-12; the
    bending series on three-field-shell 6e-10 or less (the stress at
    k / mu of 1600); the sheets 8e-12 or less."""

    def test_domain_by_type_and_shape(self):
        """The coverage report runs the part on three-field-shell where FEBio
        does (by name, or quad4 without a type) and refuses an uncoupled
        material on elastic-shell (by name, or tri3 without a type)."""
        for case, want in (
            ("sm_quad4_mooney_rivlin_default", "three-field-shell, quad4"),
            ("sm_tri3_bend_three_k5000", "three-field-shell, tri3"),
            ("sm_quad4_bend_three_k5000", "three-field-shell, quad4"),
        ):
            with self.subTest(case):
                report = inspect_model(model_of(case))
                self.assertTrue(report.runnable, msg=report.table())
                self.assertIn(want, [e.febio_name for e in report.entries if e.category == "domain"])
        cases = [f"sm_{shape}_{m}" for shape in ("tri3", "quad4") for m in UNCOUPLED]
        cases += ["sm_tri3_mooney_rivlin_default", "sm_tri3_bend_elastic_k5000", "sm_patch_mooney_rivlin_elastic_k5000"]
        for case in cases:
            with self.subTest(case):
                report = inspect_model(model_of(case))
                self.assertFalse(report.runnable)
                self.assertIn(SHELL_POINTWISE_NOTE, [e.note for e in report.missing()], msg=report.table())

    def test_basics_on_one_element(self):
        """Mooney-Rivlin at k / mu of 16 on one tri3 and one quad4
        three-field-shell: stretched, then under a small pressure. Measured on
        CPU: 3e-13 and 3e-12 (stretch), 2e-11 or less (pressure)."""
        for shape in ("tri3", "quad4"):
            for load in ("stretch", "pressure"):
                compare(self, f"sm_{shape}_three_{load}", 1e-9)

    def test_single_elements_on_three_field_shell(self):
        compare(self, "sm_quad4_mooney_rivlin_default", 1e-9)
        for shape in ("tri3", "quad4"):
            for k in (310, 5000, 500000):
                compare(self, f"sm_{shape}_bend_three_k{k}", 1e-8)

    def test_mooney_rivlin_sheets(self):
        for k in (310, 5000, 50000):
            compare(self, f"sm_patch_mooney_rivlin_three_k{k}", 1e-9)
        compare(self, "sm_patch_quad4_mooney_rivlin", 1e-9)
        compare(self, "sm_patch_fine_mooney_rivlin_three", 1e-9)  # 72 tri3

    @comprehensive_tier("five more sheets of 18 tri3 under pressure; up to 18 seconds each to compile")
    def test_sheets_under_pressure(self):
        for key in UNCOUPLED[1:]:
            compare(self, f"sm_patch_{key}", 1e-9)

    def test_three_field_shell_refused_in_a_dynamic_step(self):
        """FEBio's three-field shell has dynamic terms of its own (the
        dilatation at the end of the step, no alpha_f in its stiffness),
        which are not built. A coupled material on elastic-shell is not
        refused for it."""
        why = "three-field-shell in a dynamic step: FEBio's dynamic terms of this domain are not built"
        for case, refused in (
            ("sm_quad4_mooney_rivlin_default", True),
            ("sm_tri3_bend_three_k5000", True),
            ("sm_tri3_lee_sacks", False),
        ):
            with self.subTest(case):
                text = (CASES / "inputs" / f"{case}.feb").read_text()
                self.assertIn("<analysis>STATIC</analysis>", text)
                report = inspect_model(read_feb_string(text.replace("STATIC", "DYNAMIC")))
                self.assertEqual(why in [e.note for e in report.missing()], refused, msg=report.table())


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
    def check(self, case, tolerance, count=4, parameters=("Part1.material",), loose=(), zero=()):
        """Every scalar of `parameters` to `tolerance`, except the indices in
        `loose` (to 1e-4) and in `zero` (an adjoint of exactly zero)."""
        system = build_system(model_of(case), device=DEVICE)
        _, states = run(system, keep_states=True)
        rows = check_parameter_gradients(
            system, deflection_output(system, states), rel_step=1e-5, parameters=list(parameters)
        )
        self.assertGreaterEqual(len(rows), count)
        for r in rows:
            entry = r.index[-1]
            if entry in zero:
                self.assertEqual(r.adjoint, 0.0, msg=f"{case} {r.index}")
                self.assertLess(abs(r.finite_difference), 1e-12, msg=f"{case} {r.index}")
                continue
            self.assertNotEqual(r.adjoint, 0.0, msg=f"{case} {r.index}")
            self.assertLess(r.relative_error, 1e-4 if entry in loose else tolerance, msg=f"{case} {r.index}")
        return rows

    def test_lee_sacks_parameters_through_one_tri3(self):
        """c0, c1, c2 and k of isotropic Lee-Sacks: the adjoint through the
        shell solve against central differences. Measured on CPU: 1.6e-9
        relative or less."""
        self.check("sm_tri3_lee_sacks", 1e-7)

    def test_hgo_parameters_through_one_tri3(self):
        """c, k1, k2, kappa, gamma and k of HGO unconstrained, with the
        element's own frame, through one tri3. Measured (December 15, 2026):
        4.5e-8 relative or less on CPU, 5.0e-8 on a GPU."""
        self.check("sm_tri3_hgo_unconstrained", 1e-6, count=6)

    def test_fung_ortho_compressible_parameters_through_one_tri3(self):
        """The eleven parameters of Fung-ortho-compressible (E1 ... E3,
        G12 ... G31, v12 ... v31, c, k) through one tri3. Measured
        (December 15, 2026): 1.3e-7 relative or less on CPU, 1.2e-7 on a
        GPU."""
        self.check("sm_tri3_fung_ortho_compressible", 1e-6, count=11)

    def test_ogden_unconstrained_parameters_through_one_tri3(self):
        """cp, c1 ... c6 and m1 ... m6 of Ogden unconstrained through one
        tri3 (the order of materials/models/ogden.py). The input sets cp,
        c1 ... c3 and m1 ... m3: those agree to 9.5e-9 relative or less on
        CPU and 1.1e-8 on a GPU (December 15, 2026). The unused terms
        follow FEBio's defaults, c = 0 and m = 1: the derivative in m4 ... m6
        is zero, since each is multiplied by its c; the derivative in
        c4 ... c6 is not, but at a value of zero the difference steps by
        1e-8 only (`check_parameter_gradients`) and resolves it to 8.7e-6
        on a GPU (3.6e-7 on CPU), with the same adjoint on both."""
        self.check("sm_tri3_ogden_unconstrained", 1e-6, count=13, loose=(4, 5, 6), zero=(10, 11, 12))

    def test_hgo_parameters_on_the_sheet(self):
        """The six HGO parameters on the sheet with axes per element, under
        the pressure. Measured on CPU: 3.4e-8 relative or less. With FEBio's
        default min_residual (1e-20) Newton stopped at that bound before
        the state had converged (the pressure stiffness is FEBio's symmetric
        form, so convergence is linear) and the check gave 5e-6 for every
        step size; the input now sets 1e-40 (generate_shell_materials.py)."""
        self.check("sm_patch_hgo_unconstrained", 1e-6)

    def test_mooney_rivlin_and_pressure_on_three_field_sheets(self):
        """c1, c2 and k of Mooney-Rivlin and the pressure, through the tri3
        sheet at k / mu of 16 and the quad4 sheet without a type, both on
        three-field-shell. Measured on CPU: 1.9e-8 relative or less on tri3;
        on quad4 2.1e-9 or less, but 7.7e-7 for k, whose derivative is a
        millionth of that of c1 (central differences resolve it to that)."""
        both = ("Part1.material", "inflate.pressure")
        with self.subTest("tri3"):
            self.check("sm_patch_mooney_rivlin_three_k5000", 1e-6, count=4, parameters=both)
        with self.subTest("quad4"):
            self.check("sm_patch_quad4_mooney_rivlin", 1e-5, count=4, parameters=both)


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
