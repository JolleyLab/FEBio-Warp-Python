# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FEBio's `tangent_scale` on isotropic Lee-Sacks: a tangent for Newton that
is not the derivative of the stress (FEIsotropicLeeSacks::Tangent multiplies
c0 by it, in the tangent only).

    material   the term the setting adds is FEBio's tangent with c0 scaled,
               less the exact one
    domain     with material_tangent="febio", the default, the setting is
               applied: Newton's
               tangent changes and the exact tangent, which the adjoint
               uses, does not
    run        the shell patch under pressure with tangent_scale 2 takes
               FEBio's iterations step by step, and ends where the run with
               the exact tangent ends
    report     the coverage report lists the setting as built, and says
               where it is not applied: by the choice of the exact
               tangent, and in a part whose domain cannot apply it (solids through warp.fem)
"""

import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import FEBIO_4_13
from febio_warp.analysis.steps import build_system, run
from febio_warp.io import read_feb
from febio_warp.materials.febio import bind_material
from febio_warp.materials.models import lee_sacks_isotropic as lee_sacks
from febio_warp.solvers.linear.warp_linear import dense

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"

mat66d = wp.types.matrix(shape=(6, 6), dtype=wp.float64)
vec4d = wp.types.vector(length=4, dtype=wp.float64)


@wp.kernel
def _tangents(
    F: wp.array(dtype=wp.mat33d),
    p: wp.array(dtype=vec4d),
    p_scaled: wp.array(dtype=vec4d),
    scale: wp.float64,
    exact: wp.array(dtype=mat66d),
    scaled: wp.array(dtype=mat66d),
    correction: wp.array(dtype=mat66d),
):
    i = wp.tid()
    g = wp.vec3d()
    _, c = lee_sacks.stress_and_tangent(F[i], g, p[0])
    _, c_scaled = lee_sacks.stress_and_tangent(F[i], g, p_scaled[0])
    exact[i] = c
    scaled[i] = c_scaled
    correction[i] = lee_sacks.newton_tangent_correction(F[i], g, p[0], scale)


def patch(tangent_scale=None, steps=None):
    """The Lee-Sacks shell patch under pressure, dynamic with mass damping
    (references/small_problems), with `tangent_scale` on its material."""
    ref = json.loads((CASES / "febio" / "sh_lee_sacks_pressure.json").read_text())
    model = read_feb(CASES / ref["input"])
    if tangent_scale is not None:
        model.materials[0].params.set("tangent_scale", tangent_scale)
    if steps is not None:
        model.steps[0].control.set("time_steps", steps)
    return model


def hex8_block(tangent_scale):
    """A hex8 block of isotropic Lee-Sacks with `tangent_scale`: the block of
    bk_mass_damping (references/small_problems) with its neo-Hookean material
    replaced by the one of the shell patch, as a static analysis."""
    ref = json.loads((CASES / "febio" / "bk_mass_damping.json").read_text())
    model = read_feb(CASES / ref["input"])
    material = model.materials[0]
    material.type = "isotropic Lee-Sacks"
    material.params.attrs["type"] = material.type
    material.params.children = [c for c in material.params.children if c.tag == "density"]
    for tag, value in dict(c0=200, c1=2968.4, c2=0.2661, k=5000, tangent_scale=tangent_scale).items():
        material.params.set(tag, value)
    model.steps[0].control.set("analysis", "STATIC")
    return model


#: FEBio's value in every area but the material tangent: the exact tangent,
#: by name, which does not apply `tangent_scale`.
NOT_APPLIED = {**FEBIO_4_13, "material_tangent": "exact"}


class Material(unittest.TestCase):
    def test_the_term_is_febio_tangent_with_c0_scaled_less_the_exact_one(self):
        """c0 enters the tangent in one term, and FEBio scales it there. So
        the tangent FEBio gives Newton is the exact tangent of a material
        with c0 * tangent_scale, and the term is the difference."""
        rng = np.random.default_rng(0)
        F = np.eye(3) + 0.2 * rng.normal(size=(20, 3, 3))
        F = F[np.linalg.det(F) > 0.3]
        scale, c0 = 10.0, 200.0
        arrays = [wp.zeros(len(F), dtype=mat66d, device=DEVICE) for _ in range(3)]
        wp.launch(
            _tangents,
            dim=len(F),
            inputs=[
                wp.array(F, dtype=wp.mat33d, device=DEVICE),
                wp.array([[c0, 2968.4, 0.2661, 5000.0]], dtype=vec4d, device=DEVICE),
                wp.array([[c0 * scale, 2968.4, 0.2661, 5000.0]], dtype=vec4d, device=DEVICE),
                scale,
            ],
            outputs=arrays,
            device=DEVICE,
        )
        exact, scaled, correction = (a.numpy() for a in arrays)
        self.assertGreater(abs(correction).max(), 100.0)
        np.testing.assert_allclose(exact + correction, scaled, rtol=1e-12, atol=1e-9)
        # Only dyad4s(I): 2 c0 (scale - 1) / J on the normal diagonal, half on the shear one.
        w = 2.0 * c0 * (scale - 1.0) / np.linalg.det(F)
        expected = np.zeros_like(correction)
        for r in range(3):
            expected[:, r, r] = w
            expected[:, r + 3, r + 3] = 0.5 * w
        np.testing.assert_allclose(correction, expected, rtol=1e-12)

    def test_the_setting_is_read_and_reported_as_built(self):
        model = patch(tangent_scale=10)
        bound, issues = bind_material(model.materials[0], model)
        self.assertEqual(bound.tangent_scale, 10.0)
        (row,) = [i for i in issues if i.febio_name.endswith("tangent_scale")]
        self.assertEqual(row.status, "implemented")
        self.assertIn("Newton tangent only", row.note)
        # FEBio's default, 1, is no setting at all.
        bound, issues = bind_material(patch().materials[0], patch())
        self.assertEqual(bound.tangent_scale, 1.0)
        self.assertFalse([i for i in issues if i.febio_name.endswith("tangent_scale")])


class Domain(unittest.TestCase):
    def tangent(self, system, state, exact):
        system.tangent(state, exact=exact)
        return dense(system.matrix())

    def test_newton_tangent_changes_and_the_exact_one_does_not(self):
        system = build_system(patch(tangent_scale=10), device=DEVICE, **NOT_APPLIED)
        (shell,) = [t for t in system.terms if hasattr(t, "apply_tangent_scale")]
        self.assertEqual(shell.tangent_scale, 10.0)
        self.assertFalse(shell.apply_tangent_scale)  # the exact tangent was asked for
        # The default run applies the input's value, as FEBio does.
        (default,) = [t for t in build_system(patch(10), device=DEVICE).terms if hasattr(t, "apply_tangent_scale")]
        self.assertTrue(default.apply_tangent_scale)
        self.assertEqual(default.tangent_scale, 10.0)
        # An input that does not state it has 1: nothing to apply.
        (unstated,) = [t for t in build_system(patch(), device=DEVICE).terms if hasattr(t, "apply_tangent_scale")]
        self.assertEqual(unstated.tangent_scale, 1.0)
        state = system.state()
        rng = np.random.default_rng(1)
        state.u.assign(1e-3 * rng.standard_normal((system.n, 3)) * system.fields.free)
        system.update(state)
        newton_off = self.tangent(system, state, exact=False)
        exact_off = self.tangent(system, state, exact=True)
        applied = build_system(patch(tangent_scale=10), device=DEVICE, **FEBIO_4_13)  # material_tangent="febio"
        (shell,) = [t for t in applied.terms if hasattr(t, "apply_tangent_scale")]
        self.assertTrue(shell.apply_tangent_scale)
        applied.update(state)
        newton_on = self.tangent(applied, state, exact=False)
        exact_on = self.tangent(applied, state, exact=True)
        # The same assembly in two systems: equal to the round-off of the
        # sums, not bit for bit.
        scale = abs(exact_off).max()
        np.testing.assert_allclose(exact_on, exact_off, rtol=0, atol=1e-12 * scale)
        self.assertGreater(abs(newton_on - newton_off).max(), 1e-3 * scale)
        # The added term is a positive multiple of dyad4s(I): it stiffens.
        added = newton_on - newton_off
        np.testing.assert_allclose(added, added.T, atol=1e-9 * scale)
        self.assertGreater(np.linalg.eigvalsh(0.5 * (added + added.T)).min(), -1e-9 * scale)
        # A material without the setting has nothing to apply.
        plain = build_system(patch(), device=DEVICE, **FEBIO_4_13)
        (shell,) = [t for t in plain.terms if hasattr(t, "apply_tangent_scale")]
        self.assertIsNone(shell._newton_tangent)
        self.assertFalse([e for e in plain.report.entries if e.febio_name == "tangent_scale"])

    def test_the_report_says_where_the_setting_is_not_applied(self):
        """By choice: a run built with the exact tangent, with how to get
        FEBio's. Applied, as by default: no row beyond the material's own."""
        exact = build_system(patch(tangent_scale=10), device=DEVICE, material_tangent="exact")
        (row,) = [e for e in exact.report.entries if e.febio_name == "tangent_scale"]
        self.assertIn('material_tangent="exact": tangent_scale 10 is not applied', row.note)
        self.assertNotIn("the default", row.note)
        self.assertIn('build_system(model, material_tangent="febio")', row.note)
        for chosen in ({}, {"material_tangent": "febio"}):
            applied = build_system(patch(tangent_scale=10), device=DEVICE, **chosen)
            self.assertEqual(applied.choices["material_tangent"], "febio")
            self.assertFalse([e for e in applied.report.entries if e.febio_name == "tangent_scale"])

    def test_the_tangent_is_chosen_apart_from_the_strategy(self):
        """Either Newton strategy runs with either tangent."""
        for nonlinear in ("newton", "input"):
            for tangent in ("exact", "febio"):
                with self.subTest(nonlinear=nonlinear, material_tangent=tangent):
                    system = build_system(
                        patch(tangent_scale=10), device=DEVICE, nonlinear=nonlinear, material_tangent=tangent
                    )
                    (shell,) = [t for t in system.terms if hasattr(t, "apply_tangent_scale")]
                    self.assertEqual(shell.apply_tangent_scale, tangent == "febio")
                    self.assertEqual((system.nonlinear, system.choices["material_tangent"]), (nonlinear, tangent))

    def test_a_domain_that_cannot_apply_it_says_so(self):
        """hex8 through warp.fem has the exact tangent only: with FEBio's
        tangent asked for, the report says the setting has no effect in that
        part, and the tangent Newton gets is that of the model without it."""
        model = hex8_block(tangent_scale=10)
        system = build_system(model, device=DEVICE, solids="warp.fem", material_tangent="febio")
        (solid,) = [t for t in system.terms if getattr(t, "material", None) is not None]
        self.assertFalse(hasattr(solid, "apply_tangent_scale"))
        (row,) = [e for e in system.report.entries if e.febio_name == "tangent_scale"]
        self.assertEqual(row.status, "no effect here")
        self.assertIn("tangent_scale 10 is not applied in this part", row.note)
        # The tangent Newton gets is the one of the model without the setting.
        without = build_system(hex8_block(tangent_scale=1), device=DEVICE, solids="warp.fem", material_tangent="febio")
        self.assertFalse([e for e in without.report.entries if e.febio_name == "tangent_scale"])
        tangents = []
        for built in (system, without):
            state = built.state()
            built.update(state)
            tangents.append(self.tangent(built, state, exact=False))
        np.testing.assert_allclose(tangents[0], tangents[1], rtol=0, atol=1e-12 * abs(tangents[1]).max())
        # The same part through the brick kernel applies it, and has no such row.
        brick = build_system(model, device=DEVICE, material_tangent="febio")
        self.assertFalse([e for e in brick.report.entries if e.febio_name == "tangent_scale"])
        state = brick.state()
        brick.update(state)
        self.assertGreater(
            abs(self.tangent(brick, state, exact=False) - self.tangent(brick, state, exact=True)).max(), 1.0
        )


class Run(unittest.TestCase):
    # FEBio 4.13.0 at commit e4df3f8 (source build without MKL, skyline
    # solver) on sh_lee_sacks_pressure.feb with one line added to its
    # material, <tangent_scale>2</tangent_scale>: equilibrium iterations of
    # the first ten of its 100 steps, and of all of them (November 28, 2026).
    # Without the line FEBio takes 1397. With tangent_scale 3 or more and
    # full Newton it does not converge within max_refs.
    FEBIO_FIRST_TEN = [23, 23, 23, 23, 20, 17, 15, 18, 16, 16]
    FEBIO_ALL = 1702

    def iterations(self, system):
        results = run(system)
        return [s.iterations for s in results.states[1:]], results.states[-1].displacement

    def with_the_setting_applied(self, steps):
        """The counts are compared within one iteration per step: on this
        input the last iteration of a step is decided at round-off (the same
        holds without the setting, tests/test_dynamics.py)."""
        febio = self.FEBIO_FIRST_TEN[:steps]
        applied, u_applied = self.iterations(build_system(patch(2, steps=steps), device=DEVICE, **FEBIO_4_13))
        self.assertEqual(len(applied), steps)
        self.assertLessEqual(max(abs(a - b) for a, b in zip(applied, febio)), 1)
        self.assertLessEqual(abs(sum(applied) - sum(febio)), 3)
        # Not applied: the iterations of the input without the setting, and
        # the same state at the end, to the convergence tolerance.
        ignored, u_ignored = self.iterations(build_system(patch(2, steps=steps), device=DEVICE, **NOT_APPLIED))
        without, u_without = self.iterations(build_system(patch(steps=steps), device=DEVICE, **NOT_APPLIED))
        # (The same run twice: identical on CPU; on CUDA, where sums by many
        # threads are rounded in an order that varies, to round-off.)
        self.assertLessEqual(max(abs(a - b) for a, b in zip(ignored, without)), 0 if DEVICE == "cpu" else 1)
        np.testing.assert_allclose(u_ignored, u_without, rtol=0, atol=1e-9 * abs(u_without).max())
        self.assertNotEqual(ignored, applied)
        # Two paths to the same state: equal within the solver's tolerance.
        self.assertLess(abs(u_applied - u_without).max(), 1e-6 * abs(u_without).max())

    def test_febio_iterations_with_the_setting_applied(self):
        self.with_the_setting_applied(3)

    @comprehensive_tier("ten steps with tangent_scale 2, three runs; about 3 s on CPU")
    def test_febio_iterations_with_the_setting_applied_over_ten_steps(self):
        self.with_the_setting_applied(10)

    @comprehensive_tier("all 100 steps of the patch with tangent_scale 2; about 40 s on CPU")
    def test_febio_iterations_over_the_whole_run(self):
        applied, _ = self.iterations(build_system(patch(2), device=DEVICE, **FEBIO_4_13))
        self.assertEqual(len(applied), 100)
        self.assertAlmostEqual(sum(applied), self.FEBIO_ALL, delta=20)

    # The same input with FEBio's default strategy, BFGS with max_ups 10, and
    # tangent_scale 10 as the open mitral input has it: FEBio's iterations
    # and reformations (the same build). Without tangent_scale: 779 and 107.
    FEBIO_BFGS_FIRST_TEN = [31, 29, 27, 28, 31, 31, 29, 28, 27, 30]
    FEBIO_BFGS_ALL = (3029, 356)

    def bfgs_patch(self, steps=None):
        model = patch(10, steps=steps)
        model.steps[0].control.child("solver").child("qn_method").set("max_ups", 10)
        return build_system(model, device=DEVICE, **FEBIO_4_13)

    def test_febio_iterations_with_bfgs_and_tangent_scale_ten(self):
        applied, _ = self.iterations(self.bfgs_patch(steps=10))
        self.assertLessEqual(max(abs(a - b) for a, b in zip(applied, self.FEBIO_BFGS_FIRST_TEN)), 1)

    @comprehensive_tier("all 100 steps with BFGS and tangent_scale 10, 3,000 iterations; about a minute on CPU")
    def test_febio_iterations_and_reformations_with_bfgs_over_the_whole_run(self):
        from febio_warp.solvers.nonlinear import newton

        newton.reset_stats()
        applied, _ = self.iterations(self.bfgs_patch())
        self.assertAlmostEqual(sum(applied), self.FEBIO_BFGS_ALL[0], delta=30)
        self.assertAlmostEqual(newton.STATS["reformations"], self.FEBIO_BFGS_ALL[1], delta=6)


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
