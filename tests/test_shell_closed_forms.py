# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""tri3 and quad4 `elastic-shell` on problems with closed forms (Handoff X1).

FEBio counterpart: FEElasticShellDomain on FEShellTri3G6 and FEShellQuad4G8,
`isotropic elastic`, with FEBio's `linear constraint` boundary condition for
the midsurface pin. The inputs are written by references/small_problems/
generate_shell_closed_forms.py, which states each closed form, its source,
the regime of each thickness and how each edge is held:

    sh_cf_biaxial_*     uniform biaxial stretch of 1.05 (exact)
    sh_cf_cantilever_*  cantilever strip, cylindrical bending
    sh_cf_clamped_*     square plate, edges clamped, pressure
    sh_cf_simple_*      square plate, edges pinned on the midsurface, pressure
    sh_cf_hencky_*      Hencky's membrane, the rim pinned on the midsurface,
                        on the front face, or clamped

on tri3 and quad4, thickness 0.1, 0.3 and 1.0 mm, mesh edge 1.0 and 0.5 mm.

Against FEBio (4.13.0 at e4df3f8, the pinned build), every case pinned
on the front face or clamped (and the biaxial stretch and the cantilever,
held the same ways): FEBio's iterations, and the front-face
displacement of the probe nodes and the stress of the probe elements at
every time step, to a tolerance of the largest logged value (DISPLACEMENT,
STRESS below). FEBio writes 12 significant digits. The thin plates are
ill-conditioned (the through-thickness stiffness of a two-face shell is
about (a / t)^4 times its bending stiffness: 1.6e9 at t = 0.1), so their
solutions carry the round-off of two different direct solvers at about
1e-9 of the displacement and, through the small differences of the two
faces, more in the stress; the tolerances are set above the largest
difference measured on the grid, on CPU and on a GPU, and well below any
difference between elements or edge conditions. FEBio-Warp's own CPU
(SuperLU) and GPU (cuDSS) solutions differ from each other by as much
(3e-6 of the stress, 5e-9 of the displacement, on the thin cantilever).

Not agreed: the midsurface pin by FEBio's `linear constraint` boundary
condition (sh_cf_simple_*, sh_cf_hencky_mid_*). There FEBio takes three to
four times FEBio-Warp's iterations and ends 1 to 9 percent of the largest
displacement away; on the plates at t = 0.1 and 0.3 and on
sh_cf_hencky_mid_tri3_t10_h05 it stops at max_refs with its residual at
round-off, so those nine inputs have no reference. Written as FEBio's
`linear constraint` set in the Constraints section, FEBio gives FEBio-Warp's
answer to 1e-10 (checked on sh_cf_hencky_mid_tri3_t01_h10 and
sh_cf_simple_quad4_t10_h10, December 4, 2026, not stored). The cause is open
(Handoff X1, for a Fable session); KnownDifference records one case so that
the test shows when it changes.

Against the closed form: the biaxial stretch is exact for both elements
(the patch test), and Hencky's membrane at t = 0.1 is within 1 percent on
both. The bending cases are far below their closed forms in FEBio too (the
element locks at these h / t); their ratios are held through the agreement
with FEBio, not here. The table of every ratio is in docs/design/elements.md,
section 6, "Shells against closed forms".

Gradient: the clamped plate on tri3 has the adjoint of a static run with
respect to E, v and the pressure, against central differences. A model with
the midsurface pin by elimination has none today (`linear constraint`,
adjoint_ready False).
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import (  # noqa: F401  (device for the module)
    DEVICE,
    all_tier,
    comprehensive_tier,
    setUpModule,
    tearDownModule,
)

from febio_warp.analysis.steps import build_system, run
from febio_warp.io import read_feb
from febio_warp.sensitivity.check import check_parameter_gradients

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
FORMS = json.loads((CASES / "shell_closed_forms.json").read_text())

#: Tolerances against FEBio, relative to the largest logged value of the record.
DISPLACEMENT = 1e-7
STRESS = 1e-5
#: The midsurface pin by FEBio's `linear constraint` boundary condition: not agreed (see the docstring).
MIDSURFACE_PIN = ("sh_cf_simple_", "sh_cf_hencky_mid_")


def agreed(case):
    return not case.startswith(MIDSURFACE_PIN)


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def solve(case):
    ref, model = load(case)
    system = build_system(model, device=DEVICE)
    return ref, system, run(system)


def centre_deflection(case, state):
    """-uz of the front face at the nodes the closed form names, averaged."""
    nodes = np.array(FORMS[case]["nodes"]) - 1
    return float(-state.displacement[nodes, 2].mean())


class FebioAgreement(unittest.TestCase):
    def compare(self, case):
        ref, _, results = solve(case)
        for rec in ref["records"]:
            logged = np.array(rec["values"])
            items = np.array(rec["items"]) - 1
            if rec["data"][0] == "ux":
                mine, tolerance = np.stack([s.displacement[items] for s in results.states]), DISPLACEMENT
            else:
                stress = [np.asarray(s.stress["Part1"]).reshape(-1, 6)[items] for s in results.states]
                mine, tolerance = np.stack(stress), STRESS
            with self.subTest(case=case, record=rec["data"][0]):
                self.assertEqual(mine.shape, logged.shape)
                self.assertGreater(abs(logged).max(), 0.0)
                np.testing.assert_allclose(mine, logged, rtol=0, atol=tolerance * abs(logged).max())
        return results

    def test_one_case_of_each_problem(self):
        """The coarse mesh at the thickness of a patch, both elements."""
        for case in (
            "sh_cf_biaxial_tri3_t01_h10",
            "sh_cf_cantilever_tri3_t03_h10",
            "sh_cf_clamped_tri3_t03_h10",
            "sh_cf_hencky_clamp_tri3_t03_h10",
            "sh_cf_hencky_front_quad4_t01_h10",
        ):
            self.compare(case)

    @comprehensive_tier("every case of the grid at the mesh edge 1.0 mm; about a minute")
    def test_coarse_grid(self):
        for case in sorted(FORMS):
            if case.endswith("_h10") and agreed(case):
                self.compare(case)

    @all_tier("every case of the grid at the mesh edge 0.5 mm; a few minutes")
    def test_fine_grid(self):
        for case in sorted(FORMS):
            if case.endswith("_h05") and agreed(case):
                self.compare(case)


class KnownDifference(unittest.TestCase):
    @unittest.expectedFailure
    def test_midsurface_pin_by_the_boundary_condition(self):
        """FEBio's `linear constraint` boundary condition with a shell
        displacement as parent: FEBio and FEBio-Warp differ (the module
        docstring). Expected to fail until the cause is settled."""
        FebioAgreement().compare("sh_cf_hencky_mid_tri3_t01_h10")

    def test_the_pin_holds_the_midsurface(self):
        """Without FEBio: in FEBio-Warp the rim's midsurface (u + w) / 2 stays
        at the mesh position and the front face moves (the edge turns)."""
        model = read_feb(CASES / "inputs" / "sh_cf_hencky_mid_tri3_t01_h10.feb")
        results = run(build_system(model, device=DEVICE))
        last = results.states[-1]
        rim = np.array(model.mesh.node_sets["rim"])
        mid = 0.5 * (last.displacement[rim] + last.shell_displacement[rim])
        np.testing.assert_allclose(mid, 0.0, atol=1e-14)
        self.assertGreater(abs(last.displacement[rim]).max(), 1e-3)


class ClosedForms(unittest.TestCase):
    def test_biaxial_stretch_is_exact_on_both_elements(self):
        """St. Venant-Kirchhoff under F = diag(1.05, 1.05, s_z): sigma_xx in every
        element and the thickness stretch from the two faces."""
        for case in ("sh_cf_biaxial_tri3_t01_h10", "sh_cf_biaxial_quad4_t10_h10"):
            with self.subTest(case):
                _, _, results = solve(case)
                last, form = results.states[-1], FORMS[case]
                sx = np.asarray(last.stress["Part1"]).reshape(-1, 6)
                np.testing.assert_allclose(sx[:, 0], form["value"], rtol=1e-12)
                np.testing.assert_allclose(sx[:, 2], 0.0, atol=1e-12)
                stretch = 1 + (last.displacement[:, 2] - last.shell_displacement[:, 2]) / form["thickness"]
                np.testing.assert_allclose(stretch, form["thickness_stretch"], rtol=1e-12)

    def hencky(self, mesh, within):
        """Both elements against Hencky's w0, rim clamped or pinned on the front
        face, at t = 0.1 (w0 = 20 t, the membrane regime), and against each
        other. FEBio gives the same (FebioAgreement); this holds the reading of
        Handoff X1."""
        for rim in ("clamp", "front"):
            ratios = {}
            for element in ("tri3", "quad4"):
                case = f"sh_cf_hencky_{rim}_{element}_t01_{mesh}"
                _, _, results = solve(case)
                ratios[element] = centre_deflection(case, results.states[-1]) / FORMS[case]["value"]
            with self.subTest(rim=rim, ratios=ratios):
                for ratio in ratios.values():
                    self.assertLess(abs(ratio - 1), within)
                self.assertLess(abs(ratios["tri3"] - ratios["quad4"]), 0.005)

    def test_hencky_on_both_elements(self):
        """Mesh edge 1.0: within 3 percent (FEBio: 0.975 to 0.994)."""
        self.hencky("h10", 0.03)

    @comprehensive_tier("Hencky's membrane at the mesh edge 0.5 mm on both elements; about 20 seconds")
    def test_hencky_on_both_elements_finer(self):
        """Mesh edge 0.5: within 1 percent (FEBio: 0.991 to 0.993)."""
        self.hencky("h05", 0.01)


class Gradient(unittest.TestCase):
    def test_clamped_plate_on_tri3(self):
        """The adjoint of the static run against central differences, for E, v
        and the pressure, on the centre deflection, at the thickness of a patch.

        The tolerance is the noise of the differences, not of the adjoint: at
        t = 0.3 the solution carries round-off of about 1e-9 (the module
        docstring), and the derivative with respect to v is the smallest. With
        a relative step of 1e-5 the difference for v is 1.4e-5 from the
        adjoint, with 1e-4 it is 2.4e-6, with 1e-3 3.9e-5 (truncation); on the
        same plate at t = 1 every parameter agrees to 3e-8 (December 4, 2026)."""
        case = "sh_cf_clamped_tri3_t03_h10"
        _, model = load(case)
        system = build_system(model, device=DEVICE)
        centre = system.fields.entries_of("displacement", np.array(FORMS[case]["nodes"]) - 1)[0]

        def output(u):
            dJ = np.zeros_like(u)
            dJ[centre, 2] = -1.0
            return float(-u[centre, 2]), dJ

        rows = check_parameter_gradients(system, output, rel_step=1e-4)
        self.assertEqual({r.parameter for r in rows}, {"Part1.material", "press.pressure"})
        self.assertEqual(len(rows), 3)  # E, v and the pressure
        for r in rows:
            self.assertLess(r.relative_error, 1e-5, msg=f"{r.parameter} {r.index}")
            self.assertNotEqual(r.adjoint, 0.0)


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
