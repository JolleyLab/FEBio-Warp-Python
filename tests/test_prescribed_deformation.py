# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FEBio's `prescribed deformation` (constraints/prescribed_deformation.py).

FEBio counterpart: FEBCPrescribedDeformation, on a node set:
u = scale (F X - X) on the three displacement components, with F a 3 x 3
parameter read row by row and `scale` on a load curve.

The values are checked on their own. The comparison with FEBio reuses the
material point inputs of references/small_problems (`mp_*`): one hex8 whose
eight nodes are all under this condition, with FEBio's stress stored at
every state. Until now those references were compared with the material
laws evaluated on their own (tests/test_febio_agreement_material_point.py);
here the same inputs go through the run path, from the file to the stress of
the element. The uncoupled ones (Holzapfel-Gasser-Ogden, Ogden, Fung
orthotropic) run on the three-field solid, as in FEBio.

The condition exposes no parameter, so there is no gradient check: `scale`
and `F` are read as numbers.
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.constraints import prescribed_deformation
from febio_warp.constraints.prescribed_deformation import nodal_displacements
from febio_warp.discretization.fields import PRESCRIBED, build_field_table
from febio_warp.io import read_feb

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"

# The material point inputs, all of which this run path runs. The uncoupled
# ones (Holzapfel-Gasser-Ogden, Ogden, Fung orthotropic, Mooney-Rivlin,
# Veronda-Westmann, Arruda-Boyce, Yeoh, the uncoupled mixture) run on the
# three-field solid, as in FEBio
# (elements/three_field_domain.py). The first is in the quick tier.
QUICK = ("mp_neo_hookean_general",)
FULL = (
    "mp_isotropic_elastic_general",
    "mp_lee_sacks_uniaxial",
    "mp_lee_sacks_biaxial",
    "mp_lee_sacks_shear",
    "mp_lee_sacks_general",
    "mp_hgo_unconstrained_biaxial",
    "mp_hgo_unconstrained_general",
    "mp_hgo_unconstrained_rotated_general",
    "mp_ogden_unconstrained_uniaxial",
    "mp_ogden_unconstrained_biaxial",
    "mp_ogden_unconstrained_general",
    "mp_fung_ortho_compressible_biaxial",
    "mp_fung_ortho_compressible_general",
    "mp_coupled_mooney_rivlin_biaxial",
    "mp_coupled_mooney_rivlin_general",
    "mp_coupled_veronda_westmann_general",
    "mp_fiber_exp_pow_uniaxial",
    "mp_mix_fiber_exp_pow_uniaxial",
    "mp_mix_fiber_exp_pow_general",
    "mp_mix_fiber_pow_linear_uniaxial",
    "mp_mix_fiber_pow_linear_general",
    "mp_coupled_trans_iso_mooney_rivlin_uniaxial",
    "mp_coupled_trans_iso_mooney_rivlin_general",
)
UNCOUPLED = (
    "mp_hgo_uncoupled_biaxial",
    "mp_hgo_uncoupled_general",
    "mp_hgo_uncoupled_rotated_general",
    "mp_ogden_uncoupled_uniaxial",
    "mp_ogden_uncoupled_biaxial",
    "mp_ogden_uncoupled_general",
    "mp_fung_orthotropic_biaxial",
    "mp_fung_orthotropic_general",
    "mp_mooney_rivlin_uniaxial",
    "mp_mooney_rivlin_general",
    "mp_veronda_westmann_general",
    "mp_arruda_boyce_general",
    "mp_yeoh_uniaxial",
    "mp_yeoh_general",
    "mp_mix_uncoupled_fibers_uniaxial",
    "mp_mix_uncoupled_fibers_general",
    "mp_trans_iso_mooney_rivlin_uniaxial",
    "mp_trans_iso_mooney_rivlin_general",
    "mp_trans_iso_mooney_rivlin_c3_uniaxial",
)


def load(case):
    # Of FEBio develop where there is one (Arruda-Boyce, corrected after
    # 4.13.0; docs/design/deviations.md, row 8ab), else of 4.13.0.
    path = CASES / "febio_dev" / f"{case}.json"
    if not path.exists():
        path = CASES / "febio" / f"{case}.json"
    ref = json.loads(path.read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def record(ref, name):
    rec = next(r for r in ref["records"] if name in r["data"])
    return np.array(rec["times"]), np.array(rec["values"])


def condition(model):
    return next(r for r in model.boundary if r.type == prescribed_deformation.TYPE)


class ValueTests(unittest.TestCase):
    """u = scale (F X - X). Host arithmetic: no device."""

    def test_nodal_values_for_a_given_F_and_scale(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(7, 3))
        F = np.eye(3) + 0.3 * rng.normal(size=(3, 3))
        for scale in (1.0, 0.4, -2.0):
            u = nodal_displacements(X, F, scale)
            for i in range(7):
                np.testing.assert_allclose(u[i], scale * (F @ X[i] - X[i]), atol=1e-15)
        np.testing.assert_allclose(nodal_displacements(X, np.eye(3), 3.0), 0.0, atol=1e-16)
        # A simple shear F = I + g e_x e_y moves a node along x by g times its y.
        shear = np.eye(3)
        shear[0, 1] = 0.5
        np.testing.assert_allclose(nodal_displacements([[1.0, 2.0, 3.0]], shear), [[1.0, 0.0, 0.0]], atol=1e-15)

    def test_F_is_read_row_by_row_and_defaults_to_the_identity(self):
        _, model = load("mp_neo_hookean_general")
        r = condition(model)
        F = prescribed_deformation.deformation_gradient(r)
        np.testing.assert_allclose(F[0], np.asarray(r.child("F").value).ravel()[:3])
        nodes, values = prescribed_deformation.condition_values(model, r)
        X = model.mesh.nodes[nodes]
        np.testing.assert_allclose(values, X @ F.T - X, atol=1e-15)
        r.children.remove(r.child("F"))
        np.testing.assert_allclose(prescribed_deformation.condition_values(model, r)[1], 0.0, atol=1e-16)


class FieldTableTests(unittest.TestCase):
    def test_three_components_of_every_node_follow_the_load_curve(self):
        _, model = load("mp_neo_hookean_general")
        table = build_field_table(model)
        nodes, values = prescribed_deformation.condition_values(model, condition(model))
        entries = table.entries_of("displacement", nodes)
        self.assertTrue((table.bc[entries] == PRESCRIBED).all())
        self.assertEqual(len(table.prescribed), 3)
        for time in (0.0, 0.3, 1.0):  # the curve is a ramp from 0 to 1
            np.testing.assert_allclose(table.prescribed_values(model, time)[entries], time * values, atol=1e-16)

    def test_scale_multiplies_the_values(self):
        _, model = load("mp_neo_hookean_general")
        condition(model).child("scale").value = 0.25
        table = build_field_table(model)
        condition(model).child("scale").value = 1.0
        nodes, values = prescribed_deformation.condition_values(model, condition(model))
        entries = table.entries_of("displacement", nodes)
        np.testing.assert_allclose(table.prescribed_values(model, 1.0)[entries], 0.25 * values, atol=1e-16)


class CoverageTests(unittest.TestCase):
    def test_the_material_point_inputs_are_supported(self):
        for case in QUICK + FULL + UNCOUPLED:
            with self.subTest(case):
                report = inspect_model(load(case)[1])
                self.assertTrue(report.runnable, msg=report.table())
                row = next(e for e in report.entries if e.febio_name == prescribed_deformation.TYPE)
                self.assertIn("8 nodes", row.note)

    def test_the_uncoupled_ones_run_as_three_field(self):
        for case in UNCOUPLED:
            with self.subTest(case):
                report = inspect_model(load(case)[1])
                self.assertIn("three-field-solid, hex8", [e.febio_name for e in report.entries])

    def test_what_is_not_read_is_refused(self):
        def note(change):
            _, model = load("mp_neo_hookean_general")
            change(condition(model))
            report = inspect_model(model)
            self.assertFalse(report.runnable)
            return next(e.note for e in report.missing() if e.febio_name == prescribed_deformation.TYPE)

        self.assertIn("relative", note(lambda r: r.set("relative", 1)))
        self.assertIn("not resolved", note(lambda r: r.attrs.update(node_set="nowhere")))
        self.assertIn("setting", note(lambda r: r.set("offset", 1.0)))
        self.assertIn("load curve", note(lambda r: r.child("F").attrs.update(lc="1")))


class FebioAgreementTests(unittest.TestCase):
    def compare(self, case):
        """The stress of the element at every state against FEBio's log
        (12 digits), to 1e-9 of the largest value. The element is all
        prescribed, so nothing is solved: the comparison is of the values of
        the condition, the kinematics of the element and the material."""
        ref, model = load(case)
        results = run(build_system(model, device=DEVICE))
        times, s_ref = record(ref, "sx")
        self.assertEqual(len(results.states), len(times))
        part = model.mesh.blocks[0].name
        s = np.stack([state.stress[part] for state in results.states]).reshape(s_ref.shape)
        np.testing.assert_allclose(s, s_ref, rtol=0, atol=1e-9 * abs(s_ref).max())
        # And the nodes are where the condition puts them: FEBio logs the
        # deformation gradient of the element, I + scale (F - I).
        _, F_ref = record(ref, "Fxx")
        nodes, values = prescribed_deformation.condition_values(model, condition(model))
        F = prescribed_deformation.deformation_gradient(condition(model))
        for k, state in enumerate(results.states):
            scale = model.load_controller(1).value(times[k])
            np.testing.assert_allclose(state.displacement[nodes], scale * values, atol=1e-14)
            np.testing.assert_allclose(
                (np.eye(3) + scale * (F - np.eye(3))).ravel(), F_ref[k].ravel(), rtol=0, atol=1e-11
            )

    def test_neo_hookean_through_the_run_path(self):
        for case in QUICK:
            with self.subTest(case):
                self.compare(case)

    @comprehensive_tier("twenty-one more material point inputs through the run path; a few seconds each")
    def test_every_other_material_point_input(self):
        for case in FULL + UNCOUPLED:
            with self.subTest(case):
                self.compare(case)


class RingInTubeTests(unittest.TestCase):
    def test_crimp_hold_and_modulus_step_against_febio(self):
        """`bk_ring_in_tube` as far as it runs today: a tube, every node of
        it under this condition, closes onto a ring through a contact
        potential (to t = 1), holds while the ring's modulus rises on a load
        curve (to t = 1.5), then opens (to t = 2.5). Here the first 15 time
        steps, with FEBio's form of the contact law: the displacement of the
        logged ring node and the reaction on the ring's symmetry plane
        against FEBio, to 1e-9 of the largest value (measured: 3e-11).

        The opening is not run. In its first iteration FEBio moves K times
        the prescribed increment to the right-hand side, with the contact
        stiffness in K; here the contact blocks are in a matrix of their own
        that `System.apply_tangent` does not read (ContactPotentialInRun has
        no `apply_own_tangent`), so the ring is not told that the tube has
        moved, and the step is rejected. docs/design/constraints.md."""
        ref, model = load("bk_ring_in_tube")
        model.steps[0].control.set("time_steps", 15)
        results = run(build_system(model, device=DEVICE, contact="febio-4.13"))
        self.assertEqual(len(results.states), 16)
        compared = 0
        for rec in ref["records"]:
            values = np.array(rec["values"])[:16]
            if rec["data"] == ["ux", "uy"]:
                nodes = model.mesh.node_index(rec["items"])
                ours = np.stack([state.displacement[nodes][:, :2] for state in results.states])
            elif rec["data"] == ["Ry"]:
                nodes = model.mesh.node_index(rec["items"])
                ours = np.stack([state.reaction_force[nodes][:, 1:2] for state in results.states])
            else:
                continue
            self.assertGreater(abs(values).max(), 1e-3)
            np.testing.assert_allclose(ours, values, rtol=0, atol=1e-9 * abs(values).max())
            compared += 1
        self.assertEqual(compared, 2)


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
