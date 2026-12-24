# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Prestrain materials (materials/prestrain.py).

FEBio counterpart: FEPrestrainElastic ("prestrain elastic") and
FEPreStrainUncoupledElastic ("uncoupled prestrain elastic") with the
generator FEConstPrestrainGradient ("prestrain gradient"): the child
material evaluated at F Fp, Fp = (1 - ramp) I + ramp F0.

Against FEBio (4.13.0 at e4df3f8) on four inputs of references/small_problems:

    ps_neo_hookean_point      one hex8 under a prescribed deformation,
    ps_fung_point             stress and tangent at ten states: around
    ps_ogden_uncoupled_point  neo-Hookean, around Fung-ortho-compressible
                              with rotated axes and ramp = 0.6, and the
                              uncoupled form around Ogden
    ps_block_held             12 hex8 held at both ends, F0 as a map over
                              the elements, ramp on a load curve

    ps_in_situ_block          the same block of "coupled trans-iso
                              Mooney-Rivlin" with the generator "in-situ
                              stretch": the stretch a map, the fiber
                              <fiber type="local">, isochoric
    ps_in_situ_uncoupled_block  the uncoupled form around "trans iso
                              Mooney-Rivlin", one stretch, not isochoric

Of the suite's own prestrain inputs, ps01 and ps03 run and are compared in
tests/test_febio_suite.py; ps02 and ps04 have the "in-situ stretch" and
"prestrain" constraints (constraints/prestrain.py) and are compared there
too. Three more blocks have a constraint:

    ps_gpa_block                 ps_block_held with the ramp at 1 and the
                                 "prestrain" constraint
    ps_in_situ_constraint_block  ps_in_situ_block with the "in-situ
                                 stretch" constraint
    ps_gpa_uncoupled_block       the uncoupled in-situ block with the
                                 "prestrain" constraint

One runs in dynamic steps with `rhoi` 0.5, against FEBio develop (a2a2bdac):

    ps_in_situ_constraint_rhoi05  ps_in_situ_constraint_block with one end
                                  pulled, corrected at alpha_f

And three of tet4, each hex8 of a block above split into six (the one point
of FETet4G1, on the dedicated kernels):

    ps_tet4_block_held                ps_block_held, on both routes of tet4
    ps_gpa_tet4_block                 ps_gpa_block
    ps_in_situ_constraint_tet4_block  ps_in_situ_constraint_block

Without FEBio: the wrapper is the child at F Fp; its energy, stress and
tangent are consistent; gradients with respect to the ramp, the child's
parameters and F0; what the binding reads and what it refuses.
"""

import copy
import dataclasses
import hashlib
import json
import pathlib
import tempfile
import unittest
import unittest.mock

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import FEBIO_4_13
from febio_warp.analysis.restart import equilibrate, rest_measures
from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.io import read_feb, read_feb_string
from febio_warp.io.state_file import read_state, write_state
from febio_warp.materials import model as api
from febio_warp.materials.conformance import check_model, sample_states
from febio_warp.materials.febio import NOT_SUPPORTED, bind_material, element_maps
from febio_warp.materials.prestrain import prestrain_elastic
from febio_warp.model import Record
from febio_warp.model.activity import records_and_steps
from febio_warp.sensitivity.adjoint import (
    accumulate_parameter_gradients,
    adjoint_solve,
    equilibrium_gradient,
    parameter_gradient,
)
from febio_warp.sensitivity.check import check_parameter_gradients
from febio_warp.sensitivity.forward import output_jacobian, parameter_sensitivity, run_sensitivity
from febio_warp.sensitivity.over_steps import run_gradient
from febio_warp.sensitivity.sweep import residual_at
from febio_warp.sensitivity.template import stress_measure, stress_measure_gradient

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))
POINT_CASES = ("ps_neo_hookean_point", "ps_fung_point", "ps_ogden_uncoupled_point")

# A prestrain gradient with every entry in use and a determinant away from 1.
F0 = np.array([[1.3, 0.05, 0.0], [0.02, 0.9, 0.03], [0.0, 0.04, 0.88]])


def load(case, folder="febio"):
    ref = json.loads((CASES / folder / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def record_of(ref, first):
    rec = next(r for r in ref["records"] if r["data"][0] == first)
    return np.array(rec["times"]), np.array(rec["values"])


def material(type_, children):
    return Record("material", attrs={"id": "1", "name": "m", "type": type_}, children=children)


def neo_hookean(E=10.0, v=0.3):
    return Record("elastic", attrs={"type": "neo-Hookean"}, children=[Record("E", value=E), Record("v", value=v)])


def gradient(ramp=None, F0=None, kind="prestrain gradient"):
    children = []
    if ramp is not None:
        children.append(Record("ramp", value=ramp))
    if F0 is not None:
        children.append(Record("F0", value=np.asarray(F0, dtype=float).ravel()))
    return Record("prestrain", attrs={"type": kind}, children=children)


_KERNELS = {}


def one_pass_at_points(bound, F):
    """Cauchy stress (n, 3, 3) and tangent (n, 6, 6) as an element kernel gets them."""
    model = bound.model
    if model.name not in _KERNELS:
        func = bound.stress_and_tangent()
        pvec, gvec = model.param_vector(wp.float64), model.geometry_vector(wp.float64)
        mat66 = wp.types.matrix(shape=(6, 6), dtype=wp.float64)

        def point(
            F: wp.array(dtype=wp.mat33d),
            g: wp.array(dtype=gvec),
            p: wp.array(dtype=pvec),
            sigma: wp.array(dtype=wp.mat33d),
            c: wp.array(dtype=mat66),
        ):
            i = wp.tid()
            s, t = func(F[i], g[i], p[0])
            sigma[i] = s
            c[i] = t

        _KERNELS[model.name] = (wp.kernel(point, module="unique"), pvec, gvec, mat66)
    kernel, pvec, gvec, mat66 = _KERNELS[model.name]
    n = len(F)
    sigma = wp.zeros(n, dtype=wp.mat33d, device=DEVICE)
    c = wp.zeros(n, dtype=mat66, device=DEVICE)
    wp.launch(
        kernel,
        dim=n,
        inputs=[
            wp.array(F, dtype=wp.mat33d, device=DEVICE),
            wp.array(bound.geometry_array(n), dtype=gvec, device=DEVICE),
            wp.array([pvec(*bound.param_values())], dtype=pvec, device=DEVICE),
        ],
        outputs=[sigma, c],
        device=DEVICE,
    )
    return sigma.numpy(), c.numpy()


class WrapperTests(unittest.TestCase):
    """The model built by prestrain_elastic, on its own."""

    CHILDREN = {
        "neo_hookean": dict(E=10.0, v=0.3),
        # All six terms in use: a term at FEBio's default (c = 0) leaves only
        # round-off in a central difference with respect to it.
        "ogden_uncoupled": dict(
            c1=30.0,
            m1=4.5,
            c2=-8.0,
            m2=-2.0,
            c3=3.0,
            m3=9.0,
            c4=5.0,
            m4=1.3,
            c5=-2.0,
            m5=-4.0,
            c6=1.5,
            m6=6.0,
            k=1000.0,
        ),
    }

    def build(self, name, ramp=0.7):
        child = api.get(name)
        model = prestrain_elastic(child)
        own = {"ramp": ramp, **({"k": 500.0} if child.formulation == "uncoupled" else {})}
        values = child.with_defaults(self.CHILDREN[name])
        return child, model, model.with_defaults({**own, **{f"elastic.{k}": v for k, v in values.items()}}), values

    def test_it_is_the_child_at_the_composed_deformation(self):
        F = sample_states()[:20]
        for name in self.CHILDREN:
            with self.subTest(child=name):
                child, model, params, child_params = self.build(name)
                Fp = np.eye(3) + 0.7 * (F0 - np.eye(3))
                mine = api.evaluate(model, F, params, geometry={"prestrain": F0.ravel()}, device=DEVICE)
                theirs = api.evaluate(child, F @ Fp, child_params, device=DEVICE)
                np.testing.assert_allclose(mine["cauchy"], theirs["cauchy"], rtol=1e-13, atol=1e-13)
                # The energy is per volume of the mesh's reference configuration.
                np.testing.assert_allclose(mine["energy"], theirs["energy"] / np.linalg.det(Fp), rtol=1e-13, atol=1e-13)
                self.assertEqual(model.formulation, child.formulation)
                self.assertIs(prestrain_elastic(child), model)  # one model per child

    def test_no_prestrain_is_the_child(self):
        F = sample_states()[:10]
        child, model, params, child_params = self.build("neo_hookean", ramp=0.0)
        mine = api.evaluate(model, F, params, geometry={"prestrain": F0.ravel()}, device=DEVICE)
        theirs = api.evaluate(child, F, child_params, device=DEVICE)
        np.testing.assert_allclose(mine["cauchy"], theirs["cauchy"], rtol=1e-14, atol=1e-14)
        # And with the ramp on but no F0 given: the identity.
        _, _, params, _ = self.build("neo_hookean", ramp=1.0)
        mine = api.evaluate(model, F, params, device=DEVICE)
        np.testing.assert_allclose(mine["cauchy"], theirs["cauchy"], rtol=1e-14, atol=1e-14)

    def test_consistency_and_gradients(self):
        """Stress from energy, tangent from stress, and tape gradients with
        respect to the parameters (the ramp among them), the deformation
        and F0, against central differences. The checks at F = I are left
        out: a prestrained material is under stress there."""
        limits = {
            "objectivity_stress": 1e-12,
            "cauchy_asymmetry": 1e-12,
            "stress_vs_energy_fd": 1e-7,
            "tangent_vs_stress_fd": 1e-7,
            "tangent_asymmetry": 1e-12,
            "combined_vs_actions": 1e-12,
            "parameter_gradient_vs_fd": 1e-6,
            "stress_parameter_gradient_vs_fd": 1e-6,
            "stress_deformation_gradient_vs_fd": 1e-6,
            "geometry_gradient_vs_fd": 1e-6,
        }
        for name in self.CHILDREN:
            with self.subTest(child=name):
                _, model, params, _ = self.build(name)
                metrics = check_model(
                    model, params, geometry={"prestrain": F0.ravel()}, states=sample_states()[:30], device=DEVICE
                )
                for key, limit in limits.items():
                    self.assertLess(metrics[key], limit, msg=f"{name}: {key}")


class BindingTests(unittest.TestCase):
    def test_what_is_read(self):
        bound, issues = bind_material(
            material("prestrain elastic", [Record("density", value=2.0), neo_hookean(), gradient(0.5, F0)])
        )
        self.assertIsNotNone(bound, issues)
        self.assertEqual(bound.model.param_names, ("ramp", "elastic.E", "elastic.v"))
        self.assertEqual(bound.param_values(), [0.5, 10.0, 0.3])
        np.testing.assert_array_equal(bound.geometry_array(2), np.tile(F0.ravel(), (2, 1)))
        # FEPrestrainElastic::Density: the input's density over det Fp.
        Fp = np.eye(3) + 0.5 * (F0 - np.eye(3))
        self.assertAlmostEqual(bound.density, 2.0 / np.linalg.det(Fp), places=14)

    def test_febio_defaults(self):
        """ramp = 1 (FEConstPrestrainGradient's constructor), F0 = I, and no
        <prestrain> at all (the property is optional in FEBio)."""
        bound, issues = bind_material(material("prestrain elastic", [neo_hookean(), gradient(F0=F0)]))
        self.assertEqual(bound.param_values()[0], 1.0)
        bound, issues = bind_material(material("prestrain elastic", [neo_hookean(), gradient(ramp=1.0)]))
        np.testing.assert_array_equal(bound.geometry_array(1), np.eye(3).reshape(1, 9))
        bound, issues = bind_material(material("prestrain elastic", [neo_hookean()]))
        self.assertIsNotNone(bound, issues)
        np.testing.assert_array_equal(bound.geometry_array(1), np.eye(3).reshape(1, 9))

    def test_what_is_refused(self):
        ogden = Record("elastic", attrs={"type": "Ogden"}, children=[Record("k", value=1.0), Record("c1", value=3.0)])
        cases = (
            ([gradient(1.0, F0)], "prestrain elastic"),  # no <elastic>
            (
                [neo_hookean(), gradient(1.0, F0, kind="no such generator")],
                "prestrain elastic.prestrain type 'no such generator'",
            ),
            ([ogden, gradient(1.0, F0)], "prestrain elastic"),  # an uncoupled child in the coupled form
            ([neo_hookean(), gradient(1.0, F0), Record("extra", value=1.0)], "prestrain elastic.extra"),
            ([neo_hookean(), gradient(1.0, F0[:2])], "prestrain elastic.prestrain.F0"),
        )
        for children, expected in cases:
            with self.subTest(expected=expected):
                bound, issues = bind_material(material("prestrain elastic", children))
                self.assertIsNone(bound)
                self.assertIn(expected, {i.febio_name for i in issues if i.status == NOT_SUPPORTED})
        # The uncoupled form needs its own bulk modulus, a coupled child is
        # refused, and it runs only where the volumetric part is added.
        bound, issues = bind_material(
            material("uncoupled prestrain elastic", [ogden, gradient(1.0, F0)]), uncoupled=True
        )
        self.assertIn("uncoupled prestrain elastic.k", {i.febio_name for i in issues if i.status == NOT_SUPPORTED})
        children = [Record("k", value=50.0), ogden, gradient(1.0, F0)]
        bound, issues = bind_material(material("uncoupled prestrain elastic", children), uncoupled=True)
        self.assertIsNotNone(bound, issues)
        self.assertEqual(bound.model.param_names[:2], ("ramp", "k"))
        _, issues = bind_material(material("uncoupled prestrain elastic", children))
        self.assertTrue(any("uncoupled" in i.note for i in issues if i.status == NOT_SUPPORTED))
        # The child's range checks apply under its prefixed name.
        bad = [neo_hookean(v=0.5), gradient(1.0, F0)]
        bound, issues = bind_material(material("prestrain elastic", bad))
        self.assertIsNone(bound)
        self.assertTrue(any("out of range" in i.note for i in issues))

    def test_a_volume_changing_prestrain_is_refused_where_the_density_is_used(self):
        """FEPrestrainElastic::Density divides by det Fp, and the mass here
        does not: refused with inertia or a body force, runnable without."""
        isochoric = np.diag([1.25, 0.8, 1.0])
        shear = np.eye(3) + 0.3 * np.eye(3, k=1)

        def in_situ(isochoric):
            _, model = load("ps_in_situ_constraint_block")
            constraint = next(r for r, _ in records_and_steps(model, "constraint") if r.type == "in-situ stretch")
            constraint.set("isochoric", isochoric)
            return model

        def constant(F, ramp=1.0, lc=None):
            _, model = load("ps_neo_hookean_point")
            prestrain = model.materials[0].params.child("prestrain")
            prestrain.set("F0", np.asarray(F).ravel())
            prestrain.set("ramp", ramp)
            if lc:
                prestrain.child("ramp").attrs["lc"] = str(model.load_controllers[0].id)
            return model

        def mapped(scale):
            """F0 per element, of determinant 1 in the input, times `scale`."""
            _, model = load("ps_block_held")
            model.materials[0].params.child("prestrain").child("ramp").attrs.pop("lc")
            data = next(r for r in model.mesh_data if r.attrs.get("name") == "F0_map")
            data.value = scale * data.value
            return model

        weight = Record("body_load", {"type": "const"}, None, [Record("z", {}, 1.0)])
        for name, model, expected in (
            ("constant", constant(F0), True),
            ("isochoric", constant(isochoric), False),
            ("isochoric, part of the ramp", constant(isochoric, ramp=0.5), True),
            ("isochoric, ramp on a curve", constant(isochoric, lc=True), True),
            ("constant, ramp on a curve", constant(F0, lc=True), True),
            ("simple shear, ramp on a curve", constant(shear, lc=True), False),
            ("isochoric map", mapped(1.0), False),
            ("map", mapped(1.05), True),
            ("prestrain constraint", load("ps_gpa_block")[1], True),
            ("in-situ constraint, isochoric", in_situ(1), False),
            ("in-situ constraint, not isochoric", in_situ(0), True),
        ):
            with self.subTest(prestrain=name):
                self.assertTrue(inspect_model(model).runnable)
                model.loads.append(weight)
                self.assertEqual(inspect_model(model).runnable, not expected)
                model.loads.remove(weight)
                model.steps[0].control.set("analysis", "DYNAMIC")
                missing = inspect_model(model).missing()
                self.assertEqual([e.febio_name for e in missing], ["density"] * expected)

    def test_a_map_needs_a_row_for_every_element(self):
        _, model = load("ps_block_held")
        block = model.mesh.blocks[0]
        bound, issues = bind_material(model.materials[0], model)
        self.assertEqual(bound.maps, {"prestrain": "F0_map"})
        fields, found = element_maps(model, block, bound)
        self.assertEqual(fields["prestrain"].shape, (12, 3, 3))
        np.testing.assert_allclose(fields["prestrain"][[0, 1, 2], 0, 0], [1.15, 1.25, 1.35])
        self.assertTrue(inspect_model(model).runnable)
        # A row taken away, and then the record: refused by the coverage report.
        data = next(r for r in model.mesh_data if r.attrs.get("name") == "F0_map")
        data.value = data.value[:-1]
        report = inspect_model(model)
        self.assertFalse(report.runnable)
        self.assertTrue(any("no row for some elements" in e.note for e in report.missing()))
        model.mesh_data.remove(data)
        self.assertTrue(any("no record of that name" in e.note for e in inspect_model(model).missing()))


class InSituStretchTests(unittest.TestCase):
    def test_fiber_per_element_and_the_gradient_built_from_it(self):
        """<fiber type="local">n1,n2</fiber> is the unit vector from node n1
        to node n2 of each element (FELocalVectorGenerator), and "in-situ
        stretch" the gradient lam A + li (I - A) along it
        (FEInSituStretchGradient::Prestrain)."""
        _, model = load("ps_in_situ_block")
        block = model.mesh.blocks[0]
        bound, issues = bind_material(model.materials[0], model)
        self.assertIsNotNone(bound, issues)
        self.assertEqual(bound.maps["elastic.fiber"], ("local", 1, 2))
        fields, found = element_maps(model, block, bound)
        nodes = model.mesh.nodes
        expected = nodes[block.connectivity[:, 1]] - nodes[block.connectivity[:, 0]]
        expected /= np.linalg.norm(expected, axis=1, keepdims=True)
        np.testing.assert_allclose(fields["elastic.fiber"], expected, atol=1e-15)
        np.testing.assert_allclose(fields["elastic.fiber"], np.tile([1.0, 0.0, 0.0], (12, 1)), atol=1e-15)
        # Isochoric: lam along the fiber and 1 / sqrt(lam) across it.
        lam = np.array([1.03, 1.05, 1.07])
        F0 = fields["prestrain"]
        np.testing.assert_allclose(F0[[0, 1, 2], 0, 0], lam, rtol=1e-15)
        np.testing.assert_allclose(F0[[0, 1, 2], 1, 1], lam**-0.5, rtol=1e-15)
        np.testing.assert_allclose(np.linalg.det(F0), 1.0, rtol=1e-14)
        self.assertTrue(all(i.status != NOT_SUPPORTED for i in found))
        # Another pair of nodes turns the fiber; a node the element lacks is refused.
        model.materials[0].params.child("elastic").child("fiber").child("local").value = [1, 4]
        bound, _ = bind_material(model.materials[0], model)
        np.testing.assert_allclose(
            element_maps(model, block, bound)[0]["elastic.fiber"][0], [0.0, 1.0, 0.0], atol=1e-15
        )
        model.materials[0].params.child("elastic").child("fiber").child("local").value = [1, 9]
        self.assertFalse(inspect_model(model).runnable)

    def test_constant_stretch_not_isochoric_and_what_is_refused(self):
        _, model = load("ps_in_situ_uncoupled_block")
        block = model.mesh.blocks[0]
        bound, issues = bind_material(model.materials[0], model, uncoupled=True)
        self.assertIsNotNone(bound, issues)
        F0 = element_maps(model, block, bound)[0]["prestrain"]
        a = np.array([1.0, 0.2, 0.1]) / np.linalg.norm([1.0, 0.2, 0.1])
        A = np.outer(a, a)
        np.testing.assert_allclose(F0, np.tile(1.04 * A + (np.eye(3) - A), (12, 1, 1)), atol=1e-15)
        # FEBio divides the density by det Fp; said in the report, not done.
        self.assertTrue(any("density" in i.febio_name for i in issues))
        # A map without its record, and a child without a fiber, are refused.
        _, model = load("ps_in_situ_block")
        model.mesh_data.clear()
        self.assertFalse(inspect_model(model).runnable)
        _, model = load("ps_block_held")
        prestrain = model.materials[0].params.child("prestrain")
        prestrain.attrs["type"] = "in-situ stretch"
        prestrain.children = [Record("stretch", value=1.1)]
        bound, issues = bind_material(model.materials[0], model)
        self.assertIsNone(bound)
        self.assertTrue(any("needs an <elastic> material with a fiber" in i.note for i in issues))


class FebioAgreementTests(unittest.TestCase):
    def point(self, case):
        """Stress and tangent at FEBio's ten states, from the input through
        bind_material and the one-pass function of an element kernel."""
        ref, model = load(case)
        uncoupled = model.materials[0].params.attrs["type"].startswith("uncoupled")
        bound, issues = bind_material(model.materials[0], model, uncoupled=uncoupled)
        self.assertIsNotNone(bound, issues)
        bc = next(r for r in model.boundary if r.type == "prescribed deformation")
        target = np.asarray(bc.get("F"), dtype=float).reshape(3, 3)
        times, s_febio = record_of(ref, "sx")
        _, c_febio = record_of(ref, "cxxxx")
        # The first state is skipped: FEBio writes it before it evaluates the material.
        scale = np.array([model.load_controller(1).value(t) for t in times[1:]])
        F = np.eye(3) + scale[:, None, None] * (target - np.eye(3))
        sigma, c = one_pass_at_points(bound, F)
        if uncoupled:
            # FEUncoupledMaterial adds the volumetric part with the wrapper's
            # own k and the J of F (not of F Fp): pressure model "default".
            k = dict(zip(bound.model.param_names, bound.param_values()))["k"]
            J = np.linalg.det(F)
            p = k * np.log(J) / J
            IxI = np.zeros((6, 6))
            IxI[:3, :3] = 1.0
            I4 = np.diag([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])
            sigma = sigma + p[:, None, None] * np.eye(3)
            c = c + p[:, None, None] * (IxI - 2 * I4) + (k * (1 - np.log(J)) / J)[:, None, None] * IxI
        mine = np.array([[s[i, j] for i, j in VOIGT] for s in sigma])
        self.assertLess(abs(mine - s_febio[1:, 0]).max() / abs(s_febio).max(), 1e-10)
        mine_c = np.array([[m[n % 6, n // 6] for n in range(21)] for m in c])
        self.assertLess(abs(mine_c - c_febio[1:, 0]).max() / abs(c_febio).max(), 1e-10)
        # The prestrain is felt: at the first state compared the mesh has
        # deformed by a tenth of the path and the stress is already a
        # sizeable part of the largest.
        self.assertGreater(abs(s_febio[1]).max(), 0.02 * abs(s_febio).max())

    def test_material_points_against_febio(self):
        for case in POINT_CASES:
            with self.subTest(case):
                self.point(case)

    def through_the_run_path(self, case):
        ref, model = load(case)
        results = run(build_system(model, device=DEVICE))
        times, s_ref = record_of(ref, "sx")
        self.assertEqual(len(results.states), len(times))
        part = model.mesh.blocks[0].name
        s = np.stack([state.stress[part] for state in results.states])[1:].reshape(s_ref[1:].shape)
        np.testing.assert_allclose(s, s_ref[1:], rtol=0, atol=1e-9 * abs(s_ref).max())

    def test_a_material_point_input_through_the_run_path(self):
        self.through_the_run_path("ps_neo_hookean_point")

    @comprehensive_tier(
        "two more prestrain inputs through the run path, one on the three-field solid; a few seconds each"
    )
    def test_the_other_material_point_inputs_through_the_run_path(self):
        self.through_the_run_path("ps_fung_point")
        self.through_the_run_path("ps_ogden_uncoupled_point")
        report = inspect_model(load("ps_ogden_uncoupled_point")[1])
        self.assertIn("three-field-solid, hex8", [e.febio_name for e in report.entries])

    def test_block_held_at_both_ends(self):
        """`ps_block_held`: the displacement of every node and the stress of
        every element at every state, with F0 from a map over the elements
        and the ramp on a load curve, to 1e-9 of the largest value."""
        self.block("ps_block_held")

    def test_in_situ_stretch_along_a_fiber_per_element(self):
        """`ps_in_situ_block`: FEBio's generator "in-situ stretch", with the
        stretch from a map and the fiber from two nodes of each element."""
        self.block("ps_in_situ_block", least=0.005)

    @comprehensive_tier("the in-situ stretch around an uncoupled material, on the three-field solid; a few seconds")
    def test_in_situ_stretch_uncoupled(self):
        self.block("ps_in_situ_uncoupled_block", least=0.005)

    def block(self, case, least=0.05, folder="febio"):
        ref, model = load(case, folder)
        results = run(build_system(model, device=DEVICE, **FEBIO_4_13))
        _, u_ref = record_of(ref, "ux")
        _, s_ref = record_of(ref, "sx")
        u = np.stack([state.displacement for state in results.states])
        s = np.stack([state.stress["Part1"] for state in results.states]).reshape(s_ref.shape)
        # The stress of the first state is left out: FEBio writes that state
        # before it evaluates the material (zero in its log), and with a
        # prestrain that is on from the start the mesh as given is stressed.
        s, s_ref = s[1:], s_ref[1:]
        if least is not None:
            self.assertGreater(abs(u_ref).max(), least)
        # Against the size of the block where the displacements end near zero.
        np.testing.assert_allclose(u, u_ref, rtol=0, atol=1e-9 * max(abs(u_ref).max(), 1e-2))
        np.testing.assert_allclose(s, s_ref, rtol=0, atol=1e-9 * abs(s_ref).max())


class ConstraintTests(unittest.TestCase):
    """The "prestrain" and "in-situ stretch" constraints (constraints/prestrain.py)."""

    compare = FebioAgreementTests.block

    def test_prestrain_constraint_against_febio(self):
        """`ps_gpa_block`: FEBio's "prestrain" constraint on the held block.
        The displacements end near zero, so the stresses carry the comparison."""
        self.compare("ps_gpa_block", least=None)

    @comprehensive_tier(
        "the in-situ stretch constraint, and the prestrain constraint on the three-field solid; a few seconds"
    )
    def test_the_other_two_against_febio(self):
        self.compare("ps_in_situ_constraint_block", least=None)
        self.compare("ps_gpa_uncoupled_block", least=None)

    def test_a_dynamic_step_corrects_from_the_deformation_at_alpha_f(self):
        """`ps_in_situ_constraint_rhoi05`: alpha_f is 2/3, and FEBio takes the
        correction from the deformation gradient its points hold, which is
        that of alpha_f x + (1 - alpha_f) x_n, not of the end of the step."""
        self.compare("ps_in_situ_constraint_rhoi05", folder="febio_dev")

    def test_the_mesh_as_given_ends_in_equilibrium(self):
        """What the "prestrain" constraint is for: without it the block
        moves under the prestrain of the input; with it the prestrain is
        corrected at every integration point until the block stays put."""
        _, model = load("ps_gpa_block")
        system = build_system(model, device=DEVICE)
        (constraint,) = system.augmentations
        domain = constraint.parts[0]["domain"]
        self.assertEqual(domain.geometry_by_point, 1)
        self.assertEqual(domain.geom.shape[0], 12 * 8)
        given = constraint.parts[0]["F0"].numpy().copy()
        results = run(system)
        moved = abs(results.states[-1].displacement).max()
        Fc = constraint.correction()
        self.assertEqual(Fc.shape, (12, 8, 3, 3))
        # The correction is not the identity, differs within an element, and
        # the geometry row of each point holds Fc F0.
        self.assertGreater(abs(Fc - np.eye(3)).max(), 0.01)
        self.assertGreater(abs(Fc - Fc[:, :1]).max(), 1e-4)
        np.testing.assert_allclose(
            domain.geom.numpy()[:, :9].reshape(96, 3, 3), Fc.reshape(96, 3, 3) @ given, rtol=1e-14, atol=1e-14
        )
        self.assertLess(constraint.errors[0], constraint.tolerance)
        # The same input with the constraint switched off (update 0).
        _, model = load("ps_gpa_block")
        record = next(s for s in model.other_sections if s.tag == "Constraints").children[0]
        record.child("update").value = 0
        free = run(build_system(model, device=DEVICE))
        self.assertGreater(abs(free.states[-1].displacement).max(), 0.05)
        self.assertLess(moved, 1e-3 * abs(free.states[-1].displacement).max())

    def test_tet4_against_febio(self):
        """`ps_gpa_tet4_block`: the "prestrain" constraint on tet4 parts, with
        FEBio's 13 iterations over its 4 augmentations; one correction per
        element, tet4 having one point."""
        ref, model = load("ps_gpa_tet4_block")
        self.assertTrue(inspect_model(model).runnable)
        system = build_system(model, device=DEVICE, **FEBIO_4_13)
        results = run(system)
        (constraint,) = system.augmentations
        self.assertEqual(constraint.correction().shape, (72, 1, 3, 3))
        self.assertGreater(abs(constraint.correction() - np.eye(3)).max(), 0.01)
        self.assertLess(constraint.errors[0], constraint.tolerance)
        self.assertEqual([state.iterations for state in results.states[1:]], [13])
        _, u_ref = record_of(ref, "ux")
        _, s_ref = record_of(ref, "sx")
        u = results.states[-1].displacement
        s = np.asarray(results.states[-1].stress["Part1"]).reshape(s_ref[-1].shape)
        np.testing.assert_allclose(u, u_ref[-1], rtol=0, atol=1e-11)
        np.testing.assert_allclose(s, s_ref[-1], rtol=0, atol=1e-9 * abs(s_ref).max())
        # The mesh as given stays put, against the same block without the update.
        _, model = load("ps_gpa_tet4_block")
        next(s for s in model.other_sections if s.tag == "Constraints").children[0].child("update").value = 0
        free = run(build_system(model, device=DEVICE))
        self.assertLess(abs(u).max(), 1e-3 * abs(free.states[-1].displacement).max())

    @comprehensive_tier(
        "the in-situ stretch constraint on tet4, and the tet4 block without a constraint on both routes"
    )
    def test_tet4_the_other_two_against_febio(self):
        ref, model = load("ps_in_situ_constraint_tet4_block")
        results = run(build_system(model, device=DEVICE, **FEBIO_4_13))
        self.assertEqual([state.iterations for state in results.states[1:]], [27])
        self.compare("ps_in_situ_constraint_tet4_block")
        for solids in ("dedicated", "warp.fem"):
            ref, model = load("ps_tet4_block_held")
            results = run(build_system(model, device=DEVICE, **{**FEBIO_4_13, "solids": solids}))
            self.assertEqual([state.iterations for state in results.states[1:]], [3] * 10)
            _, s_ref = record_of(ref, "sx")
            s = np.stack([state.stress["Part1"] for state in results.states]).reshape(s_ref.shape)
            np.testing.assert_allclose(s[1:], s_ref[1:], rtol=0, atol=1e-9 * abs(s_ref).max(), err_msg=solids)

    def test_the_warp_fem_route_is_refused_by_name(self):
        """The `warp.fem` domain keeps its geometry by element, so a
        constraint cannot write a prestrain per point there: the build says
        so instead of running the input with the prestrain as given."""
        for case in ("ps_gpa_tet4_block", "ps_gpa_block"):
            _, model = load(case)
            with self.assertRaisesRegex(ValueError, "warp.fem"):
                build_system(model, device=DEVICE, solids="warp.fem")

    def test_settings_and_what_is_refused(self):
        _, model = load("ps_gpa_block")
        record = next(s for s in model.other_sections if s.tag == "Constraints").children[0]
        self.assertTrue(inspect_model(model).runnable)
        # max_iters ends the augmentations whatever the error is.
        record.child("min_iters").value = 0
        record.child("max_iters").value = 1
        system = build_system(model, device=DEVICE)
        run(system)
        self.assertGreater(system.augmentations[0].errors[0], system.augmentations[0].tolerance)
        # A setting that is not read, and a ramp other than 1, are refused.
        record.children.append(Record("laugon", value=1))
        self.assertFalse(inspect_model(model).runnable)
        record.children.pop()
        model.materials[0].params.child("prestrain").child("ramp").value = 0.5
        report = inspect_model(model)
        self.assertFalse(report.runnable)
        self.assertTrue(any("ramp other than 1" in e.note for e in report.missing()))
        # A model without a prestrain material: the constraint has no effect.
        _, model = load("ps_gpa_block")
        material = model.materials[0].params
        material.attrs["type"] = "neo-Hookean"
        material.children = [Record("density", value=1.0), Record("E", value=10.0), Record("v", value=0.3)]
        model.mesh_data.clear()  # the map of F0, which nothing reads now
        report = inspect_model(model)
        self.assertTrue(report.runnable)
        self.assertEqual(build_system(model, device=DEVICE).augmentations, [])

    def test_gradient_at_the_converged_prestrain(self):
        """The gradient a run with a prestrain constraint has: with respect
        to the material parameters at the converged prestrain held fixed.
        The corrected prestrain stays in the part's geometry after the run;
        with the update switched off, the adjoint agrees with central
        differences of the run. (The dependence of the converged prestrain
        on a parameter is not in it: constraints/prestrain.py, Gradients.)"""
        _, model = load("ps_in_situ_constraint_block")
        system = build_system(model, device=DEVICE)
        run(system)
        (constraint,) = system.augmentations
        self.assertGreater(abs(constraint.correction() - np.eye(3)).max(), 1e-3)
        constraint.active = False
        _, states = run(system, keep_states=True)
        u = states[-1].u.numpy()
        k = np.unravel_index(np.argmax(abs(u) * system.fields.free), u.shape)

        def output(u):
            dJ = np.zeros_like(u)
            dJ[k] = 1.0
            return float(u[k]), dJ

        rows = [r for r in check_parameter_gradients(system, output, rel_step=1e-5) if r.adjoint != 0.0]
        self.assertGreater(len(rows), 3)
        scale = max(abs(r.adjoint) for r in rows)
        for r in rows:
            self.assertLess(abs(r.adjoint - r.finite_difference), 1e-6 * scale, msg=f"{r.parameter} {r.index}")


class ConstraintAcrossARestart(unittest.TestCase):
    """The corrections of a prestrain constraint in the State and in its
    file (finding R6 of docs/design/restart.md). That a continued run ends
    where the uninterrupted one does is in tests/test_restart_standing.py;
    here what reads the record otherwise: the gradient, a file without the
    corrections, and a second run of one system."""

    @staticmethod
    def system(time_steps=4):
        """`ps_in_situ_constraint_block` in time steps of 0.25."""
        text = (CASES / "inputs" / "ps_in_situ_constraint_block.feb").read_text()
        changed = text.replace("<time_steps>1</time_steps>", f"<time_steps>{time_steps}</time_steps>", 1).replace(
            "<step_size>1</step_size>", "<step_size>0.25</step_size>", 1
        )
        assert "<step_size>0.25</step_size>" in changed
        return build_system(read_feb_string(changed), device=DEVICE)

    @classmethod
    def setUpClass(cls):
        cls.full = cls.system()
        _, cls.states = run(cls.full, keep_states=True)
        cls.key = cls.full.restart_keys()[id(cls.full.augmentations[0])]
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.where = pathlib.Path(folder.name)
        cls.path = write_state(cls.where / "middle.npz", cls.states[2], cls.full)

    def gradient(self, system, state):
        """dJ/dp of the largest displacement at the end of the run."""
        u = self.states[-1].u.numpy()
        dJ = np.zeros_like(u)
        dJ[np.unravel_index(np.argmax(abs(u) * system.fields.free), u.shape)] = 1.0
        return parameter_gradient(system, state, dJ)[0]

    def same(self, a, b):
        self.assertEqual(sorted(a), sorted(b))
        scale = max(abs(g).max() for g in b.values())
        self.assertGreater(scale, 0.0)
        for name in b:
            np.testing.assert_allclose(a[name], b[name], rtol=0, atol=1e-8 * scale, err_msg=name)

    def test_the_gradient_at_a_state_from_a_file(self):
        """At a State a file gave, on a system that has not run, and at the
        same State on the system that ran past it: the gradient of a run
        that ends there, whose adjoint
        `test_gradient_at_the_converged_prestrain` holds to differences.
        Without the corrections the first is at the prestrain of the input."""
        ended = self.system(time_steps=2)
        _, states = run(ended, keep_states=True)
        expected = self.gradient(ended, states[-1])
        fresh = self.system()
        self.same(self.gradient(fresh, read_state(self.path, fresh)), expected)
        self.same(self.gradient(self.full, self.states[2]), expected)

    def test_the_gradient_at_the_end_of_a_continued_run(self):
        fresh = self.system()
        _, states = run(fresh, start=read_state(self.path, fresh), keep_states=True)
        self.same(self.gradient(fresh, states[-1]), self.gradient(self.full, self.states[-1]))

    def test_a_file_without_the_corrections_is_refused(self):
        """A file written before the constraint had restart data."""
        state = self.states[2]
        older = dataclasses.replace(state.restart, terms={})
        path = write_state(self.where / "older.npz", dataclasses.replace(state, restart=older), self.full)
        # Refused with the update off too: the file may be of a rerun at a
        # prestrain that an earlier run found.
        off = self.system()
        off.augmentations[0].active = False
        for system in (self.full, off):
            with self.subTest(update=system.augmentations[0].active):
                with self.assertRaisesRegex(
                    ValueError,
                    f"'{self.key}' keeps history .* has none of it .*also where the update was off, .*did not have this constraint",
                ):
                    read_state(path, system)

    def test_a_second_dynamic_run_starts_from_the_prestrain_of_the_input(self):
        """As the runs of tests/test_second_run_dynamic.py, for a constraint,
        which is not a term. The initial accelerations do not depend on the
        prestrain (they balance the applied loads alone); the time steps do."""
        system = GradientsThroughAConstraint.system(2, dynamic=True)
        first, second = (run(system, keep_states=True)[1] for _ in range(2))
        self.assertEqual([s.time for s in first], [s.time for s in second])
        for name in ("a", "u"):
            one, two = (np.array([getattr(s, name).numpy() for s in states]) for states in (first, second))
            self.assertGreater(abs(one[0 if name == "a" else -1]).max(), 0.0)
            scale = abs(one).max()
            np.testing.assert_allclose(two[0], one[0], rtol=0, atol=1e-9 * scale, err_msg=f"{name} at time zero")
            np.testing.assert_allclose(two, one, rtol=0, atol=1e-9 * scale, err_msg=name)

    def test_a_second_run_starts_from_the_prestrain_of_the_input(self):
        system = self.system(time_steps=1)
        first = run(system)
        correction = system.augmentations[0].correction()
        again = run(system)
        self.assertEqual(again.iterations, first.iterations)
        np.testing.assert_allclose(system.augmentations[0].correction(), correction, rtol=0, atol=1e-9)


def mass_of_the_input():
    """Runs a dynamic prestrained part with the density of the input. It is
    refused, since FEBio divides it by det Fp; the tests here hold this code
    against itself, for which the mass only has to be the same."""
    return unittest.mock.patch("febio_warp.compiled.prestrain_changes_volume", return_value=False)


class GradientsThroughAConstraint(unittest.TestCase):
    """Gradients where the States of a run have different corrections, each
    held as its State has it (constraints/prestrain.py, "Gradients"):
    `ps_gpa_block` in time steps of 0.25 under a nodal load that acts at
    time zero and rises, so that every time step corrects the prestrain anew.

    The reference is central differences of runs of fresh systems, which
    solve each time step at the recorded corrections of the State it led to
    and update nothing (`rerun`). Poisson's ratio is the parameter: with the
    corrections of the last State in place of each State's own it had the
    wrong sign through the dynamic run."""

    KEY, INDEX = "Part1.material", (0, 2)
    OUT = (33, 2)  # z of node 34, which the load acts on

    @staticmethod
    def model(time_steps, dynamic=False):
        text = (CASES / "inputs" / "ps_gpa_block.feb").read_text()
        load = """<Loads><nodal_load name="push" node_set="push" type="nodal_load">
            <relative>0</relative><dof>z</dof><scale lc="1">0.5</scale></nodal_load></Loads>"""
        curve = """<LoadData><load_controller id="1" type="loadcurve"><interpolate>LINEAR</interpolate>
            <extend>CONSTANT</extend><points><pt>0,0.2</pt><pt>1,1</pt></points></load_controller></LoadData>"""
        for old, new in (
            ("<time_steps>1<", f"<time_steps>{time_steps}<"),
            ("<step_size>1<", "<step_size>0.25<"),
            ("<analysis>STATIC<", f"<analysis>{'DYNAMIC' if dynamic else 'STATIC'}<"),
            ("</Mesh>", '<NodeSet name="push">34,35</NodeSet></Mesh>'),
            ("<Constraints>", load + "<Constraints>"),
            ("<Output>", curve + "<Output>"),
        ):
            assert text.count(old) == 1, old
            text = text.replace(old, new)
        return read_feb_string(text)

    @classmethod
    def system(cls, time_steps, dynamic=False):
        with mass_of_the_input():
            return build_system(cls.model(time_steps, dynamic), device=DEVICE)

    def rerun(self, states, at, change, dynamic, cut=None):
        """(system, State `at`) of a run of a fresh system to that State at
        the corrections of `states`, with the parameter changed: the whole
        run, or continued from State `cut`, which is held fixed."""
        system = self.system(at, dynamic)
        (constraint,) = system.augmentations
        constraint.active = False
        key = system.restart_keys()[id(constraint)]
        array = system.parameters()[self.KEY]
        values = array.numpy().copy()
        values[self.INDEX] *= 1.0 + change
        array.assign(values)
        start, solved = None, 0  # the States there are
        if cut is not None:
            # The first time step takes the corrections in the start's record.
            terms = {**states[cut].restart.terms, key: states[cut + 1].restart.terms[key]}
            start = dataclasses.replace(states[cut], restart=dataclasses.replace(states[cut].restart, terms=terms))
            solved = cut + 1

        def on_state(_):
            # At each State, the corrections the next one was solved with.
            nonlocal solved
            solved += 1
            if solved <= at:
                constraint.set_restart_data(states[solved].restart.terms[key])

        _, again = run(system, start=start, keep_states=True, on_state=on_state)
        return system, again[-1]

    def difference(self, states, at, dynamic, output, cut=None):
        """d output / d parameter; output(system, State)."""
        ends = [output(*self.rerun(states, at, change, dynamic, cut)) for change in (1e-5, -1e-5)]
        value = self.system(1).parameters()[self.KEY].numpy()[self.INDEX]
        return (ends[0] - ends[1]) / (2e-5 * value)

    def ran(self, time_steps, dynamic=False):
        system = self.system(time_steps, dynamic)
        _, states = run(system, keep_states=True)
        seed = np.zeros((system.n, 3))
        seed[self.OUT] = 1.0
        direction = np.zeros(system.parameters()[self.KEY].numpy().shape)
        direction[self.INDEX] = 1.0
        return system, states, seed, [{self.KEY: direction}]

    def moved(self, system, state):
        return state.u.numpy()[self.OUT]

    def close(self, found, expected):
        np.testing.assert_allclose(found, expected, rtol=1e-5, atol=1e-8)

    def test_at_an_earlier_state(self):
        """Reverse and forward, and an output that reads the stress."""
        system, states, seed, direction = self.ran(3)
        expected = self.difference(states, 1, False, self.moved)
        # Forward first: the system then comes to it from the end of the run.
        self.close(parameter_sensitivity(system, states[1], direction)[0][self.OUT], expected)
        self.close(parameter_gradient(system, states[1], seed)[0][self.KEY][self.INDEX], expected)

        # A stress of the part, and then the force at a held node: the first
        # leaves the corrections the sweep holds for the second.
        def output(system, state):
            stress = stress_measure(system, state, "Part1", self.weights(system))
            return np.array([stress, system.terms[0].nodal_force(state)[0, 0]])

        found = output_jacobian(system, states, direction, lambda s: output(system, s), at=1)
        self.close(found[:, 0], self.difference(states, 1, False, output))

    @staticmethod
    def weights(system):
        A = np.zeros((system.terms[0].count, 3, 3))
        A[:, 2, 2] = 1.0
        return A

    def test_what_is_read_at_an_earlier_state(self):
        """The stress measure, its derivatives, the imbalance and the
        residual at a State are those of a run that ends there."""
        system, states, _, _ = self.ran(3)
        ended, last, _, _ = self.ran(1)
        A = self.weights(system)
        self.close(stress_measure(system, states[1], "Part1", A), stress_measure(ended, last[-1], "Part1", A))
        J, dJ_du, direct = stress_measure_gradient(system, states[1], "Part1", A)
        expected = stress_measure_gradient(ended, last[-1], "Part1", A)
        self.close(J, expected[0])
        self.close(dJ_du, expected[1])
        self.close(direct[self.KEY], expected[2][self.KEY])
        self.assertLess(rest_measures(system, states[1])["imbalance"], 1e-6)
        free = np.asarray(system.fields.free, dtype=bool)
        force = abs(ended.terms[0].nodal_force(last[-1])).max()
        self.assertLess(residual_at(system, states[1], free)[0], 1e-6 * force)

    def test_through_a_dynamic_run(self):
        system, states, seed, direction = self.ran(3, dynamic=True)
        self.assertGreater(abs(states[0].a.numpy()).max(), 0.0)  # the load at time zero
        expected = self.difference(states, 3, True, self.moved)
        self.close(run_gradient(system, states, {-1: seed})[self.KEY][self.INDEX], expected)
        self.close(run_sensitivity(system, states, direction)[-1][0][self.OUT], expected)

    def test_at_an_equilibrated_state(self):
        """The State `equilibrate` returns keeps the corrections it was
        solved at: the gradients at it are the same after another run of the
        system, which leaves other corrections in place."""
        system, states, seed, direction = self.ran(3)
        (constraint,) = system.augmentations
        state, _ = equilibrate(system, states[1])
        self.assertTrue(state.restart.equilibrated)
        solved = constraint.correction().copy()
        expected = parameter_gradient(system, state, seed)[0][self.KEY][self.INDEX]
        run(system)
        self.assertGreater(abs(constraint.correction() - solved).max(), 1e-3)
        self.close(parameter_gradient(system, state, seed)[0][self.KEY][self.INDEX], expected)
        self.close(parameter_sensitivity(system, state, direction)[0][self.OUT], expected)

    def test_through_a_dynamic_run_continued_from_a_state(self):
        """The run continued from its second State: over that State and the
        continued run, held fixed, and over the whole run with the continued
        part in it. Both ways, every State is evaluated at its own
        corrections, that of time zero, with the initial accelerations, too."""
        _, states, seed, direction = self.ran(3, dynamic=True)
        system = self.system(3, dynamic=True)
        _, rest = run(system, start=states[1], keep_states=True)
        joined = [*states[:2], *rest]
        self.assertEqual(len(joined), 4)
        (constraint,) = system.augmentations
        key = system.restart_keys()[id(constraint)]
        own = {s.time: s.restart.terms[key]["correction0"].reshape(-1, 3, 3) for s in joined}
        self.assertGreater(abs(own[joined[1].time] - own[0.0]).max(), 1e-3)
        found = constraint.correction().copy()
        update, evaluated = system.update, {}

        def watched(state):
            # The largest distance of the corrections in place from its own.
            gap = abs(constraint.correction().reshape(-1, 3, 3) - own[state.time]).max()
            evaluated[state.time] = max(gap, evaluated.get(state.time, 0.0))
            return update(state)

        for cut, listed, options in ((None, joined, {}), (1, joined[1:], {"start_fixed": True})):
            expected = self.difference(joined, 3, True, self.moved, cut)
            for sweep in (run_gradient, run_sensitivity):
                with self.subTest(start=cut, sweep=sweep.__name__):
                    evaluated.clear()
                    given = {-1: seed} if sweep is run_gradient else direction
                    with unittest.mock.patch.object(system, "update", watched):
                        out = sweep(system, listed, given, **options)
                    self.close(out[self.KEY][self.INDEX] if sweep is run_gradient else out[-1][0][self.OUT], expected)
                    # The start held fixed is not evaluated.
                    self.assertEqual(set(evaluated) | {s.time for s in listed[:1] if cut}, {s.time for s in listed})
                    self.assertLess(max(evaluated.values()), 1e-14)
                    np.testing.assert_allclose(constraint.correction(), found, rtol=0, atol=1e-14)
        with self.assertRaisesRegex(ValueError, "start_fixed=True"):
            run_gradient(system, joined[1:], {-1: seed})

    def test_at_a_state_of_an_earlier_analysis_step(self):
        """A static step and then a dynamic one: at a State of the first,
        the system takes that State's step and its corrections, both ways;
        at one of the second `parameter_gradient` is refused. Either way the
        system is left in its last step with the corrections of its end."""
        model = GradientsThroughAConstraint.model(2)
        later = copy.deepcopy(model.steps[0])
        later.control.set("analysis", "DYNAMIC")
        model.steps.append(later)
        with mass_of_the_input():
            system = build_system(model, device=DEVICE)
        _, states = run(system, keep_states=True)
        self.assertEqual([s.step for s in states], [0, 0, 0, 1, 1])
        found = system.augmentations[0].correction().copy()
        ended, last, seed, direction = self.ran(1)
        expected = parameter_gradient(ended, last[-1], seed)[0][self.KEY][self.INDEX]
        self.close(parameter_gradient(system, states[1], seed)[0][self.KEY][self.INDEX], expected)
        self.close(parameter_sensitivity(system, states[1], direction)[0][self.OUT], expected)
        for entry, given in ((parameter_gradient, seed), (parameter_sensitivity, direction)):
            with self.assertRaises((NotImplementedError, ValueError)):
                entry(system, states[3], given)
        self.assertEqual(system.step, 1)
        np.testing.assert_allclose(system.augmentations[0].correction(), found, rtol=0, atol=1e-14)

    def test_a_state_of_a_run_with_the_update_off(self):
        """A run with the update off, at the identity, and then one with it
        on, on one system: the State of the first keeps the prestrain it was
        solved with, for a gradient at it and for a run from it."""
        system = self.system(2)
        (constraint,) = system.augmentations
        constraint.active = False
        _, states = run(system, keep_states=True)
        seed = np.zeros((system.n, 3))
        seed[self.OUT] = 1.0
        direction = np.zeros(system.parameters()[self.KEY].numpy().shape)
        direction[self.INDEX] = 1.0
        reverse = lambda: parameter_gradient(system, states[-1], seed)[0][self.KEY][self.INDEX]
        expected = reverse()
        constraint.active = True
        run(system)
        self.close(reverse(), expected)
        self.close(parameter_sensitivity(system, states[-1], [{self.KEY: direction}])[0][self.OUT], expected)
        constraint.active = False
        _, again = run(system, start=states[1], keep_states=True)
        u = states[-1].u.numpy()
        np.testing.assert_allclose(again[-1].u.numpy(), u, rtol=0, atol=1e-6 * abs(u).max())

    def test_a_gradient_leaves_the_corrections_of_the_run(self):
        """After a gradient at an earlier State, and after a sweep that
        failed on its way, the constraint is as the run left it, and a rerun
        with the update off ends where the run did."""
        system, states, seed, direction = self.ran(3)
        (constraint,) = system.augmentations
        found = constraint.correction().copy()  # on the CPU numpy() is a view
        (at_the_state,) = states[1].restart.terms[system.restart_keys()[id(constraint)]].values()
        self.assertGreater(abs(found - at_the_state.reshape(found.shape)).max(), 0.01)

        def fails(state):
            raise KeyboardInterrupt

        calls = {
            "reverse": lambda: parameter_gradient(system, states[1], seed),
            "adjoint only": lambda: adjoint_solve(system, states[1], seed),
            "accumulate": lambda: accumulate_parameter_gradients(system, states[1], wp.zeros_like(states[1].u)),
            "stress": lambda: stress_measure(system, states[1], "Part1", self.weights(system)),
            "its derivatives": lambda: stress_measure_gradient(system, states[1], "Part1", self.weights(system)),
            "imbalance": lambda: rest_measures(system, states[1]),
            "at rest": lambda: equilibrium_gradient(system, states[1], seed),
            "forward": lambda: parameter_sensitivity(system, states[1], direction),
            "stopped": lambda: self.assertRaises(
                KeyboardInterrupt, output_jacobian, system, states, direction, fails, 1
            ),
        }
        for name, call in calls.items():
            with self.subTest(name):
                call()
                np.testing.assert_allclose(constraint.correction(), found, rtol=0, atol=1e-14)
        constraint.active = False
        _, again = run(system, keep_states=True)
        np.testing.assert_allclose(constraint.correction(), found, rtol=0, atol=1e-14)
        # Also the parameters are back: a stopped `output_jacobian` left them
        # moved by a difference step, 3e-3 of the largest displacement here.
        u = states[-1].u.numpy()
        np.testing.assert_allclose(again[-1].u.numpy(), u, rtol=0, atol=1e-6 * abs(u).max())


class GradientTests(unittest.TestCase):
    def test_gradients_of_a_run_with_prestrain(self):
        """A displacement of the held block with respect to the material row
        (the ramp, E and v), by the adjoint against central differences of
        the run. The ramp is taken off its load curve so that it is a
        parameter of the run and not a function of time."""
        _, model = load("ps_block_held")
        ramp = model.materials[0].params.child("prestrain").child("ramp")
        ramp.attrs.pop("lc")
        ramp.value = 0.8
        system = build_system(model, device=DEVICE)
        _, states = run(system, keep_states=True)
        u = states[-1].u.numpy()
        k = np.unravel_index(np.argmax(abs(u) * system.fields.free), u.shape)

        def output(u):
            dJ = np.zeros_like(u)
            dJ[k] = 1.0
            return float(u[k]), dJ

        rows = check_parameter_gradients(system, output, rel_step=1e-5)
        material_rows = [r for r in rows if r.parameter.endswith(".material")]
        self.assertEqual(len(material_rows), 3)
        ramp_row, modulus_row, poisson_row = material_rows
        # The block carries no load but its own prestrain, so its
        # equilibrium does not depend on the size of the modulus: the
        # derivative with respect to E is zero, and what the adjoint and
        # the difference leave is compared with the scale of the others.
        scale = abs(ramp_row.adjoint)
        self.assertGreater(scale, 1e-3)
        self.assertLess(abs(modulus_row.adjoint), 1e-9 * scale)
        self.assertLess(abs(modulus_row.finite_difference), 1e-6 * scale)
        for r in (ramp_row, poisson_row):
            self.assertLess(r.relative_error, 1e-6, msg=f"{r.parameter} {r.index}")
        self.assertNotEqual(poisson_row.adjoint, 0.0)


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
