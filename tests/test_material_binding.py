"""The binding between the central model and the material layer.

`febio_warp.materials.febio.bind_material` is the one place a FEBio
<material> record is interpreted. These tests cover what the reader, the
coverage report and the element kernel rely on: FEBio-style solid mixtures, a
parameter on a load curve, range checks, and reporting of what is not
interpreted.
"""

import json
import unittest
from pathlib import Path

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

try:
    import warp as wp

    from febio_warp.io import read_feb
    from febio_warp.materials import model as api
    from febio_warp.materials import status
    from febio_warp.materials.febio import NOT_SUPPORTED, bind_material
    from febio_warp.model import Record
except ImportError:
    api = None


CASES = Path(__file__).parent.parent / "references" / "small_problems"
VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))

F = np.array(
    [
        [[1.10, 0.05, 0.00], [0.02, 0.95, 0.03], [0.00, 0.04, 1.02]],
        [[0.90, 0.00, 0.10], [0.00, 1.20, 0.00], [0.05, 0.00, 1.00]],
    ]
)


def material(type_, name="m", **params):
    return Record(
        "material",
        attrs={"id": "1", "name": name, "type": type_},
        children=[Record(k, value=v) for k, v in params.items()],
    )


_KERNELS = {}


def one_pass_at_points(bound, F):
    """Cauchy stress (n, 3, 3) and tangent (n, 6, 6) as an element kernel gets them."""
    model = bound.model
    if model.name not in _KERNELS:
        func = bound.stress_and_tangent()
        pvec = model.param_vector(wp.float64)
        gvec = model.geometry_vector(wp.float64)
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


@unittest.skipIf(api is None, "Warp or the material layer is not installed")
class MaterialBinding(unittest.TestCase):
    def test_solid_mixture_is_the_sum_of_its_solids(self):
        """<material type="solid mixture"> with two <solid> children, as
        FEElasticMixture: stress and tangent are the sums of the children's."""
        a = dict(E=2.0, v=0.3)
        b = dict(c0=1.5, c1=3.0, c2=0.4, k=50.0)
        mix = Record(
            "material",
            attrs={"id": "1", "name": "mix", "type": "solid mixture"},
            children=[
                Record("density", value=1.0),
                Record(
                    "solid",
                    attrs={"type": "neo-Hookean"},
                    children=[Record(k, value=v) for k, v in a.items()],
                ),
                Record(
                    "solid",
                    attrs={"type": "isotropic Lee-Sacks"},
                    children=[Record(k, value=v) for k, v in b.items()],
                ),
            ],
        )
        bound, issues = bind_material(mix)
        self.assertIsNotNone(bound, issues)
        self.assertEqual(
            bound.model.param_names,
            (
                "solid[0].E",
                "solid[0].v",
                "solid[1].c0",
                "solid[1].c1",
                "solid[1].c2",
                "solid[1].k",
            ),
        )
        self.assertEqual(bound.density, 1.0)
        total = api.evaluate(bound.model, F, bound.material.params_at(0.0))["cauchy"]
        parts = sum(
            api.evaluate(api.by_febio_type(t), F, p)["cauchy"]
            for t, p in (("neo-Hookean", a), ("isotropic Lee-Sacks", b))
        )
        self.assertLess(abs(total - parts).max() / abs(parts).max(), 1e-14)

    def test_parameter_on_a_load_curve_matches_febio(self):
        """A modulus on a load curve (the published device model's mechanism).

        FEBio multiplies the parameter by the curve value at the time of the
        step. The reference logs F and the stress of one element at each
        time; the stress from the bound material at that F and time is
        compared with FEBio's. F is read from the log at 12 digits, which
        limits the comparison to about 1e-10; the tolerance is 1e-9.
        """
        model = read_feb(str(CASES / "inputs" / "bk_modulus_load_curve.feb"))
        bound, issues = bind_material(model.materials[0], model)
        self.assertIsNotNone(bound, issues)
        self.assertTrue(bound.time_dependent)
        records = json.loads((CASES / "febio" / "bk_modulus_load_curve.json").read_text())["records"]
        times = np.array(records[1]["times"])
        Fs = np.array(records[1]["values"])[:, 0, :].reshape(-1, 3, 3)
        stress = np.array(records[2]["values"])[:, 0, :]
        moduli = set()
        for k in range(1, len(times)):
            values = bound.material.params_at(times[k])
            moduli.add(round(values["E"], 12))
            s = api.evaluate(bound.model, Fs[k : k + 1], values)["cauchy"][0]
            mine = np.array([s[i, j] for i, j in VOIGT])
            self.assertLess(abs(mine - stress[k]).max() / abs(stress[k]).max(), 1e-9)
        self.assertEqual(moduli, {1.0, 0.25})  # the curve did change the modulus

    def test_material_point_cases_through_the_reader_match_febio(self):
        """The coupled material-point cases of the verification draft, taken
        the way a run takes them: read_feb, bind_material, and the one-pass
        stress and tangent an element kernel calls. Compared with the stored
        FEBio stress at 1e-10 (FEBio logs 12 digits). The uncoupled cases
        need the volumetric part added and are covered by
        test_febio_agreement_material_point.py.
        """
        compared = 0
        for ref_path in sorted((CASES / "febio").glob("mp_*.json")):
            ref = json.loads(ref_path.read_text())
            model = read_feb(str(CASES / ref["input"]))
            bound, issues = bind_material(model.materials[0], model)
            if bound is None or bound.model.formulation != "coupled":
                continue
            with self.subTest(case=ref["case"]):
                bc = next(r for r in model.boundary if r.type == "prescribed deformation")
                target = np.asarray(bc.get("F"), dtype=float).reshape(3, 3)
                curve = model.load_controller(int(bc.child("scale").attrs["lc"]))
                f_rec, s_rec, c_rec = ref["records"]
                times = np.array(f_rec["times"])[1:]  # skip the undeformed state
                scale = np.array([curve.value(t) for t in times])
                Fs = np.eye(3) + scale[:, None, None] * (target - np.eye(3))
                sigma, c = one_pass_at_points(bound, Fs)
                mine = np.array([[s[i, j] for i, j in VOIGT] for s in sigma])
                febio = np.array(s_rec["values"])[1:, 0, :]
                self.assertLess(abs(mine - febio).max() / abs(febio).max(), 1e-10)
                # FEBio logs the first 21 entries of the 6x6 by column.
                mine_c = np.array([[m[n % 6, n // 6] for n in range(21)] for m in c])
                febio_c = np.array(c_rec["values"])[1:, 0, :]
                self.assertLess(abs(mine_c - febio_c).max() / abs(febio_c).max(), 1e-10)
                compared += 1
        # Nine of the first models, three of Ogden unconstrained, two of
        # Fung-ortho-compressible, three of the coupled Mooney-Rivlin and
        # Veronda-Westmann, one fiber on its own, four mixtures with a fiber and two of
        # coupled trans-iso Mooney-Rivlin.
        self.assertEqual(compared, 24)

    def test_what_is_not_interpreted_is_reported(self):
        for record, expected in (
            (material("no such material", E=1.0), "no such material"),
            (material("neo-Hookean", E=1.0), "neo-Hookean.v"),  # missing
            (material("neo-Hookean", E=1.0, v=0.3, extra=2.0), "neo-Hookean.extra"),
        ):
            bound, issues = bind_material(record)
            self.assertIsNone(bound)
            self.assertIn(expected, {i.febio_name for i in issues if i.status == NOT_SUPPORTED})

    def test_range_checks_apply_as_in_febio(self):
        """FEBio rejects v outside [-1, 0.5) for neo-Hookean at initialization."""
        bound, issues = bind_material(material("neo-Hookean", E=1.0, v=0.5))
        self.assertIsNone(bound)
        self.assertTrue(any("out of range" in i.note for i in issues))

    def test_febio_defaults_for_the_ogden_terms(self):
        """An input gives the Ogden terms it uses. The others take FEBio's
        defaults, c = 0 and m = 1 (FEOgdenMaterial's constructor), and the
        result is the stress of the terms given."""
        one, issues = bind_material(material("Ogden unconstrained", cp=10.0, c1=3.0, m1=5.0))
        self.assertIsNotNone(one, issues)
        values = dict(zip(one.model.param_names, one.param_values()))
        self.assertEqual([values[f"c{j}"] for j in range(2, 7)], [0.0] * 5)
        self.assertEqual([values[f"m{j}"] for j in range(2, 7)], [1.0] * 5)
        # The same term given as the fourth: the terms are interchangeable.
        other, _ = bind_material(material("Ogden unconstrained", cp=10.0, c4=3.0, m4=5.0))
        s_one, c_one = one_pass_at_points(one, F)
        s_other, c_other = one_pass_at_points(other, F)
        np.testing.assert_allclose(s_other, s_one, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(c_other, c_one, rtol=1e-12, atol=1e-12)
        # cp has no default in FEBio's constructor: it must be given.
        bound, issues = bind_material(material("Ogden unconstrained", c1=3.0, m1=5.0))
        self.assertIsNone(bound)
        self.assertIn("Ogden unconstrained.cp", {i.febio_name for i in issues if i.status == NOT_SUPPORTED})
        # FEBio refuses an exponent of zero (FE_RANGE_NOT_EQUAL).
        bound, issues = bind_material(material("Ogden unconstrained", cp=10.0, c1=3.0, m1=0.0))
        self.assertIsNone(bound)
        self.assertTrue(any("m1 != 0" in i.note for i in issues))
        # The uncoupled form is for an element that adds the volumetric part.
        bound, issues = bind_material(material("Ogden", k=100.0, c1=3.0, m1=5.0))
        self.assertTrue(any("uncoupled" in i.note for i in issues if i.status == NOT_SUPPORTED))
        bound, issues = bind_material(material("Ogden", k=100.0, c1=3.0, m1=5.0), uncoupled=True)
        self.assertIsNotNone(bound, issues)

    def test_fung_checks_of_validate(self):
        """FEFungOrthotropic::Validate refuses v12 > sqrt(E1 / E2) and its
        two companions; the single-parameter ranges apply as well."""
        fung = dict(E1=1.0, E2=4.0, E3=1.0, G12=1.0, G23=1.0, G31=1.0, v12=0.2, v23=0.2, v31=0.2, c=1.0, k=10.0)
        bound, issues = bind_material(material("Fung-ortho-compressible", **fung))
        self.assertIsNotNone(bound, issues)
        # No mat_axis in the input: the identity, as in FEBio.
        np.testing.assert_array_equal(bound.geometry_array(1), [[1, 0, 0, 0, 1, 0, 0, 0, 1]])
        bound, issues = bind_material(material("Fung-ortho-compressible", **{**fung, "v12": 0.6}))
        self.assertIsNone(bound)
        self.assertTrue(any("v12 <= sqrt(E1/E2)" in i.note for i in issues))
        bound, issues = bind_material(material("Fung-ortho-compressible", **{**fung, "c": 0.0}))
        self.assertIsNone(bound)
        # The uncoupled form refuses a negative shear modulus; the compressible one does not check it.
        bound, issues = bind_material(material("Fung orthotropic", **{**fung, "G12": -1.0}), uncoupled=True)
        self.assertIsNone(bound)

    def test_fiber_property_and_axes_of_a_mixture(self):
        """A fiber material takes its direction from <fiber> ("vector" or
        "angles") in the frame of the mixture it is a solid of: n0 = Qp f
        (FEElasticFiberMaterial::FiberVector with FEMaterial::GetLocalCS).
        The stress of the fiber is along F n0, which shows the direction."""

        def fiber(kind, **children):
            return Record("fiber", attrs={"type": kind}, children=[Record(k, value=v) for k, v in children.items()])

        def solid(*extra):
            return Record(
                "solid",
                attrs={"type": "fiber-pow-linear"},
                children=[Record("E", value=100.0), Record("lam0", value=1.05), Record("beta", value=2.5), *extra],
            )

        def mixture(fiber_solid, *extra):
            ground = Record(
                "solid", attrs={"type": "neo-Hookean"}, children=[Record("E", value=1.0), Record("v", value=0.3)]
            )
            return Record("material", attrs={"type": "solid mixture"}, children=[ground, fiber_solid, *extra])

        # "vector" is normalized; "angles" are spherical, in degrees.
        bound, issues = bind_material(mixture(solid(fiber("vector", vector=[3.0, 0.0, 4.0]))))
        self.assertIsNotNone(bound, issues)
        np.testing.assert_allclose(bound.geometry["solid[1].fiber"], [0.6, 0.0, 0.8], atol=1e-15)
        self.assertEqual(bound.model.param_names[2:], ("solid[1].E", "solid[1].lam0", "solid[1].beta"))
        bound, _ = bind_material(mixture(solid(fiber("angles", theta=90.0, phi=30.0))))
        np.testing.assert_allclose(bound.geometry["solid[1].fiber"], [0.0, 0.5, np.sqrt(0.75)], atol=1e-15)
        bound, _ = bind_material(mixture(solid(fiber("angles"))))  # FEBio's defaults: the local x axis
        np.testing.assert_allclose(bound.geometry["solid[1].fiber"], [1.0, 0.0, 0.0], atol=1e-15)

        # The mixture's mat_axis turns the fiber. With the fiber along local
        # x and a = (0, 0, 1), the fiber is the global z axis: a stretch
        # along z loads it and a stretch along x does not.
        axis = Record(
            "mat_axis",
            attrs={"type": "vector"},
            children=[Record("a", value=[0.0, 0.0, 1.0]), Record("d", value=[1.0, 0.0, 0.0])],
        )
        turned, issues = bind_material(mixture(solid(fiber("angles")), axis))
        self.assertIsNotNone(turned, issues)
        ground, _ = bind_material(material("neo-Hookean", E=1.0, v=0.3))
        along_z = np.diag([1.0, 1.0, 1.2])[None]
        along_x = np.diag([1.2, 1.0, 1.0])[None]
        extra_z = one_pass_at_points(turned, along_z)[0] - one_pass_at_points(ground, along_z)[0]
        extra_x = one_pass_at_points(turned, along_x)[0] - one_pass_at_points(ground, along_x)[0]
        self.assertGreater(extra_z[0, 2, 2], 1.0)
        self.assertLess(abs(extra_z[0] - np.diag([0.0, 0.0, extra_z[0, 2, 2]])).max(), 1e-12)
        self.assertLess(abs(extra_x).max(), 1e-12)

        # What FEBio refuses, or this code does not read, is reported.
        for record, expected in (
            (mixture(solid()), "solid[1].fiber-pow-linear.fiber"),  # no <fiber>
            (mixture(solid(fiber("user"))), "solid[1].fiber-pow-linear.fiber type 'user'"),
            # FEBio reads no mat_axis on a fiber material itself.
            (mixture(solid(fiber("angles"), axis)), "solid[1].fiber-pow-linear.mat_axis"),
            (
                mixture(solid(fiber("angles"), Record("tension_only", value=0))),
                "solid[1].fiber-pow-linear.tension_only",
            ),
        ):
            bound, issues = bind_material(record)
            self.assertIsNone(bound, expected)
            self.assertIn(expected, {i.febio_name for i in issues if i.status == NOT_SUPPORTED})
        # FEFiberPowLinear wants lam0 > 1 (FE_RANGE_GREATER).
        at_one = Record(
            "solid",
            attrs={"type": "fiber-pow-linear"},
            children=[Record("E", value=100.0), Record("lam0", value=1.0), fiber("angles")],
        )
        bound, issues = bind_material(mixture(at_one))
        self.assertIsNone(bound)
        self.assertTrue(any("out of range" in i.note for i in issues))

    def test_uncoupled_solid_mixture(self):
        """<material type="uncoupled solid mixture">: the sum of the
        deviatoric parts of its solids, with the mixture's own bulk modulus
        (FEUncoupledElasticMixture). A solid may leave its k out."""

        def mixture(*children, **own):
            return Record(
                "material",
                attrs={"type": "uncoupled solid mixture"},
                children=[Record(k, value=v) for k, v in own.items()] + list(children),
            )

        mr = Record(
            "solid", attrs={"type": "Mooney-Rivlin"}, children=[Record("c1", value=2.0), Record("c2", value=0.5)]
        )
        vw = Record(
            "solid",
            attrs={"type": "Veronda-Westmann"},
            children=[Record("c1", value=1.0), Record("c2", value=0.8), Record("k", value=0.0)],
        )
        record = mixture(mr, vw, k=70.0, pressure_model="default")
        # An uncoupled material is for an element that adds the volumetric part.
        bound, issues = bind_material(record)
        self.assertTrue(any("uncoupled" in i.note for i in issues if i.status == NOT_SUPPORTED))
        bound, issues = bind_material(record, uncoupled=True)
        self.assertIsNotNone(bound, issues)
        self.assertEqual(bound.model.formulation, "uncoupled")
        self.assertEqual(dict(bound.model.options)["pressure_model"], "default")
        self.assertEqual(
            bound.model.param_names,
            ("k", "solid[0].c1", "solid[0].c2", "solid[0].k", "solid[1].c1", "solid[1].c2", "solid[1].k"),
        )
        values = dict(zip(bound.model.param_names, bound.param_values()))
        self.assertEqual((values["k"], values["solid[0].k"]), (70.0, 0.0))
        total, tangent = one_pass_at_points(bound, F)
        parts = [
            bind_material(material("Mooney-Rivlin", c1=2.0, c2=0.5, k=1.0), uncoupled=True)[0],
            bind_material(material("Veronda-Westmann", c1=1.0, c2=0.8, k=1.0), uncoupled=True)[0],
        ]
        each = [one_pass_at_points(b, F) for b in parts]
        np.testing.assert_allclose(total, each[0][0] + each[1][0], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(tangent, each[0][1] + each[1][1], rtol=1e-13, atol=1e-13)
        # The sum is deviatoric: the pressure is the element's to add.
        self.assertLess(abs(np.trace(total, axis1=1, axis2=2)).max(), 1e-13)

        # The mixture needs its own k, takes the pressure model the input
        # names (FEUncoupledMaterial's parameter, Handoff AD1), and takes
        # uncoupled solids only.
        bound, issues = bind_material(mixture(mr, vw), uncoupled=True)
        self.assertIsNone(bound)
        self.assertIn("uncoupled solid mixture.k", {i.febio_name for i in issues if i.status == NOT_SUPPORTED})
        bound, issues = bind_material(mixture(mr, vw, k=70.0, pressure_model="NIKE3D"), uncoupled=True)
        self.assertEqual(dict(bound.model.options)["pressure_model"], "NIKE3D")
        self.assertTrue(bound.model.name.endswith("__pressure_model_1"))
        bound, issues = bind_material(mixture(mr, vw, k=70.0, pressure_model="Abaqus (exact)"), uncoupled=True)
        self.assertIsNone(bound)
        coupled = Record(
            "solid", attrs={"type": "neo-Hookean"}, children=[Record("E", value=1.0), Record("v", value=0.3)]
        )
        bound, issues = bind_material(mixture(mr, coupled, k=70.0), uncoupled=True)
        self.assertIsNone(bound)
        self.assertTrue(any("uncoupled models" in i.note for i in issues))

    def test_febio_defaults_of_the_isotropic_laws(self):
        """Arruda-Boyce's N is 1 where an input leaves it out (FEArrudaBoyce's
        constructor) and a Yeoh term left out is zero; c1 and c2 of
        Mooney-Rivlin have no default."""
        bound, issues = bind_material(material("Arruda-Boyce", mu=3.0, k=100.0), uncoupled=True)
        self.assertIsNotNone(bound, issues)
        self.assertEqual(dict(zip(bound.model.param_names, bound.param_values()))["N"], 1.0)
        bound, issues = bind_material(material("Yeoh", c1=3.0, c3=0.2, k=100.0), uncoupled=True)
        self.assertIsNotNone(bound, issues)
        self.assertEqual(bound.param_values(), [3.0, 0.0, 0.2, 0.0, 0.0, 0.0, 100.0])
        bound, issues = bind_material(material("Mooney-Rivlin", c1=3.0, k=100.0), uncoupled=True)
        self.assertIsNone(bound)
        self.assertIn("Mooney-Rivlin.c2", {i.febio_name for i in issues if i.status == NOT_SUPPORTED})
        # FECoupledMooneyRivlin wants c1 > 0 and k > 0.
        bound, issues = bind_material(material("coupled Mooney-Rivlin", c1=0.0, c2=1.0, k=100.0))
        self.assertIsNone(bound)

    def test_element_and_material_share_status_codes(self):
        from febio_warp.elements import brick8

        self.assertIs(brick8.NEGATIVE_JACOBIAN, status.NEGATIVE_JACOBIAN)
        self.assertIs(brick8.NON_FINITE, status.NON_FINITE)
        self.assertEqual(brick8.OK, status.OK)


if __name__ == "__main__":
    unittest.main()
