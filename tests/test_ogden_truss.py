"""The Ogden truss: a nonlinear chord law FEBio does not have (item G5).

Thread G, November 2026 (docs/design/trusses_and_springs.md, section 13;
row A11 of docs/design/beyond_febio.md).

What it is compared with
    FEBio 4.13.0 (source build at e4df3f8, no MKL) has no nonlinear truss
    material, so the reference is FEBio's solid material "Ogden" on one hex8
    in uniaxial stress, `ch_ogden_uniaxial`: the reaction on its moved face
    is the axial force of a truss of unit length and area with the same law,
    and its sx is the truss's Cauchy stress. FEBio's cube has a bulk modulus
    of 1e8 kPa and the truss is exactly incompressible, so the two agree to
    what that leaves and not to round-off: the cube's volume changes by
    about 3e-6, which a law with m1 = 20 turns into about ten times that in
    stress. Asserted at 1e-4 of the largest value (measured 2e-5 in force
    and in stress).

    FEBio's "elastic-truss" domain, which takes a solid material on a truss,
    was tried once with the same material and one truss under a load of
    700 and did not converge in its first step, so it gave nothing to
    compare with. That input is not stored (docs/design/deviations.md,
    question 16).

    Everything else is checked against the closed form, central differences
    and equilibrium.
"""

import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.assembly.system import State
from febio_warp.elements.truss_domain import TrussDomain
from febio_warp.io import read_feb
from febio_warp.materials.models.ogden_truss import (
    OGDEN_TRUSS,
    SMOOTH_TENSION_ONLY_OGDEN_TRUSS,
    TENSION_ONLY_OGDEN_TRUSS,
    ogden_stress,
    ogden_truss_values,
)
from febio_warp.model import Record
from febio_warp.sensitivity.check import check_parameter_gradients

wp.config.quiet = True

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"

# The parameters of ch_ogden_uniaxial (references/small_problems/generate_trusses.py).
C1, M1 = 1000.0, 20.0
# The three terms of ch_ogden3_uniaxial.
C3, M3 = (600.0, 300.0, 100.0), (20.0, 8.0, -4.0)


def one_truss(law, row, stretch, length=1.0, area=1.0):
    """One truss along x, its second node moved to the stretches given: one
    element per stretch."""
    stretch = np.atleast_1d(np.asarray(stretch, dtype=np.float64))
    n = len(stretch)
    X = np.zeros((n, 2, 3))
    X[:, 1, 0] = length
    emap = np.arange(2 * n).reshape(n, 2)
    term = TrussDomain("one", X, emap, area, [row], 2 * n, DEVICE, model=law)
    u = np.zeros((2 * n, 3))
    u[1::2, 0] = (stretch - 1.0) * length
    state = State(0.0, wp.array(u, dtype=wp.vec3d, device=DEVICE))
    assert term.update(state) == 0
    return term, state


def force(law, row, stretch, **kwargs):
    term, _ = one_truss(law, row, stretch, **kwargs)
    return term.data["axial_force"].numpy().copy(), term.data["axial_tangent"].numpy().copy()


def ogden_model(case="ch_truss_rest_length", febio_type="Ogden truss", c1=100.0, m1=12.0, **more):
    """A stored truss input with its "linear truss" replaced by an Ogden
    truss. c1 = 100 has the small-strain modulus of the input's E = 150."""
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    model = read_feb(CASES / ref["input"])
    params = model.material("chord").params
    params.attrs["type"] = febio_type
    params.children[:] = [c for c in params.children if c.tag not in ("E", "v")]
    for name, value in dict(c1=c1, m1=m1, **more).items():
        if value is not None:
            params.children.append(Record(name, {}, value=value))
    return model


class OgdenTrussAgainstFEBioTests(unittest.TestCase):
    def test_force_and_stress_equal_febio_ogden_in_uniaxial_stress(self):
        self.compare("ch_ogden_uniaxial", ogden_truss_values(C1, M1))

    def test_three_terms_equal_febio_ogden_in_uniaxial_stress(self):
        """The same cube with three Ogden terms, one with a negative
        exponent (references/small_problems/generate_trusses.py)."""
        self.compare("ch_ogden3_uniaxial", ogden_truss_values(C3, M3))

    def compare(self, case, values):
        ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
        self.assertEqual(ref["febio"]["version"], "4.13.0")
        nodes, element = (np.array(r["values"]) for r in ref["records"])
        stretch = 1.0 + nodes[:, 0, 0]
        # The cube goes into compression and then into tension.
        self.assertLess(stretch.min(), 0.96)
        self.assertGreater(stretch.max(), 1.14)
        # FEBio's Rx is the reaction on the moved face: the force the cube
        # pulls back with has the opposite sign.
        febio_force = -nodes[:, :, 3].sum(axis=1)
        febio_stress = element[:, 0, 0]
        # The cube is in uniaxial stress and keeps its volume.
        self.assertLess(np.abs(element[:, 0, 1:3]).max(), 1e-6 * np.abs(febio_stress).max())
        self.assertLess(np.abs(element[:, 0, 3] - 1.0).max(), 1e-5)

        term, _ = one_truss(OGDEN_TRUSS, values, stretch)
        N = term.data["axial_force"].numpy()
        self.assertLess(np.abs(N - febio_force).max(), 1e-4 * np.abs(febio_force).max())
        cauchy = term.plot("stress")[:, 0, 0, 0]
        self.assertLess(np.abs(cauchy - febio_stress).max(), 1e-4 * np.abs(febio_stress).max())
        # The stretch written is FEBio's "truss stretch".
        np.testing.assert_allclose(term.plot("truss stretch"), stretch, rtol=1e-14)


class OgdenTrussLawTests(unittest.TestCase):
    W = 0.01
    STRETCHES = np.array([0.8, 0.95, 0.999, 1.0, 1.001, 1.05, 1.15, 1.3])

    def test_closed_form(self):
        """N = tau L A / l with tau = c1 / m1 (lambda^m1 - lambda^(-m1 / 2)),
        zero at a stretch of 1 with the slope 3 c1 / 2."""
        length, area = 2.0, 0.4
        N, _ = force(OGDEN_TRUSS, ogden_truss_values(C1, M1), self.STRETCHES, length=length, area=area)
        lam = self.STRETCHES
        tau = C1 / M1 * (lam**M1 - lam ** (-M1 / 2))
        np.testing.assert_allclose(N, tau * area / lam, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(ogden_stress(np.log(lam), C1, M1), tau, rtol=1e-13, atol=1e-13)
        self.assertEqual(N[3], 0.0)
        h = 1e-7
        up, down = force(OGDEN_TRUSS, ogden_truss_values(C1, M1), [1.0 + h, 1.0 - h])[0]
        self.assertAlmostEqual((up - down) / (2 * h), 1.5 * C1, delta=1e-5 * C1)

    def test_terms_add_and_defaults_carry_nothing(self):
        """The law with several terms is the sum of the one-term laws, and a
        term left at FEBio's defaults (c = 0, m = 1) carries nothing."""
        lam = self.STRETCHES
        three, slope3 = force(OGDEN_TRUSS, ogden_truss_values(C3, M3), lam)
        parts = [force(OGDEN_TRUSS, ogden_truss_values(c, m), lam) for c, m in zip(C3, M3)]
        np.testing.assert_allclose(sum(N for N, _ in parts), three, rtol=1e-13)
        np.testing.assert_allclose(sum(k for _, k in parts), slope3, rtol=1e-13)
        np.testing.assert_allclose(ogden_stress(np.log(lam), C3, M3), three * lam, rtol=1e-13, atol=1e-13)
        self.assertEqual(ogden_truss_values(C1, M1), [C1, 0, 0, 0, 0, 0, M1, 1, 1, 1, 1, 1])
        with self.assertRaises(ValueError):
            ogden_truss_values((1.0, 2.0), (3.0,))

    def test_is_the_uniaxial_stress_of_the_ogden_solid(self):
        """The truss law and the solid "Ogden unconstrained" (materials/models/
        ogden.py) are one energy: for an isochoric uniaxial stretch the
        solid's sigma_xx - sigma_yy, in which its pressure-like terms cancel,
        is the truss's Cauchy stress."""
        from febio_warp.materials import model as api
        from febio_warp.materials.models.ogden import OGDEN_UNCONSTRAINED

        lam = self.STRETCHES
        F = np.array([np.diag([l, l**-0.5, l**-0.5]) for l in lam])
        terms = {f"c{j + 1}": c for j, c in enumerate(C3)} | {f"m{j + 1}": m for j, m in enumerate(M3)}
        sigma = api.evaluate(OGDEN_UNCONSTRAINED, F, {"cp": 7.0, **terms}, device=DEVICE)["cauchy"]
        # Relative to the largest stress: at a stretch of 1 the stress is
        # zero, and the difference of two principal stresses is round-off
        # there (7e-14 on a GPU).
        tau = ogden_stress(np.log(lam), C3, M3)
        np.testing.assert_allclose(sigma[:, 0, 0] - sigma[:, 1, 1], tau, rtol=1e-12, atol=1e-12 * np.abs(tau).max())

    def test_stiffness_is_the_derivative_of_the_force(self):
        h, length = 1e-6, 2.0
        rows = {
            OGDEN_TRUSS: ogden_truss_values(C1, M1),
            TENSION_ONLY_OGDEN_TRUSS: ogden_truss_values(C1, M1),
            SMOOTH_TENSION_ONLY_OGDEN_TRUSS: ogden_truss_values(C1, M1, self.W),
        }
        # None of the points is a corner of a law (a stretch of 1, the edges
        # of the band), where a central difference is of first order only.
        stretch = np.exp(np.concatenate([np.linspace(-1.7 * self.W, 1.7 * self.W, 24), [-0.2, 0.1, 0.25]]))
        for law, row in rows.items():
            with self.subTest(law=law.febio_type):
                _, dN = force(law, row, stretch, length=length)
                up, _ = force(law, row, stretch + h / length, length=length)
                down, _ = force(law, row, stretch - h / length, length=length)
                scale = max(np.abs(dN).max(), C1)
                np.testing.assert_allclose(dN, (up - down) / (2 * h), atol=1e-6 * scale)

    def test_tension_only_forms(self):
        lam = self.STRETCHES
        full, _ = force(OGDEN_TRUSS, ogden_truss_values(C1, M1), lam)
        sharp, slope = force(TENSION_ONLY_OGDEN_TRUSS, ogden_truss_values(C1, M1), lam)
        # Nothing below a stretch of 1, the Ogden law from there on, and
        # active at a stretch of 1 (stiffness in the first iteration).
        np.testing.assert_array_equal(sharp[lam < 1.0], 0.0)
        np.testing.assert_array_equal(slope[lam < 1.0], 0.0)
        # Two kernels with the same expression: equal to round-off.
        np.testing.assert_allclose(sharp[lam >= 1.0], full[lam >= 1.0], rtol=1e-13, atol=0.0)
        self.assertAlmostEqual(slope[3], 1.5 * C1, delta=1e-12 * C1)

        w = self.W
        outside = np.array([0.8, np.exp(-1.5 * w), np.exp(1.5 * w), 1.1, 1.3])
        np.testing.assert_allclose(
            force(SMOOTH_TENSION_ONLY_OGDEN_TRUSS, ogden_truss_values(C1, M1, w), outside)[0],
            force(TENSION_ONLY_OGDEN_TRUSS, ogden_truss_values(C1, M1), outside)[0],
            rtol=1e-13,
            atol=1e-13,
        )
        # A smoothing strain of zero is the tension-only law.
        np.testing.assert_allclose(
            force(SMOOTH_TENSION_ONLY_OGDEN_TRUSS, ogden_truss_values(C1, M1, 0.0), lam)[0], sharp, rtol=1e-13, atol=0.0
        )
        # Inside the band: never compression, and within the law at a
        # quarter of the smoothing strain of the tension-only form, which is
        # what it carries at a stretch of 1.
        inside = np.exp(np.linspace(-w, w, 41))
        smooth, _ = force(SMOOTH_TENSION_ONLY_OGDEN_TRUSS, ogden_truss_values(C1, M1, w), inside)
        difference = (
            smooth - force(TENSION_ONLY_OGDEN_TRUSS, ogden_truss_values(C1, M1), inside)[0]
        ) * inside  # Kirchhoff stress
        bound = float(ogden_stress(w / 4.0, C1, M1))
        self.assertGreaterEqual(smooth.min(), 0.0)
        self.assertLessEqual(difference.max(), bound * (1.0 + 1e-12))
        self.assertAlmostEqual(difference[20], bound, delta=1e-12 * bound)


class OgdenTrussInARunTests(unittest.TestCase):
    """Through `build_system` and `run`, on the three-truss network of
    `ch_truss_rest_length` with its material type changed."""

    def test_network_is_in_equilibrium_with_the_closed_form(self):
        model = ogden_model()
        system = build_system(model, device=DEVICE)
        (term,) = [t for t in system.all_terms if isinstance(t, TrussDomain)]
        self.assertIs(term.law, OGDEN_TRUSS)
        self.assertEqual(term.poisson_ratio, 0.5)
        results = run(system)
        self.assertEqual(len(results.states), 11)
        last = results.states[-1]
        x = model.mesh.nodes + last.displacement
        r = x[3] - x[:3]
        length = np.linalg.norm(r, axis=1)
        rest = np.linalg.norm(model.mesh.nodes[3] - model.mesh.nodes[:3], axis=1)
        lam = length / rest
        # Two trusses stretched and one shortened, as with FEBio's law.
        self.assertEqual(sorted(lam > 1.0), [False, True, True])
        N = ogden_stress(np.log(lam), 100.0, 12.0) * rest / length  # area 1
        np.testing.assert_allclose(last.axial_force["Chords"], N, rtol=1e-12)
        # The three chord forces balance the load on the junction (6, -2, 4).
        pull = -(N[:, None] * r / length[:, None]).sum(axis=0)
        np.testing.assert_allclose(pull, [-6.0, 2.0, -4.0], atol=1e-8)
        # Incompressible: the reported Cauchy stress is the Kirchhoff stress.
        np.testing.assert_allclose(last.stress["Chords"][:, :3].sum(axis=1), N * lam, rtol=1e-12)
        # The coverage report names the type and says FEBio will not read it.
        notes = [e.note for e in system.report.entries if e.febio_name == "Ogden truss"]
        self.assertTrue(any("FEBio will not read this input" in n for n in notes))

    def test_trusses_choice_reaches_the_ogden_truss(self):
        model = ogden_model()
        forms = {"febio": OGDEN_TRUSS, "tension-only": TENSION_ONLY_OGDEN_TRUSS}
        compressed = {}
        for trusses, law in forms.items():
            system = build_system(model, device=DEVICE, trusses=trusses)
            (term,) = [t for t in system.all_terms if isinstance(t, TrussDomain)]
            self.assertIs(term.law, law)
            compressed[trusses] = run(system).states[-1].axial_force["Chords"].min()
        self.assertLess(compressed["febio"], -0.1)
        self.assertEqual(compressed["tension-only"], 0.0)
        system = build_system(model, device=DEVICE, trusses="smooth", truss_smoothing_strain=1e-3)
        (term,) = [t for t in system.all_terms if isinstance(t, TrussDomain)]
        self.assertIs(term.law, SMOOTH_TENSION_ONLY_OGDEN_TRUSS)
        np.testing.assert_allclose(term.params.numpy()[0], ogden_truss_values(100.0, 12.0, 1e-3))
        (row,) = [e for e in system.report.entries if 'trusses="smooth"' in e.note]
        self.assertIn('"smooth tension-only Ogden truss"', row.note)
        self.assertIn(f"at most {float(ogden_stress(1e-3 / 4.0, 100.0, 12.0)):g}", row.note)
        self.assertGreaterEqual(run(system).states[-1].axial_force["Chords"].min(), 0.0)

    def test_gradients_with_respect_to_every_parameter(self):
        """c1, m1, the areas and the rest lengths of the three trusses, and
        the load, by the adjoint against central differences of the run."""
        system = build_system(ogden_model(), device=DEVICE)
        _, states = run(system, keep_states=True)
        u = states[-1].u.numpy()
        k = np.unravel_index(np.argmax(abs(u) * system.fields.free), u.shape)

        def output(u):
            dJ = np.zeros_like(u)
            dJ[k] = 1.0
            return float(u[k]), dJ

        # Not the reference positions of the truss ends, which do not depend
        # on the law; tests/test_truss_design_gradients.py has them, with the
        # solver tolerance a difference in a position needs.
        names = [key for key in system.parameters() if not key.endswith(".reference_position")]
        rows = check_parameter_gradients(system, output, rel_step=1e-5, parameters=names)
        self.assertTrue({"Chords.material", "Chords.area", "Chords.rest_length"} <= {r.parameter for r in rows})
        for r in rows:
            # The terms the input does not give sit at FEBio's defaults,
            # c = 0 among them. The difference step is relative to the value
            # with a floor of 1e-8 there, which leaves round-off of about
            # 1e-6 in the difference itself (measured 1.1e-6).
            unused = r.parameter == "Chords.material" and r.index[1] not in (0, 6)
            self.assertLess(r.relative_error, 1e-5 if unused else 1e-6, msg=f"{r.parameter} {r.index}")
        material = {r.index: r.adjoint for r in rows if r.parameter == "Chords.material"}
        # c1 and m1, the term the input gives (the row is c1 ... c6, m1 ... m6).
        self.assertNotEqual(material[(0, 0)], 0.0)
        self.assertNotEqual(material[(0, 6)], 0.0)

    def test_what_is_refused(self):
        for more, name in ((dict(c1=None), "c1"), (dict(c1=-1.0), "c1"), (dict(m1=0.0), "m1"), (dict(v=0.3), "v")):
            with self.subTest(**more):
                report = inspect_model(ogden_model(**more))
                self.assertFalse(report.runnable)
                self.assertIn(f"Ogden truss.{name}", [e.febio_name for e in report.missing()])
        # The smoothing strain belongs to the smooth type only.
        report = inspect_model(ogden_model(smoothing_strain=1e-3))
        self.assertFalse(report.runnable)
        report = inspect_model(ogden_model(febio_type="smooth tension-only Ogden truss", smoothing_strain=1e-3))
        self.assertTrue(report.runnable)


if __name__ == "__main__":
    unittest.main()
