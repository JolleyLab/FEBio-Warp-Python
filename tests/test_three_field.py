# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""FEBio's three-field solid on hex8 and penta6
(elements/three_field_domain.py).

FEBio counterpart: FE3FieldElasticSolidDomain, in the penalty form (`laugon`
0, FEBio's default) and with the augmented Lagrangian (`laugon` 1). One dilatation eJ = v / V and one pressure ep = U'(eJ)
per element; the stress at a point is the deviatoric stress of the material
there plus ep.

Here: one hex8 against the closed form of its dilatation, its pressure and
the mean stress at its points; the tangent, with the dilatational part,
against central differences of the residual on hex8 and penta6; what the
coverage report says; gradients. Against FEBio on `bk_three_field_penalty`
(hex8, a prescribed stretch with the sides free) and `bk_three_field_wedges`
(penta6, under a nodal force and a body force) of references/small_problems,
and `bk_hgo_three_field` (hex8 with the augmented Lagrangian): its run, its
multipliers over a retried step, and its refused gradient.
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.assembly.system import State
from febio_warp.elements.three_field_domain import ThreeFieldDomain
from febio_warp.io import read_feb
from febio_warp.solvers.linear.warp_linear import dense

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
BULK = 100.0  # k of the inputs
SHAPES = {
    "hex8": (
        "bk_three_field_penalty",
        [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
    ),
    "penta6": ("bk_three_field_wedges", [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1)]),
}


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def pressure(J):
    """U'(J) = k (J - 1 / J) / 2: the volumetric energy FEBio's
    Holzapfel-Gasser-Ogden material chooses for itself, `pressure_model` 3,
    U = k ((J^2 - 1) / 2 - ln J) / 2 (FEHolzapfelGasserOgden's constructor)."""
    return 0.5 * BULK * (J - 1.0 / J)


class OneElement:
    """One element of the given shape on nodes of its own, moved a little
    off the regular shape, with the material of the inputs and nothing
    constrained."""

    def __init__(self, shape):
        case, corners = SHAPES[shape]
        _, model = load(case)
        self.X = np.array(corners, dtype=float)
        self.X += 0.1 * np.random.default_rng(0).uniform(-1, 1, size=self.X.shape)
        self.count = len(self.X)
        model.mesh.nodes[: self.count] = self.X
        block = model.mesh.blocks[0]
        block.connectivity = np.arange(self.count, dtype=np.int32)[None]
        block.ids = block.ids[:1]
        model.boundary.clear()
        model.loads.clear()
        self.system = build_system(model, device=DEVICE)
        self.term = self.system.terms[0]
        self.entries = self.system.fields.entries_of("displacement", np.arange(self.count))

    def at(self, u_nodes):
        u = np.zeros((self.system.n, 3))
        u[self.entries] = u_nodes
        state = State(0.0, wp.array(u, dtype=wp.vec3d, device=DEVICE))
        self.system.update(state)
        return state


class OneHexTests(unittest.TestCase):
    def setUp(self):
        self.one = OneElement("hex8")

    def test_it_is_the_three_field_domain(self):
        term = self.one.term
        self.assertIsInstance(term, ThreeFieldDomain)
        self.assertEqual((term.febio_type, term.element, term.nodes), ("three-field-solid", "hex8", 8))

    def test_dilatation_and_pressure_of_a_homogeneous_deformation(self):
        """u = (F - 1) X: the volume ratio of the element is det F, the
        pressure is U'(J) (see `pressure`), and the mean stress at every
        point is that pressure, the rest of the stress being deviatoric."""
        F = np.eye(3) + np.array([[0.10, 0.05, -0.03], [0.02, -0.08, 0.04], [-0.06, 0.03, 0.12]])
        J = np.linalg.det(F)
        self.one.at(self.one.X @ F.T - self.one.X)
        term = self.one.term
        np.testing.assert_allclose(term.plot("average dilatation"), [J], rtol=1e-13)
        np.testing.assert_allclose(term.plot("pressure"), [pressure(J)], rtol=1e-11)
        sigma = term.plot("stress")[0]
        np.testing.assert_allclose(np.trace(sigma, axis1=1, axis2=2) / 3.0, pressure(J), rtol=1e-11)
        # The same stress at the eight points, and not a pressure alone.
        np.testing.assert_allclose(sigma, np.broadcast_to(sigma[0], sigma.shape), atol=1e-11)
        self.assertGreater(abs(sigma[0] - np.trace(sigma[0]) / 3.0 * np.eye(3)).max(), 1e-3)

    def test_one_pressure_for_the_element_when_the_deformation_varies(self):
        """A deformation that is not homogeneous: the volume ratio is that
        of the whole element, by its integration rule, and every point has
        the pressure of the element as its mean stress, whatever its own
        volume ratio."""
        u = 0.05 * np.random.default_rng(2).normal(size=(8, 3))
        term = self.one.term
        self.one.at(np.zeros((8, 3)))
        reference = term.w.numpy()[0].copy()  # det J0 times the weight, per point
        self.one.at(u)
        current = term.w.numpy()[0].copy()
        eJ = current.sum() / reference.sum()
        np.testing.assert_allclose(term.plot("average dilatation"), [eJ], rtol=1e-13)
        sigma = term.plot("stress")[0]
        np.testing.assert_allclose(np.trace(sigma, axis1=1, axis2=2) / 3.0, pressure(eJ), rtol=1e-10)
        # The points do differ in their own volume ratio.
        self.assertGreater((current / reference).max() - (current / reference).min(), 1e-3)

    def test_inverted_element_is_reported(self):
        from febio_warp.materials.status import NEGATIVE_JACOBIAN

        u = np.zeros((8, 3))
        u[4:, 2] = -1.5  # the top face pushed through the bottom one
        u_all = np.zeros((self.one.system.n, 3))
        u_all[self.one.entries] = u
        state = State(0.0, wp.array(u_all, dtype=wp.vec3d, device=DEVICE))
        self.assertEqual(self.one.term.update(state), NEGATIVE_JACOBIAN)


class TangentTests(unittest.TestCase):
    def test_tangent_is_minus_the_derivative_of_the_residual(self):
        """The material, geometric and dilatational parts together are the
        exact derivative of the internal force (decision E5 of the note).
        Without the dilatational part the difference is of the order of the
        bulk modulus, which the last line holds. Also with a multiplier
        Lk of the augmented Lagrangian."""
        for shape, Lk in [(shape, Lk) for shape in SHAPES for Lk in (0.0, 30.0)]:
            with self.subTest(shape, Lk=Lk):
                one = OneElement(shape)
                # A multiplier of the augmented Lagrangian: its part of the
                # pressure, Lk / eJ, and of the stiffness, -Lk / eJ^2.
                one.term.set_augmentation(Lk != 0.0)
                one.term.Lk.assign([Lk])
                n = one.count
                u = 0.03 * np.random.default_rng(1).normal(size=(n, 3))
                one.system.tangent(one.at(u), exact=True)
                K = dense(one.system.matrix())
                h = 1e-6
                fd = np.zeros_like(K)
                for a in range(n):
                    for c in range(3):
                        du = np.zeros((n, 3))
                        du[a, c] = h
                        Rp = one.system.residual(one.at(u + du)).numpy().reshape(-1)
                        Rm = one.system.residual(one.at(u - du)).numpy().reshape(-1)
                        fd[:, 3 * one.entries[a] + c] = -(Rp - Rm) / (2 * h)
                used = np.repeat(np.isin(np.arange(one.system.n), one.entries), 3)
                np.testing.assert_allclose(K[:, used], fd[:, used], atol=1e-7 * abs(K).max())
                np.testing.assert_allclose(K, K.T, atol=1e-11 * abs(K).max())
                self.assertGreater(abs(K).max(), 0.1 * BULK * 0.01)


class CoverageTests(unittest.TestCase):
    def test_both_inputs_are_supported_as_three_field(self):
        for case, shape in (("bk_three_field_penalty", "hex8"), ("bk_three_field_wedges", "penta6")):
            with self.subTest(case):
                report = inspect_model(load(case)[1])
                self.assertTrue(report.runnable, msg=report.table())
                self.assertIn(f"three-field-solid, {shape}", [e.febio_name for e in report.entries])

    def test_augmented_lagrangian_is_supported(self):
        """`bk_hgo_three_field` has `laugon` 1 on its domain, with `atol`,
        `minaug` and `maxaug`: all four are reported as built."""
        report = inspect_model(load("bk_hgo_three_field")[1])
        self.assertTrue(report.runnable, msg=report.table())
        names = [e.febio_name for e in report.entries]
        for setting in ("laugon", "atol", "minaug", "maxaug"):
            self.assertIn(setting, names)


class MaterialPointInputTests(unittest.TestCase):
    def test_stress_of_the_three_uncoupled_material_point_inputs(self):
        """The `mp_hgo_uncoupled_*` inputs are one hex8 that FEBio runs as
        three-field, under a prescribed deformation gradient. Here the
        element is put at each logged deformation gradient, u = (F - 1) X,
        and its stress compared with FEBio's log, to 1e-8 of the largest
        value (measured 1.3e-9: the log has twelve digits of F, and the
        bulk modulus multiplies what is lost of the volume ratio). (`prescribed deformation` itself is a separate change; the
        condition is taken out and the displacements set directly.)"""
        for case in ("mp_hgo_uncoupled_biaxial", "mp_hgo_uncoupled_general", "mp_hgo_uncoupled_rotated_general"):
            with self.subTest(case):
                ref, model = load(case)
                model.boundary.clear()
                system = build_system(model, device=DEVICE)
                term = system.terms[0]
                self.assertIsInstance(term, ThreeFieldDomain)
                records = {rec["data"][0]: np.array(rec["values"]) for rec in ref["records"]}
                gradients = records["Fxx"].reshape(-1, 3, 3)
                logged = records["sx"].reshape(len(gradients), -1)[:, :6]
                X = model.mesh.nodes
                entries = system.fields.entries_of("displacement", np.arange(len(X)))
                mine = []
                for F in gradients:
                    u = np.zeros((system.n, 3))
                    u[entries] = X @ F.T - X
                    system.update(State(0.0, wp.array(u, dtype=wp.vec3d, device=DEVICE)))
                    sigma = term.plot("stress")[0]
                    np.testing.assert_allclose(
                        sigma, np.broadcast_to(sigma[0], sigma.shape), atol=1e-9 * abs(logged).max()
                    )
                    mine.append([sigma[0][i, j] for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))])
                self.assertGreater(abs(logged).max(), 1e-3)
                np.testing.assert_allclose(np.array(mine), logged, rtol=0, atol=1e-8 * abs(logged).max())


class FebioAgreementTests(unittest.TestCase):
    """FEBio 4.13.0 at e4df3f8. Tolerances are of the largest value of the
    record; measured 8e-11 or better on CPU and on a Tesla P100."""

    def run_case(self, case):
        ref, model = load(case)
        results = run(build_system(model, device=DEVICE))
        records = {rec["data"][0]: np.array(rec["values"]) for rec in ref["records"]}
        return results, records

    def close(self, mine, logged, tolerance):
        self.assertGreater(abs(logged).max(), 1e-3)
        np.testing.assert_allclose(mine, logged, rtol=0, atol=tolerance * abs(logged).max())

    def test_hex8_block_stretched_with_free_sides(self):
        """Displacement, reaction force and stress at every state. The
        sides are free, so the lateral contraction is set by the element's
        pressure against the deviatoric stress. FEBio takes 47 iterations;
        the count here is within one of it (a convergence test met at its
        threshold with a bulk modulus 1e4 times the shear modulus)."""
        results, records = self.run_case("bk_three_field_penalty")
        u = np.stack([s.displacement for s in results.states])
        self.close(u, records["ux"][..., :3], 1e-8)
        R = np.stack([s.reaction_force for s in results.states])[..., 0]
        self.close(R, records["ux"][..., 3], 1e-8)
        stress = np.stack([s.stress["Part1"] for s in results.states])
        logged = records["sx"]
        self.close(stress.reshape(logged.shape[0], logged.shape[1], -1)[..., :6], logged[..., :6], 1e-8)
        self.assertLessEqual(abs(sum(s.iterations for s in results.states) - 47), 1)

    def test_augmented_lagrangian(self):
        """`bk_hgo_three_field`: the block stretched with the sides free and
        `laugon` 1, `atol` 0.01. Displacement, reaction force and stress at
        every state (measured 2e-12 on CPU), and FEBio's 64 iterations: two
        augmentations in each of the ten steps (FEBio 4.13.0 at e4df3f8,
        Pardiso; the stored record is of the skyline build at 552138d). The
        count is held to within one, as in the penalty case: a P100 took 63,
        a convergence test met at its threshold. The multipliers pull every
        element's volume back towards its reference."""
        results, records = self.run_case("bk_hgo_three_field")
        self.close(np.stack([s.displacement for s in results.states]), records["ux"][..., :3], 1e-8)
        R = np.stack([s.reaction_force for s in results.states])[..., 0]
        self.close(R, records["ux"][..., 3], 1e-8)
        stress = np.stack([s.stress["Part1"] for s in results.states])
        logged = records["sx"]
        self.close(stress.reshape(logged.shape[0], logged.shape[1], -1)[..., :6], logged[..., :6], 1e-8)
        self.assertLessEqual(abs(sum(s.iterations for s in results.states) - 64), 1)

    def test_penta6_block_under_a_nodal_force_and_a_body_force(self):
        """Displacement and stress at every state, every node above the
        base free."""
        results, records = self.run_case("bk_three_field_wedges")
        self.close(np.stack([s.displacement for s in results.states]), records["ux"], 1e-8)
        stress = np.stack([s.stress["Part1"] for s in results.states])
        self.close(stress.reshape(records["sx"].shape), records["sx"], 1e-8)


class AugmentationTests(unittest.TestCase):
    def test_only_with_laugon_is_it_an_augmentation(self):
        """With `laugon` 0 (FEBio's default) Newton leaves the domain out of
        the augmentations, as FEBio enters DoAugmentations only for a domain
        with it on."""
        from febio_warp.solvers.nonlinear.newton import _augments

        term = OneElement("hex8").term
        self.assertFalse(_augments(term))
        term.set_augmentation(True)
        self.assertTrue(_augments(term))

    def test_augment_rollback_and_restart(self):
        """Augmentations of a compressed hex8 at one state, `atol` 0.01 and
        `maxaug` 2: the first takes Lk from 0 to k ln(eJ) and is not
        converged; the second doubles it, a change of the norm of 1/2, and
        is not converged either; the third is, by `maxaug`, and leaves Lk.
        The pressure is then Lk / eJ + U'(eJ). A rollback, and the start of
        a time step, restore the committed Lk; a restart record carries it."""
        one = OneElement("hex8")
        term = one.term
        term.set_augmentation(True, atol=0.01, minaug=0, maxaug=2)
        X = one.X
        u = np.zeros((one.system.n, 3))
        u[one.entries] = -0.05 * (X - X.mean(axis=0))
        state = State(0.0, wp.array(u, dtype=wp.vec3d, device=DEVICE))
        one.system.update(state)
        lnJ = np.log(term.eJ.numpy()[0])
        self.assertLess(lnJ, -0.1)
        self.assertFalse(term.augment(state, 0))
        np.testing.assert_allclose(term.Lk.numpy(), [BULK * lnJ], rtol=1e-14)
        self.assertFalse(term.augment(state, 1))
        np.testing.assert_allclose(term.Lk.numpy(), [2 * BULK * lnJ], rtol=1e-14)
        self.assertTrue(term.augment(state, 2))
        np.testing.assert_allclose(term.Lk.numpy(), [2 * BULK * lnJ], rtol=1e-14)
        one.system.update(state)
        np.testing.assert_allclose(term.ep.numpy(), [2 * BULK * lnJ / np.exp(lnJ) + pressure(np.exp(lnJ))], rtol=1e-12)
        term.commit(None)
        term.Lk.assign([5.0])
        term.rollback()
        np.testing.assert_allclose(term.Lk.numpy(), [2 * BULK * lnJ], rtol=1e-14)
        term.Lk.assign([5.0])
        term.begin_time_step()  # a retry after a failure of any kind
        np.testing.assert_allclose(term.Lk.numpy(), [2 * BULK * lnJ], rtol=1e-14)
        data = term.restart_data()
        term.set_restart_data(None, state)
        self.assertEqual(float(term.Lk.numpy()[0]), 0.0)
        term.set_restart_data(data, state)
        np.testing.assert_allclose(term.Lk.numpy(), [2 * BULK * lnJ], rtol=1e-14)

    def test_gradient_is_refused(self):
        """The multipliers depend on every augmentation before, which the
        sweep does not follow."""
        from febio_warp.sensitivity.adjoint import adjoint_solve

        _, model = load("bk_hgo_three_field")
        system = build_system(model, device=DEVICE)
        state = State(0.0, wp.zeros(system.n, dtype=wp.vec3d, device=DEVICE))
        with self.assertRaisesRegex(NotImplementedError, "augmented Lagrangian"):
            adjoint_solve(system, state, np.zeros((system.n, 3)))


class GradientTests(unittest.TestCase):
    def test_adjoint_gradient_matches_finite_differences(self):
        """Every parameter of the system on the wedge block (the material
        parameters, the bulk modulus among them, and the loads) against
        central differences."""
        from febio_warp.sensitivity.check import check_parameter_gradients

        _, model = load("bk_three_field_wedges")
        model.steps[0].control.child("solver").set("dtol", 1e-11)
        system = build_system(model, device=DEVICE)
        node = system.n - 1  # a node of the top face

        def output(u):
            dJ = np.zeros_like(u)
            dJ[node] = 1.0
            return float(u[node].sum()), dJ

        # Six entries per array: the material's are c, k1, k2, kappa, gamma
        # and the bulk modulus k.
        rows = check_parameter_gradients(system, output, rel_step=1e-4, entries=6)
        self.assertIn(("Part1.material", (0, 5)), [(r.parameter, tuple(r.index)) for r in rows])
        largest = max(abs(r.finite_difference) for r in rows)
        self.assertGreater(largest, 1e-6)
        for r in rows:
            self.assertLess(abs(r.adjoint - r.finite_difference), 1e-5 * largest, msg=f"{r.parameter}{r.index}")


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
