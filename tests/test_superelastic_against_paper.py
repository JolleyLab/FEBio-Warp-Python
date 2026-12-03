# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The uniaxial superelastic law (materials/models/nitinol.py) beside its
source: Auricchio and Taylor, "Shape-memory alloys: modelling and numerical
simulations of the finite-strain superelastic behavior", Comput. Methods
Appl. Mech. Engrg. 143 (1997) 175-194, doi:10.1016/s0045-7825(96)01147-4.
Equation numbers below are the paper's.

FEBio counterpart: none.

What is checked is the linear flow rule in uniaxial tension at one
temperature with alpha = 0 (no pressure dependence), which is what the law
here has. With F = |sigma| (sqrt(2/3) + alpha) for uniaxial stress
((3), (12)) and C T = 0, the factor sqrt(2/3) + alpha drops out of the
ratios of (10) and (19), and the paper's time-discrete equations (52) and
(53) become

    (sigma - s_AS_f) lam + (1 - xi) (sigma - sigma_n) = 0      A -> S
    (sigma - s_SA_f) lam - xi (sigma - sigma_n) = 0            S -> A

with lam = xi - xi_n (47) and xi at the new time. The stress is (38) with
the uniaxial transformation strain of (46): tau = E (e - eps_L xi), e the
logarithmic strain.

Checked: the update satisfies those two equations where the step starts
on the plateau; where the step enters the plateau, with sigma_n replaced
by the start stress (the paper's rule is active only past it, (11) and
(20); how its algorithm treats the entry is in its reference [3], which
was not read); the conditions (11) and (20); and the paper's own
constants for the linear model (section 5.1), where the strains at which
the transformations start and finish follow from the equations.

Not in that law, and in the paper: alpha (0.15 there), so tension and
compression differ; the exponential rule; the three-dimensional form and
the reorientation of martensite.

The second law, with two moduli and alpha (`NITINOL_SUPERELASTIC_TWO_MODULI`),
beside its two sources:

    AS97   Auricchio and Sacco, Int. J. Non-Linear Mech. 32 (1997)
           1101-1114, doi:10.1016/s0020-7462(96)00130-8: its discrete
           equations (24) and (25) with the Reuss modulus (21) and the
           strain relation (5), (6), (28), on the constants of its section
           4.1 (the NDC wire); its tables 1 and 2 for the complete
           transformations
    ATL97  Auricchio, Taylor and Lubliner, Comput. Methods Appl. Mech.
           Engrg. 146 (1997) 281-312, doi:10.1016/s0045-7825(96)01232-7:
           the ratio of the start stresses in compression and tension that
           its loading function gives, and its (82), which returns alpha
           from them

and without a source: that it is the first law for equal moduli and alpha
zero, that a step of any size gives the same state, that the tangent is the
derivative of the stress, and tape gradients through a path.
"""

import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.materials.models.nitinol import NITINOL_SUPERELASTIC_TWO_MODULI as TWO
from febio_warp.materials.models.nitinol import NITINOL_SUPERELASTIC_UNIAXIAL as LAW
from febio_warp.materials.models.nitinol import asymmetry_from_alpha
from febio_warp.materials.uniaxial import integrate, make_update_kernel

#: Section 5.1 of the paper, linear model: E, the uniaxial transformation
#: strain, and the four stresses (MPa).
PAPER = dict(E=60000.0, eps_L=0.075, s_AM_s=520.0, s_AM_f=600.0, s_MA_s=300.0, s_MA_f=200.0)


def run(path):
    """Stress, fraction and committed |stress| along a strain path that
    starts from virgin material."""
    stress, _, state = integrate(LAW, np.asarray(path, dtype=np.float64), PAPER, device=DEVICE)
    return stress[:, 0], state[:, 0, 0], state[:, 0, 1]


class DiscreteEquations(unittest.TestCase):
    def test_forward_steps_on_the_plateau_satisfy_equation_52(self):
        """Steps of several sizes from a state on the upper plateau."""
        on_plateau = 0.03
        for step in (1e-4, 3e-3, 2e-2):
            with self.subTest(step=step):
                stress, xi, _ = run([on_plateau, on_plateau + step])
                (sigma_n, sigma), (xi_n, xi_new) = stress, xi
                self.assertTrue(PAPER["s_AM_s"] < sigma_n < sigma < PAPER["s_AM_f"])
                lam = xi_new - xi_n
                residual = (sigma - PAPER["s_AM_f"]) * lam + (1.0 - xi_new) * (sigma - sigma_n)
                self.assertLess(abs(residual), 1e-12 * PAPER["s_AM_f"])
                # (38) with (46): the stress from the strain and the fraction.
                np.testing.assert_allclose(
                    sigma, PAPER["E"] * (on_plateau + step - PAPER["eps_L"] * xi_new), rtol=1e-13
                )

    def test_reverse_steps_on_the_plateau_satisfy_equation_53(self):
        """Loaded to full martensite, unloaded onto the lower plateau, then
        steps of several sizes along it."""
        on_plateau = 0.03
        for step in (1e-4, 3e-3, 1e-2):
            with self.subTest(step=step):
                stress, xi, _ = run([0.1, on_plateau, on_plateau - step])
                sigma_n, sigma, xi_n, xi_new = stress[1], stress[2], xi[1], xi[2]
                self.assertEqual(xi[0], 1.0)
                self.assertTrue(PAPER["s_MA_f"] < sigma < sigma_n < PAPER["s_MA_s"])
                lam = xi_new - xi_n
                residual = (sigma - PAPER["s_MA_f"]) * lam - xi_new * (sigma - sigma_n)
                self.assertLess(abs(residual), 1e-12 * PAPER["s_MA_s"])

    def test_a_step_that_enters_the_plateau_counts_from_the_start_stress(self):
        """From below the start stress to the plateau in one step: (52)
        with sigma_n replaced by s_AM_s, so the result does not depend on
        where below the start the step began."""
        target = 0.03
        ends = []
        for before in (0.0, 0.004, 0.008):
            stress, xi, _ = run([before, target])
            self.assertLess(stress[0], PAPER["s_AM_s"])
            lam = xi[1] - xi[0]
            residual = (stress[1] - PAPER["s_AM_f"]) * lam + (1.0 - xi[1]) * (stress[1] - PAPER["s_AM_s"])
            self.assertLess(abs(residual), 1e-12 * PAPER["s_AM_f"])
            ends.append((stress[1], xi[1]))
        np.testing.assert_allclose(ends, [ends[0]] * 3, rtol=1e-13)


class ActivationConditions(unittest.TestCase):
    """(11) and (20): a transformation runs only between its start and
    finish stresses, and only while the stress moves the right way."""

    def test_no_forward_transformation_below_the_start_or_while_unloading(self):
        _, xi, _ = run([0.004, 0.0086])  # 516 MPa: below 520
        np.testing.assert_array_equal(xi, 0.0)
        stress, xi, _ = run([0.03, 0.0299])  # on the plateau, then the stress falls
        self.assertGreater(stress[1], PAPER["s_AM_s"])
        self.assertEqual(xi[1], xi[0])

    def test_no_reverse_transformation_above_its_start_or_while_loading(self):
        stress, xi, _ = run([0.1, 0.0805])  # 330 MPa: above 300
        self.assertGreater(stress[1], PAPER["s_MA_s"])
        np.testing.assert_array_equal(xi, 1.0)
        stress, xi, _ = run([0.1, 0.03, 0.0305])  # on the lower plateau, then the stress rises
        self.assertLess(stress[2], PAPER["s_MA_s"])
        self.assertEqual(xi[2], xi[1])


class ThePapersConstants(unittest.TestCase):
    def test_where_the_transformations_start_and_finish(self):
        """With the constants of section 5.1: the forward transformation
        from a strain of 520 / E to 600 / E + 7.5 %, where the fraction
        reaches 1; the reverse one from 300 / E + 7.5 % to 200 / E."""
        E, eps_L = PAPER["E"], PAPER["eps_L"]
        start_f, end_f = PAPER["s_AM_s"] / E, PAPER["s_AM_f"] / E + eps_L
        start_r, end_r = PAPER["s_MA_s"] / E + eps_L, PAPER["s_MA_f"] / E
        self.assertAlmostEqual(end_f, 0.085)
        path = [start_f * 0.999, 0.5 * (start_f + end_f), end_f * 0.9999, end_f * 1.0001]
        path += [start_r * 1.0001, 0.5 * (start_r + end_r), end_r * 1.001, end_r * 0.999, 0.0]
        stress, xi, _ = run(path)
        self.assertEqual(xi[0], 0.0)
        self.assertTrue(0.0 < xi[1] < xi[2] < 1.0)
        self.assertEqual(xi[3], 1.0)
        np.testing.assert_allclose(stress[3], PAPER["s_AM_f"], rtol=1e-3)
        self.assertEqual(xi[4], 1.0)
        np.testing.assert_allclose(stress[4], PAPER["s_MA_s"], rtol=2e-3)
        self.assertTrue(0.0 < xi[5] < 1.0)
        self.assertTrue(0.0 < xi[6] < 1e-2)
        self.assertEqual(xi[7], 0.0)
        np.testing.assert_allclose(stress[7], PAPER["s_MA_f"], rtol=2e-3)
        self.assertEqual(stress[8], 0.0)
        # Along each plateau the fraction is linear in the stress, as the
        # linear rule integrates: (1 - xi) / (s_f - sigma) is constant.
        ratio = (1.0 - xi[1:3]) / (PAPER["s_AM_f"] - stress[1:3])
        np.testing.assert_allclose(ratio, 1.0 / (PAPER["s_AM_f"] - PAPER["s_AM_s"]), rtol=1e-8)


#: AS97, section 4.1: the NDC wire (MPa).
NDC = dict(
    E_A=60000.0,
    E_S=7500.0,
    eps_L=0.08,
    s_AM_s=520.0,
    s_AM_f=600.0,
    s_MA_s=240.0,
    s_MA_f=200.0,
    r_stress=1.0,
    r_strain=1.0,
)


def run_two(path, params=NDC):
    stress, tangent, state = integrate(TWO, np.asarray(path, dtype=np.float64), params, device=DEVICE)
    return stress[:, 0], state[:, 0, 0], tangent[:, 0]


def reuss(xi, params=NDC):
    """AS97 (21)."""
    return 1.0 / ((1.0 - xi) / params["E_A"] + xi / params["E_S"])


class TwoModuliDiscreteEquations(unittest.TestCase):
    def test_forward_steps_satisfy_equation_24(self):
        on_plateau = 0.03
        for step in (1e-4, 5e-3, 4e-2):
            with self.subTest(step=step):
                strain = on_plateau + step
                stress, xi, _ = run_two([on_plateau, strain])
                self.assertTrue(NDC["s_AM_s"] < stress[0] < stress[1] < NDC["s_AM_f"])
                lam = xi[1] - xi[0]
                residual = lam * (stress[1] - NDC["s_AM_f"]) + (1.0 - xi[1]) * (stress[1] - stress[0])
                self.assertLess(abs(residual), 1e-11 * NDC["s_AM_f"])
                # (5), (6) with (21): the stress from the strain and the fraction.
                np.testing.assert_allclose(stress[1], reuss(xi[1]) * (strain - NDC["eps_L"] * xi[1]), rtol=1e-12)

    def test_reverse_steps_satisfy_equation_25(self):
        """Loaded to full martensite (a strain of 17 %: 600 / E_S + 8 % is
        16 %), unloaded onto the lower plateau, then steps along it."""
        on_plateau = 0.06
        for step in (1e-4, 5e-3, 3e-2):
            with self.subTest(step=step):
                stress, xi, _ = run_two([0.17, on_plateau, on_plateau - step])
                self.assertEqual(xi[0], 1.0)
                self.assertTrue(NDC["s_MA_f"] < stress[2] < stress[1] < NDC["s_MA_s"])
                lam = xi[2] - xi[1]
                residual = lam * (stress[2] - NDC["s_MA_f"]) - xi[2] * (stress[2] - stress[1])
                self.assertLess(abs(residual), 1e-11 * NDC["s_MA_s"])

    def test_the_complete_transformations(self):
        """AS97, tables 1 and 2, second trial state: the stress with the
        fraction at 1 past the forward finish stress, or with it at 0 under
        the reverse finish stress, is the solution."""
        full = NDC["s_AM_f"] / NDC["E_S"] + NDC["eps_L"]
        stress, xi, tangent = run_two([full * 0.999, full * 1.001, NDC["s_MA_f"] / NDC["E_A"] * 0.999])
        self.assertLess(xi[0], 1.0)
        self.assertEqual((xi[1], tangent[1]), (1.0, NDC["E_S"]))
        np.testing.assert_allclose(stress[1], NDC["E_S"] * (full * 1.001 - NDC["eps_L"]), rtol=1e-13)
        self.assertEqual((xi[2], tangent[2]), (0.0, NDC["E_A"]))

    def test_a_step_of_any_size_gives_the_same_state(self):
        """Along each branch the fraction is linear in the stress, so one
        step and two hundred end in the same state: loading to a partial
        transformation, and unloading from the full one."""
        for path in (np.linspace(0.0, 0.1, 201), np.concatenate([[0.17], np.linspace(0.17, 0.05, 201)])):
            fine_stress, fine_xi, _ = run_two(path)
            coarse_stress, coarse_xi, _ = run_two([path[0], path[-1]])
            np.testing.assert_allclose(coarse_stress[-1], fine_stress[-1], rtol=1e-10)
            np.testing.assert_allclose(coarse_xi[-1], fine_xi[-1], rtol=1e-10)
            self.assertTrue(0.0 < fine_xi[-1] < 1.0)


class TwoModuliWithoutASource(unittest.TestCase):
    LOOP = np.concatenate([np.linspace(0.0, 0.1, 41), np.linspace(0.1, 0.0, 41)[1:]])

    def test_equal_moduli_and_no_alpha_is_the_first_law(self):
        equal = {
            **{k: v for k, v in PAPER.items() if k != "E"},
            "E_A": PAPER["E"],
            "E_S": PAPER["E"],
            "r_stress": 1.0,
            "r_strain": 1.0,
        }
        for path in (self.LOOP, -self.LOOP):
            one = integrate(LAW, path, PAPER, device=DEVICE)
            two = integrate(TWO, path, equal, device=DEVICE)
            for a, b in zip(one, two, strict=True):
                np.testing.assert_allclose(b, a, rtol=0, atol=1e-10 * abs(a).max())

    def test_the_tangent_is_the_derivative_of_the_stress(self):
        """At every state of a loop, against a central difference of the
        last strain of the path. The loop is chosen so that no state is on
        a switch."""
        _, _, tangent = run_two(self.LOOP)
        h = 1e-7
        for i in range(1, len(self.LOOP)):
            up, down = self.LOOP[: i + 1].copy(), self.LOOP[: i + 1].copy()
            up[-1] += h
            down[-1] -= h
            slope = (run_two(up)[0][-1] - run_two(down)[0][-1]) / (2.0 * h)
            np.testing.assert_allclose(tangent[i], slope, rtol=1e-5, err_msg=f"state {i}")

    def test_the_loop_closes(self):
        stress, xi, _ = run_two(self.LOOP)
        self.assertTrue(0.3 < xi.max() < 1.0)
        self.assertEqual((xi[-1], stress[-1]), (0.0, 0.0))

    def test_tape_gradients_through_a_path(self):
        """The last stress of a path that goes onto the upper plateau, back
        onto the lower one and up again, with respect to the nine
        parameters: reverse mode through three updates against central
        differences."""
        path = [0.05, 0.02, 0.03]
        names = TWO.param_names
        kernel = make_update_kernel(TWO)
        dev = dict(device=DEVICE)

        def last_stress(values, tape=None):
            params = wp.array([TWO.pack(**dict(zip(names, values, strict=True)))], dtype=TWO.param_vector(), **dev)
            params.requires_grad = True
            state = wp.zeros(1, dtype=TWO.state_vector(), requires_grad=True, **dev)
            stress = None
            for strain in path:
                stress = wp.zeros(1, dtype=wp.float64, requires_grad=True, **dev)
                tangent = wp.zeros(1, dtype=wp.float64, **dev)
                trial = wp.zeros(1, dtype=TWO.state_vector(), requires_grad=True, **dev)
                wp.launch(
                    kernel,
                    dim=1,
                    inputs=[wp.array([strain], dtype=wp.float64, **dev), wp.zeros(1, dtype=int, **dev), params, state],
                    outputs=[stress, tangent, trial],
                    **dev,
                )
                state = trial
            return stress, params

        base = np.array([NDC[name] for name in names])
        base[-2:] = (1.3, 0.8)  # the compression ratios, though the path is in tension
        tape = wp.Tape()
        with tape:
            stress, params = last_stress(base)
        tape.backward(grads={stress: wp.ones(1, dtype=wp.float64, **dev)})
        found = params.grad.numpy()[0]
        for i, name in enumerate(names):
            h = 1e-6 * max(abs(base[i]), 1e-2)
            up, down = base.copy(), base.copy()
            up[i] += h
            down[i] -= h
            expected = (last_stress(up)[0].numpy()[0] - last_stress(down)[0].numpy()[0]) / (2.0 * h)
            np.testing.assert_allclose(found[i], expected, rtol=1e-5, atol=1e-7 * abs(found).max(), err_msg=name)
        self.assertTrue(all(found[i] != 0.0 for i in range(7)))
        np.testing.assert_array_equal(found[7:], 0.0)  # tension only


class TensionAndCompression(unittest.TestCase):
    """ATL97: F = ||t|| + 3 alpha p, so in uniaxial compression the
    transformation stresses are those of tension times
    (sqrt(2/3) + alpha) / (sqrt(2/3) - alpha), and the transformation
    strain is divided by it."""

    ALPHA = 0.15  # the value of the papers' examples

    def with_alpha(self):
        r_stress, r_strain = asymmetry_from_alpha(self.ALPHA)
        return {**NDC, "r_stress": r_stress, "r_strain": r_strain}

    def test_separate_constants_in_compression(self):
        """The GAC wire of Auricchio and Sacco's beam paper (its tables 3
        and 5): in compression the stresses are twice those of tension and
        the transformation strain is 7 % against 10 %, which no alpha
        gives. Full martensite in each direction shows both."""
        gac = dict(E_A=47000.0, E_S=17000.0, eps_L=0.10, s_AM_s=350.0, s_AM_f=351.0, s_MA_s=126.0, s_MA_f=125.0)
        params = {**gac, "r_stress": 2.0, "r_strain": 0.7}
        for sign, start, strain in ((1.0, 350.0, 0.10), (-1.0, 700.0, 0.07)):
            path = sign * np.linspace(0.0, 0.3, 3001)
            stress, xi, _ = run_two(path, params)
            first = int(np.argmax(xi > 0.0))
            np.testing.assert_allclose(abs(stress[first]), start, rtol=5e-3)
            self.assertEqual(xi[-1], 1.0)
            np.testing.assert_allclose(0.3 - abs(stress[-1]) / gac["E_S"], strain, rtol=1e-12)

    def test_the_start_stresses_give_alpha_back_by_equation_82(self):
        params = self.with_alpha()
        ratio = (np.sqrt(2.0 / 3.0) + self.ALPHA) / (np.sqrt(2.0 / 3.0) - self.ALPHA)
        starts = {}
        for sign in (1.0, -1.0):
            path = sign * np.linspace(0.0, 0.03, 3001)
            stress, xi, _ = run_two(path, params)
            first = int(np.argmax(xi > 0.0))
            starts[sign] = abs(stress[first])
        tension, compression = starts[1.0], starts[-1.0]
        np.testing.assert_allclose(tension, NDC["s_AM_s"], rtol=2e-3)
        np.testing.assert_allclose(compression / tension, ratio, rtol=2e-3)
        alpha = np.sqrt(2.0 / 3.0) * (compression - tension) / (compression + tension)  # (82)
        np.testing.assert_allclose(alpha, self.ALPHA, rtol=1e-2)

    def test_the_transformation_strain_in_compression(self):
        """Full martensite in compression: the strain left after the
        elastic part is eps_L over the ratio."""
        params = self.with_alpha()
        ratio = (np.sqrt(2.0 / 3.0) + self.ALPHA) / (np.sqrt(2.0 / 3.0) - self.ALPHA)
        stress, xi, _ = run_two([-0.3], params)
        self.assertEqual(xi[0], 1.0)
        np.testing.assert_allclose(0.3 - abs(stress[0]) / NDC["E_S"], NDC["eps_L"] / ratio, rtol=1e-12)

    def test_without_alpha_compression_mirrors_tension(self):
        loop = TwoModuliWithoutASource.LOOP
        tension, compression = run_two(loop), run_two(-loop)
        np.testing.assert_allclose(compression[0], -tension[0], rtol=0, atol=1e-10 * abs(tension[0]).max())
        np.testing.assert_allclose(compression[1], tension[1], rtol=0, atol=1e-12)


class AycockRebeloCravenPoints(unittest.TestCase):
    """Aycock, Rebelo and Craven, "Method of exact solutions code
    verification of a superelastic constitutive model in a commercial
    finite element solver", Adv. Eng. Softw. 191 (2024) 103609,
    arXiv:2305.19191 (the arXiv text was read).

    Their exact solution is for a cube in uniaxial strain, one modulus, no
    asymmetry, loaded to a stretch of 1.1 and unloaded. Its scalar part is
    their (48), eps = q / (2 G) + (3/2) eps^L xi, with the fraction linear
    in the Mises stress q between the start and end stresses, (42), (43).
    That is the uniaxial law here with E = 2 G and a transformation strain
    of (3/2) eps^L, so the pairs (q, xi) of their table 2 and the strains
    of their table 5 are reference values for it. The stress components of
    the cube, which need the bulk modulus and the three-dimensional law,
    are for stage 6 of the nitinol note.

    Their table 4: G = 19 000 MPa, eps^L = 0.05, 370 and 410 MPa in
    loading, 160 and 120 MPa in unloading.
    """

    PARAMS = dict(E=38000.0, eps_L=0.075, s_AM_s=370.0, s_AM_f=410.0, s_MA_s=160.0, s_MA_f=120.0)
    #: (logarithmic strain, q, xi) at their points 1 to 4 (loading) and
    #: 5 to 7 (unloading), to the four digits the paper prints.
    POINTS = (
        (0.009737, 370.0, 0.0),
        (0.04776, 390.0, 0.5),
        (0.08579, 410.0, 1.0),
        (np.log(1.1), 771.8, 1.0),
        (0.07921, 160.0, 1.0),
        (0.04118, 140.0, 0.5),
        (0.003158, 120.0, 0.0),
    )

    def test_the_seven_points(self):
        strains = [point[0] for point in self.POINTS]
        for law, params in ((LAW, self.PARAMS), (TWO, self.two_moduli())):
            with self.subTest(law=law.name):
                stress, _, state = integrate(law, np.array(strains), params, device=DEVICE)
                for (_, q, xi), found_q, found_xi in zip(self.POINTS, stress[:, 0], state[:, 0, 0], strict=True):
                    # The strains are printed to four digits, and on a
                    # plateau the stress moves little with the strain.
                    np.testing.assert_allclose(found_q, q, rtol=2e-3)
                    np.testing.assert_allclose(found_xi, xi, atol=2e-3)

    def test_the_strains_follow_from_the_stresses(self):
        """Their (48) the other way: at the q and xi of each point, the
        strain, to the printed digits."""
        for strain, q, xi in self.POINTS:
            np.testing.assert_allclose(q / self.PARAMS["E"] + self.PARAMS["eps_L"] * xi, strain, rtol=5e-4)

    def two_moduli(self):
        rest = {k: v for k, v in self.PARAMS.items() if k != "E"}
        return {"E_A": self.PARAMS["E"], "E_S": self.PARAMS["E"], **rest, "r_stress": 1.0, "r_strain": 1.0}


class AuricchioSaccoBeamSection(unittest.TestCase):
    """Auricchio and Sacco, "A superelastic shape-memory-alloy beam model",
    J. Intell. Mater. Syst. Struct. 8 (1997) 489-501,
    doi:10.1177/1045389x9700800602 (read through a reader's report of it).

    Its section is the one here: plane sections, the uniaxial law at every
    point, the force and the moment summed over the section. Its first
    example (section 5.1, figure 2) is a rectangular section in pure
    bending: the GAC wire, h = 0.64 mm deep and b = 0.46 mm wide, with one
    modulus of 47 000 MPa, a transformation strain of 10 %, and plateaus
    without slope at 350 MPa (forward) and 125 MPa (reverse), the same in
    tension and compression, bent to a curvature of 0.5 / mm and back.

    The plateaus here need a slope, so the finish stresses are 1 MPa past
    the start ones. Reference values: where the transformation starts and
    the moment on the plateau follow from the profile of the stress (a
    linear core of half-depth sigma / (E chi) and a constant stress outside
    it); the peak and the unloading plateau are read from the paper's
    figure 2, so to two percent."""

    H, B = 0.64, 0.46
    GAC = dict(
        E_A=47000.0,
        E_S=47000.0,
        eps_L=0.10,
        s_AM_s=350.0,
        s_AM_f=351.0,
        s_MA_s=126.0,
        s_MA_f=125.0,
        r_stress=1.0,
        r_strain=1.0,
    )

    def moments(self, curvatures):
        from febio_warp.elements.fiber_beam_domain import section_rule

        xi, _, omega = section_rule("rectangular", 40)
        y = self.H / np.sqrt(12.0) * xi  # the rule has a unit second moment: I / A = h^2 / 12
        area = self.B * self.H * omega
        stress, _, _ = integrate(TWO, np.outer(curvatures, y), self.GAC, device=DEVICE)
        return (stress * area * y).sum(axis=1)

    def test_the_moment_of_a_rectangular_section_in_pure_bending(self):
        E, s = self.GAC["E_A"], self.GAC["s_AM_s"]
        start = 2.0 * s / (E * self.H)  # the outer fiber reaches the start stress
        up = np.linspace(0.0, 0.5, 201)
        down = np.linspace(0.5, 0.0, 201)[1:]
        moment = self.moments(np.concatenate([up, down]))
        loading, unloading = moment[:201], moment[201:]
        at = lambda curvature, branch, grid: float(np.interp(curvature, grid, branch))
        # Elastic to the start of the transformation: M = sigma b h^2 / 6 there.
        np.testing.assert_allclose(at(start, loading, up), s * self.B * self.H**2 / 6.0, rtol=5e-3)
        # On the plateau: b sigma (h^2 / 4 - y1^2 / 3), y1 = sigma / (E chi).
        for curvature in (0.1, 0.2, 0.3):
            core = s / (E * curvature)
            expected = self.B * s * (self.H**2 / 4.0 - core**2 / 3.0)
            np.testing.assert_allclose(at(curvature, loading, up), expected, rtol=1e-2)
        # Read from figure 2: the peak, and the plateau on the way back.
        np.testing.assert_allclose(loading[-1], 50.5, rtol=2e-2)
        np.testing.assert_allclose(at(0.2, unloading[::-1], down[::-1]), 5.9, rtol=3e-2)
        np.testing.assert_allclose(unloading[-1], 0.0, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
