# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A beam with a fiber-integrated section and a uniaxial law
(elements/fiber_beam_domain.py; the material "superelastic beam").

FEBio counterpart: none for the section. The element is FEBio's
`linear-beam`. With the law in its linear range the part is FEBio's beam,
and that is tested here against this code's `linear-beam` on the two beam
inputs that are held against FEBio (tests/test_beam_febio.py): the section
"reduces" to FEBio's.

Unverified against FEBio beyond that; consistency checks only:

    the section rule    its area and second moments are those asked for,
                        with no first or product moment, for any size
    the tangent         the stiffness of an element whose section is partly
                        transformed, with an axial force, against central
                        differences of the residual in the increment of an
                        iterate: the coupling of the axial force to the
                        curvatures is in it
    pure bending        a cantilever of three-node elements turned at its
                        tip and turned back: the moment against the same
                        law integrated over the same fibers along the
                        curvature history, and against a much finer rule;
                        the loop closes. With FEBio's two-node element the
                        same on a fine mesh only: its shear in bending
                        (which FEBio's beam has too) moves the moment of a
                        superelastic section, by an amount that falls with
                        the square of the element length
    history             a restart from the middle of the unloading
"""

import pathlib
import re
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)
from test_beam import apply, array, residual_of

from febio_warp.analysis.choices import FEBIO_4_13
from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.assembly.system import State
from febio_warp.elements.beam_domain import POINTS
from febio_warp.elements.fiber_beam_domain import SHAPES, FiberBeamDomain, section_rule
from febio_warp.io import read_feb_string
from febio_warp.materials.discrete import SUPERELASTIC_BEAM
from febio_warp.materials.models.nitinol import NITINOL_SUPERELASTIC_TWO_MODULI as LAW
from febio_warp.materials.uniaxial import integrate

INPUTS = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems" / "inputs"

#: A wire of radius 0.25 (mm): area and second moment of a disc.
RADIUS = 0.25
AREA, INERTIA = np.pi * RADIUS**2, np.pi * RADIUS**4 / 4.0
#: Made-up constants (MPa): not those of an alloy.
WIRE = dict(E_A=50000.0, E_S=30000.0, eps_L=0.05, s_AM_s=400.0, s_AM_f=500.0, s_MA_s=250.0, s_MA_f=150.0, alpha=0.0)
LENGTH = 10.0


def law_children(**values):
    names = {"E_A": "E", "E_S": "E_martensite"}
    return "".join(f"<{names.get(k, k)}>{v!r}</{names.get(k, k)}>" for k, v in values.items() if v is not None)


def cantilever(turn=1.6, elements=4, shape="round", points=4, steps=40, element="line3", **changes):
    """A wire along x, clamped at x = 0, its tip turned about z by `turn`
    and back: pure bending, with a curvature of turn / LENGTH throughout.
    The other two rotation components of the tip are held: FEBio's beam
    takes a prescribed rotation at a node only when all three of its
    rotation components are constrained (elements/beam_domain.py).

    Three-node elements unless asked: with two Gauss points they bend with
    no shear. FEBio's two-node element has a shear strain at its Gauss
    points in bending (the rotation varies along it and the tangent does
    not), of the order of the angle the element turns through; it cancels
    in the nodal forces but leaves an axial strain of second order, which a
    linear section does not feel in its moment and a superelastic one
    does (`test_two_node_elements_need_a_finer_mesh`).

    Forty time steps: with twenty, Newton's iteration does not converge
    in one step of the unloading, where many fibers leave the lower plateau
    at once (the tangent of the law has a corner at every switch). FEBio's
    time stepper would cut such a step; these inputs have none."""
    per = 2 if element == "line3" else 1  # node intervals of an element
    count = per * elements + 1
    nodes = "".join(f'<node id="{i + 1}">{LENGTH * i / (count - 1)!r},0,0</node>' for i in range(count))
    if element == "line3":
        # FEBio's order: the two ends, then the middle.
        elems = "".join(f'<elem id="{i + 1}">{2 * i + 1},{2 * i + 3},{2 * i + 2}</elem>' for i in range(elements))
    else:
        elems = "".join(f'<elem id="{i + 1}">{i + 1},{i + 2}</elem>' for i in range(elements))
    law = law_children(**{**WIRE, **changes})
    return f"""<?xml version="1.0"?>
<febio_spec version="4.0">
<Module type="solid"/>
<Control><analysis>STATIC</analysis><time_steps>{steps}</time_steps><step_size>{1.0 / steps!r}</step_size>
<solver type="solid"><symmetric_stiffness>non-symmetric</symmetric_stiffness><max_refs>25</max_refs>
<dtol>1e-10</dtol><etol>1e-16</etol><rtol>0</rtol><lstol>0.9</lstol>
<qn_method type="BFGS"><max_ups>0</max_ups></qn_method></solver></Control>
<Material><material id="1" name="wire" type="{SUPERELASTIC_BEAM}"><density>6.5e-9</density>
<G>19000.0</G><A>{AREA!r}</A><A1>{AREA!r}</A1><A2>{AREA!r}</A2><I1>{INERTIA!r}</I1><I2>{INERTIA!r}</I2>
<section>{shape}</section><section_points>{points}</section_points>{law}</material></Material>
<Mesh><Nodes name="N">{nodes}</Nodes>
<Elements type="{element}" name="Wire">{elems}</Elements>
<NodeSet name="clamped">1</NodeSet><NodeSet name="tip">{count}</NodeSet></Mesh>
<MeshDomains><BeamDomain name="Wire" mat="wire" type="linear-beam"/></MeshDomains>
<Boundary>
<bc name="hold" node_set="clamped" type="zero displacement"><x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof></bc>
<bc name="clamp" node_set="clamped" type="zero rotation"><u_dof>1</u_dof><v_dof>1</v_dof><w_dof>1</w_dof></bc>
<bc name="plane" node_set="tip" type="zero rotation"><u_dof>1</u_dof><v_dof>1</v_dof><w_dof>0</w_dof></bc>
<bc name="turn" node_set="tip" type="prescribed rotation"><dof>w</dof><value lc="1">{turn!r}</value>
<relative>0</relative></bc>
</Boundary>
<LoadData><load_controller id="1" type="loadcurve"><interpolate>LINEAR</interpolate><extend>CONSTANT</extend>
<points><pt>0,0</pt><pt>0.5,1</pt><pt>1,0</pt></points></load_controller></LoadData>
</febio_spec>"""


def moment_from_the_law(domain, curvatures, y1=None, area=None):
    """The bending moment about E2 of a section whose curvature about E2
    goes through `curvatures`: the law integrated fiber by fiber along the
    strain history -kappa y1, then summed (the module docstring of the
    domain). With the fibers of the domain, or with those given."""
    y1 = domain.fiber_y1 if y1 is None else y1
    area = domain.fiber_area if area is None else area
    path = -np.outer(curvatures, y1)
    params = dict(zip(LAW.param_names, domain.law_params.numpy()[0], strict=True))
    stress, _, state = integrate(LAW, path, params, device=DEVICE)
    return -(stress * area * y1).sum(axis=1), state[:, :, 0]


class SectionRule(unittest.TestCase):
    def test_its_moments(self):
        for shape in SHAPES:
            for count in (2, 3, 6):
                with self.subTest(shape=shape, count=count):
                    xi, eta, omega = section_rule(shape, count)
                    moments = [omega.sum(), (omega * xi * xi).sum(), (omega * eta * eta).sum()]
                    np.testing.assert_allclose(moments, 1.0, rtol=1e-13)
                    np.testing.assert_allclose(
                        [(omega * xi).sum(), (omega * eta).sum(), (omega * xi * eta).sum()], 0.0, atol=1e-14
                    )
                    self.assertTrue((omega > 0.0).all())

    def test_a_round_section_is_inside_its_radius(self):
        """Scaled to the area and second moment of a disc, the fibers of
        the round rule lie in that disc."""
        xi, eta, _ = section_rule("round", 5)
        radius = np.sqrt(INERTIA / AREA) * np.hypot(xi, eta)
        self.assertLess(radius.max(), RADIUS)
        self.assertGreater(radius.max(), 0.9 * RADIUS)

    def test_what_is_refused(self):
        with self.assertRaises(ValueError):
            section_rule("hexagonal", 3)
        # One point in each direction is at the middle: no second moment.
        with self.assertRaises(ValueError):
            section_rule("rectangular", 1)


class ReducesToFEBiosBeam(unittest.TestCase):
    """With start stresses that are never reached the law is linear with
    the E of the input, and the part is FEBio's `linear-beam`: the static
    cantilever in three dimensions with unequal I1 and I2, and the spun arm
    of the dynamic tests. Any section, any size: the rule has the A, I1 and
    I2 of the input exactly."""

    FAR = law_children(eps_L=0.05, s_AM_s=1e12, s_AM_f=2e12, s_MA_s=5e11, s_MA_f=1e11)

    def both(self, case, section):
        text = (INPUTS / f"{case}.feb").read_text()
        material = re.search(r'<material[^>]*type="linear-beam".*?</material>', text, re.S).group(0)
        fibers = material.replace('type="linear-beam"', f'type="{SUPERELASTIC_BEAM}"')
        fibers = fibers.replace("</material>", self.FAR + section + "</material>")
        ends = []
        for variant in (text, text.replace(material, fibers)):
            system = build_system(read_feb_string(variant), device=DEVICE, **FEBIO_4_13)
            _, states = run(system, keep_states=True)
            ends.append((system, np.array([s.u.numpy() for s in states])))
        return ends

    def test_the_static_cantilever(self):
        for section in ("", "<section>rectangular</section><section_points>2</section_points>"):
            with self.subTest(section=section):
                (_, febio), (system, fibers) = self.both("bm_cantilever_3d", section)
                self.assertTrue(any(isinstance(t, FiberBeamDomain) for t in system.terms))
                np.testing.assert_allclose(fibers, febio, rtol=0, atol=1e-11 * abs(febio).max())

    def test_the_spun_arm(self):
        (_, febio), (_, fibers) = self.both("bm_spun_arm", "<section_points>2</section_points>")
        np.testing.assert_allclose(fibers, febio, rtol=0, atol=1e-9 * abs(febio).max())


class Tangent(unittest.TestCase):
    def test_stiffness_is_the_derivative_of_the_residual_in_the_increment(self):
        """One element, stretched and bent by two accepted increments so
        that part of its section is transforming and the state of the
        section is not symmetric: the axial force then depends on the
        curvatures, which FEBio's linear material never has."""
        params = (1.3, 7.0, 2.5, 0.9, 0.6, 0.7, 0.11, 0.17)  # density, E, G, A, A1, A2, I1, I2
        law = [7.0, 4.0, 0.06, 0.25, 0.45, 0.15, 0.05, 1.3, 0.8]
        for nodes in (2, 3):
            with self.subTest(nodes=nodes):
                rng = np.random.default_rng(4)
                start, axis = rng.normal(size=3), rng.normal(size=3)
                axis /= np.linalg.norm(axis)
                X = np.stack([start, start + 1.7 * axis] + ([start + 0.85 * axis] if nodes == 3 else []))
                entries = np.arange(2 * nodes)
                domain = FiberBeamDomain(
                    "beam", f"line{nodes}", X[None], entries[None, :nodes], entries[None, nodes:], params,
                    2 * nodes, DEVICE, law=LAW, law_params=law, shape="rectangular", points=5,
                )  # fmt: skip
                n = 2 * nodes
                rows = wp.zeros(domain.block_count, dtype=wp.int32, device=DEVICE)
                cols = wp.zeros(domain.block_count, dtype=wp.int32, device=DEVICE)
                vals = wp.zeros(domain.block_count, dtype=wp.mat33d, device=DEVICE)
                domain.bind_blocks(rows, cols, vals)
                rng = np.random.default_rng(5)
                u = np.zeros((n, 3))
                for _ in range(2):
                    u = apply(domain, u, 0.15 * rng.normal(size=(n, 3)))
                domain.linearize(State(0.0, array(u)), None, exact=True)
                # Some fibers are transforming, some are not, and the
                # section couples the axial force to a curvature.
                fraction = domain.fiber_trial.numpy()[..., 0]
                self.assertTrue(((fraction > 0.0) & (fraction < 1.0)).any())
                self.assertTrue((fraction == 0.0).any())
                D = domain.D.numpy()
                self.assertGreater(abs(D[..., 0, 1:]).max(), 1e-2 * abs(D).max())
                K = np.zeros((n, 3, n, 3))
                np.add.at(K, (rows.numpy(), slice(None), cols.numpy()), vals.numpy())
                K = K.reshape(3 * n, 3 * n)
                h = 1e-6
                K_fd = np.zeros_like(K)
                for j in range(3 * n):
                    du = np.zeros(3 * n)
                    du[j] = h
                    column = []
                    for sign in (1.0, -1.0):
                        moved = apply(domain, u, sign * du.reshape(n, 3), final=False)
                        column.append(residual_of(domain, moved).reshape(-1))
                    K_fd[:, j] = -(column[0] - column[1]) / (2 * h)
                np.testing.assert_allclose(K, K_fd, rtol=0, atol=2e-6 * abs(K_fd).max())


class PureBending(unittest.TestCase):
    TURN = 1.6  # a curvature of 0.16 / mm: an outer fiber strain of 4 %

    @classmethod
    def setUpClass(cls):
        cls.system = build_system(read_feb_string(cantilever(cls.TURN)), device=DEVICE, **FEBIO_4_13)
        cls.results, cls.states = run(cls.system, keep_states=True)
        cls.domain = next(t for t in cls.system.terms if isinstance(t, FiberBeamDomain))
        times = np.array([s.time for s in cls.states[1:]])
        cls.curvature = cls.TURN / LENGTH * np.where(times <= 0.5, 2.0 * times, 2.0 * (1.0 - times))

    def moments(self):
        """The moment about z in every element at every state after the first."""
        return np.array([r.beam["Wire"]["beam stress couple"][:, 2] for r in self.results.states[1:]])

    def test_the_moment_is_the_law_integrated_over_the_fibers(self):
        found = self.moments()
        expected, fraction = moment_from_the_law(self.domain, self.curvature)
        # The same in every element: pure bending.
        np.testing.assert_allclose(found, found[:, :1] * np.ones_like(found), rtol=0, atol=1e-8 * abs(found).max())
        np.testing.assert_allclose(found[:, 0], expected, rtol=0, atol=1e-8 * abs(expected).max())
        # The outer fibers transform and the inner ones do not.
        self.assertGreater(fraction.max(), 0.5)
        self.assertEqual(fraction[:, np.argmin(abs(self.domain.fiber_y1))].max(), 0.0)

    def test_no_axial_force_and_a_loop_that_closes(self):
        force = np.array([r.beam["Wire"]["beam stress"] for r in self.results.states[1:]])
        moment = self.moments()[:, 0]
        self.assertLess(abs(force).max(), 1e-8 * abs(moment).max() / RADIUS)
        np.testing.assert_allclose(moment[-1], 0.0, atol=1e-9 * abs(moment).max())
        np.testing.assert_array_equal(self.domain.fiber_state()[..., 0], 0.0)
        # Hysteresis: at the same curvature the moment on the way back is smaller.
        np.testing.assert_allclose(self.curvature[11], self.curvature[27], rtol=1e-12)
        self.assertLess(moment[27], 0.9 * moment[11])

    def test_against_a_much_finer_section(self):
        """The moment of the rule in use (4 Gauss rings of 16 fibers)
        against 24 rings of 96: within two percent of the largest moment at
        every state, and a larger rule closer."""
        xi, _, omega = section_rule("round", 24)
        fine, _ = moment_from_the_law(self.domain, self.curvature, np.sqrt(INERTIA / AREA) * xi, AREA * omega)
        coarse, _ = moment_from_the_law(self.domain, self.curvature)
        self.assertLess(abs(coarse - fine).max(), 2e-2 * abs(fine).max())
        system = build_system(read_feb_string(cantilever(self.TURN, points=8)), device=DEVICE, **FEBIO_4_13)
        results, _ = run(system, keep_states=True)
        finer = np.array([r.beam["Wire"]["beam stress couple"][0, 2] for r in results.states[1:]])
        self.assertLess(abs(finer - fine).max(), 0.5 * abs(coarse - fine).max())

    def test_two_node_elements_need_a_finer_mesh(self):
        """The moment at the largest curvature with two-node elements, 4
        and then 16 over the length, against the law integrated at that
        curvature: off by more than a tenth on 4 (each turns through 0.4
        rad), and by about a sixteenth of that on 16."""
        expected, _ = moment_from_the_law(self.domain, self.curvature[:20])
        errors = []
        for elements in (4, 16):
            text = cantilever(self.TURN, elements=elements, element="line2")
            results, _ = run(build_system(read_feb_string(text), device=DEVICE, **FEBIO_4_13), keep_states=True)
            moment = results.states[20].beam["Wire"]["beam stress couple"][0, 2]
            errors.append(abs(moment - expected[-1]) / expected[-1])
        self.assertGreater(errors[0], 0.1)
        self.assertLess(errors[1], errors[0] / 10.0)

    def test_a_restart_continues_with_the_fiber_history(self):
        system = build_system(read_feb_string(cantilever(self.TURN)), device=DEVICE, **FEBIO_4_13)
        _, states = run(system, keep_states=True)
        end = np.array([s.u.numpy() for s in states[29:]])
        results, again = run(system, keep_states=True, start=states[28])  # on the way back
        found = np.array([s.u.numpy() for s in again[-len(end) :]])
        np.testing.assert_allclose(found, end, rtol=0, atol=1e-9 * abs(end).max())
        domain = next(t for t in system.terms if isinstance(t, FiberBeamDomain))
        np.testing.assert_array_equal(domain.fiber_state()[..., 0], 0.0)
        self.assertEqual(domain.fiber_state().shape, (4, POINTS, 64, 2))


class Binding(unittest.TestCase):
    def test_the_coverage_report(self):
        report = inspect_model(read_feb_string(cantilever()))
        self.assertTrue(report.runnable)
        notes = [e.note for e in report.entries if e.febio_name == SUPERELASTIC_BEAM]
        self.assertTrue(any("FEBio will not read this input" in n and "not for device results" in n for n in notes))

    def test_what_is_refused(self):
        cases = (
            (dict(eps_L=None), "eps_L"),
            (dict(s_AM_f=390.0), "s_AM_s"),
            (dict(alpha=0.9), "alpha"),
        )
        for changes, name in cases:
            with self.subTest(**changes):
                report = inspect_model(read_feb_string(cantilever(**changes)))
                self.assertFalse(report.runnable)
                self.assertIn(f"{SUPERELASTIC_BEAM}.{name}", [e.febio_name for e in report.missing()])
        report = inspect_model(read_feb_string(cantilever(shape="hexagonal")))
        self.assertIn(f"{SUPERELASTIC_BEAM}.section", [e.febio_name for e in report.missing()])


if __name__ == "__main__":
    unittest.main()
