# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The beam that carries gradients with a superelastic section: fibers that
follow a uniaxial law, with history, on elements/invariant_beam_domain.py
(the material "superelastic beam" on a part of the domain type
"invariant-beam"; docs/design/nitinol.md, section 8.1, piece B3).

FEBio counterpart: none. FEBio has no superelastic material, no fiber
section and no beam with gradients. Unverified against FEBio; what holds it:

    the linear range    with start stresses never reached, the element with
                        fibers is the element with FEBio's linear section
    pure bending        a cantilever of 4 elements turned at its tip and
                        back: the moment at every state is the law
                        integrated over the same fibers along the curvature
                        history, there is no force, and the loop closes. On
                        4 elements: one section an element has no shear in
                        bending (FEBio's two-node element needs many more,
                        tests/test_fiber_beam.py)
    history             States hold the fiber states; a restart; the
                        tangent at a state where fibers are transforming
    gradients           a cantilever pulled sideways at its tip until the
                        outer fibers near the clamp transform, then partly
                        released: the reverse sweep against central
                        differences of runs for the nine constants of the
                        law, the section (A, I1, I2, G) and the loads. The
                        forward sweep either agrees with it or refuses (a
                        fiber near a corner of the law) and leaves the
                        system as it was
"""

import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import FEBIO_4_13
from febio_warp.analysis.steps import build_system, run
from febio_warp.assembly.coloring import check_tangent
from febio_warp.elements.invariant_beam_domain import TYPE, InvariantBeamDomain
from febio_warp.io import read_feb_string
from febio_warp.materials.discrete import SUPERELASTIC_BEAM
from febio_warp.materials.models.nitinol import NITINOL_SUPERELASTIC_TWO_MODULI as LAW
from febio_warp.materials.uniaxial import integrate
from febio_warp.sensitivity.forward import run_sensitivity, unit_directions
from febio_warp.sensitivity.over_steps import run_gradient

#: A wire of radius 0.25 (mm).
RADIUS = 0.25
AREA, INERTIA = np.pi * RADIUS**2, np.pi * RADIUS**4 / 4.0
#: Made-up constants (MPa): not those of an alloy.
WIRE = dict(E=50000.0, E_martensite=30000.0, eps_L=0.05, s_AM_s=400.0, s_AM_f=500.0, s_MA_s=250.0, s_MA_f=150.0)
LENGTH = 10.0
FAR = dict(s_AM_s=1e12, s_AM_f=2e12, s_MA_s=5e11, s_MA_f=1e11)


def cantilever(drive, curve, elements=4, steps=40, law=True, points=4, **changes):
    """A wire along x, clamped at x = 0. `drive` is the conditions and loads
    of its tip; `curve` the points of load curve 1."""
    nodes = "".join(f'<node id="{i + 1}">{LENGTH * i / elements!r},0,0</node>' for i in range(elements + 1))
    elems = "".join(f'<elem id="{i + 1}">{i + 1},{i + 2}</elem>' for i in range(elements))
    section = f"<G>19000.0</G><A>{AREA!r}</A><A1>{AREA!r}</A1><A2>{AREA!r}</A2><I1>{INERTIA!r}</I1><I2>{INERTIA!r}</I2>"
    if law:
        constants = "".join(f"<{k}>{v!r}</{k}>" for k, v in {**WIRE, **changes}.items() if v is not None)
        material = (
            f'<material id="1" name="wire" type="{SUPERELASTIC_BEAM}"><density>6.5e-9</density>{section}'
            f"<section>round</section><section_points>{points}</section_points>{constants}</material>"
        )
    else:
        material = (
            f'<material id="1" name="wire" type="linear-beam"><density>6.5e-9</density><E>{WIRE["E"]!r}</E>'
            f"{section}</material>"
        )
    points_xml = "".join(f"<pt>{t!r},{v!r}</pt>" for t, v in curve)
    return f"""<?xml version="1.0"?>
<febio_spec version="4.0"><Module type="solid"/>
<Control><analysis>STATIC</analysis><time_steps>{steps}</time_steps><step_size>{1.0 / steps!r}</step_size>
<solver type="solid"><symmetric_stiffness>non-symmetric</symmetric_stiffness><max_refs>25</max_refs>
<dtol>1e-10</dtol><etol>1e-16</etol><rtol>0</rtol><lstol>0.9</lstol>
<qn_method type="BFGS"><max_ups>0</max_ups></qn_method></solver></Control>
<Material>{material}</Material>
<Mesh><Nodes name="N">{nodes}</Nodes><Elements type="line2" name="Wire">{elems}</Elements>
<NodeSet name="clamped">1</NodeSet><NodeSet name="tip">{elements + 1}</NodeSet></Mesh>
<MeshDomains><BeamDomain name="Wire" mat="wire" type="{TYPE}"/></MeshDomains>
<Boundary><bc name="hold" node_set="clamped" type="zero displacement"><x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof></bc>
<bc name="clamp" node_set="clamped" type="zero rotation"><u_dof>1</u_dof><v_dof>1</v_dof><w_dof>1</w_dof></bc>
{drive[0]}</Boundary>
<Loads>{drive[1]}</Loads>
<LoadData><load_controller id="1" type="loadcurve"><interpolate>LINEAR</interpolate><extend>CONSTANT</extend>
<points>{points_xml}</points></load_controller></LoadData></febio_spec>"""


def turned(angle):
    """The tip turned about z by `angle`; its other unknowns free."""
    return (
        '<bc name="turn" node_set="tip" type="prescribed rotation"><dof>w</dof>'
        f'<value lc="1">{angle!r}</value><relative>0</relative></bc>',
        "",
    )


def pulled(fy, fz=0.0):
    loads = ""
    for dof, value in (("y", fy), ("z", fz)):
        if value:
            loads += (
                f'<nodal_load name="pull_{dof}" node_set="tip" type="nodal_load"><relative>0</relative>'
                f'<dof>{dof}</dof><scale lc="1">{value!r}</scale></nodal_load>'
            )
    return ("", loads)


UP_AND_BACK = ((0.0, 0.0), (0.5, 1.0), (1.0, 0.0))


def solve(text):
    system = build_system(read_feb_string(text), device=DEVICE, **FEBIO_4_13)
    results, states = run(system, keep_states=True)
    return system, results, states


def beam(system):
    return next(t for t in system.terms if isinstance(t, InvariantBeamDomain))


class LinearRange(unittest.TestCase):
    def test_fibers_that_never_transform_are_the_linear_section(self):
        drive, curve = pulled(0.3, -0.2), ((0.0, 0.0), (1.0, 1.0))
        _, _, linear = solve(cantilever(drive, curve, steps=5, law=False))
        system, _, fibers = solve(cantilever(drive, curve, steps=5, E_martensite=None, **FAR))
        self.assertEqual(beam(system).fibers, 64)
        a, b = linear[-1].u.numpy(), fibers[-1].u.numpy()
        self.assertGreater(abs(a).max(), 0.05 * LENGTH)
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-9 * abs(a).max())


class PureBending(unittest.TestCase):
    TURN = 1.6  # a curvature of 0.16 / mm: an outer fiber strain of 4 %

    @classmethod
    def setUpClass(cls):
        cls.system, cls.results, cls.states = solve(cantilever(turned(cls.TURN), UP_AND_BACK))
        cls.domain = beam(cls.system)
        times = np.array([s.time for s in cls.states[1:]])
        cls.curvature = cls.TURN / LENGTH * np.where(times <= 0.5, 2.0 * times, 2.0 * (1.0 - times))

    def from_the_law(self):
        """The moment about z of a section along the curvature history: the
        law integrated fiber by fiber, on the fibers of the domain."""
        d = self.domain
        A, I1, I2 = (d.params.numpy()[i] for i in (3, 6, 7))
        y1 = np.sqrt(I2 / A) * d._xi.numpy()
        area = A * d._omega.numpy()
        params = dict(zip(LAW.param_names, d.law_params.numpy()[0], strict=True))
        # The beam is along x: z is E2 of the section, and a curvature
        # about E2 strains a fiber by -kappa y1.
        stress, _, state = integrate(LAW, -np.outer(self.curvature, y1), params, device=DEVICE)
        return -(stress * area * y1).sum(axis=1), state[..., 0]

    def test_the_moment_is_the_law_integrated_over_the_fibers(self):
        found = np.array([r.beam["Wire"]["beam stress couple"][:, 2] for r in self.results.states[1:]])
        expected, fraction = self.from_the_law()
        self.assertEqual(found.shape[1], 4)  # four elements, each turning through 0.4 rad
        np.testing.assert_allclose(found, expected[:, None] * np.ones(4), rtol=0, atol=1e-8 * abs(expected).max())
        self.assertGreater(fraction.max(), 0.5)
        # The fiber states the States hold are those of the law too.
        held = self.domain.fiber_state(self.states[20])[0, :, 0]
        np.testing.assert_allclose(held, fraction[19], rtol=0, atol=1e-9)

    def test_no_force_and_a_loop_that_closes(self):
        force = np.array([r.beam["Wire"]["beam stress"] for r in self.results.states[1:]])
        moment = np.array([r.beam["Wire"]["beam stress couple"][0, 2] for r in self.results.states[1:]])
        self.assertLess(abs(force).max(), 1e-7 * abs(moment).max() / RADIUS)
        np.testing.assert_allclose(moment[-1], 0.0, atol=1e-9 * abs(moment).max())
        np.testing.assert_array_equal(self.domain.fiber_state()[..., 0], 0.0)
        np.testing.assert_allclose(self.curvature[11], self.curvature[27], rtol=1e-12)
        self.assertLess(moment[27], 0.9 * moment[11])
        # The tip comes back to where it started.
        np.testing.assert_allclose(self.states[-1].u.numpy(), 0.0, atol=1e-9 * LENGTH)

    def test_states_hold_their_history(self):
        name = self.domain.name
        self.assertEqual(self.states[0].history, {})
        for before, after in zip(self.states[1:-1], self.states[2:], strict=True):
            self.assertIs(before.history[name][1], after.history[name][0])

    def test_the_tangent_where_fibers_are_transforming(self):
        for k in (14, 30):  # loading, and on the way back
            with self.subTest(state=k):
                found = check_tangent(self.system, self.states[k], self.states[k - 1])
                self.assertLess(found.difference, 1e-6 * found.scale)

    def test_a_restart_continues_with_the_fiber_history(self):
        system, _, states = solve(cantilever(turned(self.TURN), UP_AND_BACK))
        end = np.array([s.u.numpy() for s in states[29:]])
        _, again = run(system, keep_states=True, start=states[28])
        found = np.array([s.u.numpy() for s in again[-len(end) :]])
        np.testing.assert_allclose(found, end, rtol=0, atol=1e-9 * LENGTH)


class Gradients(unittest.TestCase):
    """The tip pulled sideways by 0.9 N, which takes it a quarter of the
    length away and transforms the outer fibers near the clamp, then
    released to a third of the force: the fibers near the clamp have gone
    onto the upper plateau and part of the way back."""

    CURVE = ((0.0, 0.0), (0.5, 1.0), (1.0, 0.35))
    MIDDLE = 20

    @classmethod
    def setUpClass(cls):
        cls.system, cls.results, cls.states = solve(cantilever(pulled(0.85, 0.3), cls.CURVE, steps=40))
        cls.domain = beam(cls.system)
        cls.weights = np.random.default_rng(0).standard_normal((cls.system.n, 3))
        cls.seeds = {-1: cls.weights, cls.MIDDLE: 0.5 * cls.weights}
        cls.gradients = run_gradient(cls.system, cls.states, cls.seeds)

    def output(self):
        states = run(self.system, keep_states=True)[1]
        return float((self.weights * (states[-1].u.numpy() + 0.5 * states[self.MIDDLE].u.numpy())).sum())

    def difference(self, key, index):
        array = self.system.parameters()[key]
        base = array.numpy().copy()
        h = 1e-6 * max(abs(base[index]), 1.0)
        values = []
        try:
            for sign in (1.0, -1.0):
                moved = base.copy()
                moved[index] += sign * h
                array.assign(moved)
                values.append(self.output())
        finally:
            array.assign(base)
        return (values[0] - values[1]) / (2.0 * h)

    def test_the_path(self):
        peak = self.domain.fiber_state(self.states[self.MIDDLE])[..., 0]
        end = self.domain.fiber_state(self.states[-1])[..., 0]
        self.assertTrue(0.1 < peak[0].max() < 1.0)  # the element at the clamp
        self.assertEqual(peak[-1].max(), 0.0)  # the element at the tip
        self.assertTrue((end[0] < peak[0]).any())  # some came part of the way back
        tip = self.states[self.MIDDLE].u.numpy()[self.system.fields.entries_of("displacement", [4])[0]]
        self.assertGreater(np.linalg.norm(tip), 0.2 * LENGTH)

    def test_the_reverse_sweep_against_differences_of_runs(self):
        cases = {
            "Wire.law": [(0, i) for i in range(9)],
            "Wire.section": [(2,), (3,), (6,), (7,)],  # G, A, I1, I2
            "pull_y.scale": [(0,)],
            "pull_z.scale": [(0,)],
        }
        for key, indices in cases.items():
            found = np.asarray(self.gradients[key], dtype=np.float64)
            expected = np.array([self.difference(key, i) for i in indices])
            got = np.array([found[i] for i in indices])
            # Each against its own size.
            scale = np.maximum(abs(expected), 1e-9 * abs(expected).max())
            np.testing.assert_array_less(abs(got - expected), 2e-5 * scale + 1e-300, err_msg=key)
        # Every constant matters: the fibers on the inside of the bend are
        # in compression, so the two compression ratios do too.
        self.assertTrue(all(np.asarray(self.gradients["Wire.law"])[0, i] != 0.0 for i in range(9)))

    def test_the_forward_sweep_agrees_or_refuses(self):
        """The forward sweep takes the partial derivatives of the law by
        two-sided differences, which are wrong for a fiber within the step
        of a corner of the law (docs/design/nitinol.md, 5.5). It checks
        every difference and refuses when one straddles a corner; with
        hundreds of fibers that happens in many runs, and the reverse sweep,
        which replays one branch, is the one to rely on for a superelastic
        section. Either the columns agree with the reverse sweep, or the
        sweep refuses and leaves the parameters where they were."""
        directions, labels = unit_directions(self.system, parameters=("Wire.law",))
        before = self.domain.law_params.numpy().copy()
        try:
            columns = run_sensitivity(self.system, self.states, directions, at=(-1, self.MIDDLE))
        except NotImplementedError as refusal:
            self.assertIn("switch of its law", str(refusal))
        else:
            both = columns[-1] + 0.5 * columns[self.MIDDLE]
            found = np.array([(self.weights * column).sum() for column in both])
            expected = np.array([np.asarray(self.gradients[key])[index] for key, index in labels])
            np.testing.assert_allclose(found, expected, rtol=0, atol=1e-4 * abs(expected).max())
        np.testing.assert_array_equal(self.domain.law_params.numpy(), before)
        again = run(self.system, keep_states=True)[1][-1].u.numpy()
        end = self.states[-1].u.numpy()
        np.testing.assert_allclose(again, end, rtol=0, atol=1e-12 * abs(end).max())


class TangentInTwoParts(unittest.TestCase):
    def test_it_is_the_tangent_of_the_whole_update_on_a_tape(self):
        """`linearize` forms G D G^T / L from the tangent of the section
        and takes only the geometric part by reverse mode; with the whole
        update on a tape, fibers and all, the same matrix comes out. At a
        state of the gradient run where fibers are transforming."""
        system, _, states = solve(cantilever(pulled(0.85, 0.3), Gradients.CURVE, steps=40))
        domain = beam(system)
        state = states[18]
        self.assertTrue(((domain.fiber_state(state)[..., 0] > 0.0) & (domain.fiber_state(state)[..., 0] < 1.0)).any())
        domain.linearize(state, None, exact=True)
        split = domain.vals.numpy().copy()
        domain.linearize_by_tape(state)
        whole = domain.vals.numpy().copy()
        np.testing.assert_allclose(split, whole, rtol=0, atol=1e-11 * abs(whole).max())


class DynamicGradients(unittest.TestCase):
    def test_a_superelastic_cantilever_in_a_dynamic_run(self):
        """The tip force of the static case applied over a dynamic run of 30
        time steps, so that fibers near the clamp transform while the wire
        swings: the reverse sweep, which here carries the velocities, the
        accelerations and the fiber states together, against central
        differences of runs for constants of the law, the section and the
        load."""
        text = cantilever(pulled(0.85, 0.3), ((0.0, 0.0), (0.5, 1.0), (1000.0, 1.0)), steps=30)
        text = text.replace("<analysis>STATIC</analysis>", "<analysis>DYNAMIC</analysis>")
        text = text.replace("<density>6.5e-9</density>", "<density>6.5e-3</density>")  # heavy, so that it swings
        system, _, states = solve(text)
        self.assertTrue(all(s.v is not None for s in states[1:]))
        domain = beam(system)
        self.assertGreater(domain.fiber_state(states[-1])[..., 0].max(), 0.05)
        weights = np.random.default_rng(0).standard_normal((system.n, 3))
        gradients = run_gradient(system, states, {-1: weights, 15: 0.5 * weights})

        def output():
            again = run(system, keep_states=True)[1]
            return float((weights * (again[-1].u.numpy() + 0.5 * again[15].u.numpy())).sum())

        for key, indices in (
            ("Wire.law", [(0, 0), (0, 2), (0, 3), (0, 7)]),
            ("Wire.section", [(6,)]),
            ("pull_y.scale", [(0,)]),
        ):
            array = system.parameters()[key]
            base = array.numpy().copy()
            for index in indices:
                h = 1e-6 * max(abs(base[index]), 1.0)
                values = []
                for sign in (1.0, -1.0):
                    moved = base.copy()
                    moved[index] += sign * h
                    array.assign(moved)
                    values.append(output())
                array.assign(base)
                expected = (values[0] - values[1]) / (2.0 * h)
                found = np.asarray(gradients[key])[index]
                np.testing.assert_allclose(
                    found, expected, rtol=1e-4, atol=1e-9 * abs(expected), err_msg=f"{key}{index}"
                )


if __name__ == "__main__":
    unittest.main()
