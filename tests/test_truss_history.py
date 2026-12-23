# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A uniaxial law with history on trusses: the superelastic placeholder
(materials/models/nitinol.py) as the truss material "superelastic truss"
(elements/truss_domain.py, elements/point_history.py).

FEBio counterpart: none. FEBio has no superelastic material and its truss
has no history. Below the start of the transformation the law is FEBio's
"linear truss", and that is tested here against this code's linear truss,
which is held against FEBio elsewhere (tests/test_truss_and_spring_elements.py).

Unverified against FEBio beyond that. What is tested here is the mechanism
(history on a line element, in a run and in both sweeps); the law is held
beside its source in tests/test_superelastic_against_paper.py.

    in a run        a wire pulled through a whole loop reproduces the law's
                    own integration (`uniaxial.integrate`), with both
                    plateaus, saturation and a fraction that returns to zero
    the mechanism   States hold their history; a State evaluated again; a
                    restart; the tangent against differences of the residual
    gradients       a three-bar truss, loaded, held and partly unloaded, so
                    that a bar transforms, saturates or stops short, waits
                    and transforms back: every parameter (the six constants
                    of each part, areas, rest lengths, anchors, the load)
                    by the reverse sweep against central differences of the
                    run, and the forward sweep against the reverse one;
                    static and dynamic; and of the tension of a bar, which
                    reads the history the last time step started from
    the switches    where the law is one-sided (docs/design/nitinol.md,
                    section 5.5), which branch its tangent is that of
"""

import unittest

import numpy as np
import warp as wp
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import FEBIO_4_13
from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.assembly.coloring import check_tangent
from febio_warp.io import read_feb_string
from febio_warp.materials.discrete import SUPERELASTIC_TRUSS
from febio_warp.materials.models.nitinol import NITINOL_SUPERELASTIC_TWO_MODULI as TWO_MODULI
from febio_warp.materials.models.nitinol import NITINOL_SUPERELASTIC_UNIAXIAL as LAW
from febio_warp.materials.models.nitinol import asymmetry_from_alpha
from febio_warp.materials.uniaxial import integrate, make_update_kernel
from febio_warp.sensitivity.chord_tension import chord_tension, chord_tension_gradient
from febio_warp.sensitivity.forward import run_sensitivity, unit_directions
from febio_warp.sensitivity.over_steps import run_gradient

#: Made-up constants in consistent units (MPa, mm): not those of an alloy.
P = dict(E=50000.0, eps_L=0.05, s_AM_s=400.0, s_AM_f=500.0, s_MA_s=250.0, s_MA_f=150.0)
#: The state the outputs read beside the last one: in the hold.
MIDDLE = 10


def material(name, febio_type=SUPERELASTIC_TRUSS, **changes):
    values = {**P, **changes}
    body = "".join(f"<{k}>{v!r}</{k}>" for k, v in values.items() if v is not None)
    return f'<material id="1" name="{name}" type="{febio_type}"><density>1e-3</density>{body}</material>'


def deck(materials, mesh, domains, boundary, loads, curve, analysis="STATIC", steps=20):
    points = "".join(f"<pt>{t!r},{v!r}</pt>" for t, v in curve)
    return f"""<?xml version="1.0"?>
<febio_spec version="4.0">
<Module type="solid"/>
<Control><analysis>{analysis}</analysis><time_steps>{steps}</time_steps><step_size>{1.0 / steps!r}</step_size>
<solver type="solid"><symmetric_stiffness>symmetric</symmetric_stiffness><max_refs>25</max_refs>
<dtol>1e-10</dtol><etol>1e-16</etol><rtol>0</rtol><lstol>0.9</lstol>
<qn_method type="BFGS"><max_ups>0</max_ups></qn_method></solver></Control>
<Material>{materials}</Material>
<Mesh>{mesh}</Mesh>
<MeshDomains>{domains}</MeshDomains>
<Boundary>{boundary}</Boundary>
{loads}
<LoadData><load_controller id="1" type="loadcurve"><interpolate>LINEAR</interpolate><extend>CONSTANT</extend>
<points>{points}</points></load_controller></LoadData>
</febio_spec>"""


def wire(pull=0.16, febio_type=SUPERELASTIC_TRUSS, curve=((0.0, 0.0), (0.5, 1.0), (1.0, 0.0)), **changes):
    """Two trusses in a line along x, 2 long together, the far end moved by
    `pull` and back: a wire in uniaxial stress."""
    if febio_type == "linear truss":
        mat = '<material id="1" name="wire" type="linear truss"><density>1e-3</density><E>50000.0</E></material>'
    else:
        mat = material("wire", febio_type, **changes)
    return deck(
        mat,
        '<Nodes name="N"><node id="1">0,0,0</node><node id="2">1,0,0</node><node id="3">2,0,0</node></Nodes>'
        '<Elements type="line2" name="Wire"><elem id="1">1,2</elem><elem id="2">2,3</elem></Elements>'
        '<NodeSet name="left">1</NodeSet><NodeSet name="right">3</NodeSet><NodeSet name="all">1,2,3</NodeSet>',
        '<BeamDomain name="Wire" mat="wire" type="linear-truss">'
        "<cross_sectional_area>0.01</cross_sectional_area></BeamDomain>",
        '<bc name="fix" node_set="left" type="zero displacement"><x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof></bc>'
        '<bc name="guide" node_set="all" type="zero displacement"><x_dof>0</x_dof><y_dof>1</y_dof><z_dof>1</z_dof></bc>'
        f'<bc name="pull" node_set="right" type="prescribed displacement"><dof>x</dof><value lc="1">{pull!r}</value>'
        "<relative>0</relative></bc>",
        "",
        curve,
    )


def three_bars(analysis="STATIC", hold=True):
    """Three bars from three fixed points to one free node, in a plane, the
    node pulled by a force that is ramped on, held and partly taken off.
    The frame is redundant, so the bars share the load by their history.
    Two parts with the same constants: two bars of area 0.01 and one of
    0.004, which transforms most of the way, waits and comes part of the
    way back, while one of the others saturates."""
    return deck(
        material("wire") + material("thin").replace('id="1"', 'id="2"'),
        '<Nodes name="N"><node id="1">0,0,0</node><node id="2">1,0.4,0</node><node id="3">0,1,0</node>'
        '<node id="4">2,0.2,0</node></Nodes>'
        '<Elements type="line2" name="Wire"><elem id="1">1,2</elem><elem id="2">3,2</elem></Elements>'
        '<Elements type="line2" name="Thin"><elem id="3">2,4</elem></Elements>'
        '<NodeSet name="held">1,3,4</NodeSet><NodeSet name="free">2</NodeSet><NodeSet name="all">1,2,3,4</NodeSet>',
        '<BeamDomain name="Wire" mat="wire" type="linear-truss">'
        "<cross_sectional_area>0.01</cross_sectional_area></BeamDomain>"
        '<BeamDomain name="Thin" mat="thin" type="linear-truss">'
        "<cross_sectional_area>0.004</cross_sectional_area></BeamDomain>",
        '<bc name="fix" node_set="held" type="zero displacement"><x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof></bc>'
        '<bc name="plane" node_set="all" type="zero displacement"><x_dof>0</x_dof><y_dof>0</y_dof><z_dof>1</z_dof></bc>',
        '<Loads><nodal_load name="pull" node_set="free" type="nodal_force"><relative>0</relative>'
        '<value lc="1">-9,3,0</value><shell_bottom>0</shell_bottom></nodal_load></Loads>',
        ((0.0, 0.0), (0.4, 1.0), (0.6, 1.0), (1.0, 0.42)) if hold else ((0.0, 0.0), (0.5, 1.0), (1.0, 0.42)),
        analysis,
    )


def build(text):
    return build_system(read_feb_string(text), device=DEVICE, **FEBIO_4_13)


def with_history(system):
    return [t for t in system.terms if getattr(t, "history", False)]


def fractions(states, term):
    """The martensite fraction of each truss of `term` at the end of every
    time step, (steps, trusses)."""
    return np.array([s.history[term.name][1].numpy()[:, 0] for s in states[1:]])


class Binding(unittest.TestCase):
    def test_what_is_read(self):
        system = build(wire())
        (domain,) = with_history(system)
        self.assertIs(domain.law, LAW)
        np.testing.assert_array_equal(domain.params.numpy()[0], [P[name] for name in LAW.param_names])
        self.assertEqual(domain.committed.numpy().shape, (2, 2))
        # The coverage report says it is not FEBio's and what it is for.
        notes = [e.note for e in system.report.entries if e.febio_name == SUPERELASTIC_TRUSS]
        self.assertTrue(any("FEBio will not read this input" in n and "not for device results" in n for n in notes))

    def test_two_moduli_and_alpha(self):
        """With `E_martensite` or `alpha` the part runs the law with two
        moduli; a wire through a loop is that law's own integration."""
        more = dict(E_martensite=20000.0, alpha=0.1)
        system = build(wire(pull=0.3, **more))
        (domain,) = with_history(system)
        self.assertIs(domain.law, TWO_MODULI)
        expected = [P["E"], 20000.0, *[P[name] for name in LAW.param_names[1:]], *asymmetry_from_alpha(0.1)]
        np.testing.assert_array_equal(domain.params.numpy()[0], expected)
        _, states = run(system, keep_states=True)
        stretch, tau = [], []
        for state in states[1:]:
            system.update(state)
            stretch.append(domain.data["stretch"].numpy().copy())
            tau.append(domain.data["tau"].numpy().copy())
        params = dict(zip(TWO_MODULI.param_names, expected, strict=True))
        stress, _, held = integrate(TWO_MODULI, np.log(stretch), params, device=DEVICE)
        np.testing.assert_allclose(tau, stress, rtol=0, atol=1e-10 * abs(stress).max())
        self.assertEqual(held[:, 0, 0].max(), 1.0)
        self.assertEqual(held[-1, 0, 0], 0.0)

    def test_what_is_refused(self):
        cases = (
            (dict(eps_L=None), "eps_L"),
            (dict(E=-1.0), "E"),
            (dict(s_MA_s=450.0), "s_AM_s"),  # above the forward start
            (dict(s_AM_f=390.0), "s_AM_s"),  # the forward finish below its start
            (dict(E_martensite=-1.0), "E_martensite"),
            (dict(alpha=0.9), "alpha"),  # past sqrt(2/3)
            (dict(alpha=0.1, compression_stress_ratio=2.0), "alpha"),  # one way or the other
            (dict(compression_strain_ratio=-1.0), "compression_strain_ratio"),
        )
        for changes, name in cases:
            with self.subTest(**changes):
                report = inspect_model(read_feb_string(wire(**changes)))
                self.assertFalse(report.runnable)
                self.assertIn(f"{SUPERELASTIC_TRUSS}.{name}", [e.febio_name for e in report.missing()])


class InARun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.system = build(wire())
        cls.results, cls.states = run(cls.system, keep_states=True)
        (cls.domain,) = with_history(cls.system)

    def path(self):
        """Stretch and Kirchhoff stress of the two trusses at every state,
        from the States evaluated again."""
        stretch, tau = [], []
        for state in self.states[1:]:
            self.system.update(state)
            stretch.append(self.domain.data["stretch"].numpy().copy())
            tau.append(self.domain.data["tau"].numpy().copy())
        return np.array(stretch), np.array(tau)

    def test_a_loop_is_the_laws_own_integration(self):
        stretch, tau = self.path()
        expected, _, state = integrate(LAW, np.log(stretch), P, device=DEVICE)
        np.testing.assert_allclose(tau, expected, rtol=0, atol=1e-10 * abs(expected).max())
        held = np.array([s.history[self.domain.name][1].numpy() for s in self.states[1:]])
        np.testing.assert_allclose(held, state, rtol=0, atol=1e-10 * abs(state).max())

    def test_the_loop_has_two_plateaus_and_closes(self):
        stretch, tau = self.path()
        xi = fractions(self.states, self.domain)[:, 0]
        loading, unloading = tau[:10, 0], tau[10:, 0]
        # Loading: states between the forward start and finish stresses,
        # then saturated (fraction 1) and stiff again.
        on_upper = (loading > P["s_AM_s"]) & (loading < P["s_AM_f"])
        self.assertGreaterEqual(on_upper.sum(), 4)
        self.assertEqual(xi[9], 1.0)
        self.assertGreater(loading[-1], 2.0 * P["s_AM_f"])
        # Unloading: states between the reverse start and finish stresses,
        # below the upper plateau, and virgin material at the end.
        on_lower = (unloading < P["s_MA_s"]) & (unloading > P["s_MA_f"])
        self.assertGreaterEqual(on_lower.sum(), 4)
        self.assertEqual(xi[-1], 0.0)
        np.testing.assert_allclose(tau[-1], 0.0, atol=1e-9)
        # The two trusses of the wire are in the same state.
        np.testing.assert_allclose(tau[:, 0], tau[:, 1], rtol=0, atol=1e-9 * abs(tau).max())

    def test_below_the_transformation_it_is_the_linear_truss(self):
        """Pulled to a stress of about 300, under the start stress of 400:
        FEBio's "linear truss" with the same E, at every state."""
        ends = []
        for febio_type in (SUPERELASTIC_TRUSS, "linear truss"):
            results, states = run(build(wire(pull=0.012, febio_type=febio_type)), keep_states=True)
            ends.append((np.array([s.u.numpy() for s in states]), results.states[10].stress["Wire"]))
        self.assertGreater(abs(ends[0][1]).max(), 250.0)
        np.testing.assert_allclose(ends[0][0], ends[1][0], rtol=0, atol=1e-12 * abs(ends[1][0]).max())
        np.testing.assert_allclose(ends[0][1], ends[1][1], rtol=0, atol=1e-10 * abs(ends[1][1]).max())

    def test_states_hold_their_history(self):
        name = self.domain.name
        self.assertEqual(self.states[0].history, {})
        for before, after in zip(self.states[1:-1], self.states[2:], strict=True):
            self.assertIs(before.history[name][1], after.history[name][0])
        self.assertIs(self.states[-1].history[name][1], self.domain.committed)

    def test_an_output_on_the_side_leaves_the_trial_history_alone(self):
        """`axial_force` evaluates a State into arrays of its own, also the
        trial history: from the history the State holds."""
        trial, values = self.domain.trial, self.domain.trial.numpy().copy()
        state = self.states[6]
        force = self.domain.axial_force(state).numpy()
        self.system.update(state)
        np.testing.assert_allclose(force, self.domain.data["axial_force"].numpy(), rtol=1e-13)
        self.assertIs(self.domain.trial, trial)
        # (the update just above wrote the trial of state 6; before it, nothing had)
        self.assertEqual(values.shape, trial.numpy().shape)

    def test_a_restart_continues_with_the_history(self):
        system = build(wire())
        _, states = run(system, keep_states=True)
        end = np.array([s.u.numpy() for s in states[13:]])
        _, again = run(system, keep_states=True, start=states[12])  # on the way back, saturated
        found = np.array([s.u.numpy() for s in again[-len(end) :]])
        np.testing.assert_allclose(found, end, rtol=0, atol=1e-11 * abs(end).max())
        (domain,) = with_history(system)
        self.assertEqual(domain.committed.numpy()[0, 0], 0.0)

    def test_the_tangent_is_the_derivative_of_the_residual(self):
        """On the upper plateau (state 4) and on the lower one (state 15)."""
        for k in (4, 15):
            with self.subTest(state=k):
                found = check_tangent(self.system, self.states[k], self.states[k - 1])
                self.assertLess(found.difference, 1e-6 * found.scale)


class Gradients(unittest.TestCase):
    """Both sweeps through a run in which bars transform, wait and come back."""

    def setUp(self):
        self.weights = None

    def solve(self, analysis="STATIC", hold=True):
        system = build(three_bars(analysis, hold))
        self.weights = np.random.default_rng(0).standard_normal((system.n, 3))
        return system, run(system, keep_states=True)[1]

    def output(self, states):
        return float((self.weights * (states[-1].u.numpy() + 0.5 * states[MIDDLE].u.numpy())).sum())

    def seeds(self):
        return {-1: self.weights, MIDDLE: 0.5 * self.weights}

    def difference(self, system, key, index, output=None):
        output = output or self.output
        array = system.parameters()[key]
        base = array.numpy().copy()
        h = 1e-6 * max(abs(base[index]), 1e-3)
        values = []
        try:
            for sign in (1.0, -1.0):
                moved = base.copy()
                moved[index] += sign * h
                array.assign(moved)
                values.append(output(run(system, keep_states=True)[1]))
        finally:
            array.assign(base)
        return (values[0] - values[1]) / (2.0 * h)

    def against_differences(self, system, gradients, keys, rtol=2e-5):
        """Every scalar of the arrays `keys`. The scale is the largest entry
        of the array's gradient, so one that is zero is held to zero."""
        for key in keys:
            found = np.asarray(gradients[key], dtype=np.float64)
            expected = np.array([self.difference(system, key, i) for i in np.ndindex(found.shape)])
            scale = max(abs(expected).max(), abs(found).max())
            self.assertGreater(scale, 0.0, key)
            np.testing.assert_allclose(found.reshape(-1), expected, rtol=0, atol=rtol * scale, err_msg=key)

    def test_the_path_has_every_kind_of_step(self):
        system, states = self.solve()
        wire_part, thin = with_history(system)
        xi_wire, xi_thin = fractions(states, wire_part), fractions(states, thin)[:, 0]
        self.assertEqual(xi_wire[-1, 1], 1.0)  # one bar saturates
        self.assertEqual(xi_wire[:, 0].max(), 0.0)  # one never transforms
        peak = xi_thin.max()
        self.assertTrue(0.5 < peak < 1.0)  # one stops short of saturation,
        self.assertAlmostEqual(xi_thin[9], xi_thin[11], delta=1e-10)  # waits through the hold,
        self.assertTrue(0.0 < xi_thin[-1] < peak)  # and comes part of the way back

    def test_the_reverse_sweep_against_differences_of_runs(self):
        system, states = self.solve()
        gradients = run_gradient(system, states, self.seeds())
        self.against_differences(system, gradients, ("Thin.material", "Wire.material", "Thin.area", "pull.scale"))
        # The bar that never transforms and the one that only goes forward
        # do not see the reverse stresses.
        np.testing.assert_array_equal(np.asarray(gradients["Wire.material"])[0, 4:], 0.0)
        self.assertGreater(abs(np.asarray(gradients["Thin.material"])[0, 4:]).min(), 0.0)

    def test_the_forward_sweep_against_the_reverse_one(self):
        """Without the hold: loaded and partly unloaded, so that no bar
        waits on a plateau."""
        system, states = self.solve(hold=False)
        directions, labels = unit_directions(system)
        columns = run_sensitivity(system, states, directions, at=(-1, MIDDLE))
        gradients = run_gradient(system, states, self.seeds())
        both = columns[-1] + 0.5 * columns[MIDDLE]
        found = np.array([(self.weights * column).sum() for column in both])
        expected = np.array([np.asarray(gradients[key])[index] for key, index in labels])
        # Each against the largest gradient of its own array.
        scale = np.array([abs(np.asarray(gradients[key])).max() for key, _ in labels])
        np.testing.assert_array_less(abs(found - expected), 1e-6 * scale + 1e-300)
        self.assertGreater(len(labels), 30)

    def test_the_forward_sweep_refuses_a_bar_that_waits_on_a_plateau(self):
        """In the hold the thin bar is on its upper plateau with a strain
        that does not change: on a switch of the law (nitinol note, 5.5).
        The forward sweep's two-sided differences would be the mean of the
        plateau and the elastic branch there; it notices and refuses. The
        reverse sweep is right, as the test against differences of runs
        above shows on the same run."""
        system, states = self.solve()
        directions, _ = unit_directions(system, parameters=("Thin.material",))
        with self.assertRaisesRegex(NotImplementedError, "switch of its law"):
            run_sensitivity(system, states, directions)

    def test_a_dynamic_run(self):
        system, states = self.solve("DYNAMIC")
        self.assertTrue(all(s.v is not None for s in states[1:]))
        gradients = run_gradient(system, states, self.seeds())
        self.against_differences(system, gradients, ("Thin.material", "pull.scale"))

    def test_the_tension_of_a_bar_on_the_way_back(self):
        """The tension reads the martensite fraction the last time step
        started from, so every step before passes into its gradient beside
        the displacements: static, dynamic, and at alpha_f = 2/3."""
        weights = {"Thin": 1.0}
        for analysis, rhoi in (("STATIC", None), ("DYNAMIC", None), ("DYNAMIC", 0.5)):
            with self.subTest(analysis=analysis, rhoi=rhoi):
                text = three_bars(analysis)
                if rhoi is not None:
                    text = text.replace('<solver type="solid">', f'<solver type="solid"><rhoi>{rhoi}</rhoi>')
                system = build(text)
                states = run(system, keep_states=True)[1]
                J, gradients = chord_tension_gradient(system, states, weights)
                output = lambda states, system=system: chord_tension(system, states[-1], weights)
                self.assertAlmostEqual(J / output(states), 1.0, places=11)
                for key, index in (("Thin.material", (0, 4)), ("Thin.rest_length", (0,)), ("pull.scale", (0,))):
                    expected = self.difference(system, key, index, output)
                    self.assertNotEqual(expected, 0.0)
                    self.assertLess(abs(gradients[key][index] - expected), 2e-5 * abs(expected), key)

    @comprehensive_tier("rest lengths and anchor positions of every bar against differences of runs")
    def test_lengths_and_anchors(self):
        system, states = self.solve()
        gradients = run_gradient(system, states, self.seeds())
        keys = ("Wire.area", "Wire.rest_length", "Thin.rest_length", "Wire.reference_position")
        self.against_differences(system, gradients, keys)


class Switches(unittest.TestCase):
    """Where the law is one-sided, which branch the tangent it returns (and
    so the Newton tangent and the adjoint) is that of. One fiber, the
    update called directly. With den = 1 + A E eps_L of the branch, the
    slope on a plateau is E / den and the elastic one is E."""

    def call(self, strain, committed):
        kernel = make_update_kernel(LAW)
        dev = dict(device=DEVICE)
        stress = wp.zeros(1, dtype=wp.float64, **dev)
        tangent = wp.zeros(1, dtype=wp.float64, **dev)
        trial = wp.zeros(1, dtype=LAW.state_vector(), **dev)
        wp.launch(
            kernel,
            dim=1,
            inputs=[
                wp.array([strain], dtype=wp.float64, **dev),
                wp.zeros(1, dtype=int, **dev),
                wp.array([LAW.pack(**P)], dtype=LAW.param_vector(), **dev),
                wp.array([committed], dtype=LAW.state_vector(), **dev),
            ],
            outputs=[stress, tangent, trial],
            **dev,
        )
        return stress.numpy()[0], tangent.numpy()[0], trial.numpy()[0]

    def slopes(self, strain, committed, h=1e-7):
        """(below, above): one-sided differences of the stress."""
        here = self.call(strain, committed)[0]
        below = (here - self.call(strain - h, committed)[0]) / h
        above = (self.call(strain + h, committed)[0] - here) / h
        return below, above

    #: Relative distance from a switch at which a side is evaluated. At the
    #: switch itself the branch is decided by round-off in the trial stress;
    #: the stress and the state are continuous across it, so either is a
    #: valid value and only the tangent differs.
    NEAR = 1e-9

    def test_the_start_of_the_transformation(self):
        """Virgin material at the start stress. Below: elastic. Above: the
        plateau, with a fraction that has begun to move."""
        E = P["E"]
        strain = P["s_AM_s"] / E
        plateau = E / (1.0 + E * P["eps_L"] / (P["s_AM_f"] - P["s_AM_s"]))
        _, tangent, trial = self.call(strain * (1.0 - self.NEAR), (0.0, 0.0))
        self.assertEqual((tangent, trial[0]), (E, 0.0))
        _, tangent, trial = self.call(strain * (1.0 + self.NEAR), (0.0, 0.0))
        np.testing.assert_allclose(tangent, plateau, rtol=1e-12)
        self.assertGreater(trial[0], 0.0)
        below, above = self.slopes(strain, (0.0, 0.0))
        np.testing.assert_allclose(below, E, rtol=1e-6)
        np.testing.assert_allclose(above, plateau, rtol=1e-4)

    def test_a_reversal_and_neutral_loading(self):
        """A point on the upper plateau (fraction 0.5, stress 450) whose
        strain hardly changes in the step: every point of a frame that has
        come to rest. A strain a little smaller: elastic unloading, the
        fraction as it was. A little larger: the plateau goes on. At the
        strain itself round-off decides, and the stress and the state are
        the same to round-off either way."""
        E = P["E"]
        committed = (0.5, 450.0)
        strain = 450.0 / E + P["eps_L"] * 0.5
        A = (1.0 - 0.5) / (P["s_AM_f"] - 450.0)
        plateau = E / (1.0 + A * E * P["eps_L"])
        _, tangent, trial = self.call(strain * (1.0 - self.NEAR), committed)
        self.assertEqual((tangent, trial[0]), (E, 0.5))
        _, tangent, trial = self.call(strain * (1.0 + self.NEAR), committed)
        np.testing.assert_allclose(tangent, plateau, rtol=1e-12)
        self.assertGreater(trial[0], 0.5)
        stress, tangent, trial = self.call(strain, committed)
        np.testing.assert_allclose(stress, 450.0, rtol=1e-12)
        np.testing.assert_allclose(trial, committed, rtol=1e-12)
        self.assertTrue(tangent == E or abs(tangent - plateau) < 1e-9 * plateau)
        below, above = self.slopes(strain, committed)
        np.testing.assert_allclose(below, E, rtol=1e-6)
        np.testing.assert_allclose(above, plateau, rtol=1e-4)

    def test_saturation(self):
        """From the same point to where the fraction reaches 1. Just short
        of it the tangent is the plateau's; beyond it the saturated value
        with the elastic tangent."""
        E = P["E"]
        committed = (0.5, 450.0)
        full = P["s_AM_f"] / E + P["eps_L"]  # the strain at which the fraction reaches 1
        A = (1.0 - 0.5) / (P["s_AM_f"] - 450.0)
        plateau = E / (1.0 + A * E * P["eps_L"])
        _, short, trial = self.call(full * (1.0 - self.NEAR), committed)
        np.testing.assert_allclose(short, plateau, rtol=1e-12)
        self.assertLess(trial[0], 1.0)
        _, beyond, trial = self.call(full * (1.0 + self.NEAR), committed)
        self.assertEqual((beyond, trial[0]), (E, 1.0))


if __name__ == "__main__":
    unittest.main()
