# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The guard of `run_sensitivity` against a difference across a switch of a
law with history (`_require_smooth`, sensitivity/forward.py):

    where the switch lies   a wire whose stress is above the start of the
                            transformation by a part d of the difference step
                            has to be refused for every d below 1
    a force elsewhere       a truss that is not connected to the part, with
                            a large reaction, changes nothing
    no false refusal        away from a switch, and with round-off for a
                            second difference, the columns are given and are
                            those of the reverse sweep
"""

import types
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, run
from febio_warp.io import read_feb_string
from febio_warp.sensitivity.forward import _require_smooth, run_sensitivity
from febio_warp.sensitivity.over_steps import run_gradient

LAW = dict(E=5e4, eps_L=0.05, s_AM_s=400.0, s_AM_f=500.0, s_MA_s=250.0, s_MA_f=150.0)
#: The difference step of `run_sensitivity`, relative to the value moved.
STEP = 1e-5
AREA, INERTIA = np.pi * 0.25**2, np.pi * 0.25**4 / 4.0
ALL = "<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>"
SIDE = "<x_dof>0</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>"


def deck(material, domain, nodes, conditions, loads, curve, steps, reaction):
    """One line of elements "Wire" from node 1 (set `left`) to the last (set
    `tip`), and with `reaction` a truss far from it, stretched to that force."""
    n = len(nodes)
    held = lambda name, nodes, dofs: f'<bc name="{name}" node_set="{nodes}" type="zero displacement">{dofs}</bc>'
    if reaction:
        material += f'<material id="2" name="far" type="linear truss"><density>1</density><E>{reaction}</E></material>'
        nodes = [*nodes, (0, 5, 0), (1, 5, 0)]
        domain += '<BeamDomain name="Far" mat="far" type="linear-truss"><cross_sectional_area>100</cross_sectional_area></BeamDomain>'
        conditions += held("far", "far_left", ALL) + held("far_side", "far_right", SIDE)
        conditions += (
            '<bc name="stretch" node_set="far_right" type="prescribed displacement"><dof>x</dof><value lc="1">0.01</value>'
            "<relative>0</relative></bc>"
        )
    far = f'<Elements type="line2" name="Far"><elem id="99">{n + 1},{n + 2}</elem></Elements>' if reaction else ""
    far += f'<NodeSet name="far_left">{n + 1}</NodeSet><NodeSet name="far_right">{n + 2}</NodeSet>' if reaction else ""
    return f"""<febio_spec version="4.0"><Module type="solid"/>
<Control><analysis>STATIC</analysis><time_steps>{steps}</time_steps><step_size>{1.0 / steps!r}</step_size><solver type="solid">
<symmetric_stiffness>non-symmetric</symmetric_stiffness><max_refs>40</max_refs><dtol>1e-9</dtol><etol>1e-18</etol><rtol>0</rtol>
<min_residual>1e-11</min_residual><qn_method type="BFGS"><max_ups>0</max_ups></qn_method></solver></Control>
<Material>{material}</Material><Mesh><Nodes name="N">
{"".join(f'<node id="{i + 1}">{x!r},{y!r},{z!r}</node>' for i, (x, y, z) in enumerate(nodes))}</Nodes>
<Elements type="line2" name="Wire">{"".join(f'<elem id="{i}">{i},{i + 1}</elem>' for i in range(1, n))}</Elements>{far}
<NodeSet name="left">1</NodeSet><NodeSet name="tip">{n}</NodeSet></Mesh><MeshDomains>{domain}</MeshDomains>
<Boundary>{held("fix", "left", ALL)}{conditions}</Boundary><Loads>{loads}</Loads>
<LoadData><load_controller id="1" type="loadcurve"><interpolate>LINEAR</interpolate><extend>CONSTANT</extend>
<points>{"".join(f"<pt>{t},{v}</pt>" for t, v in curve)}</points></load_controller></LoadData></febio_spec>"""


def constants(values):
    return "".join(f"<{name}>{value!r}</{name}>" for name, value in values.items())


def wire(start, reaction=0.0):
    """A superelastic truss under a dead load that is raised in six steps and
    taken half back in four."""
    law = constants({**LAW, "s_AM_s": start})
    return deck(
        f'<material id="1" name="wire" type="superelastic truss"><density>1e-3</density>{law}</material>',
        '<BeamDomain name="Wire" mat="wire" type="linear-truss"><cross_sectional_area>0.01</cross_sectional_area></BeamDomain>',
        [(0, 0, 0), (1, 0, 0)],
        f'<bc name="side" node_set="tip" type="zero displacement">{SIDE}</bc>',
        '<nodal_load name="pull" node_set="tip" type="nodal_force"><relative>0</relative><value lc="1">6,0,0</value></nodal_load>',
        ((0, 0), (0.6, 0.6), (1, 0.3)),
        10,
        reaction,
    )


def beam(load, reaction=0.0):
    """A clamped superelastic beam of 144 fibers an element, its tip pulled
    across and partly let go."""
    section = f"<G>19000</G><A>{AREA}</A><A1>{AREA}</A1><A2>{AREA}</A2><I1>{INERTIA}</I1><I2>{INERTIA}</I2>"
    law = constants({**LAW, "E_martensite": 3e4})
    loads = "".join(
        f'<nodal_load name="pull_{dof}" node_set="tip" type="nodal_load"><relative>0</relative><dof>{dof}</dof>'
        f'<scale lc="1">{force * load!r}</scale></nodal_load>'
        for dof, force in (("x", 0.2), ("y", 0.85), ("z", 0.3))
    )
    return deck(
        f'<material id="1" name="wire" type="superelastic beam"><density>6e-9</density>{section}<section>round</section>'
        f"<section_points>6</section_points>{law}</material>",
        '<BeamDomain name="Wire" mat="wire" type="invariant-beam"/>',
        [(10.0 * i / 6, 0, 0) for i in range(7)],
        '<bc name="clamp" node_set="left" type="zero rotation"><u_dof>1</u_dof><v_dof>1</v_dof><w_dof>1</w_dof></bc>',
        loads,
        ((0, 0), (0.5, 1), (1, 0.4)),
        20,
        reaction,
    )


def solve(text):
    system = build_system(read_feb_string(text), device=DEVICE)
    return system, run(system, linear_solver="direct", keep_states=True)[1]


def columns(system, states, key, index, **settings):
    """(reverse, forward) derivative of an output of the tip along the value
    of one parameter; forward None where the sweep refuses."""
    weights = np.zeros((system.n, 3))
    tip = system.model.mesh.node_set_indices("tip")
    weights[system.fields.entries_of("displacement", tip)] = (1.0, 0.6, 0.3)
    values = system.parameters()[key].numpy()
    direction = np.zeros_like(values)
    direction[index] = values[index]
    reverse = float((run_gradient(system, states, {-1: weights}, "direct")[key] * direction).sum())
    try:
        forward = run_sensitivity(system, states, [{key: direction}], "direct", **settings)[-1][0]
    except NotImplementedError as refusal:
        assert "switch of its law" in str(refusal)
        return reverse, None
    return reverse, float((weights * forward).sum())


class WhereTheSwitchLies(unittest.TestCase):
    def outcome(self, distance, reaction=0.0):
        start = LAW["s_AM_s"]
        for _ in range(4):
            # The stress at the peak follows the load; the start stress is put just below it.
            _, states = solve(wire(start, reaction))
            start = float(states[6].history["Wire"][1].numpy()[0, 1]) / (1.0 + distance * STEP)
        system, states = solve(wire(start, reaction))
        found = (states[6].history["Wire"][1].numpy()[0, 1] / start - 1.0) / STEP
        self.assertAlmostEqual(found, distance, delta=0.01)
        return columns(system, states, "Wire.material", (0, 2))

    def test_a_switch_within_the_step_is_refused(self):
        for distance in (0.2, 0.6, 0.75, 0.9):
            for reaction in (0.0, 1e9):
                with self.subTest(distance=distance, reaction=reaction):
                    self.assertIsNone(self.outcome(distance, reaction)[1])

    def test_a_switch_beyond_the_step_is_not(self):
        reverse, forward = self.outcome(1.3)
        self.assertAlmostEqual(forward, reverse, delta=1e-5 * abs(reverse))


class AForceElsewhere(unittest.TestCase):
    def test_it_does_not_hide_a_switch(self):
        """At this load the column is off by 1.1e-4 where it is not refused."""
        for reaction in (0.0, 1e9):
            with self.subTest(reaction=reaction):
                system, states = solve(beam(1.13, reaction))
                self.assertIsNone(columns(system, states, "pull_y.scale", (0,), rel_step=1e-4)[1])


class NoFalseRefusal(unittest.TestCase):
    def test_a_run_away_from_its_switches(self):
        system, states = solve(beam(1.0))
        for key, index in [("Wire.law", (0, i)) for i in range(9)] + [("pull_y.scale", (0,)), ("Wire.section", (6,))]:
            with self.subTest(key=key, index=index):
                reverse, forward = columns(system, states, key, index)
                self.assertIsNotNone(forward)
                self.assertAlmostEqual(forward, reverse, delta=1e-6 * abs(reverse))

    def test_the_guard_itself(self):
        """Second differences of a kink at d of the step, of a curvature and of round-off."""
        state, groups = types.SimpleNamespace(time=0.0), [((slice(None), 0), 1e-12)]

        def look(f):
            at = lambda k: np.array([[f(k)]])
            _require_smooth(at, {1.0: at(1.0), -1.0: at(-1.0)}, at(0.0), groups, "residual", state)

        for d in (0.0, 0.3, 0.5, 0.7, 0.9):
            with self.subTest(d=d), self.assertRaises(NotImplementedError):
                look(lambda k, d=d: max(k - d, 0.0))
        # Two points of a part: a larger switch beyond the step does not hide one within it.
        both = lambda k: np.array([[max(k - 0.5, 0.0)], [6.0 * max(k - 2.2, 0.0)]])
        with self.assertRaises(NotImplementedError):
            _require_smooth(both, {1.0: both(1.0), -1.0: both(-1.0)}, both(0.0), groups, "residual", state)
        # Points that switch one after another and add up in one force: the growth is 10 and 11.
        with self.assertRaises(NotImplementedError):
            look(lambda k: 0.04 * max(k - 0.5, 0.0) + 0.3 * max(k - 1.5, 0.0) + max(k - 2.5, 0.0))
        look(lambda k: k + 1e-3 * k**2)  # a slope
        look(lambda k: k**2 + 0.1 * k**4 / 16)  # a curvature with no slope
        look(lambda k: 1e-13 * abs(k))  # below round-off
        look(lambda k: 1e-9 * (k != 0.0))  # noise that does not grow


if __name__ == "__main__":
    unittest.main()
