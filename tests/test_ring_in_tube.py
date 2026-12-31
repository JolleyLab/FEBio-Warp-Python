# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A ring of superelastic wire crimped and released into a vessel: the
pieces of the nitinol plan together (docs/design/nitinol.md, 8.1, piece B4).

FEBio counterpart: none for the whole. The vessel is FEBio's neo-Hookean
hex8 part; the ring is the beam that carries gradients
(elements/invariant_beam_domain.py) with FEBio's linear section or the
superelastic fiber section; the contact is the penalty contact of an edge
with a surface (contact/edge_sliding.py). Unverified against FEBio:
consistency checks only, the gradients against central differences of
whole runs.

The model
    A zigzag ring (6 crowns, 12 struts of 4 elements, 48 elements) of wire
    of radius 0.25 on a cylinder of radius 11, 4 high; a vessel of inner
    radius 10 and wall 1, 12 long, of 24 x 6 hex8, its ends held. The ring
    is larger than the vessel, as a self-expanding frame is.

    In its plane the ring is held at two nodes: the one at 0 degrees in y
    and the one at 90 degrees in x. Two supports do not stop the ring from
    turning as a rigid body. When the ring is crimped by nodal forces (the
    default), a third support is added: the node at 180 degrees is held in
    y. When it is crimped by the tool of `crimp_to`, the tool stops the
    turning and the third support is left out.

    time 0 to 1   radial forces on the ring's nodes crimp it. The contact is
                  off (its penalty is on a load curve at zero), since the
                  ring starts where the wall is
    time 1 to 2   the contact comes on; the ring is clear of the wall
    time 2 to 3   the crimping forces go to zero and the ring opens into
                  the vessel

    FEBio's time stepper, so that a time step that does not converge is cut.

What is tested
    elastic ring       it is crimped clear of the lumen, comes to rest
                       between the vessel's radius and its own, and widens
                       the vessel; the gradient of its deployed mean radius
                       with respect to the vessel's stiffness, the contact
                       penalty and the wire's section, by the adjoint of
                       the last state, against differences of runs
    superelastic ring  in a stiffer vessel: its fibers transform fully in
                       the crimp and are still partly transformed when
                       deployed (it sits on the unloading plateau); the
                       reverse sweep through the history, with contact,
                       against differences of runs for the vessel's
                       stiffness, the reverse start stress of the law, the
                       modulus and the radius of the wire (all tier)

Crimping by forces is the simple thing and is fragile with a superelastic
ring (a force on a plateau): some force levels do not converge. With
`crimp_to` the forces are replaced by a crimping tool that is moved, the
constraint `rigid cylinder` (its radius on load curve 3: at the ring at
time 0, `crimp_to` at times 1 and 2, `release_to` at time 3); `vessel=False`
is the ring alone. Those are tested in tests/test_rigid_cylinder.py.
"""

import unittest

import numpy as np
from support import (  # noqa: F401  (device for the module)
    DEVICE,
    all_tier,
    comprehensive_tier,
    setUpModule,
    tearDownModule,
)

from febio_warp.analysis.choices import FEBIO_4_13
from febio_warp.analysis.steps import build_system, run
from febio_warp.io import read_feb_string
from febio_warp.materials.models.nitinol import effective_modulus_nitinol_beam, round_wire
from febio_warp.sensitivity.adjoint import parameter_gradient
from febio_warp.sensitivity.over_steps import run_gradient

WIRE, VESSEL_RADIUS, RING_RADIUS = 0.25, 10.0, 11.0


def ring_in_tube(
    crowns=6,
    per_strut=4,
    ring_radius=11.0,
    height=4.0,
    wire=0.25,
    tube_radius=10.0,
    wall=1.0,
    tube_length=12.0,
    n_circ=24,
    n_axial=6,
    tube_E=1.0,
    crimp=1.0,
    penalty=20.0,
    steps=30,
    superelastic=False,
    wire_E=50000.0,
    crimp_to=None,
    release_to=12.5,
    cylinder_penalty=2000.0,
    vessel=True,
):
    A, I = np.pi * wire**2, np.pi * wire**4 / 4.0
    struts = 2 * crowns
    count = struts * per_strut
    nodes = []
    for i in range(count):
        s, k = divmod(i, per_strut)
        theta = 2.0 * np.pi * (s + k / per_strut) / struts
        up = s % 2 == 0
        frac = k / per_strut
        z = (-0.5 + frac) * height if up else (0.5 - frac) * height
        nodes.append((ring_radius * np.cos(theta), ring_radius * np.sin(theta), z))
    ring_elems = [(i + 1, (i + 1) % count + 1) for i in range(count)]
    first = len(nodes)
    for r in (tube_radius, tube_radius + wall):
        for j in range(n_axial + 1):
            for i in range(n_circ):
                th = 2.0 * np.pi * i / n_circ
                nodes.append((r * np.cos(th), r * np.sin(th), -0.5 * tube_length + tube_length * j / n_axial))
    per_layer = (n_axial + 1) * n_circ
    tn = lambda layer, j, i: first + layer * per_layer + j * n_circ + (i % n_circ) + 1
    hexes, facets = [], []
    for j in range(n_axial):
        for i in range(n_circ):
            hexes.append(
                [
                    tn(0, j, i),
                    tn(0, j, i + 1),
                    tn(0, j + 1, i + 1),
                    tn(0, j + 1, i),
                    tn(1, j, i),
                    tn(1, j, i + 1),
                    tn(1, j + 1, i + 1),
                    tn(1, j + 1, i),
                ]
            )
            # inner face, normal toward the axis
            facets.append([tn(0, j, i), tn(0, j + 1, i), tn(0, j + 1, i + 1), tn(0, j, i + 1)])
    ends = [tn(l, j, i) for l in (0, 1) for j in (0, n_axial) for i in range(n_circ)]
    mid = [i + 1 for i in range(count) if i % per_strut == per_strut // 2]
    join = lambda v: ",".join(str(x) for x in v)
    f = lambda v: repr(float(v))
    node_xml = "".join(f'<node id="{i + 1}">{f(x)},{f(y)},{f(z)}</node>' for i, (x, y, z) in enumerate(nodes))
    section = f"<G>19000.0</G><A>{f(A)}</A><A1>{f(A)}</A1><A2>{f(A)}</A2><I1>{f(I)}</I1><I2>{f(I)}</I2>"
    if superelastic:
        wire_mat = (
            f'<material id="1" name="wire" type="superelastic beam"><density>1</density>{section}<E>{f(wire_E)}</E>'
            "<E_martensite>30000.0</E_martensite><eps_L>0.05</eps_L><s_AM_s>400.0</s_AM_s><s_AM_f>500.0</s_AM_f>"
            "<s_MA_s>250.0</s_MA_s><s_MA_f>150.0</s_MA_f></material>"
        )
    else:
        wire_mat = f'<material id="1" name="wire" type="linear-beam"><density>1</density><E>{f(wire_E)}</E>{section}</material>'
    sets, loads = "", ""
    for i in range(count if crimp_to is None else 0):
        x, y, _ = nodes[i]
        r = np.hypot(x, y)
        sets += f'<NodeSet name="n{i + 1}">{i + 1}</NodeSet>'
        for dof, c in (("x", -x / r), ("y", -y / r)):
            if abs(c) > 1e-12:
                loads += (
                    f'<nodal_load name="crimp_{dof}{i + 1}" node_set="n{i + 1}" type="nodal_load"><relative>0</relative>'
                    f'<dof>{dof}</dof><scale lc="1">{f(crimp * c)}</scale></nodal_load>'
                )
    quarter = (struts // 4) * per_strut + 1
    # Add a third support (at 180 degrees) if nodal forces crimp the ring (no crimping tool).
    at_0 = f"1,{count // 2 + 1}" if crimp_to is None else "1"
    constraint = (
        '<constraint name="ring_on_vessel" type="edge-to-surface sliding" surface="lumen">'
        f'<penalty lc="2">{f(penalty)}</penalty><radius>{f(wire)}</radius><search_radius>3.0</search_radius>'
        "<edgelist>ring_edge</edgelist></constraint>"
    )
    cylinder, cylinder_curve = "", ""
    if crimp_to is not None:
        # The crimping tool: a cylinder that starts at the ring, closes to
        # `crimp_to` (the radius of the wire's surface), holds while the
        # contact comes on, and opens past the ring.
        cylinder = (
            '<constraint name="crimper" type="rigid cylinder" node_set="ring_nodes">'
            f'<penalty>{f(cylinder_penalty)}</penalty><radius lc="3">1.0</radius><offset>{f(wire)}</offset></constraint>'
        )
        cylinder_curve = (
            '<load_controller id="3" type="loadcurve"><interpolate>LINEAR</interpolate><extend>CONSTANT</extend>'
            f"<points><pt>0,{f(ring_radius + wire)}</pt><pt>1,{f(crimp_to)}</pt><pt>2,{f(crimp_to)}</pt>"
            f"<pt>3,{f(release_to)}</pt></points></load_controller>"
        )
        sets += f'<NodeSet name="ring_nodes">{join(range(1, count + 1))}</NodeSet>'
    if not vessel:
        constraint = ""
    vessel_elements = "".join(f'<elem id="{1000 + i}">{join(h)}</elem>' for i, h in enumerate(hexes))
    vessel_mesh = f'<Elements type="hex8" name="Vessel">{vessel_elements}</Elements>'
    vessel_sets = f'<NodeSet name="vessel_ends">{join(ends)}</NodeSet>'
    facet_xml = "".join(f'<quad4 id="{i + 1}">{join(q)}</quad4>' for i, q in enumerate(facets))
    lumen = f'<Surface name="lumen">{facet_xml}</Surface>'
    vessel_domain = '<SolidDomain name="Vessel" mat="vessel"/>'
    vessel_bc = '<bc name="ends" node_set="vessel_ends" type="zero displacement"><x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof></bc>'
    if not vessel:
        # The ring alone, for the radial force of a crimp.
        node_xml = "".join(
            f'<node id="{i + 1}">{f(x)},{f(y)},{f(z)}</node>' for i, (x, y, z) in enumerate(nodes[:count])
        )
        constraint = vessel_mesh = vessel_sets = lumen = vessel_domain = vessel_bc = ""
    text = f"""<?xml version="1.0"?>
<febio_spec version="4.0"><Module type="solid"/>
<Control><analysis>STATIC</analysis><time_steps>{steps}</time_steps><step_size>{f(3.0 / steps)}</step_size>
<time_stepper type="default"><max_retries>8</max_retries><opt_iter>10</opt_iter><dtmin>{f(3.0 / steps / 64)}</dtmin><dtmax>{f(3.0 / steps)}</dtmax><aggressiveness>0</aggressiveness><cutback>0.5</cutback><dtforce>0</dtforce></time_stepper>
<solver type="solid"><symmetric_stiffness>non-symmetric</symmetric_stiffness><max_refs>25</max_refs>
<dtol>1e-8</dtol><etol>1e-12</etol><rtol>0</rtol><lstol>0.9</lstol>
<qn_method type="BFGS"><max_ups>0</max_ups></qn_method></solver></Control>
<Material>{wire_mat}
<material id="2" name="vessel" type="neo-Hookean"><density>1</density><E>{f(tube_E)}</E><v>0.3</v></material></Material>
<Mesh><Nodes name="N">{node_xml}</Nodes>
<Elements type="line2" name="Ring">{"".join(f'<elem id="{i + 1}">{a},{b}</elem>' for i, (a, b) in enumerate(ring_elems))}</Elements>
{vessel_mesh}
{sets}{vessel_sets}<NodeSet name="mid_struts">{join(mid)}</NodeSet>
<NodeSet name="at_0">{at_0}</NodeSet><NodeSet name="at_90">{quarter}</NodeSet>
<Edge name="ring_edge">{"".join(f'<line2 id="{i + 1}">{a},{b}</line2>' for i, (a, b) in enumerate(ring_elems))}</Edge>
{lumen}</Mesh>
<MeshDomains><BeamDomain name="Ring" mat="wire" type="invariant-beam"/>{vessel_domain}</MeshDomains>
<Boundary>
{vessel_bc}
<bc name="plane" node_set="mid_struts" type="zero displacement"><x_dof>0</x_dof><y_dof>0</y_dof><z_dof>1</z_dof></bc>
<bc name="no_y" node_set="at_0" type="zero displacement"><x_dof>0</x_dof><y_dof>1</y_dof><z_dof>0</z_dof></bc>
<bc name="no_x" node_set="at_90" type="zero displacement"><x_dof>1</x_dof><y_dof>0</y_dof><z_dof>0</z_dof></bc>
</Boundary>
<Loads>{loads}</Loads>
<Constraints>{constraint}{cylinder}</Constraints>
<LoadData>
<load_controller id="1" type="loadcurve"><interpolate>LINEAR</interpolate><extend>CONSTANT</extend>
<points><pt>0,0</pt><pt>1,1</pt><pt>2,1</pt><pt>3,0</pt></points></load_controller>
<load_controller id="2" type="loadcurve"><interpolate>LINEAR</interpolate><extend>CONSTANT</extend>
<points><pt>0,0</pt><pt>1,0</pt><pt>2,1</pt><pt>3,1</pt></points></load_controller>
{cylinder_curve}</LoadData></febio_spec>"""
    return text, count


class Deployment:
    """One run of the model, with the mean radius of the ring as output."""

    def __init__(self, prepare=None, **options):
        text, self.count = ring_in_tube(**options)
        self.model = read_feb_string(text)
        self.system = build_system(self.model, device=DEVICE, **FEBIO_4_13)
        if prepare is not None:
            prepare(self.system)  # before the run: a release, a round wire
        self.X = self.model.mesh.nodes[: self.count]
        self.entries = self.system.fields.entries_of("displacement", np.arange(self.count))
        self.results, self.states = run(self.system, keep_states=True)

    def at(self, time):
        """Index of the state at `time`."""
        return int(np.argmin([abs(s.time - time) for s in self.states]))

    def positions(self, state):
        return self.X + state.u.numpy()[self.entries]

    def radius(self, state):
        x = self.positions(state)
        return float(np.hypot(x[:, 0], x[:, 1]).mean())

    def radius_weights(self, k=-1):
        """d(mean radius of the ring at state `k`, by default the last)/du."""
        x = self.positions(self.states[k])
        r = np.hypot(x[:, 0], x[:, 1])
        weights = np.zeros((self.system.n, 3))
        weights[self.entries, 0] = x[:, 0] / r / self.count
        weights[self.entries, 1] = x[:, 1] / r / self.count
        return weights

    def difference(self, key, index, relative):
        array = self.system.parameters()[key]
        base = array.numpy().copy()
        h = relative * abs(base[index])
        values = []
        try:
            for sign in (1.0, -1.0):
                moved = base.copy()
                moved[index] += sign * h
                array.assign(moved)
                values.append(self.radius(run(self.system, keep_states=True)[1][-1]))
        finally:
            array.assign(base)
        return (values[0] - values[1]) / (2.0 * h)


class ElasticRing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.deployed = Deployment(crimp=1.5, tube_E=1.0, steps=30)

    def test_crimped_clear_of_the_wall_then_deployed(self):
        d = self.deployed
        contact = lambda k: d.results.states[k].contact["ring_on_vessel"]
        crimped = d.positions(d.states[d.at(1.0)])
        self.assertLess(np.hypot(crimped[:, 0], crimped[:, 1]).max() + WIRE, VESSEL_RADIUS)
        # Off while the ring is where the wall is; on, and nothing in reach.
        self.assertEqual(contact(d.at(0.5))["pairs"], 0)
        self.assertEqual(contact(d.at(2.0))["pairs"], 0)
        # Deployed: between the vessel's radius and its own, pressing on a
        # vessel that it has widened.
        final = d.radius(d.states[-1])
        self.assertTrue(VESSEL_RADIUS < final < RING_RADIUS)
        self.assertGreater(contact(-1)["pairs"], 20)
        self.assertTrue(-0.05 < contact(-1)["gap"] < 0.0)
        vessel = np.arange(d.count, len(d.model.mesh.nodes))
        moved = d.states[-1].u.numpy()[d.system.fields.entries_of("displacement", vessel)]
        outward = (moved[:, :2] * d.model.mesh.nodes[vessel][:, :2]).sum(axis=1)
        self.assertGreater(outward.max(), 0.3 * VESSEL_RADIUS)  # x . u > 0.3 r: more than 0.3 out

    def test_the_gradient_of_the_deployed_radius(self):
        """The ring is elastic and the steps are static, so the last state
        stands alone: the adjoint of that state."""
        d = self.deployed
        gradients, _ = parameter_gradient(d.system, d.states[-1], d.radius_weights())
        for key, index in (("Vessel.material", (0, 0)), ("ring_on_vessel.penalty", (0,)), ("Ring.section", (1,))):
            expected = d.difference(key, index, 1e-4)
            np.testing.assert_allclose(np.asarray(gradients[key])[index], expected, rtol=1e-5, err_msg=key)
        # A stiffer vessel holds the ring smaller.
        self.assertLess(np.asarray(gradients["Vessel.material"])[0, 0], 0.0)


def released_round_wire(system):
    """The simple nitinol level: E (and G) times 0.75 once the crimp starts
    to come off (from the first state past t = 2.05, between two time steps so
    that rounding of the time does not decide the state), and the section as a
    round wire of radius WIRE."""
    effective_modulus_nitinol_beam(system, "Ring", 2.05, RELEASE_FACTOR)
    round_wire(system, "Ring", WIRE)


RELEASE_FACTOR = 0.75


@comprehensive_tier("two runs of the ring and six for the differences, about a minute on CPU")
class ReleasedRing(unittest.TestCase):
    """The elastic ring with the simple nitinol level and its wire as one
    number (docs/design/beams.md, section 12): the gradient of the deployed
    mean radius with respect to the wire's E, the release factor and the
    wire radius, by the adjoint of the last state, against differences of
    runs (relative step 1e-4)."""

    @classmethod
    def setUpClass(cls):
        cls.deployed = Deployment(prepare=released_round_wire, crimp=1.5, tube_E=1.0, steps=30)
        cls.plain = Deployment(crimp=1.5, tube_E=1.0, steps=30)

    def test_the_release_softens_the_ring(self):
        """A softer ring opens the vessel less."""
        self.assertLess(self.deployed.radius(self.deployed.states[-1]), self.plain.radius(self.plain.states[-1]))

    def test_the_gradient_of_the_deployed_radius(self):
        d = self.deployed
        gradients, _ = parameter_gradient(d.system, d.states[-1], d.radius_weights())
        for key, index in (("Ring.section", (1,)), ("Ring.release_factor", (0,)), ("Ring.wire_radius", (0,))):
            expected = d.difference(key, index, 1e-4)
            np.testing.assert_allclose(np.asarray(gradients[key])[index], expected, rtol=1e-5, err_msg=key)
        # A stiffer wire, a smaller drop at release, a thicker wire: each opens the ring further.
        for key in ("Ring.section", "Ring.release_factor", "Ring.wire_radius"):
            index = 1 if key == "Ring.section" else 0
            self.assertGreater(np.asarray(gradients[key])[index], 0.0, key)


class SuperelasticRing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.deployed = Deployment(crimp=0.8, tube_E=30.0, steps=60, superelastic=True)
        cls.beam = next(t for t in cls.deployed.system.terms if getattr(t, "history", False))

    def test_it_sits_on_the_unloading_plateau(self):
        d = self.deployed
        crimped = self.beam.fiber_state(d.states[d.at(1.0)])[..., 0]
        deployed = self.beam.fiber_state(d.states[-1])[..., 0]
        self.assertEqual(crimped.max(), 1.0)
        self.assertTrue(0.1 < deployed.max() < 0.9)
        self.assertLess(d.radius(d.states[d.at(1.0)]), 0.5 * RING_RADIUS)
        # The stiff vessel hardly gives: the wire's surface is at its wall.
        np.testing.assert_allclose(d.radius(d.states[-1]) + WIRE, VESSEL_RADIUS, atol=0.05)

    def test_the_sweep_runs_through_the_whole_history(self):
        """Without differences (those are in the all tier): the gradient
        has the signs the mechanics gives. A stiffer vessel and a thicker
        wire hold the centerline smaller; a higher reverse start stress,
        which is the force the ring pushes back with, opens it."""
        d = self.deployed
        gradients = run_gradient(d.system, d.states, {-1: d.radius_weights()})
        self.assertLess(np.asarray(gradients["Vessel.material"])[0, 0], 0.0)
        self.assertLess(np.asarray(gradients["ring_on_vessel.radius"])[0], 0.0)
        names = self.beam.law.param_names
        self.assertGreater(np.asarray(gradients["Ring.law"])[0, names.index("s_MA_s")], 0.0)

    @all_tier("differences of whole runs of the superelastic deployment; 92 s on CPU, 50 s on a P100 (warm)")
    def test_the_gradient_through_the_history(self):
        d = self.deployed
        gradients = run_gradient(d.system, d.states, {-1: d.radius_weights()})
        names = self.beam.law.param_names
        cases = (
            ("Vessel.material", (0, 0), 1e-4),
            ("Ring.law", (0, names.index("s_MA_s")), 1e-5),
            ("Ring.law", (0, names.index("E_A")), 1e-5),
            ("ring_on_vessel.radius", (0,), 1e-4),
        )
        for key, index, relative in cases:
            expected = d.difference(key, index, relative)
            np.testing.assert_allclose(np.asarray(gradients[key])[index], expected, rtol=1e-5, err_msg=f"{key}{index}")


if __name__ == "__main__":
    unittest.main()
