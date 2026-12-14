# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""A beam against a surface: the smooth form of the edge-to-surface contact
potential (contact/edge_to_surface.py, "smooth edge-to-surface contact
potential") with the beam that carries gradients
(elements/invariant_beam_domain.py).

FEBio counterpart: FEEdgeToSurfaceContactPotential for the interface, in
FEBio's form, which is held against FEBio in tests/test_edge_to_surface.py.
The smooth form, the wire radius and the beam are not FEBio's. Unverified
against FEBio; consistency checks:

    it holds           a cantilever wire pressed onto a fixed plate by a
                       tip force: the wire's surface stays above the plate,
                       and the pairs act
    the wire radius    a thicker wire rests with its centerline higher, by
                       about the difference of the radii
    the tangent        against differences of the residual, with contact
    gradients          `parameter_gradient` at the last state against
                       differences of runs for kc, the section and the
                       load; and the reverse sweep with a superelastic
                       section in contact
    the input          FEBio's type runs in FEBio's form, and in the smooth
                       form in a run built with contact="smooth"

And the penalty form, `edge-to-surface sliding` (contact/edge_sliding.py):
what FEBio's sliding-elastic does, frictionless and in compression, with an
edge for the primary surface. Not a FEBio interface. The closest point of a
triangle against a search; the wire resting on a plate of large facets; a
symmetric tangent that is the derivative of the residual; gradients for the
penalty, the radius of the wire, the section and the load; a plate that
gives way under the wire; a plate moved into it, whose prescribed increment
loads the wire in the first iteration and whose reaction counts the contact
force, as FEBio's does; and the reverse sweep with a
superelastic section.
"""

import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import FEBIO_4_13
from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.assembly.coloring import check_tangent
from febio_warp.contact.edge_sliding import TYPE as SLIDING
from febio_warp.contact.edge_sliding import EdgeSliding, closest_barycentric
from febio_warp.contact.edge_to_surface import SMOOTH_TYPE, TYPE, EdgeToSurfacePotential
from febio_warp.io import read_feb_string
from febio_warp.sensitivity.adjoint import parameter_gradient
from febio_warp.sensitivity.over_steps import run_gradient

RADIUS = 0.25
AREA, INERTIA = np.pi * RADIUS**2, np.pi * RADIUS**4 / 4.0
LENGTH, ELEMENTS = 10.0, 10
R_IN, R_OUT = 0.1, 0.2


def wire_over_plate(
    height=1.0,
    radius=RADIUS,
    force=0.6,
    contact=SMOOTH_TYPE,
    superelastic=False,
    steps=10,
    r_in=R_IN,
    r_out=R_OUT,
    kc=1e-3,
    penalty=50.0,
    plate_free=False,
    lift=0.0,
    min_residual=0.0,
):
    """A wire along x at `height` above a fixed plate whose top is z = 0,
    clamped at x = 0 and pushed down at its tip. With `lift`, the plate is
    moved up by that much instead (prescribed displacement on its nodes).

    min_residual is 0 by default here, not FEBio's 1e-20, so that every time
    step stops on dtol and etol, whose norms are far above round-off and the
    same from run to run, and not on the residual norm, which is at round-off
    when it decides (about 6e-21 in the last step of OnAPlate): the order of
    the sums on a GPU moves it across 1e-20 from one run to the next. A run
    that stops one iteration sooner ends 1.2e-11 away in the weighted sum of
    the gradient tests, which a difference of runs with h = 1e-5 I2 turns
    into a gradient of 2e-4 where there is none."""
    nodes, n = [], ELEMENTS + 1
    for i in range(n):
        nodes.append((LENGTH * i / ELEMENTS, 0.0, height))
    # The plate: 6 x 1 x 1 hex8, 12 by 2 by 1, under the wire.
    px = np.linspace(-1.0, 11.0, 7)
    first = len(nodes)
    for z in (-1.0, 0.0):
        for y in (-1.0, 1.0):
            for x in px:
                nodes.append((float(x), y, z))
    node = lambda column, row, layer: first + layer * 14 + row * 7 + column + 1
    hexes, facets = [], []
    for k in range(6):
        hexes.append([node(k, 0, 0), node(k + 1, 0, 0), node(k + 1, 1, 0), node(k, 1, 0),
                      node(k, 0, 1), node(k + 1, 0, 1), node(k + 1, 1, 1), node(k, 1, 1)])  # fmt: skip
        facets.append([node(k, 0, 1), node(k + 1, 0, 1), node(k + 1, 1, 1), node(k, 1, 1)])
    join = lambda rows: ",".join(str(v) for v in rows)
    node_xml = "".join(f'<node id="{i + 1}">{x!r},{y!r},{z!r}</node>' for i, (x, y, z) in enumerate(nodes))
    wire_xml = "".join(f'<elem id="{i + 1}">{i + 1},{i + 2}</elem>' for i in range(ELEMENTS))
    hex_xml = "".join(f'<elem id="{100 + i}">{join(h)}</elem>' for i, h in enumerate(hexes))
    edge_xml = "".join(f'<line2 id="{i + 1}">{i + 1},{i + 2}</line2>' for i in range(ELEMENTS))
    facet_xml = "".join(f'<quad4 id="{i + 1}">{join(f)}</quad4>' for i, f in enumerate(facets))
    plate_nodes = join(range(first + 1, len(nodes) + 1))
    section = f"<G>19000.0</G><A>{AREA!r}</A><A1>{AREA!r}</A1><A2>{AREA!r}</A2><I1>{INERTIA!r}</I1><I2>{INERTIA!r}</I2>"
    if superelastic:
        wire = (
            f'<material id="1" name="wire" type="superelastic beam"><density>1</density>{section}<E>50000.0</E>'
            "<E_martensite>30000.0</E_martensite><eps_L>0.05</eps_L><s_AM_s>400.0</s_AM_s><s_AM_f>500.0</s_AM_f>"
            "<s_MA_s>250.0</s_MA_s><s_MA_f>150.0</s_MA_f></material>"
        )
    else:
        wire = f'<material id="1" name="wire" type="linear-beam"><density>1</density><E>50000.0</E>{section}</material>'
    more = f"<radius>{radius!r}</radius>" if contact == SMOOTH_TYPE else "<R0_min>0</R0_min><w_tol>0</w_tol>"
    settings = f"<kc>{kc!r}</kc><p>4</p><R_in>{r_in}</R_in><R_out>{r_out}</R_out>{more}"
    if contact == SLIDING:
        settings = f"<penalty>{penalty!r}</penalty><radius>{radius!r}</radius><search_radius>1.0</search_radius>"
    # The plate fixed everywhere, or only at its bottom (its first 14 nodes).
    held = join(range(first + 1, first + 15)) if plate_free else plate_nodes
    lift_xml = (
        f'<bc name="lift" node_set="plate" type="prescribed displacement"><dof>z</dof><value lc="1">{lift!r}</value>'
        "<relative>0</relative></bc>"
        if lift
        else ""
    )
    return f"""<?xml version="1.0"?>
<febio_spec version="4.0"><Module type="solid"/>
<Control><analysis>STATIC</analysis><time_steps>{steps}</time_steps><step_size>{1.0 / steps!r}</step_size>
<solver type="solid"><symmetric_stiffness>non-symmetric</symmetric_stiffness><max_refs>25</max_refs>
<dtol>1e-9</dtol><etol>1e-14</etol><rtol>0</rtol><lstol>0.9</lstol><min_residual>{min_residual!r}</min_residual>
<qn_method type="BFGS"><max_ups>0</max_ups></qn_method></solver></Control>
<Material>{wire}
<material id="2" name="plate" type="neo-Hookean"><density>1</density><E>1000</E><v>0.3</v></material></Material>
<Mesh><Nodes name="N">{node_xml}</Nodes>
<Elements type="line2" name="Wire">{wire_xml}</Elements>
<Elements type="hex8" name="Plate">{hex_xml}</Elements>
<NodeSet name="clamped">1</NodeSet><NodeSet name="tip">{n}</NodeSet><NodeSet name="plate">{held}</NodeSet>
<Edge name="wire_edge">{edge_xml}</Edge>
<Surface name="plate_top">{facet_xml}</Surface></Mesh>
<MeshDomains><BeamDomain name="Wire" mat="wire" type="invariant-beam"/><SolidDomain name="Plate" mat="plate"/></MeshDomains>
<Boundary>
<bc name="hold" node_set="clamped" type="zero displacement"><x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof></bc>
<bc name="clamp" node_set="clamped" type="zero rotation"><u_dof>1</u_dof><v_dof>1</v_dof><w_dof>1</w_dof></bc>
<bc name="fix" node_set="plate" type="zero displacement"><x_dof>1</x_dof><y_dof>1</y_dof><z_dof>{0 if lift else 1}</z_dof></bc>
{lift_xml}</Boundary>
<Loads><nodal_load name="push" node_set="tip" type="nodal_load"><relative>0</relative><dof>z</dof>
<scale lc="1">{-force!r}</scale></nodal_load></Loads>
<Constraints><constraint name="wire_on_plate" type="{contact}" surface="plate_top">
{settings}<edgelist>wire_edge</edgelist></constraint></Constraints>
<LoadData><load_controller id="1" type="loadcurve"><interpolate>LINEAR</interpolate><extend>CONSTANT</extend>
<points><pt>0,0</pt><pt>1,1</pt></points></load_controller></LoadData></febio_spec>"""


def solve(text, **options):
    system = build_system(read_feb_string(text), device=DEVICE, **{**FEBIO_4_13, **options})
    results, states = run(system, keep_states=True)
    return system, results, states


def wire_displacements(system, states, k=-1):
    return states[k].u.numpy()[system.fields.entries_of("displacement", np.arange(ELEMENTS + 1))]


def interface(system):
    return next(t for t in system.terms if isinstance(t, EdgeToSurfacePotential))


class OnAPlate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.system, cls.results, cls.states = solve(wire_over_plate())

    def test_the_wire_stays_above_the_plate(self):
        u = wire_displacements(self.system, self.states)
        surface = 1.0 + u[:, 2] - RADIUS  # the lowest point of the wire at each node
        # Without the plate the tip would be far below it.
        free = 0.6 * LENGTH**3 / (3.0 * 50000.0 * INERTIA)
        self.assertGreater(free, 1.2)
        self.assertGreater(surface.min(), 0.0)
        self.assertLess(surface.min(), R_OUT)
        self.assertEqual(interface(self.system).tier, "smooth")
        self.assertGreater(interface(self.system).pairs, 0)
        # The first steps are free of the plate; then the pairs come in.
        pairs = [r.contact["wire_on_plate"]["pairs"] for r in self.results.states[1:]]
        self.assertEqual(pairs[0], 0)
        self.assertGreater(pairs[-1], 0)

    def test_a_thicker_wire_rests_higher(self):
        """A pair's distance is taken from the wire's surface: a wire of
        radius 0.4 comes to rest with its surface as far from the plate as
        the wire of radius 0.25 does (within R_out), so its centerline is
        higher by about the difference of the radii."""
        thick, _, states = solve(wire_over_plate(radius=0.4))
        tip_thin = 1.0 + wire_displacements(self.system, self.states)[-1, 2]
        tip_thick = 1.0 + wire_displacements(thick, states)[-1, 2]
        for tip, radius in ((tip_thin, RADIUS), (tip_thick, 0.4)):
            self.assertTrue(0.0 < tip - radius < R_OUT)
        np.testing.assert_allclose(tip_thick - tip_thin, 0.4 - RADIUS, atol=0.2 * R_OUT)

    def test_the_tangent_with_contact(self):
        found = check_tangent(self.system, self.states[-1], self.states[-2])
        self.assertLess(found.difference, 1e-6 * found.scale)

    def test_gradients_against_differences_of_runs(self):
        system, states = self.system, self.states
        weights = np.random.default_rng(0).standard_normal((system.n, 3))
        gradients, _ = parameter_gradient(system, states[-1], weights)

        def output():
            return float((weights * run(system, keep_states=True)[1][-1].u.numpy()).sum())

        for key, indices in (
            ("wire_on_plate.kc", [(0,)]),
            ("Wire.section", [(1,), (6,), (7,)]),
            ("push.scale", [(0,)]),
        ):
            array = system.parameters()[key]
            base = array.numpy().copy()
            for index in indices:
                h = 1e-5 * abs(base[index])
                values = []
                for sign in (1.0, -1.0):
                    moved = base.copy()
                    moved[index] += sign * h
                    array.assign(moved)
                    values.append(output())
                array.assign(base)
                expected = (values[0] - values[1]) / (2.0 * h)
                found = np.asarray(gradients[key])[index]
                # I2 has no part in bending toward the plate: held to zero
                # beside the largest gradient of its array.
                floor = 1e-6 * abs(np.asarray(gradients[key])).max()
                np.testing.assert_allclose(found, expected, rtol=2e-5, atol=floor, err_msg=f"{key}{index}")


class WithASuperelasticSection(unittest.TestCase):
    def test_the_reverse_sweep_through_contact(self):
        """The wire with its superelastic section, pushed hard enough that
        fibers near the clamp transform while it lies on the plate: the
        sweep carries the fiber states, and the contact tangent is in every
        step's matrix."""
        system, _, states = solve(wire_over_plate(height=2.0, force=1.0, superelastic=True, steps=20))
        beam = next(t for t in system.terms if getattr(t, "history", False))
        self.assertGreater(beam.fiber_state(states[-1])[..., 0].max(), 0.05)
        self.assertGreater(interface(system).pairs, 0)
        weights = np.random.default_rng(0).standard_normal((system.n, 3))
        gradients = run_gradient(system, states, {-1: weights})

        def output():
            return float((weights * run(system, keep_states=True)[1][-1].u.numpy()).sum())

        for key, index in (
            ("Wire.law", (0, 0)),
            ("Wire.law", (0, 3)),
            ("wire_on_plate.kc", (0,)),
            ("push.scale", (0,)),
        ):
            array = system.parameters()[key]
            base = array.numpy().copy()
            h = 1e-6 * max(abs(base[index]), 1e-3)
            values = []
            for sign in (1.0, -1.0):
                moved = base.copy()
                moved[index] += sign * h
                array.assign(moved)
                values.append(output())
            array.assign(base)
            expected = (values[0] - values[1]) / (2.0 * h)
            found = np.asarray(gradients[key])[index]
            np.testing.assert_allclose(found, expected, rtol=1e-4, atol=1e-9 * abs(expected), err_msg=f"{key}{index}")


class Sliding(unittest.TestCase):
    """The penalty form: `edge-to-surface sliding`
    (contact/edge_sliding.py). The gap is to the facet itself."""

    @classmethod
    def setUpClass(cls):
        cls.system, cls.results, cls.states = solve(wire_over_plate(contact=SLIDING))
        cls.term = next(t for t in cls.system.terms if isinstance(t, EdgeSliding))

    def test_the_wire_rests_on_the_plate(self):
        """With facets 2 across, which the contact potential in FEBio's form
        cannot hold a wire on: the wire's surface comes to the plate and
        goes into it by the contact force over the penalty and no more."""
        u = wire_displacements(self.system, self.states)
        surface = 1.0 + u[:, 2] - RADIUS
        self.assertGreater(self.term.pairs, 0)
        gap = self.results.states[-1].contact["wire_on_plate"]["gap"]
        self.assertTrue(-0.05 < gap < 0.0)
        # The gap is at the points of the edge (two Gauss points an
        # element). The tip node is past the last of them and a little lower.
        self.assertTrue(-0.06 < surface.min() <= gap + 1e-12)
        # Each pressing point carries penalty x length x penetration, so the
        # deepest is bounded by the whole load over the stiffness of one.
        weight = self.term._weight.numpy().min()
        self.assertLess(-gap, 0.6 / (50.0 * weight))
        # Free of the plate at first.
        self.assertEqual(self.results.states[1].contact["wire_on_plate"]["pairs"], 0)

    def test_the_closest_point_of_a_triangle(self):
        """Face, edge and corner, against a search over the triangle."""
        import warp as wp

        @wp.kernel
        def probe(p: wp.array(dtype=wp.vec3d), out: wp.array(dtype=wp.vec3d)):
            i = wp.tid()
            a = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
            b = wp.vec3d(wp.float64(1.0), wp.float64(0.0), wp.float64(0.0))
            c = wp.vec3d(wp.float64(0.0), wp.float64(1.0), wp.float64(0.5))
            out[i] = closest_barycentric(p[i], a, b, c)

        rng = np.random.default_rng(3)
        points = rng.uniform(-1.0, 2.0, size=(200, 3))
        out = wp.zeros(200, dtype=wp.vec3d, device=DEVICE)
        wp.launch(
            probe, dim=200, inputs=[wp.array(points, dtype=wp.vec3d, device=DEVICE)], outputs=[out], device=DEVICE
        )
        bary = out.numpy()
        corners = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.5]])
        np.testing.assert_allclose(bary.sum(axis=1), 1.0, atol=1e-14)
        self.assertGreaterEqual(bary.min(), 0.0)
        found = np.linalg.norm(points - bary @ corners, axis=1)
        # No point of a fine lattice over the triangle is closer.
        s, t = np.meshgrid(np.linspace(0, 1, 201), np.linspace(0, 1, 201))
        keep = s + t <= 1.0
        lattice = np.stack([1 - s[keep] - t[keep], s[keep], t[keep]], axis=1) @ corners
        best = np.linalg.norm(points[:, None, :] - lattice[None], axis=2).min(axis=1)
        self.assertTrue((found <= best + 1e-12).all())
        np.testing.assert_allclose(found, best, atol=5e-3)
        self.assertTrue(((bary == 0.0).sum(axis=1) == 2).any())  # a corner
        self.assertTrue(((bary == 0.0).sum(axis=1) == 1).any())  # an edge
        self.assertTrue(((bary > 0.0).all(axis=1)).any())  # the face

    def test_the_tangent_is_symmetric_and_the_derivative_of_the_residual(self):
        found = check_tangent(self.system, self.states[-1], self.states[-2])
        self.assertLess(found.difference, 1e-6 * found.scale)
        K = self.term.contact_matrix(self.system.free)
        dense = np.zeros((self.system.n, 3, self.system.n, 3))
        nnz = K.nnz_sync()
        rows, cols = K.uncompress_rows().numpy()[:nnz], K.columns.numpy()[:nnz]
        np.add.at(dense, (rows, slice(None), cols), K.values.numpy()[:nnz])
        dense = dense.reshape(3 * self.system.n, -1)
        self.assertGreater(abs(dense).max(), 0.0)
        self.assertLess(abs(dense - dense.T).max(), 1e-10 * abs(dense).max())

    def test_gradients_against_differences_of_runs(self):
        """The penalty, the radius of the wire, the section and the load."""
        system, states = self.system, self.states
        weights = np.random.default_rng(0).standard_normal((system.n, 3))
        gradients, _ = parameter_gradient(system, states[-1], weights)

        def output():
            return float((weights * run(system, keep_states=True)[1][-1].u.numpy()).sum())

        cases = (
            ("wire_on_plate.penalty", [(0,)]),
            ("wire_on_plate.radius", [(0,)]),
            ("Wire.section", [(1,), (6,)]),
            ("push.scale", [(0,)]),
        )
        for key, indices in cases:
            array = system.parameters()[key]
            base = array.numpy().copy()
            for index in indices:
                h = 1e-5 * abs(base[index])
                values = []
                for sign in (1.0, -1.0):
                    moved = base.copy()
                    moved[index] += sign * h
                    array.assign(moved)
                    values.append(output())
                array.assign(base)
                expected = (values[0] - values[1]) / (2.0 * h)
                found = np.asarray(gradients[key])[index]
                np.testing.assert_allclose(found, expected, rtol=1e-4, err_msg=f"{key}{index}")

    def test_a_plate_that_gives_way(self):
        """The plate held at its bottom only: its top goes down under the
        wire, the forces on its nodes being those on the wire reversed, and
        the tangent of the pairs couples the two bodies."""
        system, results, states = solve(wire_over_plate(contact=SLIDING, plate_free=True, penalty=200.0))
        top_nodes = np.arange(ELEMENTS + 1 + 14, ELEMENTS + 1 + 28)
        top = states[-1].u.numpy()[system.fields.entries_of("displacement", top_nodes)]
        self.assertLess(top[:, 2].min(), -1e-5)
        self.assertGreater(results.states[-1].contact["wire_on_plate"]["pairs"], 0)
        found = check_tangent(system, states[-1], states[-2])
        self.assertLess(found.difference, 1e-6 * found.scale)

    def test_a_plate_moved_into_the_wire(self):
        """The plate's nodes prescribed to rise by 1 under the wire, which
        has no load of its own: from t = 0.8 the plate lifts it. In the
        first iteration of a time step the prescribed increment times the
        tangent of the pairs is the wire's load (apply_own_tangent), so the
        last time step, in contact from the one before, converges as Newton
        does: measured, 4 iterations, and 8 without that load; the test
        allows 5. With FEBio's min_residual: a count of iterations, not a
        difference of runs."""
        system, results, states = solve(wire_over_plate(contact=SLIDING, force=0.0, lift=1.0, min_residual=1e-20))
        pairs = [s.contact["wire_on_plate"]["pairs"] for s in results.states]
        self.assertEqual(pairs[1], 0)
        self.assertGreater(pairs[-2], 0)
        self.assertLessEqual(results.states[-1].iterations, 5)
        self.assertGreater(wire_displacements(system, states)[:, 2].max(), 0.4)

    def test_the_reaction_of_the_lifted_plate_counts_the_contact_force(self):
        """The plate is prescribed and moves rigidly, so its elements carry no
        force: its reaction is the contact force on its nodes, as FEBio
        reports it (FEResidualVector::Assemble), the opposite of that on
        the wire."""
        system, results, states = solve(wire_over_plate(contact=SLIDING, force=0.0, lift=1.0))
        term = next(t for t in system.terms if isinstance(t, EdgeSliding))
        force = wp.zeros(system.n, dtype=wp.vec3d, device=system.device)
        term.update(states[-1])
        term.residual(states[-1], None, force)
        force = force.numpy()
        wire = system.fields.entries_of("displacement", np.arange(ELEMENTS + 1))
        plate = system.fields.entries_of("displacement", np.arange(ELEMENTS + 1, ELEMENTS + 29))
        reaction = results.states[-1].reaction_force[ELEMENTS + 1 :, 2].sum()
        self.assertLess(reaction, -1.0)
        self.assertAlmostEqual(reaction, force[plate, 2].sum(), delta=1e-9 * abs(reaction))
        self.assertAlmostEqual(reaction, -force[wire, 2].sum(), delta=1e-9 * abs(reaction))

    def test_the_reverse_sweep_with_a_superelastic_section(self):
        text = wire_over_plate(height=2.0, force=1.0, superelastic=True, steps=20, contact=SLIDING)
        system, _, states = solve(text)
        beam = next(t for t in system.terms if getattr(t, "history", False))
        self.assertGreater(beam.fiber_state(states[-1])[..., 0].max(), 0.05)
        term = next(t for t in system.terms if isinstance(t, EdgeSliding))
        self.assertGreater(term.pairs, 0)
        weights = np.random.default_rng(0).standard_normal((system.n, 3))
        gradients = run_gradient(system, states, {-1: weights})

        def output():
            return float((weights * run(system, keep_states=True)[1][-1].u.numpy()).sum())

        for key, index in (("Wire.law", (0, 0)), ("wire_on_plate.penalty", (0,)), ("wire_on_plate.radius", (0,))):
            array = system.parameters()[key]
            base = array.numpy().copy()
            h = 1e-6 * max(abs(base[index]), 1e-3)
            values = []
            for sign in (1.0, -1.0):
                moved = base.copy()
                moved[index] += sign * h
                array.assign(moved)
                values.append(output())
            array.assign(base)
            expected = (values[0] - values[1]) / (2.0 * h)
            found = np.asarray(gradients[key])[index]
            np.testing.assert_allclose(found, expected, rtol=2e-4, err_msg=f"{key}{index}")


class TheInput(unittest.TestCase):
    def test_the_coverage_report(self):
        report = inspect_model(read_feb_string(wire_over_plate()))
        self.assertTrue(report.runnable, msg=report.table())
        notes = [e.note for e in report.entries if e.febio_name == SMOOTH_TYPE]
        self.assertTrue(any("FEBio will not read this input" in n for n in notes))
        negative = inspect_model(read_feb_string(wire_over_plate(radius=-0.1)))
        self.assertFalse(negative.runnable)

    def test_febios_type_in_both_forms(self):
        """FEBio's `edge-to-surface contact potential` on the same model:
        FEBio's form by default, the smooth form in a run built with
        contact="smooth". FEBio's type has no radius: the wire is its
        centerline, and its radius goes into R_in (0.25 here, with an R_out
        of 0.5), as an input for FEBio would have it. The smooth form then
        holds the centerline off the plate by about that much."""
        ends = {}
        # One value of `contact` governs this interface too: the weights of
        # FEBio develop since a2a2bdac, or those of 4.13.0.
        weights = {"febio-dev": "reference", "febio-4.13": "current", "smooth": "reference"}
        for form, contact in (("febio", "febio-dev"), ("febio", "febio-4.13"), ("smooth", "smooth")):
            text = wire_over_plate(height=1.0, contact=TYPE, r_in=0.25, r_out=0.5, kc=0.05)
            system, _, states = solve(text, contact=contact)
            self.assertEqual(interface(system).potential.weight_mode, weights[contact])
            self.assertEqual(interface(system).tier, contact)
            self.assertEqual(interface(system).radius, 0.0)
            ends[contact if form == "febio" else form] = 1.0 + wire_displacements(system, states)[:, 2]
        self.assertTrue(0.1 < ends["smooth"].min() < 0.5)
        # FEBio's form does not hold it on this mesh: its facet points are
        # at the facet nodes, 2 apart here against an R_out of 0.5, and the
        # wire goes down between them. FEBio's interface wants facets of
        # the size of R_out; the smooth form places points by facet size.
        self.assertLess(ends["febio-4.13"].min(), 0.0)
        self.assertLess(ends["febio-dev"].min(), 0.0)


if __name__ == "__main__":
    unittest.main()
