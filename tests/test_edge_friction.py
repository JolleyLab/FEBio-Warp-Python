# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Friction on the edge-to-surface sliding contact (contact/edge_friction.py),
FEBio-Warp only: FEBio's interface has no friction, so there is no FEBio
reference. Checked here in closed form and against central differences.

The input: a plate of held shells (tri3 or quad4), and a truss segment of two
nodes lying on it, pressed by a nodal force on each node and then dragged
along x by a prescribed displacement of both nodes (y held). The segment does
not stretch, so the reaction of each node in x is its friction force, and in
z its normal force is the nodal force. With W the weight of a node, eps the
penalty, mu the coefficient and N the nodal force, the traction per unit
weight follows the one-dimensional return mapping T <- clip(T + eps dx,
mu N / W) over the time steps of the drag (dx the drag of the time step),
starting from 0 when the node comes into contact.
"""

import itertools
import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.contact.edge_to_surface_sliding import EdgeToSurfaceSliding
from febio_warp.coverage import IMPLEMENTED
from febio_warp.io import read_feb_string

PENALTY = 1000.0
FORCE = 1.0  # the nodal force on each node of the segment
LENGTH = 0.4  # of the segment, so W = 0.2 at each node
DRAG = 0.012  # in 10 time steps


def plate_input(mu=0.3, tri=True, slope=0.0, steps=(10, 10), drag=DRAG, start=0.2, friction=True):
    """The plate z = slope x over [-1, 2] x [0, 1] in 3 x 1 cells (tri3: two
    per cell) and the segment from (start, 0.5) along x, LENGTH long, on it.
    Time steps of 0.1: `steps[0]` pressing (t = 0 to 1) and `steps[1]`
    dragging by `drag` (t = 1 to 2)."""
    xs = [-1.0, 0.0, 1.0, 2.0]
    plate = [(x, y, slope * x) for y in (0.0, 1.0) for x in xs]
    nodes = "".join(f'\t\t\t<node id="{k + 1}">{x},{y},{z}</node>\n' for k, (x, y, z) in enumerate(plate))
    a, b = start, start + LENGTH
    wire = [(a, 0.5, slope * a), (b, 0.5, slope * b)]
    nodes_wire = "".join(f'\t\t\t<node id="{9 + k}">{x},{y},{z}</node>\n' for k, (x, y, z) in enumerate(wire))
    cells = [(1 + i, 2 + i, 6 + i, 5 + i) for i in range(3)]
    if tri:
        shells = [(p, q, r) for (p, q, r, s) in cells] + [(p, r, s) for (p, q, r, s) in cells]
        kind = "tri3"
    else:
        shells, kind = cells, "quad4"
    elems = "".join(f'\t\t\t<elem id="{k + 1}">{",".join(map(str, c))}</elem>\n' for k, c in enumerate(shells))
    facets = "".join(f'\t\t\t<{kind} id="{k + 1}">{",".join(map(str, c))}</{kind}>\n' for k, c in enumerate(shells))
    n = len(shells)
    fric = f"\t\t\t<fric_coeff>{mu}</fric_coeff>\n" if friction else ""
    total = steps[0] + steps[1]
    return f"""<?xml version="1.0" encoding="ISO-8859-1"?>
<febio_spec version="4.0">
	<Module type="solid"/>
	<Control>
		<analysis>STATIC</analysis>
		<time_steps>{total}</time_steps>
		<step_size>0.1</step_size>
		<solver type="solid">
			<symmetric_stiffness>non-symmetric</symmetric_stiffness>
			<max_refs>25</max_refs>
			<dtol>1e-9</dtol>
			<etol>1e-14</etol>
			<rtol>0</rtol>
			<lstol>0</lstol>
			<qn_method type="BFGS"><max_ups>0</max_ups></qn_method>
		</solver>
	</Control>
	<Material>
		<material id="1" name="plate" type="neo-Hookean"><density>1</density><E>100</E><v>0.3</v></material>
		<material id="2" name="wire" type="linear truss"><density>1</density><E>1000</E></material>
	</Material>
	<Mesh>
		<Nodes name="Plate">
{nodes}		</Nodes>
		<Nodes name="Wire">
{nodes_wire}		</Nodes>
		<Elements type="{kind}" name="Plate">
{elems}		</Elements>
		<Elements type="line2" name="Wire">
			<elem id="{n + 1}">9,10</elem>
		</Elements>
		<Edge name="wire">
			<line2 id="1">9,10</line2>
		</Edge>
		<Surface name="plate_top">
{facets}		</Surface>
		<NodeSet name="plate">1,2,3,4,5,6,7,8</NodeSet>
		<NodeSet name="wire">9,10</NodeSet>
	</Mesh>
	<MeshDomains>
		<ShellDomain name="Plate" mat="plate"><shell_thickness>0.1</shell_thickness></ShellDomain>
		<BeamDomain name="Wire" mat="wire" type="linear-truss"><cross_sectional_area>0.01</cross_sectional_area></BeamDomain>
	</MeshDomains>
	<Boundary>
		<bc name="plate" node_set="plate" type="zero displacement"><x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof></bc>
		<bc name="plate_shell" node_set="plate" type="zero shell displacement"><sx_dof>1</sx_dof><sy_dof>1</sy_dof><sz_dof>1</sz_dof></bc>
		<bc name="wire_y" node_set="wire" type="zero displacement"><y_dof>1</y_dof></bc>
		<bc name="wire_x" node_set="wire" type="prescribed displacement">
			<dof>x</dof>
			<value lc="2">{drag}</value>
			<relative>0</relative>
		</bc>
	</Boundary>
	<Loads>
		<nodal_load name="press" node_set="wire" type="nodal_force">
			<value lc="1">{-FORCE * slope / np.hypot(1.0, slope)},0,{-FORCE / np.hypot(1.0, slope)}</value>
		</nodal_load>
	</Loads>
	<Constraints>
		<constraint name="wire_on_plate" surface="plate_top" type="edge-to-surface sliding contact">
			<tolerance>0.1</tolerance>
			<penalty>{PENALTY}</penalty>
			<search_tol>0.01</search_tol>
			<seg_up>0</seg_up>
			<search_radius>0</search_radius>
{fric}			<edgelist>wire</edgelist>
		</constraint>
	</Constraints>
	<LoadData>
		<load_controller id="1" type="loadcurve"><interpolate>LINEAR</interpolate>
			<points><pt>0,0</pt><pt>1,1</pt><pt>{total / 10},1</pt></points></load_controller>
		<load_controller id="2" type="loadcurve"><interpolate>LINEAR</interpolate>
			<points><pt>0,0</pt><pt>1,0</pt><pt>{total / 10},1</pt></points></load_controller>
	</LoadData>
</febio_spec>
"""


def build(**kwargs):
    model = read_feb_string(plate_input(**kwargs))
    return model, build_system(model, device=DEVICE)


def contact(system) -> EdgeToSurfaceSliding:
    return next(t for t in system.terms if isinstance(t, EdgeToSurfaceSliding))


def expected_friction(mu, steps=(10, 10), drag=DRAG):
    """The friction force on one node, per time step from the first state:
    0 while pressing, then the return mapping of the drag."""
    W = LENGTH / 2
    cap = mu * FORCE / W
    out, T = [0.0] * (steps[0] + 1), 0.0
    for _ in range(steps[1]):
        T = min(T + PENALTY * drag / steps[1], cap)
        out.append(W * T)
    return np.array(out)


class CoverageTests(unittest.TestCase):
    def test_fric_coeff_is_ours(self):
        report = inspect_model(read_feb_string(plate_input()))
        self.assertTrue(report.runnable, msg=report.table())
        entry = next(e for e in report.entries if e.febio_name == "edge-to-surface sliding contact")
        self.assertEqual(entry.status, IMPLEMENTED)
        self.assertIn("FEBio-Warp only", entry.note)

    def test_negative_coefficient_is_refused(self):
        self.assertFalse(inspect_model(read_feb_string(plate_input(mu=-0.1))).runnable)


class ClosedFormTests(unittest.TestCase):
    def check(self, mu, tri):
        model, system = build(mu=mu, tri=tri)
        results = run(system)
        wire = model.mesh.node_index([9, 10])
        R = np.stack([s.reaction_force[wire] for s in results.states])
        expected = expected_friction(mu)
        # The reaction holds the node against the friction: R_x = -F_x.
        np.testing.assert_allclose(-R[:, 0, 0], expected, atol=1e-9)
        np.testing.assert_allclose(-R[:, 1, 0], expected, atol=1e-9)
        return results, expected

    def test_stick_then_slip_on_tri3(self):
        """Stick while the traction is below the cap, then mu N per node in
        every time step of the slide (the return mapping keeps it)."""
        _, expected = self.check(0.3, tri=True)
        self.assertLess(expected[11], 0.3 * FORCE)
        self.assertAlmostEqual(expected[-1], 0.3 * FORCE)

    def test_stick_then_slip_on_quad4(self):
        self.check(0.3, tri=False)

    def test_stick_throughout(self):
        """With mu large the nodes stick: eps W times the drag."""
        _, expected = self.check(10.0, tri=True)
        self.assertAlmostEqual(expected[-1], PENALTY * LENGTH / 2 * DRAG)

    def test_without_friction_is_febio_interface(self):
        """fric_coeff 0 and no fric_coeff give the same run to the last bit."""
        runs = []
        for kwargs in ({"mu": 0.0}, {"friction": False}):
            model, system = build(**kwargs)
            runs.append(np.stack([s.displacement for s in run(system).states]))
        np.testing.assert_array_equal(runs[0], runs[1])

    def test_slides_across_facets(self):
        """Dragged by 1.2 the segment crosses a facet boundary (x = 1) and
        keeps mu N in slip."""
        model, system = build(mu=0.3, tri=True, drag=1.2, start=0.4, steps=(10, 20))
        results = run(system)
        wire = model.mesh.node_index([9, 10])
        R = np.array([s.reaction_force[wire][:, 0] for s in results.states])
        np.testing.assert_allclose(-R[-10:], 0.3 * FORCE, atol=1e-9)
        self.assertGreater(results.states[-1].displacement[wire][1, 0] + 0.4 + LENGTH, 1.0)


class TangentTests(unittest.TestCase):
    def test_tangent_against_differences(self):
        """On a sloped tri3 plate, at states in stick (with no traction and
        with one) and in slip, and with the anchor on another facet than the
        projection: the interface's blocks against central differences of
        its residual, measured to 1e-6 of the largest entry."""
        for kwargs in (
            dict(mu=0.3, drag=0.9, start=0.55, steps=(10, 6)),  # slides over facets
            dict(mu=1.0, drag=0.012, start=0.55, steps=(10, 6)),  # sticks with a traction, then slips
        ):
            with self.subTest(**kwargs):
                loaded = self._states(build(tri=True, slope=0.3, **kwargs)[1])
                if kwargs["mu"] == 1.0:
                    self.assertTrue(loaded)

    def _states(self, system):
        _, states = run(system, keep_states=True)
        term = contact(system)
        seen, loaded = set(), False
        for before, state in itertools.pairwise(states[1:]):
            # The anchors the state was solved with: those committed at the one before.
            term.set_restart_data(before.restart.terms[term.name], before)
            system.update(state)
            system.residual(state)
            kinds = set(term.friction_state.numpy()[term.facet.numpy() >= 0].tolist())
            anchors_elsewhere = bool(np.any(term.anchor.numpy() != term.facet.numpy()))
            stick_loaded = bool(np.any((term.friction_state.numpy() == 1) & (abs(term.friction.numpy()).max(1) > 0)))
            if not (kinds - seen) and not anchors_elsewhere and not (stick_loaded and not loaded):
                continue
            seen |= kinds
            loaded |= stick_loaded
            self._compare(system, state)
        self.assertTrue({1, 2} <= seen, seen)
        return loaded

    def _compare(self, system, state):
        """The interface's own blocks, unmasked (FEBio's, the change of the
        weights and the friction's), against central differences of its
        own residual over every component of the edge and of the plate."""
        term = contact(system)
        u0 = state.u.numpy().copy()
        n = len(u0)

        def force(u):
            s = state.at(wp.array(u, dtype=wp.vec3d, device=DEVICE))
            system.update(s)
            out = wp.zeros(n, dtype=wp.vec3d, device=DEVICE)
            term.residual(s, None, out)
            return out.numpy().reshape(-1)

        force(u0)
        term.linearize(state, None, exact=True)
        K = np.zeros((3 * n, 3 * n))
        for rows, cols, vals in term._tangent_triplets():
            for r, c, v in zip(rows.numpy(), cols.numpy(), vals.numpy(), strict=True):
                K[3 * r : 3 * r + 3, 3 * c : 3 * c + 3] += v
        h = 1e-7
        fd = np.zeros_like(K)
        for j in range(n):
            for c in range(3):
                plus, minus = u0.copy(), u0.copy()
                plus[j, c] += h
                minus[j, c] -= h
                fd[:, 3 * j + c] = -(force(plus) - force(minus)) / (2 * h)
        force(u0)
        np.testing.assert_allclose(K, fd, atol=1e-6 * abs(K).max())


class HistoryTests(unittest.TestCase):
    def test_anchors_restored_and_restarted(self):
        model, system = build(mu=0.3)
        _, states = run(system, keep_states=True)
        term = contact(system)
        kept = term.restart_data()
        self.assertIn("anchor", kept)
        self.assertTrue(np.all(kept["anchor"] >= 0))
        term.anchor.fill_(-1)
        term.begin_time_step()
        np.testing.assert_array_equal(term.anchor.numpy(), kept["anchor"])
        term.set_restart_data(None, states[0])
        self.assertTrue(np.all(term.anchor.numpy() == -1))
        term.set_restart_data(kept, states[-1])
        np.testing.assert_array_equal(term.anchor.numpy(), kept["anchor"])

    def test_gradient_is_refused(self):
        from febio_warp.sensitivity.adjoint import adjoint_solve

        model, system = build(mu=0.3)
        _, states = run(system, keep_states=True)
        with self.assertRaisesRegex(NotImplementedError, "friction"):
            adjoint_solve(system, states[-1], np.zeros((system.n, 3)))


if __name__ == "__main__":
    wp.config.quiet = True
    unittest.main()
