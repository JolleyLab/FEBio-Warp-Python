# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The beam that carries gradients (elements/invariant_beam_domain.py; the
domain type "invariant-beam"; docs/design/beams.md, section 12).

FEBio counterpart: none for the element. Its material is FEBio's
`linear-beam`, and the two elements converge to the same solution, which is
how this one is held against FEBio: against this code's `linear-beam` (held
against FEBio in tests/test_beam_febio.py) on a cantilever loaded in three
dimensions, with FEBio's three-node element on a fine mesh as the reference
and with FEBio's two-node element under refinement.

Against the papers the element follows, both read (through a reader's
report of them) on December 2, 2026: Crisfield and Jelenic, Proc. R. Soc.
A 455 (1999) 1125-1147 (P1), and Jelenic and Crisfield, Comput. Methods
Appl. Mech. Engrg. 171 (1999) 141-171 (P2). Its strains are their two-node
strain-invariant element with one integration point. Its nodal moments are
not theirs: here they follow from the virtual work of those strains, there
from plain test functions, and the two differ at second order in the
rotation an element turns through. So the published numbers that depend on
the strains alone are met to their printed digits, and those of a loaded
coarse mesh to a fraction of a percent:

    P1 appendix C, P2 tables 1 and 3   one element with rotations given at
                       both ends: its curvature, to the 15 digits printed;
                       the same after the rigid rotation of the papers; and
                       where its free end goes
    P2 table 4         an elbow of two elements under a tip force, its
                       clamped end turned a quarter turn: the tip comes
                       down by 10.00000, which the formulations that
                       interpolate rotations miss in the second digit
    P2 tables 2 and 6  a 45 degree bend of 8 elements under a tip force of
                       600, and the elbow without the turn: within 0.15 %
                       and 0.5 % of the published displacements

Without FEBio:

    objectivity        strains unchanged, and forces turned, by a rigid
                       rotation and translation on top of a deformed state;
                       none at all under a rigid motion alone
    an exact case      a cantilever bent to a half circle by an end moment
                       of pi E I / L: the tip turns by pi and comes back
                       over the clamp exactly, on any mesh; its height
                       converges to 2 L / pi with the square of the element
                       length
    the tangent        the twelve reverse passes against central
                       differences of the residual, away from equilibrium
                       and at a state of a run
    the state alone    a converged State gives a zero residual in a system
                       that never ran, and half the load steps end in the
                       same state
    the adjoint        `parameter_gradient` at the last state against
                       central differences of runs: the section's
                       parameters, the loads, and the reference positions
    dynamic steps      the tip of a swinging cantilever against FEBio's
                       three-node beam; the mass; `run_gradient` through a
                       dynamic run against differences of runs
"""

import unittest

import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import FEBIO_4_13
from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.assembly.coloring import check_tangent
from febio_warp.assembly.system import State
from febio_warp.elements.invariant_beam_domain import SLOTS, TYPE, InvariantBeamDomain
from febio_warp.io import read_feb_string
from febio_warp.sensitivity.adjoint import parameter_gradient

E, G, A, I1, I2 = 1000.0, 400.0, 1.0, 0.01, 0.02
LENGTH = 10.0
#: density, E, G, A, A1, A2, I1, I2: all different, so that an exchange shows.
PARAMS = (1.3, 7.0, 2.5, 0.9, 0.6, 0.7, 0.11, 0.17)


def rotation(v):
    """exp of the skew matrix of v, on the host."""
    v = np.asarray(v, dtype=float)
    a = np.linalg.norm(v)
    if a == 0.0:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]) / a
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def vector(R):
    """log, for an angle below pi."""
    w = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s, c = np.linalg.norm(w), 0.5 * (np.trace(R) - 1.0)
    return w if s < 1e-12 else np.arctan2(s, c) / s * w


def left_jacobian(v):
    """Jl(v): a change dv of a rotation vector is the spin Jl dv."""
    v = np.asarray(v, dtype=float)
    a = np.linalg.norm(v)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    if a < 1e-8:
        return np.eye(3) + 0.5 * K
    return np.eye(3) + (1 - np.cos(a)) / a**2 * K + (a - np.sin(a)) / a**3 * K @ K


def as_moments(u, rows):
    """The element's rows (4, 3) with its two rotation rows, which are
    conjugate to the rotation vectors, turned back into moments."""
    out = np.array(rows, dtype=float)
    for slot in (1, 3):
        out[slot] = np.linalg.solve(left_jacobian(u[slot]).T, rows[slot])
    return out


def load(dof, value):
    return (
        f'<nodal_load name="load_{dof}" node_set="tip" type="nodal_load"><relative>0</relative><dof>{dof}</dof>'
        f'<scale lc="1">{value!r}</scale></nodal_load>'
    )


# Forces only: a load on a rotation component of this element is conjugate
# to the rotation vector, which is a moment only while the node turns about
# the axis of the load (the half circle below).
THREE_D = load("y", 0.3) + load("z", -0.2)


def cantilever(elements, loads, kind=TYPE, element="line2", steps=10, analysis="STATIC", more=""):
    """A beam along x, clamped at x = 0 and loaded at its tip."""
    per = 2 if element == "line3" else 1
    count = per * elements + 1
    nodes = "".join(f'<node id="{i + 1}">{LENGTH * i / (count - 1)!r},0,0</node>' for i in range(count))
    if element == "line3":
        elems = "".join(f'<elem id="{i + 1}">{2 * i + 1},{2 * i + 3},{2 * i + 2}</elem>' for i in range(elements))
    else:
        elems = "".join(f'<elem id="{i + 1}">{i + 1},{i + 2}</elem>' for i in range(elements))
    return f"""<?xml version="1.0"?>
<febio_spec version="4.0"><Module type="solid"/>
<Control><analysis>{analysis}</analysis><time_steps>{steps}</time_steps><step_size>{1.0 / steps!r}</step_size>
<solver type="solid"><symmetric_stiffness>non-symmetric</symmetric_stiffness><max_refs>25</max_refs>
<dtol>1e-10</dtol><etol>1e-16</etol><rtol>0</rtol><lstol>0.9</lstol>
<qn_method type="BFGS"><max_ups>0</max_ups></qn_method></solver></Control>
<Material><material id="1" name="wire" type="linear-beam"><density>1</density><E>{E}</E><G>{G}</G>
<A>{A}</A><A1>{A}</A1><A2>{A}</A2><I1>{I1}</I1><I2>{I2}</I2></material></Material>
<Mesh><Nodes name="N">{nodes}</Nodes><Elements type="{element}" name="Wire">{elems}</Elements>{more}
<NodeSet name="clamped">1</NodeSet><NodeSet name="tip">{count}</NodeSet></Mesh>
<MeshDomains><BeamDomain name="Wire" mat="wire" type="{kind}"/>{'<BeamDomain name="Other" mat="wire" type="linear-beam"/>' if more else ""}</MeshDomains>
<Boundary><bc name="hold" node_set="clamped" type="zero displacement"><x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof></bc>
<bc name="clamp" node_set="clamped" type="zero rotation"><u_dof>1</u_dof><v_dof>1</v_dof><w_dof>1</w_dof></bc></Boundary>
<Loads>{loads}</Loads>
<LoadData><load_controller id="1" type="loadcurve"><interpolate>LINEAR</interpolate><extend>CONSTANT</extend>
<points><pt>0,0</pt><pt>1,1</pt></points></load_controller></LoadData></febio_spec>"""


def solve(text):
    system = build_system(read_feb_string(text), device=DEVICE, **FEBIO_4_13)
    _, states = run(system, keep_states=True)
    return system, states


def tip(system, states, variable="displacement"):
    return states[-1].u.numpy()[system.fields.entries_of(variable, [len(system.model.mesh.nodes) - 1])[0]]


def one_element(seed=0):
    rng = np.random.default_rng(seed)
    start, axis = rng.normal(size=3), rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    X = np.stack([start, start + 1.7 * axis])
    domain = InvariantBeamDomain("beam", X[None], np.array([[0, 2]]), np.array([[1, 3]]), PARAMS, SLOTS, DEVICE)
    return domain, X


def evaluate(domain, u):
    """Strains and element forces at the entries u (4, 3): displacement and
    rotation vector of node a, then of node b."""
    domain.update(State(0.0, wp.array(np.asarray(u, dtype=np.float64), dtype=wp.vec3d, device=DEVICE)))
    d = domain.data
    return d["Gamma"].numpy()[0].copy(), d["Kappa"].numpy()[0].copy(), d["fe"].numpy()[0].copy()


class Objectivity(unittest.TestCase):
    def test_a_rigid_motion_gives_no_strain_and_no_force(self):
        domain, X = one_element()
        rng = np.random.default_rng(1)
        for angle in (0.3, 2.0, 3.0):
            axis = rng.normal(size=3)
            turn = angle * axis / np.linalg.norm(axis)
            R, shift = rotation(turn), rng.normal(size=3)
            u = np.array([R @ X[0] + shift - X[0], turn, R @ X[1] + shift - X[1], turn])
            gamma, kappa, forces = evaluate(domain, u)
            np.testing.assert_allclose(gamma, 0.0, atol=1e-13)
            np.testing.assert_allclose(kappa, 0.0, atol=1e-13)
            np.testing.assert_allclose(forces, 0.0, atol=1e-12)

    def test_a_rigid_motion_on_a_deformed_state_changes_no_strain(self):
        """The strains are the same and the forces are turned with the
        element, whatever the rotation: the property FEBio's interpolation
        of rotation increments does not have."""
        domain, X = one_element()
        rng = np.random.default_rng(2)
        u = 0.3 * rng.normal(size=(4, 3))
        gamma, kappa, forces = evaluate(domain, u)
        self.assertGreater(abs(kappa).max(), 0.05)
        for angle in (0.4, 1.5, 2.6):
            axis = rng.normal(size=3)
            R, shift = rotation(angle * axis / np.linalg.norm(axis)), rng.normal(size=3)
            moved = u.copy()
            for d, r, x in ((0, 1, X[0]), (2, 3, X[1])):
                moved[d] = R @ (x + u[d]) + shift - x
                moved[r] = vector(R @ rotation(u[r]))
            gamma2, kappa2, forces2 = evaluate(domain, moved)
            np.testing.assert_allclose(gamma2, gamma, atol=1e-13)
            np.testing.assert_allclose(kappa2, kappa, atol=1e-13)
            turned = as_moments(u, forces) @ R.T
            np.testing.assert_allclose(as_moments(moved, forces2), turned, atol=1e-11 * abs(forces).max())

    def test_the_element_is_in_equilibrium_with_itself(self):
        """No net force, and no net moment about any point, at any state."""
        domain, X = one_element()
        u = 0.3 * np.random.default_rng(3).normal(size=(4, 3))
        _, _, forces = evaluate(domain, u)
        forces = as_moments(u, forces)
        np.testing.assert_allclose(forces[0] + forces[2], 0.0, atol=1e-13)
        xa, xb = X[0] + u[0], X[1] + u[2]
        moment = forces[1] + forces[3] + np.cross(xa, forces[0]) + np.cross(xb, forces[2])
        np.testing.assert_allclose(moment, 0.0, atol=1e-12 * abs(forces).max())


class Tangent(unittest.TestCase):
    def test_against_differences_away_from_equilibrium(self):
        domain, _ = one_element(seed=4)
        n = SLOTS
        rows = wp.zeros(domain.block_count, dtype=wp.int32, device=DEVICE)
        cols = wp.zeros(domain.block_count, dtype=wp.int32, device=DEVICE)
        vals = wp.zeros(domain.block_count, dtype=wp.mat33d, device=DEVICE)
        domain.bind_blocks(rows, cols, vals)
        u = 0.4 * np.random.default_rng(5).normal(size=(n, 3))
        domain.linearize(State(0.0, wp.array(u, dtype=wp.vec3d, device=DEVICE)), None, exact=True)
        K = np.zeros((n, 3, n, 3))
        np.add.at(K, (rows.numpy(), slice(None), cols.numpy()), vals.numpy())
        K = K.reshape(3 * n, 3 * n)
        h = 1e-6
        K_fd = np.zeros_like(K)
        for j in range(3 * n):
            du = np.zeros(3 * n)
            du[j] = h
            plus = evaluate(domain, u + du.reshape(n, 3))[2].reshape(-1)
            minus = evaluate(domain, u - du.reshape(n, 3))[2].reshape(-1)
            K_fd[:, j] = (plus - minus) / (2 * h)
        np.testing.assert_allclose(K, K_fd, rtol=0, atol=1e-8 * abs(K_fd).max())
        # Symmetric, also away from equilibrium: the rows are conjugate to
        # the unknowns, so the tangent is the second derivative of an energy.
        self.assertLess(abs(K - K.T).max(), 1e-12 * abs(K).max())

    def test_at_a_state_of_a_run(self):
        system, states = solve(cantilever(6, THREE_D))
        found = check_tangent(system, states[-1], states[-2])
        self.assertLess(found.difference, 1e-7 * found.scale)


class HalfCircle(unittest.TestCase):
    """An end moment of pi E I / L about z bends the beam to a half circle
    of radius L / pi. The section about z is E I2 for a beam along x."""

    MOMENT = load("w", np.pi * E * I2 / LENGTH)

    def test_the_tip_turns_by_pi_and_comes_back_over_the_clamp(self):
        heights = []
        for elements in (4, 8, 16):
            system, states = solve(cantilever(elements, self.MOMENT))
            np.testing.assert_allclose(tip(system, states, "rotation"), [0.0, 0.0, np.pi], atol=1e-9)
            displacement = tip(system, states)
            np.testing.assert_allclose(displacement[[0, 2]], [-LENGTH, 0.0], atol=1e-9)
            heights.append(displacement[1])
            # No force in the beam, and the same moment in every element.
            domain = next(t for t in system.terms if isinstance(t, InvariantBeamDomain))
            np.testing.assert_allclose(domain.plot("beam stress"), 0.0, atol=1e-9)
            np.testing.assert_allclose(domain.plot("beam stress couple")[:, 2], np.pi * E * I2 / LENGTH, rtol=1e-10)
        errors = np.array(heights) - 2.0 * LENGTH / np.pi
        # Each element is a chord of its arc: second order in its length.
        np.testing.assert_allclose(errors[:-1] / errors[1:], 4.0, rtol=0.03)
        self.assertLess(abs(errors[-1]), 2e-3 * LENGTH)


class AgainstFEBiosBeam(unittest.TestCase):
    """A cantilever under two forces at its tip, which take it a third of
    its length away."""

    def test_febios_three_node_element_on_a_fine_mesh(self):
        febio = tip(*solve(cantilever(32, THREE_D, kind="linear-beam", element="line3")))
        self.assertGreater(np.linalg.norm(febio), 0.3 * LENGTH)
        errors = []
        for elements in (8, 16, 32):
            errors.append(np.linalg.norm(tip(*solve(cantilever(elements, THREE_D))) - febio) / np.linalg.norm(febio))
        self.assertLess(errors[0], 5e-3)
        self.assertLess(errors[-1], 5e-4)
        self.assertLess(errors[1], 0.5 * errors[0])

    def test_febios_two_node_element_under_refinement(self):
        """FEBio's two-node element has two Gauss points and a shear strain
        at them in bending; for this slender beam it is far too stiff on a
        coarse mesh (a tip that moves a ninth of what it should on 4
        elements), and comes to this element's answer with the square of
        the element length."""
        differences = []
        for elements in (8, 16, 32, 64):
            ours = tip(*solve(cantilever(elements, THREE_D)))
            febio = tip(*solve(cantilever(elements, THREE_D, kind="linear-beam")))
            differences.append(np.linalg.norm(ours - febio) / np.linalg.norm(ours))
        self.assertGreater(differences[0], 0.5)
        self.assertLess(differences[-1], 0.05)
        ratios = np.array(differences[:-1]) / np.array(differences[1:])
        self.assertTrue((ratios > 1.5).all())
        # The square of the element length once the mesh is fine enough.
        np.testing.assert_allclose(ratios[-1], 4.0, rtol=0.2)


def frame(nodes, elements, material, conditions, loads, steps=5, line_search=True):
    """A part of invariant beams with its first node held in place."""
    node_xml = "".join(f'<node id="{i + 1}">{x!r},{y!r},{z!r}</node>' for i, (x, y, z) in enumerate(nodes))
    elem_xml = "".join(f'<elem id="{i + 1}">{a},{b}</elem>' for i, (a, b) in enumerate(elements))
    return f"""<?xml version="1.0"?>
<febio_spec version="4.0"><Module type="solid"/>
<Control><analysis>STATIC</analysis><time_steps>{steps}</time_steps><step_size>{1.0 / steps!r}</step_size>
<solver type="solid"><symmetric_stiffness>non-symmetric</symmetric_stiffness><max_refs>50</max_refs>
<dtol>1e-9</dtol><etol>1e-13</etol><rtol>0</rtol><lstol>{0.9 if line_search else 0}</lstol>
<qn_method type="BFGS"><max_ups>0</max_ups></qn_method></solver></Control>
<Material><material id="1" name="wire" type="linear-beam"><density>1</density>{material}</material></Material>
<Mesh><Nodes name="N">{node_xml}</Nodes><Elements type="line2" name="Wire">{elem_xml}</Elements>
<NodeSet name="clamped">1</NodeSet><NodeSet name="tip">{len(nodes)}</NodeSet></Mesh>
<MeshDomains><BeamDomain name="Wire" mat="wire" type="{TYPE}"/></MeshDomains>
<Boundary><bc name="hold" node_set="clamped" type="zero displacement"><x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof></bc>
{conditions}</Boundary>
<Loads>{loads}</Loads>
<LoadData><load_controller id="1" type="loadcurve"><interpolate>LINEAR</interpolate><extend>CONSTANT</extend>
<points><pt>0,0</pt><pt>1,1</pt></points></load_controller></LoadData></febio_spec>"""


CLAMP = '<bc name="clamp" node_set="clamped" type="zero rotation"><u_dof>1</u_dof><v_dof>1</v_dof><w_dof>1</w_dof></bc>'


class AgainstCrisfieldAndJelenic(unittest.TestCase):
    #: P2 (5.3): the rotation vectors given at the two ends of one element of length 1.
    PSI = (np.array([1.0, -0.5, 0.25]), np.array([-0.4, 0.7, 0.1]))
    #: P1 appendix C(c): the curvature of the invariant element.
    KAPPA = np.array([-1.26382526668860, 1.27101536749935, -0.42294120253196])
    #: P2 (5.4): the same two vectors after a rigid rotation by (0.2, 1.2, -0.5).
    TURNED = (
        np.array([1.0014566233243990, 0.3467974254223510, -0.8371718210055340]),
        np.array([0.0884914860020040, 1.9332047713480180, -0.0818660178894010]),
    )

    def element(self, psi):
        X = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        domain = InvariantBeamDomain("beam", X[None], np.array([[0, 2]]), np.array([[1, 3]]), PARAMS, SLOTS, DEVICE)
        evaluate(domain, [np.zeros(3), psi[0], np.zeros(3), psi[1]])
        Q = domain.Q.numpy()[0]
        # The curvature as a vector, and the rotation of the section.
        return Q @ domain.data["Kappa"].numpy()[0], domain.data["frame"].numpy()[0] @ Q.T

    def test_the_curvature_of_one_element(self):
        kappa, _ = self.element(self.PSI)
        np.testing.assert_allclose(kappa, self.KAPPA, rtol=0, atol=1e-13)
        # The formulations that interpolate total rotations give
        # (-1.27464, 1.26756, -0.40350) (P2 table 1): not this.
        self.assertGreater(abs(kappa - [-1.27464, 1.26756, -0.40350]).max(), 1e-2)

    def test_the_same_after_the_rigid_rotation_of_the_paper(self):
        """P2 table 3: unchanged, where the other formulations go to
        (-1.26399, 1.31371, -0.33751). The rotated vectors are the paper's,
        so the rotation is not ours to get right."""
        kappa, _ = self.element(self.TURNED)
        np.testing.assert_allclose(kappa, self.KAPPA, rtol=0, atol=1e-13)

    def test_where_the_free_end_goes(self):
        """P2 table 1, invariant row: with no load the element has no
        strain, so its far end is at the section's axis."""
        _, R = self.element(self.PSI)
        np.testing.assert_allclose(R @ [1.0, 0.0, 0.0] - [1.0, 0.0, 0.0], [-0.02408, 0.20094, -0.08490], atol=5e-6)

    #: The elbow of P2, section 5.4: two legs of 10, E A = G A = 1e6,
    #: E I = G J = 1e3 (with FEBio's J = I1 + I2, so G = 5e5 and A1 = A2 = 2).
    ELBOW = ([(0.0, 0.0, 0.0), (0.0, 10.0, 0.0), (10.0, 10.0, 0.0)], [(1, 2), (2, 3)])
    ELBOW_SECTION = "<E>1e6</E><G>5e5</G><A>1</A><A1>2</A1><A2>2</A2><I1>1e-3</I1><I2>1e-3</I2>"

    def elbow(self, conditions, steps):
        # With FEBio's line search, which stalled here while the rotation
        # rows were moments (docs/design/beams.md, BM4).
        text = frame(*self.ELBOW, self.ELBOW_SECTION, conditions, load("z", -5.0), steps)
        system, states = solve(text)
        return states[-1].u.numpy()[system.fields.entries_of("displacement", [2])[0]]

    def test_the_elbow_turned_a_quarter_turn_under_its_load(self):
        """P2 table 4. The clamp turns the frame from the X-Y plane into the
        X-Z plane, where the load lies: the tip's Y goes from 10 to 0
        exactly. The invariant element: -10.00000; total, incremental and
        iterative interpolation with one linear element a leg: -9.89719,
        -9.46626, -9.44092."""
        turn = (
            f'<bc name="turn" node_set="clamped" type="prescribed rotation"><dof>u</dof>'
            f'<value lc="1">{np.pi / 2!r}</value><relative>0</relative></bc>'
            '<bc name="rest" node_set="clamped" type="zero rotation"><u_dof>0</u_dof><v_dof>1</v_dof><w_dof>1</w_dof></bc>'
        )
        ends = [self.elbow(turn, steps) for steps in (10, 20)]
        for tip_displacement in ends:
            np.testing.assert_allclose(tip_displacement[1], -10.0, atol=1e-7)
        np.testing.assert_allclose(ends[1], ends[0], rtol=0, atol=1e-7)

    def test_the_elbow_under_its_load(self):
        """P2 table 6, one linear element a leg: W = -6.18601 for the
        invariant element. Here -6.2159: the moments are shared between the
        nodes otherwise, and each leg turns through a third of a radian."""
        np.testing.assert_allclose(self.elbow(CLAMP, 5)[2], -6.18601, rtol=5e-3)

    def test_the_45_degree_bend(self):
        """P2 table 2: a quarter-arc of radius 100 as 8 chords, clamped at
        one end, a force of 600 across its plane at the other. Invariant
        element: (-23.47948, 53.37149, -13.48282), whatever the load steps.
        Here within 0.15 % of the tip's displacement, and the same for 3
        and 10 load steps."""
        angles = np.linspace(0.0, np.pi / 4.0, 9)
        nodes = [(float(100.0 * np.sin(t)), 0.0, float(100.0 * (1.0 - np.cos(t)))) for t in angles]
        section = f"<E>1e7</E><G>5e6</G><A>1</A><A1>1</A1><A2>1</A2><I1>{1 / 12!r}</I1><I2>{1 / 12!r}</I2>"
        published = np.array([-23.47948, 53.37149, -13.48282])
        ends = []
        for steps in (3, 10):
            text = frame(nodes, [(i + 1, i + 2) for i in range(8)], section, CLAMP, load("y", 600.0), steps)
            system, states = solve(text)
            ends.append(states[-1].u.numpy()[system.fields.entries_of("displacement", [8])[0]])
        self.assertLess(np.linalg.norm(ends[0] - published), 1.5e-3 * np.linalg.norm(published))
        np.testing.assert_allclose(ends[1], ends[0], rtol=0, atol=1e-6)


class TheStateAlone(unittest.TestCase):
    def test_a_converged_state_in_a_system_that_never_ran(self):
        system, states = solve(cantilever(6, THREE_D))
        fresh = build_system(read_feb_string(cantilever(6, THREE_D)), device=DEVICE, **FEBIO_4_13)
        fresh.update(states[-1])
        residual = fresh.residual(states[-1]).numpy() * fresh.fields.free
        self.assertLess(abs(residual).max(), 1e-9 * 0.5)  # the largest load is 0.5

    def test_the_end_state_does_not_depend_on_the_steps(self):
        ends = [solve(cantilever(6, THREE_D, steps=steps))[1][-1].u.numpy() for steps in (10, 5, 20)]
        for other in ends[1:]:
            np.testing.assert_allclose(other, ends[0], rtol=0, atol=1e-9 * abs(ends[0]).max())


class Adjoint(unittest.TestCase):
    def test_parameter_gradient_against_differences_of_runs(self):
        text = cantilever(6, THREE_D, steps=4)
        system, states = solve(text)
        weights = np.random.default_rng(0).standard_normal((system.n, 3))
        gradients, _ = parameter_gradient(system, states[-1], weights)

        def output():
            return float((weights * run(system, keep_states=True)[1][-1].u.numpy()).sum())

        checked = 0
        for key, array in system.parameters().items():
            base = array.numpy().copy()
            found = np.asarray(gradients[key], dtype=np.float64)
            indices = list(np.ndindex(base.shape))
            if key.endswith("reference_position"):
                indices = [i for i in indices if i[0] in (0, 3, 5)]  # three of the six elements
            expected = []
            for index in indices:
                h = 1e-5 * max(abs(base[index]), 1e-2)
                values = []
                for sign in (1.0, -1.0):
                    moved = base.copy()
                    moved[index] += sign * h
                    array.assign(moved)
                    values.append(output())
                array.assign(base)
                expected.append((values[0] - values[1]) / (2.0 * h))
            expected = np.array(expected)
            scale = max(abs(expected).max(), abs(found).max())
            np.testing.assert_allclose(
                [found[i] for i in indices], expected, rtol=0, atol=2e-6 * scale + 1e-300, err_msg=key
            )
            checked += len(indices)
        self.assertIn("Wire.section", gradients)
        self.assertGreater(checked, 25)
        # The density has no effect on a static state.
        self.assertEqual(np.asarray(gradients["Wire.section"])[0], 0.0)


def dynamic_cantilever(elements, kind=TYPE, element="line2", steps=40, loads=None):
    """The cantilever in a dynamic analysis: the tip forces ramped on over
    one unit of time and held, time steps of 0.25."""
    loads = load("y", 0.05) + load("z", -0.03) if loads is None else loads
    text = cantilever(elements, loads, kind=kind, element=element, steps=steps, analysis="DYNAMIC")
    text = text.replace(f"<step_size>{1.0 / steps!r}</step_size>", "<step_size>0.25</step_size>")
    return text.replace("<pt>0,0</pt><pt>1,1</pt>", "<pt>0,0</pt><pt>1,1</pt><pt>1000,1</pt>")


class RotationCap(unittest.TestCase):
    """Newton scales an increment that turns a node by more than
    ROTATION_CAP (1 rad) as a whole to it (solvers/nonlinear/newton.py;
    beams.md, 'Robustness'). The half circle in two time steps: the first
    iterate of each turns the tip by about pi / 2. The path changes, not the
    states."""

    def test_capped_run_ends_at_the_half_circle(self):
        lines = []
        system = build_system(read_feb_string(cantilever(8, HalfCircle.MOMENT, steps=2)), device=DEVICE, **FEBIO_4_13)
        _, states = run(system, keep_states=True, log=lambda *a: lines.append(" ".join(map(str, a))))
        self.assertTrue(any("capped to 1" in line for line in lines))
        np.testing.assert_allclose(tip(system, states, "rotation"), [0.0, 0.0, np.pi], atol=1e-9)
        reference = solve(cantilever(8, HalfCircle.MOMENT))[1][-1].u.numpy()
        np.testing.assert_allclose(states[-1].u.numpy(), reference, rtol=0, atol=1e-9)

    def test_gradient_through_a_capped_run(self):
        system = build_system(read_feb_string(cantilever(6, THREE_D, steps=1)), device=DEVICE, **FEBIO_4_13)
        lines = []
        _, states = run(system, keep_states=True, log=lambda *a: lines.append(" ".join(map(str, a))))
        self.assertTrue(any("capped to 1" in line for line in lines))
        weights = np.random.default_rng(0).standard_normal((system.n, 3))
        gradients, _ = parameter_gradient(system, states[-1], weights)

        def output():
            return float((weights * run(system, keep_states=True)[1][-1].u.numpy()).sum())

        key = "Wire.section"
        array = system.parameters()[key]
        base = array.numpy().copy()
        for index in [(1,), (2,), (6,), (7,)]:  # E, G, I1, I2
            h = 1e-5 * abs(base[index])
            values = []
            for sign in (1.0, -1.0):
                moved = base.copy()
                moved[index] += sign * h
                array.assign(moved)
                values.append(output())
            array.assign(base)
            expected = (values[0] - values[1]) / (2.0 * h)
            np.testing.assert_allclose(np.asarray(gradients[key])[index], expected, rtol=1e-5, err_msg=f"{key}{index}")


class Dynamics(unittest.TestCase):
    """Dynamic steps: the consistent mass of the translations and one rotary
    inertia at each node (the module docstring of the element)."""

    def history(self, text):
        system, states = solve(text)
        entry = system.fields.entries_of("displacement", [len(system.model.mesh.nodes) - 1])[0]
        return np.array([s.u.numpy()[entry] for s in states])

    def test_against_febios_three_node_beam(self):
        """The tip over twenty units of time, in which it swings out to a sixth
        of the length and back: against FEBio's three-node element on 16
        elements, which has the rate of angular momentum of its sections
        where this element has one number. For this slender beam the
        difference is that of the meshes."""
        febio = self.history(dynamic_cantilever(16, kind="linear-beam", element="line3", steps=80))
        self.assertGreater(abs(febio).max(), 0.15 * LENGTH)
        errors = [abs(self.history(dynamic_cantilever(n, steps=80)) - febio).max() / abs(febio).max() for n in (8, 32)]
        self.assertLess(errors[0], 2e-2)
        self.assertLess(errors[1], 2e-3)

    def test_the_mass(self):
        system, _ = solve(dynamic_cantilever(4, steps=2))
        domain = next(t for t in system.terms if isinstance(t, InvariantBeamDomain))
        entries, mass = domain.lumped_mass()
        # A body force acts on the translations, with the whole mass rho A L.
        displacement = system.fields.entries_of("displacement", np.arange(5))
        self.assertTrue(set(entries) <= set(displacement))
        np.testing.assert_allclose(mass.sum(), 1.0 * A * LENGTH, rtol=1e-13)
        blocks = domain.mass_coefficients().reshape(4, SLOTS, SLOTS)
        np.testing.assert_allclose(blocks[:, [0, 0, 2, 2], [0, 2, 0, 2]].sum(), A * LENGTH, rtol=1e-13)
        np.testing.assert_allclose(blocks[0, 1, 1], (2.0 / 3.0) * (I1 + I2) * (LENGTH / 4) / 2.0, rtol=1e-13)
        self.assertEqual(blocks[0, 0, 1], 0.0)

    def test_gradients_through_a_dynamic_run(self):
        """`run_gradient` over 12 dynamic time steps, an output of the last
        state and of one on the way: the section's parameters and a load
        against central differences of runs."""
        from febio_warp.sensitivity.over_steps import run_gradient

        system, states = solve(dynamic_cantilever(6, steps=12))
        weights = np.random.default_rng(0).standard_normal((system.n, 3))
        seeds = {-1: weights, 6: 0.5 * weights}
        gradients = run_gradient(system, states, seeds)

        def output():
            again = run(system, keep_states=True)[1]
            return float((weights * (again[-1].u.numpy() + 0.5 * again[6].u.numpy())).sum())

        for key, indices in (("Wire.section", [(1,), (2,), (3,), (6,), (7,)]), ("load_y.scale", [(0,)])):
            array = system.parameters()[key]
            base = array.numpy().copy()
            for index in indices:
                h = 1e-5 * max(abs(base[index]), 1e-2)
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
                    found, expected, rtol=2e-5, atol=1e-9 * abs(expected), err_msg=f"{key}{index}"
                )


class Binding(unittest.TestCase):
    def test_the_coverage_report(self):
        report = inspect_model(read_feb_string(cantilever(4, THREE_D)))
        self.assertTrue(report.runnable, msg=report.table())
        notes = [e.note for e in report.entries if e.febio_name.startswith(TYPE)]
        self.assertTrue(any("FEBio will not read this input" in n for n in notes))

    def test_what_is_refused(self):
        dynamic = read_feb_string(cantilever(4, THREE_D, analysis="DYNAMIC"))
        report = inspect_model(dynamic)
        self.assertTrue(report.runnable, msg=report.table())
        self.assertIn("rotary inertia", [e.febio_name for e in report.entries])
        # FEBio's generalized-alpha rules (rhoi above 0) put alpha_f below 1.
        dynamic.steps[0].control.set("rhoi", 0.5)
        self.assertFalse(inspect_model(dynamic).runnable)
        three = inspect_model(read_feb_string(cantilever(4, THREE_D, element="line3")))
        self.assertFalse(three.runnable)

    def test_the_choice_of_the_run(self):
        """beams="invariant" runs an input's linear-beam as this element,
        without an edit of the input, and says so; a line3 part keeps
        FEBio's element."""
        febios = cantilever(4, THREE_D, kind="linear-beam")
        system = build_system(read_feb_string(febios), device=DEVICE, beams="invariant")
        self.assertEqual(system.choices["beams"], "invariant")
        self.assertEqual(sum(isinstance(t, InvariantBeamDomain) for t in system.terms), 1)
        (row,) = [e for e in system.report.entries if e.febio_name.startswith(TYPE)]
        self.assertIn('beams="invariant"', row.note)
        self.assertFalse(any(isinstance(t, InvariantBeamDomain) for t in build_system(read_feb_string(febios)).terms))
        # The same element and the same answer as the input that names it.
        _, states = run(system, keep_states=True)
        named, named_states = solve(cantilever(4, THREE_D))
        np.testing.assert_allclose(states[-1].u.numpy(), named_states[-1].u.numpy(), rtol=0, atol=1e-12)
        three = inspect_model(read_feb_string(cantilever(4, THREE_D, kind="linear-beam", element="line3")), "invariant")
        self.assertTrue(three.runnable, msg=three.table())
        self.assertTrue(any("FEBio's element kept" in e.note for e in three.entries))

    def test_a_whole_turn_is_refused(self):
        """A tip bent through nearly a whole turn (an end moment of 1.99 pi
        E I / L) is refused at the converged time step that gets there,
        with the reason and FEBio's element as the way out."""
        moment = load("w", 1.99 * np.pi * E * I2 / LENGTH)
        with self.assertRaisesRegex(ValueError, "whole turn") as caught:
            solve(cantilever(16, moment))
        self.assertIn('beams="febio"', str(caught.exception))

    def test_a_node_shared_with_febios_beam_is_refused(self):
        more = '<Elements type="line2" name="Other"><elem id="100">5,4</elem></Elements>'
        with self.assertRaisesRegex(NotImplementedError, "different rules"):
            build_system(read_feb_string(cantilever(4, THREE_D, more=more)), device=DEVICE, **FEBIO_4_13)


if __name__ == "__main__":
    unittest.main()
