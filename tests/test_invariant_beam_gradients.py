# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""What the parameters of the `invariant-beam` reach (docs/design/beams.md, section 12).

FEBio counterpart: none for the element or its gradients.

    section             reaches the mass and the weight: the kernels write the
                        numbers of the host forms, and both sweeps agree with
                        runs of inputs built anew, and with closed forms
    reference_position  the zero of displacement of a node, not its place: at
                        a clamp the gradient is that of a prescribed
                        displacement of the clamp

The input is changed and the system built anew for every difference: central,
relative step 1e-4, with convergence tolerances at round-off.
"""

import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, run
from febio_warp.elements.invariant_beam_domain import TYPE, InvariantBeamDomain
from febio_warp.io import read_feb_string
from febio_warp.loads.body_force import BodyForce
from febio_warp.sensitivity.adjoint import parameter_gradient
from febio_warp.sensitivity.forward import parameter_sensitivity, run_sensitivity
from febio_warp.sensitivity.over_steps import run_gradient

NAMES = ("density", "E", "G", "A", "A1", "A2", "I1", "I2")
SECTION = dict(zip(NAMES, (1.0, 1000.0, 400.0, 1.0, 1.0, 1.0, 0.01, 0.02), strict=True))
LENGTH = 10.0


def beam(changes=None, count=5, weight=0.0, tip=0.0, damping=0.0, steps=0, held=(1,), moved=None):
    """A beam along x in two parts of different density. `held`: the clamped
    nodes; `moved`: the x displacement of the last node, clamped. `steps`:
    dynamic time steps of 0.25, or 0 for one static step."""
    section = SECTION | (changes or {})
    half = (count - 1) // 2
    parts = {"Wire": range(1, half + 1), "Rest": range(half + 1, count)}
    material = lambda s: "".join(f"<{n}>{float(s[n])!r}</{n}>" for n in NAMES)
    nodal = lambda name, nodes, value: (
        f'<nodal_load name="{name}" node_set="{nodes}" type="nodal_load"><relative>0</relative>'
        f"<dof>z</dof><scale>{value!r}</scale></nodal_load>"
    )
    loads = f'<body_load name="weight" type="const"><z>{weight!r}</z></body_load>' if weight else ""
    loads += f'<body_load name="damp" type="mass damping"><C>{damping!r}</C></body_load>' if damping else ""
    loads += nodal("tip", "tip", tip) if tip else ""
    clamp = ""
    if held:
        clamp = """<bc name="u" node_set="held" type="zero displacement"><x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof></bc>
<bc name="r" node_set="held" type="zero rotation"><u_dof>1</u_dof><v_dof>1</v_dof><w_dof>1</w_dof></bc>"""
    if moved is not None:
        clamp += f"""<bc name="m" node_set="tip" type="prescribed displacement"><dof>x</dof><value>{moved!r}</value><relative>0</relative></bc>
<bc name="mu" node_set="tip" type="zero displacement"><x_dof>0</x_dof><y_dof>1</y_dof><z_dof>1</z_dof></bc>
<bc name="mr" node_set="tip" type="zero rotation"><u_dof>1</u_dof><v_dof>1</v_dof><w_dof>1</w_dof></bc>"""
    return f"""<?xml version="1.0"?>
<febio_spec version="4.0"><Module type="solid"/>
<Control><analysis>{"DYNAMIC" if steps else "STATIC"}</analysis><time_steps>{steps or 1}</time_steps>
<step_size>{0.25 if steps else 1.0}</step_size><solver type="solid">
<symmetric_stiffness>non-symmetric</symmetric_stiffness><max_refs>25</max_refs>
<dtol>1e-10</dtol><etol>1e-16</etol><rtol>0</rtol><lstol>0.9</lstol>
<qn_method type="BFGS"><max_ups>0</max_ups></qn_method></solver></Control>
<Material><material id="1" name="wire" type="linear-beam">{material(section)}</material>
<material id="2" name="rest" type="linear-beam">{material(section | dict(density=0.5 * section["density"]))}</material></Material>
<Mesh><Nodes name="N">{"".join(f'<node id="{i + 1}">{LENGTH * i / (count - 1)!r},0,0</node>' for i in range(count))}</Nodes>
{"".join(f'<Elements type="line2" name="{p}">' + "".join(f'<elem id="{i}">{i},{i + 1}</elem>' for i in r) + "</Elements>" for p, r in parts.items())}
<NodeSet name="held">{",".join(map(str, held or (1,)))}</NodeSet><NodeSet name="tip">{count}</NodeSet>
</Mesh>
<MeshDomains><BeamDomain name="Wire" mat="wire" type="{TYPE}"/><BeamDomain name="Rest" mat="rest" type="{TYPE}"/></MeshDomains>
<Boundary>{clamp}</Boundary><Loads>{loads}</Loads></febio_spec>"""


def solved(text):
    system = build_system(read_feb_string(text), device=DEVICE)
    return system, run(system, keep_states=True)[1]


def deflection(system, states, node=-1):
    entry = system.fields.entries_of("displacement", [len(system.model.mesh.nodes) + node])[0]
    seed = np.zeros((system.n, 3))
    seed[entry, 2] = 1.0
    return float(states[-1].u.numpy()[entry, 2]), seed


class TheMassAndTheWeight(unittest.TestCase):
    def test_the_kernels_write_the_host_forms(self):
        """A run has the mass, the damping coefficients and the weight that
        `mass_coefficients` and `lumped_mass` give, in the right blocks."""
        system, _ = solved(beam(weight=1e-3, damping=0.3, steps=1))
        (load,) = [t for t in system.all_terms if isinstance(t, BodyForce)]
        mass, weight, offset = np.zeros(system.block_count), np.zeros(system.n), 0
        for term in system.all_terms:
            if isinstance(term, InvariantBeamDomain):
                mass[offset : offset + term.block_count] = term.mass_coefficients()
                np.add.at(weight, *term.lumped_mass())
            offset += term.block_count
        self.assertGreater(np.count_nonzero(mass), 0)
        np.testing.assert_allclose(system.mass.numpy(), mass, rtol=1e-14)
        np.testing.assert_allclose(system.all_damping_loads[0].coefficient.numpy(), mass, rtol=1e-14)
        np.testing.assert_allclose(load.following.numpy(), weight, rtol=1e-14)

    def compare(self, names, closed=None, **case):
        """d(tip)/d(name) of both parts together, by both sweeps, against runs."""
        system, states = solved(beam(**case))
        tip, seed = deflection(system, states)
        if case.get("steps"):
            gradients = run_gradient(system, states, {-1: seed})
        else:
            gradients = parameter_gradient(system, states[-1], seed)[0]
        for name in names:
            unit = np.eye(8)[NAMES.index(name)]
            change = {"Wire.section": unit, "Rest.section": 0.5 * unit if name == "density" else unit}
            reverse = sum(float((gradients[key] * d).sum()) for key, d in change.items())
            if case.get("steps"):
                forward = float((run_sensitivity(system, states, [change])[-1][0] * seed).sum())
            else:
                forward = float((parameter_sensitivity(system, states[-1], [change])[0] * seed).sum())
            h = 1e-4 * SECTION[name]
            up, down = (deflection(*solved(beam({name: SECTION[name] + s * h}, **case)))[0] for s in (1, -1))
            expected = (up - down) / (2.0 * h)
            np.testing.assert_allclose([reverse, forward], expected, rtol=1e-5, err_msg=name)
            if closed is not None:
                np.testing.assert_allclose(reverse, closed * tip / SECTION[name], rtol=1e-5, err_msg=name)

    def test_under_its_own_weight(self):
        """Small deflection: the tip is proportional to the weight."""
        self.compare(("density", "A"), closed=1.0, weight=1e-5)

    def test_a_free_beam_in_a_dynamic_run(self):
        """A weight and nothing else: every mass falls alike, whatever A and density."""
        system, states = solved(beam(weight=0.05, held=(), steps=3))
        gradients = run_gradient(system, states, {-1: deflection(system, states)[1]})
        for part in ("Wire", "Rest"):
            np.testing.assert_allclose(gradients[f"{part}.section"], 0.0, atol=1e-9)

    def test_a_damped_cantilever_in_a_dynamic_run(self):
        """A load at time zero, so the initial acceleration follows the mass; I1 by the rotary inertia."""
        self.compare(("density", "A", "I1"), tip=0.01, weight=1e-3, damping=0.3, steps=6)


class TheReferencePosition(unittest.TestCase):
    def test_at_a_clamp_it_is_a_displacement_of_the_support(self):
        case = dict(weight=2e-3)
        system, states = solved(beam(moved=0.0, **case))
        _, seed = deflection(system, states, node=-3)
        gradient = parameter_gradient(system, states[-1], seed)[0]["Rest.reference_position"][-1, 1, 0]
        h = 1e-4
        up, down = (deflection(*solved(beam(moved=s * h, **case)), node=-3)[0] for s in (1, -1))
        self.assertGreater(abs(gradient), 1e-3)
        np.testing.assert_allclose(gradient, (up - down) / (2.0 * h), rtol=1e-5)

    def test_moving_a_free_cantilever_node_moves_only_its_zero(self):
        """Both element ends of an inner node: no strain changes, so no
        deflection does; a longer beam would deflect more."""
        system, states = solved(beam(tip=1e-3))
        gradients = parameter_gradient(system, states[-1], deflection(system, states)[1])[0]
        at_node = gradients["Wire.reference_position"][-1, 1] + gradients["Rest.reference_position"][0, 0]
        np.testing.assert_allclose(at_node, 0.0, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
