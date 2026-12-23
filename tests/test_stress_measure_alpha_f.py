# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""`stress_measure_gradient` at alpha_f below 1 (sensitivity/template.py): the stress is that of alpha_f u + (1 - alpha_f) u_n.

One hex8 pulled in a dynamic run. With the sides held the deformation is prescribed and the stress has a closed form (neo-Hookean, uniaxial
strain); with the sides free the gradient is held against central differences of whole runs."""

import tempfile
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.restart import equilibrate
from febio_warp.analysis.steps import build_system, run
from febio_warp.io import read_feb_string
from febio_warp.io.state_file import read_state, write_state
from febio_warp.sensitivity.over_steps import run_gradient
from febio_warp.sensitivity.template import stress_measure, stress_measure_gradient

ZZ = np.zeros((1, 3, 3))
ZZ[0, 2, 2] = 1.0
VISCO = (
    '<material id="1" name="m" type="viscoelastic"><density>0.2</density><g1>0.5</g1><t1>0.4</t1>'
    '<elastic type="neo-Hookean"><E>10</E><v>0.3</v></elastic></material>'
)
PLAIN = '<material id="1" name="m" type="neo-Hookean"><density>0.2</density><E>10</E><v>0.3</v></material>'


def deck(rhoi, free, material=PLAIN):
    X = [(x, y, z) for z in (0, 1) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))]
    nodes = "".join(f'<node id="{i + 1}">{x},{y},{z}</node>' for i, (x, y, z) in enumerate(X))
    points = "".join(f"<pt>{k / 4},{(k / 4) ** 2}</pt>" for k in range(5))
    xy = "<x_dof>1</x_dof><y_dof>1</y_dof>"
    sides = "" if free else f'<bc name="s" node_set="top" type="zero displacement">{xy}<z_dof>0</z_dof></bc>'
    return f"""<febio_spec version="4.0"><Module type="solid"/><Control><analysis>DYNAMIC</analysis><time_steps>4</time_steps>
<step_size>0.25</step_size><solver type="solid"><dtol>1e-11</dtol><etol>1e-20</etol><rtol>0</rtol><rhoi>{rhoi}</rhoi></solver></Control>
<Material>{material}</Material><Mesh><Nodes name="all">{nodes}</Nodes>
<Elements type="hex8" name="cube"><elem id="1">1,2,3,4,5,6,7,8</elem></Elements><NodeSet name="bottom">1,2,3,4</NodeSet>
<NodeSet name="top">5,6,7,8</NodeSet></Mesh><MeshDomains><SolidDomain name="cube" mat="m"/></MeshDomains><Boundary>
<bc name="fix" node_set="bottom" type="zero displacement">{xy}<z_dof>1</z_dof></bc>{sides}
<bc name="pull" node_set="top" type="prescribed displacement"><dof>z</dof><value lc="1">0.3</value><relative>0</relative></bc></Boundary>
<LoadData><load_controller id="1" type="loadcurve"><interpolate>LINEAR</interpolate><extend>CONSTANT</extend><points>{points}</points>
</load_controller></LoadData></febio_spec>"""


def solve(rhoi, free=True, change=0.0, material=PLAIN):
    system = build_system(read_feb_string(deck(rhoi, free, material)), device=DEVICE)
    array = system.parameters()["cube.material"]
    array.assign(array.numpy() + change)
    return system, run(system, keep_states=True)[1]


class StressBetweenTheEnds(unittest.TestCase):
    def test_the_measure_is_that_of_the_closed_form(self):
        for rhoi in (-1, 0.5, 0.9):
            with self.subTest(rhoi=rhoi):
                system, states = solve(rhoi, free=False)
                a = 1.0 if rhoi < 0 else 1.0 / (1.0 + rhoi)
                F = 1.0 + 0.3 * (a + (1.0 - a) * 0.75**2)
                expected = (10.0 / 2.6 * (F * F - 1.0) + 3.0 / (1.3 * 0.4) * np.log(F)) / F
                J, _, direct = stress_measure_gradient(system, states[-1], "cube", ZZ, before=states[-2])
                self.assertAlmostEqual(stress_measure(system, states[-1], "cube", ZZ), expected, delta=1e-12 * expected)
                self.assertAlmostEqual(J, expected, delta=1e-12 * expected)
                # The stress is linear in E.
                self.assertAlmostEqual(direct["cube.material"][0, 0], expected / 10.0, delta=1e-12 * expected)

    def test_the_gradient_against_whole_runs(self):
        for rhoi in (-1, 0.5):
            with self.subTest(rhoi=rhoi):
                system, states = solve(rhoi)
                _, seeds, direct = stress_measure_gradient(system, states[-1], "cube", ZZ, before=states[-2])
                gradients = run_gradient(system, states, seeds)
                found = (gradients["cube.material"] + direct["cube.material"])[0]
                h = 1e-5
                for k, change in enumerate(h * np.eye(2)):
                    ends = [solve(rhoi, change=sign * change) for sign in (1.0, -1.0)]
                    plus, minus = (stress_measure(s, end[-1], "cube", ZZ) for s, end in ends)
                    self.assertAlmostEqual(found[k], (plus - minus) / (2 * h), delta=1e-6 * abs(found[k]))

    def test_what_would_be_another_stress_is_refused(self):
        system, states = solve(0.5)
        with self.assertRaisesRegex(ValueError, "pass it as `before`"):
            stress_measure_gradient(system, states[-1], "cube", ZZ)
        with self.assertRaisesRegex(ValueError, "not the State that"):
            stress_measure_gradient(system, states[-1], "cube", ZZ, before=states[-3])
        with tempfile.TemporaryDirectory() as folder:
            write_state(f"{folder}/s.npz", states[-1], system)
            read = read_state(f"{folder}/s.npz", system)
        with self.assertRaisesRegex(ValueError, "u_alpha"):
            stress_measure(system, read, "cube", ZZ)
        rest, _ = equilibrate(system, states[-1], method="static")  # at rest: one configuration
        J = stress_measure(system, rest, "cube", ZZ)
        self.assertAlmostEqual(stress_measure_gradient(system, rest, "cube", ZZ)[0], J, delta=1e-12 * J)

    def test_a_material_with_history_is_refused(self):
        system, states = solve(-1, material=VISCO)
        with self.assertRaisesRegex(NotImplementedError, "history"):
            stress_measure_gradient(system, states[-1], "cube", ZZ)


if __name__ == "__main__":
    unittest.main()
