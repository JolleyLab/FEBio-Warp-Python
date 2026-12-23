# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""`equilibrate` holds the prescribed components where the State it is given
has them, whatever the system ran before: a `relative` condition of a later
step at u(start of the step) + f(t), and nodes that a "rigid" condition of a
step ties to a moved body where the body has them.

A column of two hex8 is pulled and sheared by a force; the next step holds its
top with `relative` 1 and moves it on by 0.05. Whatever the material becomes,
the held nodes stay (no FEBio run needed). `rn_grab_moved_dynamic` for the tie."""

import dataclasses
import pathlib
import tempfile
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.restart import equilibrate
from febio_warp.analysis.steps import build_system, run
from febio_warp.io import read_feb, read_feb_string
from febio_warp.io.state_file import read_state, write_state

INPUTS = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems" / "inputs"
POINTS = [(x, y, z) for z in (0, 1, 2) for x, y in ((0, 0), (1.2, 0), (1.2, 0.8), (0, 0.8))]


def column(kind):
    def step(number, inner):
        return f"""<step id="{number}" name="s{number}"><Control><analysis>{kind}</analysis><time_steps>4</time_steps>
<step_size>0.25</step_size><solver type="solid"><dtol>1e-10</dtol><etol>1e-18</etol><rtol>0</rtol></solver></Control>{inner}</step>"""

    def curve(number, points):
        return f"""<load_controller id="{number}" type="loadcurve"><interpolate>LINEAR</interpolate><extend>CONSTANT</extend>
<points>{points}</points></load_controller>"""

    nodes = "".join(f'<node id="{i + 1}">{x},{y},{z}</node>' for i, (x, y, z) in enumerate(POINTS))
    keep = "".join(
        f'<bc name="keep_{dof}" node_set="top" type="prescribed displacement"><dof>{dof}</dof>'
        f'<value lc="2">{value}</value><relative>1</relative></bc>'
        for dof, value in (("x", 0.05), ("y", 0.0), ("z", 0.0))
    )
    pull = (
        '<Loads><nodal_load name="pull" node_set="top" type="nodal_force"><relative>0</relative>'
        '<value lc="1">0.18,0,0.6</value></nodal_load></Loads>'
    )
    return f"""<febio_spec version="4.0"><Module type="solid"/>
<Material><material id="1" name="m" type="neo-Hookean"><density>1e-3</density><E>10</E><v>0.3</v></material></Material>
<Mesh><Nodes name="all">{nodes}</Nodes><Elements type="hex8" name="column"><elem id="1">1,2,3,4,5,6,7,8</elem>
<elem id="2">5,6,7,8,9,10,11,12</elem></Elements><NodeSet name="bottom">1,2,3,4</NodeSet><NodeSet name="top">9,10,11,12</NodeSet>
</Mesh><MeshDomains><SolidDomain name="column" mat="m"/></MeshDomains>
<Boundary><bc name="fix" node_set="bottom" type="zero displacement"><x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof></bc></Boundary>
<Step>{step(1, pull)}{step(2, f"<Boundary>{keep}</Boundary>")}</Step>
<LoadData>{curve(1, "<pt>0,0</pt><pt>1,1</pt>")}{curve(2, "<pt>0,0</pt><pt>1,0</pt><pt>2,1</pt>")}</LoadData></febio_spec>"""


def change(system, key, index, factor):
    array = system.parameters()[key]
    values = array.numpy().copy()
    values[index] *= factor
    array.assign(values)


def from_file(state, written_by, system):
    with tempfile.TemporaryDirectory() as folder:
        write_state(pathlib.Path(folder) / "state.npz", state, written_by)
        return read_state(pathlib.Path(folder) / "state.npz", system)


class RelativeConditions(unittest.TestCase):
    KEY = "column.material"

    def held(self, kind, method, prepare):
        ran = build_system(read_feb_string(column(kind)), device=DEVICE)
        states = run(ran, keep_states=True)[1]
        top = ran.fields.entries_of("displacement")[8:]
        expected = states[4].u.numpy()[top] + [0.05, 0.0, 0.0]
        system, state = prepare(kind, ran, states[-1])
        change(system, self.KEY, (0, 1), 0.7)  # Poisson's ratio: the nodes between move
        new, info = equilibrate(system, state, method=method, rest_tol=1e-2)
        self.assertGreater(info["iterations"], 0)
        np.testing.assert_allclose(new.u.numpy()[top], expected, rtol=0, atol=1e-12)

    def fresh(self, kind, ran, state):
        system = build_system(read_feb_string(column(kind)), device=DEVICE)
        return system, from_file(state, ran, system)

    def rerun(self, kind, ran, state):
        change(ran, self.KEY, (0, 0), 0.7)
        run(ran)  # its offsets are now those of a softer column
        change(ran, self.KEY, (0, 0), 1.0 / 0.7)
        return ran, state

    def test_a_state_from_a_file(self):
        for kind, method in (("STATIC", "static"), ("DYNAMIC", "static"), ("DYNAMIC", "dynamic")):
            with self.subTest(kind=kind, method=method):
                self.held(kind, method, self.fresh)

    def test_a_system_that_ran_again(self):
        for kind, method in (("STATIC", "static"), ("DYNAMIC", "dynamic")):
            with self.subTest(kind=kind, method=method):
                self.held(kind, method, self.rerun)

    def test_a_state_without_its_record_is_refused(self):
        system = build_system(read_feb_string(column("STATIC")), device=DEVICE)
        end = run(system, keep_states=True)[1][-1]
        with self.assertRaisesRegex(ValueError, "relative = 1"):
            equilibrate(system, dataclasses.replace(end, restart=None))


class TiedNodes(unittest.TestCase):
    def test_nodes_a_step_ties_to_a_moved_body(self):
        text = INPUTS / "rn_grab_moved_dynamic.feb"
        ran = build_system(read_feb(str(text)), device=DEVICE)
        end = run(ran, keep_states=True)[1][-1]
        system = build_system(read_feb(str(text)), device=DEVICE)
        state = from_file(end, ran, system)
        (tied,) = system.fields.tied
        change(system, "Part1.material", (0, 0), 1.05)
        new, info = equilibrate(system, state, method="static")
        self.assertGreater(info["iterations"], 0)
        expected = end.u.numpy()[tied.entries]
        self.assertGreater(abs(expected).max(), 0.1)
        np.testing.assert_allclose(new.u.numpy()[tied.entries], expected, rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
