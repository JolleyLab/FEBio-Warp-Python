# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Gradients through a prescribed condition with `relative` 1 declared in a
later step (sensitivity/over_steps.py, "Conditions with relative").

FEBio counterpart: none. FEBio has no adjoint. The forward runs are held
against FEBio elsewhere: `relative` on `prescribed displacement` in
tests/test_relative_hold.py, on `normal displacement` in
tests/test_normal_displacement.py.

The offset of such a condition is the displacement its components have
where its step starts, so every state of the step reads that state. What is
tested is consistency: the gradient of an output of the last state against
central differences of whole runs, every entry of every parameter array.

    block       two hex8, one end fixed, the other pulled and bent by nodal
                forces in step 1; in step 2 `prescribed displacement` with
                relative 1 holds its z where step 1 left it and moves its x
                on by 0.05 (generated here). Static and dynamic
    tube        bk_normal_displacement_tube: a `normal displacement` in each
                step, the second with relative 1, so the offset reaches the
                scale of the first. Static and dynamic
    segment     es_e3_beam_on_tri3_plate with a second step: the free tip of
                the beam, pressed onto the plate in step 1, is moved along
                and lifted by conditions with relative 1 while the segment
                slides on the facet. Static, with our beam and the smooth
                contact potential (preset febio_warp)

And that the term is needed: without it the gradients are wrong by far
more than the tolerance.
"""

import pathlib
import unittest
from unittest import mock

import numpy as np
from support import (  # noqa: F401  (device for the module)
    DEVICE,
    all_tier,
    comprehensive_tier,
    setUpModule,
    tearDownModule,
)

from febio_warp.analysis.choices import FEBIO_4_13, FEBIO_WARP
from febio_warp.analysis.steps import build_system, run
from febio_warp.discretization.fields import FieldTable
from febio_warp.io import read_feb_string
from febio_warp.sensitivity.adjoint import parameter_gradient
from febio_warp.sensitivity.over_steps import run_gradient

INPUTS = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems" / "inputs"

SOLVER = """<solver type="solid">
					<symmetric_stiffness>non-symmetric</symmetric_stiffness>
					<max_refs>25</max_refs>
					<dtol>1e-12</dtol>
					<etol>0</etol>
					<rtol>0</rtol>
					<lstol>0.9</lstol>
					<qn_method type="BFGS">
						<max_ups>0</max_ups>
					</qn_method>
				</solver>"""


def _block(analysis: str) -> str:
    node = lambda i, j, k: 1 + i + 3 * j + 6 * k
    nodes = "\n".join(
        f'\t\t\t<node id="{node(i, j, k)}">{i},{j},{k}</node>' for k in range(2) for j in range(2) for i in range(3)
    )
    elems = "\n".join(
        f'\t\t\t<hex8 id="{i + 1}">'
        + ",".join(
            str(node(*c))
            for c in [
                (i, 0, 0),
                (i + 1, 0, 0),
                (i + 1, 1, 0),
                (i, 1, 0),
                (i, 0, 1),
                (i + 1, 0, 1),
                (i + 1, 1, 1),
                (i, 1, 1),
            ]
        )
        + "</hex8>"
        for i in range(2)
    )
    x0 = ",".join(str(node(0, j, k)) for k in range(2) for j in range(2))
    x1 = ",".join(str(node(2, j, k)) for k in range(2) for j in range(2))
    control = lambda: (
        f"""<Control>
				<analysis>{analysis}</analysis>
				<time_steps>5</time_steps>
				<step_size>0.2</step_size>
				{SOLVER}
			</Control>"""
    )
    return f"""<?xml version="1.0" encoding="ISO-8859-1"?>
<febio_spec version="4.0">
	<Module type="solid"/>
	<Material>
		<material id="1" name="m" type="neo-Hookean">
			<density>1</density>
			<E>10</E>
			<v>0.3</v>
		</material>
	</Material>
	<Mesh>
		<Nodes name="Block">
{nodes}
		</Nodes>
		<Elements type="hex8" name="Block">
{elems}
		</Elements>
		<NodeSet name="x0">{x0}</NodeSet>
		<NodeSet name="x1">{x1}</NodeSet>
	</Mesh>
	<MeshDomains>
		<SolidDomain name="Block" mat="m"/>
	</MeshDomains>
	<Boundary>
		<bc name="fix" node_set="x0" type="zero displacement">
			<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>
		</bc>
	</Boundary>
	<Loads>
		<nodal_load name="pull" node_set="x1" type="nodal_load">
			<relative>0</relative>
			<dof>x</dof>
			<scale lc="1">0.5</scale>
		</nodal_load>
		<nodal_load name="bend" node_set="x1" type="nodal_load">
			<relative>0</relative>
			<dof>z</dof>
			<scale lc="1">-0.2</scale>
		</nodal_load>
	</Loads>
	<Step>
		<step id="1" name="load">
			{control()}
		</step>
		<step id="2" name="hold">
			{control()}
			<Boundary>
				<bc name="move" node_set="x1" type="prescribed displacement">
					<dof>x</dof>
					<value lc="2">0.05</value>
					<relative>1</relative>
				</bc>
				<bc name="hold" node_set="x1" type="prescribed displacement">
					<dof>z</dof>
					<value lc="2">0</value>
					<relative>1</relative>
				</bc>
			</Boundary>
		</step>
	</Step>
	<LoadData>
		<load_controller id="1" type="loadcurve">
			<interpolate>LINEAR</interpolate>
			<extend>CONSTANT</extend>
			<points><pt>0,0</pt><pt>1,1</pt></points>
		</load_controller>
		<load_controller id="2" type="loadcurve">
			<interpolate>LINEAR</interpolate>
			<extend>CONSTANT</extend>
			<points><pt>1,0</pt><pt>2,1</pt></points>
		</load_controller>
	</LoadData>
</febio_spec>
"""


def _tube(analysis: str) -> str:
    text = (INPUTS / "bk_normal_displacement_tube.feb").read_text(encoding="latin-1")
    assert text.count("<analysis>STATIC</analysis>") == 2
    return text.replace("<analysis>STATIC</analysis>", f"<analysis>{analysis}</analysis>")


def _segment() -> str:
    text = (INPUTS / "es_e3_beam_on_tri3_plate.feb").read_text(encoding="latin-1")
    text = text.replace(
        '<NodeSet name="loaded">27,28,29,30,31,32</NodeSet>',
        '<NodeSet name="loaded">27,28,29,30,31,32</NodeSet>\n\t\t<NodeSet name="tip">32</NodeSet>',
    )
    step1 = text[text.index('\t\t<step id="1"') : text.index("\t</Step>")]
    control = step1[step1.index("<Control>") : step1.index("</Control>") + len("</Control>")]
    control = control.replace("<time_steps>10</time_steps>", "<time_steps>5</time_steps>")
    step2 = f"""		<step id="2" name="lift">
			{control}
			<Boundary>
				<bc name="along" node_set="tip" type="prescribed displacement">
					<dof>x</dof>
					<value lc="2">0.03</value>
					<relative>1</relative>
				</bc>
				<bc name="lift" node_set="tip" type="prescribed displacement">
					<dof>z</dof>
					<value lc="2">0.02</value>
					<relative>1</relative>
				</bc>
			</Boundary>
		</step>
"""
    text = text.replace("\t</Step>", step2 + "\t</Step>", 1)
    curve = """		<load_controller id="2" type="loadcurve">
			<interpolate>LINEAR</interpolate>
			<extend>CONSTANT</extend>
			<points><pt>1,0</pt><pt>1.5,1</pt></points>
		</load_controller>
	</LoadData>"""
    return text.replace("\t</LoadData>", curve, 1).replace("<dtol>1e-7</dtol>", "<dtol>1e-12</dtol>")


class Problem:
    """A run of a model, J = W . u_last, and central differences of J."""

    def __init__(self, text, **choices):
        self.system = build_system(read_feb_string(text), device=DEVICE, **choices)
        self.weights = np.random.default_rng(0).standard_normal((self.system.n, 3))

    def run(self):
        _, states = run(self.system, keep_states=True)
        return states

    def output(self, states):
        return float((self.weights * states[-1].u.numpy()).sum())

    def difference(self, key, index, relative=1e-5):
        array = self.system.parameters()[key]
        base = array.numpy().copy()
        value = abs(base.reshape(-1)[index])
        h = relative * (value if value > 0.0 else 1e-2)  # a section's I is 1e-5
        values = []
        try:
            for sign in (1.0, -1.0):
                moved = base.copy()
                moved.reshape(-1)[index] += sign * h
                array.assign(moved)
                values.append(self.output(self.run()))
        finally:
            array.assign(base)
        return (values[0] - values[1]) / (2.0 * h)

    def compare(self, test, gradients, rtol):
        """Every entry of every parameter array against differences; the
        scale is the largest of the array, so a zero entry is held to zero.
        Returns the largest error relative to that scale."""
        worst = 0.0
        for key in self.system.parameters():
            found = np.asarray(gradients[key], dtype=np.float64).reshape(-1)
            expected = np.array([self.difference(key, i) for i in range(found.size)])
            scale = max(abs(expected).max(), abs(found).max())
            if scale == 0.0:
                continue  # a parameter the output does not read (a density in a static run)
            np.testing.assert_allclose(found, expected, rtol=0, atol=rtol * scale, err_msg=key)
            worst = max(worst, abs(found - expected).max() / scale)
        return worst


def without_the_term():
    """The sweep as it was before the term: no condition seen as relative."""
    return mock.patch.object(FieldTable, "relative_in_a_step", lambda self: False)


class Check:
    def check(self, problem, rtol=1e-7):
        self.assertTrue(problem.system.fields.relative_in_a_step())
        states = problem.run()
        gradients = run_gradient(problem.system, states, {-1: problem.weights})
        worst = problem.compare(self, gradients, rtol)
        if any(s.v is not None for s in states):
            # The sweep without the term is wrong by far more than the tolerance.
            with without_the_term():
                missing = run_gradient(problem.system, states, {-1: problem.weights})
            off = max(
                abs(np.asarray(missing[k]) - np.asarray(gradients[k])).max()
                / max(abs(np.asarray(gradients[k])).max(), 1e-300)
                for k in gradients
            )
            self.assertGreater(off, 100 * rtol)
        return worst


class RelativeGradientQuick(Check, unittest.TestCase):
    """One case in the quick tier: the static block, about 5 s on one core."""

    def test_block_static(self):
        self.check(Problem(_block("STATIC"), **FEBIO_4_13))


@comprehensive_tier("gradients through relative conditions: each entry two whole runs, about 5 s a case on one core")
class RelativeGradients(Check, unittest.TestCase):
    # Measured worst errors against differences (relative to the largest entry of each array):
    # block 1.6e-9 static, 5.2e-9 dynamic; tube 8.8e-11 static, 1.1e-9 dynamic.
    def test_block_dynamic(self):
        self.check(Problem(_block("DYNAMIC"), **FEBIO_4_13))

    def test_tube_static(self):
        self.check(Problem(_tube("STATIC"), **FEBIO_4_13))

    def test_tube_dynamic(self):
        self.check(Problem(_tube("DYNAMIC"), **FEBIO_4_13))


@all_tier("gradient through relative conditions moving a beam segment on a facet: about 200 s on one core")
class RelativeGradientSegment(Check, unittest.TestCase):
    def test_segment_on_a_facet(self):
        # Measured worst error 1.7e-7 (Plate.material), the others at most 9e-9.
        self.check(Problem(_segment(), **FEBIO_WARP), rtol=1e-6)


class Refusals(unittest.TestCase):
    def test_one_state_refuses(self):
        """The adjoint of one state does not follow the offset: it points to the sweep."""
        problem = Problem(_block("STATIC"), **FEBIO_4_13)
        state = problem.run()[-1]
        with self.assertRaisesRegex(NotImplementedError, "run_gradient"):
            parameter_gradient(problem.system, state, problem.weights)


if __name__ == "__main__":
    unittest.main()
