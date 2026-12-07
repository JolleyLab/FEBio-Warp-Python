# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Load curves on the constants of a beam's section (beam_domain.SectionCurves).

FEBio sets a parameter with a load curve to the value of the input times
the curve at the time being solved, before every time step
(FESolver::InitStep, FEModel::EvaluateLoadParameters), and
FEElasticBeamMaterial reads it in every evaluation after that. The section
is total (N = E A Gamma), so a step in E acts on the whole strain at once.

Against FEBio: `bm_cantilever_curves` and `bm_cantilever_curves_dynamic` of
references/small_problems (the two cantilevers of bm_cantilever_3d, line2
and line3, every constant of the section on a curve of its own, E stepping
from 1 to 0.75 at t = 0.5; in the dynamic case A, I1 and I2 are constant).
FEBio 4.13.0 at e4df3f8 built with MKL (the stiffness is not symmetric).
Measured on December 6, 2026, on CPU: 3e-12 (static) and 2e-12 (dynamic) of
the largest displacement, in FEBio's 41 and 44 iterations.

Our beam (`invariant-beam`) reads the section through the same mixin: a
constant curve value v on E gives what E v gives, and the gradient with
respect to the section through a curve against central differences of
whole runs. FEBio has no such element to compare with.

The release of the simple nitinol level (nitinol.effective_modulus_nitinol_beam):
E and G times the release factor after the release time give, on both
beams, what FEBio's form of it gives, a STEP curve on E and on G; on our
beam the factor carries a gradient, against central differences. A round
wire given by its radius (nitinol.round_wire) against the five numbers of
its section in the input, and the gradient of the radius.
"""

import hashlib
import json
import pathlib
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.coverage import NOT_SUPPORTED
from febio_warp.io import read_feb, read_feb_string
from febio_warp.materials.models.nitinol import effective_modulus_nitinol_beam, round_wire
from febio_warp.sensitivity.adjoint import parameter_gradient

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
# FEBio 4.13.0's equilibrium iterations, from its log of the run that made the reference.
FEBIO_ITERATIONS = {"bm_cantilever_curves": 41, "bm_cantilever_curves_dynamic": 44}


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


class FebioAgreement(unittest.TestCase):
    def check(self, case):
        ref, model = load(case)
        report = inspect_model(model)
        self.assertTrue(report.runnable, report.table())
        results = run(build_system(model, device=DEVICE))
        logged = np.array(ref["records"][0]["values"])
        mine = np.stack([s.displacement for s in results.states])
        self.assertEqual(mine.shape, logged.shape)
        np.testing.assert_allclose(mine, logged, rtol=0, atol=1e-10 * abs(logged).max())
        self.assertEqual(sum(s.iterations for s in results.states), FEBIO_ITERATIONS[case])
        return mine

    def test_static(self):
        u = self.check("bm_cantilever_curves")
        # The step of E between t = 0.5 and 0.6: the tip of the line2 part gives way.
        tip = np.linalg.norm(u[:, 4], axis=1)
        steps = np.diff(tip)
        self.assertGreater(steps[5], 2.0 * steps[4])

    def test_dynamic(self):
        self.check("bm_cantilever_curves_dynamic")


WEIGHT = '\t\t<body_load name="weight" type="const"><x>0</x><y>0</y><z>-0.01</z></body_load>\n\t</Loads>'


def with_weight(text):
    """The text with a body force on every part (the body force reads the mass once, at the input's A)."""
    return text.replace("\t</Loads>", WEIGHT, 1)


class Coverage(unittest.TestCase):
    def status(self, model, name):
        return [e.status for e in inspect_model(model).entries if e.febio_name == name]

    def test_curves_on_the_mass_are_refused(self):
        """The mass is a constant of the system: no curve on the density, nor
        on A, I1 or I2 in a dynamic analysis."""
        _, model = load("bm_cantilever_curves")
        model.materials[0].params.child("density").attrs["lc"] = "2"
        self.assertIn(NOT_SUPPORTED, self.status(model, "density"))
        _, model = load("bm_cantilever_curves")
        model.steps[0].control.set("analysis", "DYNAMIC")
        for name in ("A", "I1", "I2"):
            self.assertIn(NOT_SUPPORTED, self.status(model, name), name)
        for name in ("E", "G", "A1", "A2"):
            self.assertNotIn(NOT_SUPPORTED, self.status(model, name), name)

    def test_a_curve_on_A_with_a_body_force_is_refused(self):
        text = with_weight(cantilever(STEP)).replace("<A>1</A>", '<A lc="2">1</A>')
        report = inspect_model(read_feb_string(text))
        self.assertIn(NOT_SUPPORTED, [e.status for e in report.entries if e.febio_name == "A"])
        self.assertFalse(report.runnable)

    def test_a_missing_curve_is_refused(self):
        _, model = load("bm_cantilever_curves")
        model.materials[0].params.child("E").attrs["lc"] = "99"
        self.assertFalse(inspect_model(model).runnable)


def cantilever(
    e_curve: str, g_curve: str | None = None, beam: str = "invariant-beam", interpolate: str = "LINEAR"
) -> str:
    """Eight line2 elements along x, clamped at x = 0, a tip force and moment
    on a ramp; E on curve 2, given by its points, and G on curve 3 if given."""
    g = '<G lc="3">4</G>' if g_curve else "<G>4</G>"
    g_lc = (
        f'<load_controller id="3" type="loadcurve"><interpolate>{interpolate}</interpolate><extend>CONSTANT</extend>'
        f"<points>{g_curve}</points></load_controller>"
        if g_curve
        else ""
    )
    nodes = "\n".join(f'\t\t\t<node id="{i + 1}">{0.25 * i:g},0,0</node>' for i in range(9))
    elems = "\n".join(f'\t\t\t<elem id="{i + 1}">{i + 1},{i + 2}</elem>' for i in range(8))
    load = lambda name, dof, value: (
        f'\t\t<nodal_load name="{name}" node_set="tip" type="nodal_load">'
        f'<relative>0</relative><dof>{dof}</dof><scale lc="1">{value}</scale></nodal_load>'
    )
    return f"""<?xml version="1.0" encoding="ISO-8859-1"?>
<febio_spec version="4.0">
	<Module type="solid"/>
	<Control>
		<analysis>STATIC</analysis>
		<time_steps>10</time_steps>
		<step_size>0.1</step_size>
		<solver type="solid">
			<symmetric_stiffness>non-symmetric</symmetric_stiffness>
			<max_refs>25</max_refs>
			<dtol>1e-12</dtol>
			<etol>0</etol>
			<rtol>0</rtol>
			<qn_method type="BFGS"><max_ups>0</max_ups></qn_method>
		</solver>
	</Control>
	<Material>
		<material id="1" name="wire" type="linear-beam">
			<density>1</density><E lc="2">10</E>{g}<A>1</A><A1>0.8</A1><A2>0.7</A2><I1>0.05</I1><I2>0.08</I2>
		</material>
	</Material>
	<Mesh>
		<Nodes name="Wire">
{nodes}
		</Nodes>
		<Elements type="line2" name="Wire">
{elems}
		</Elements>
		<NodeSet name="root">1</NodeSet>
		<NodeSet name="tip">9</NodeSet>
	</Mesh>
	<MeshDomains>
		<BeamDomain name="Wire" mat="wire" type="{beam}"/>
	</MeshDomains>
	<Boundary>
		<bc name="hold" node_set="root" type="zero displacement"><x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof></bc>
		<bc name="clamp" node_set="root" type="zero rotation"><u_dof>1</u_dof><v_dof>1</v_dof><w_dof>1</w_dof></bc>
	</Boundary>
	<Loads>
{load("fy", "y", 0.05)}
{load("fz", "z", -0.08)}
{load("mx", "u", 0.04)}
	</Loads>
	<LoadData>
		<load_controller id="1" type="loadcurve"><interpolate>LINEAR</interpolate><extend>CONSTANT</extend>
			<points><pt>0,0</pt><pt>1,1</pt></points></load_controller>
		<load_controller id="2" type="loadcurve"><interpolate>{interpolate}</interpolate><extend>CONSTANT</extend>
			<points>{e_curve}</points></load_controller>
		{g_lc}
	</LoadData>
</febio_spec>
"""


STEP = "<pt>0,1</pt><pt>0.5,1</pt><pt>0.51,0.75</pt><pt>1,0.75</pt>"


class OurBeam(unittest.TestCase):
    def test_a_constant_curve_scales_the_value(self):
        """E 10 on a curve of constant value 0.75 gives what E 7.5 gives."""
        curved = run(build_system(read_feb_string(cantilever("<pt>0,0.75</pt><pt>1,0.75</pt>")), device=DEVICE))
        plain = read_feb_string(cantilever("<pt>0,1</pt><pt>1,1</pt>").replace('<E lc="2">10</E>', "<E>7.5</E>"))
        scaled = run(build_system(plain, device=DEVICE))
        a, b = curved.states[-1].displacement, scaled.states[-1].displacement
        self.assertGreater(abs(b).max(), 0.05)
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12 * abs(b).max())

    def test_gradient_through_a_curve(self):
        """J = W . u at the end, after the step of E: the gradient with
        respect to every constant of the section against central differences
        of whole runs (relative step 1e-5). The section is elastic, so the
        last state depends on the curve values at the last time only."""
        system = build_system(read_feb_string(cantilever(STEP)), device=DEVICE)
        _, states = run(system, keep_states=True)
        weights = np.random.default_rng(1).standard_normal((system.n, 3))
        gradients, _ = parameter_gradient(system, states[-1], weights)
        key = next(k for k in system.parameters() if k.endswith(".section"))
        found = np.asarray(gradients[key]).reshape(-1)
        array = system.parameters()[key]
        base = array.numpy().copy()
        expected = np.zeros(len(base))
        for i in range(1, len(base)):  # the density does not act in a static run
            h = 1e-5 * abs(base[i])
            values = []
            for sign in (1.0, -1.0):
                moved = base.copy()
                moved[i] += sign * h
                array.assign(moved)
                _, s = run(system, keep_states=True)
                values.append(float((weights * s[-1].u.numpy()).sum()))
            array.assign(base)
            expected[i] = (values[0] - values[1]) / (2.0 * h)
        scale = abs(expected).max()
        self.assertGreater(scale, 0.0)
        np.testing.assert_allclose(found, expected, rtol=0, atol=1e-6 * scale)


ONE = "<pt>0,1</pt><pt>1,1</pt>"
RELEASE = 0.55  # between time steps 0.5 and 0.6
FACTOR = 0.75
STEP_CURVE = (
    f"<pt>{RELEASE},1</pt><pt>{RELEASE + 1},{FACTOR}</pt>"  # FEBio's STEP: the later value after the first point
)


class Release(unittest.TestCase):
    """The simple nitinol level on a beam: E and G times the release factor
    after the release time (nitinol.effective_modulus_nitinol_beam)."""

    def released(self, beam):
        system = build_system(read_feb_string(cantilever(ONE, beam=beam)), device=DEVICE)
        effective_modulus_nitinol_beam(system, "Wire", RELEASE, FACTOR)
        return system

    def test_same_as_step_curves_on_E_and_G(self):
        """The release and FEBio's form of it, a STEP curve on E and on G, at every state, on both beams."""
        for beam in ("linear-beam", "invariant-beam"):
            mine = run(self.released(beam))
            text = cantilever(STEP_CURVE, STEP_CURVE, beam=beam, interpolate="STEP")
            curves = run(build_system(read_feb_string(text), device=DEVICE))
            a = np.stack([s.displacement for s in mine.states])
            b = np.stack([s.displacement for s in curves.states])
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-12 * abs(b).max(), err_msg=beam)
            # It acts: the tip gives way after the release.
            tip = np.linalg.norm(a[:, -1], axis=1)
            self.assertGreater(tip[6] - tip[5], 1.5 * (tip[5] - tip[4]), beam)

    def test_gradient_of_the_factor(self):
        """J = W . u at the end: the gradient with respect to the release
        factor (and the section) against central differences of runs."""
        system = self.released("invariant-beam")
        _, states = run(system, keep_states=True)
        weights = np.random.default_rng(2).standard_normal((system.n, 3))
        gradients, _ = parameter_gradient(system, states[-1], weights)
        array = system.parameters()["Wire.release_factor"]
        h = 1e-5 * FACTOR
        values = []
        for sign in (1.0, -1.0):
            array.assign(np.array([FACTOR + sign * h]))
            _, s = run(system, keep_states=True)
            values.append(float((weights * s[-1].u.numpy()).sum()))
        array.assign(np.array([FACTOR]))
        expected = (values[0] - values[1]) / (2.0 * h)
        found = float(np.asarray(gradients["Wire.release_factor"])[0])
        self.assertGreater(abs(expected), 0.0)
        self.assertLess(abs(found - expected), 1e-6 * abs(expected))

    def test_a_fiber_section_is_refused(self):
        system = build_system(read_feb_string(cantilever(ONE)), device=DEVICE)
        next(t for t in system.terms if t.name == "Wire").law = object()
        with self.assertRaisesRegex(ValueError, "does not read E"):
            effective_modulus_nitinol_beam(system, "Wire", RELEASE, FACTOR)


WIRE = 0.5  # A 0.79 and I 0.049, near the section of the case


class RoundWire(unittest.TestCase):
    """A section given by a wire radius (nitinol.round_wire): A, A1, A2 =
    pi r^2 and I1, I2 = pi r^4 / 4."""

    def five(self, r):
        a, i = np.pi * r**2, np.pi * r**4 / 4.0
        return f"<A>{a!r}</A><A1>{a!r}</A1><A2>{a!r}</A2><I1>{i!r}</I1><I2>{i!r}</I2>"

    def test_same_as_the_five_numbers(self):
        for beam in ("linear-beam", "invariant-beam"):
            system = build_system(read_feb_string(cantilever(STEP, beam=beam)), device=DEVICE)
            round_wire(system, "Wire", WIRE)
            mine = run(system)
            text = cantilever(STEP, beam=beam).replace(
                "<A>1</A><A1>0.8</A1><A2>0.7</A2><I1>0.05</I1><I2>0.08</I2>", self.five(WIRE)
            )
            given = run(build_system(read_feb_string(text), device=DEVICE))
            a = np.stack([s.displacement for s in mine.states])
            b = np.stack([s.displacement for s in given.states])
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-12 * abs(b).max(), err_msg=beam)

    def test_gradient_of_the_radius(self):
        """Through all five, with E on its curve, against central differences of runs."""
        system = build_system(read_feb_string(cantilever(STEP)), device=DEVICE)
        round_wire(system, "Wire", WIRE)
        _, states = run(system, keep_states=True)
        weights = np.random.default_rng(3).standard_normal((system.n, 3))
        gradients, _ = parameter_gradient(system, states[-1], weights)
        array = system.parameters()["Wire.wire_radius"]
        h = 1e-5 * WIRE
        values = []
        for sign in (1.0, -1.0):
            array.assign(np.array([WIRE + sign * h]))
            _, s = run(system, keep_states=True)
            values.append(float((weights * s[-1].u.numpy()).sum()))
        array.assign(np.array([WIRE]))
        expected = (values[0] - values[1]) / (2.0 * h)
        found = float(np.asarray(gradients["Wire.wire_radius"])[0])
        self.assertGreater(abs(expected), 0.0)
        self.assertLess(abs(found - expected), 1e-6 * abs(expected))
        # The section's own A to I2 no longer act: their gradient is zero.
        np.testing.assert_array_equal(np.asarray(gradients["Wire.section"])[3:], 0.0)

    def test_a_body_force_is_refused(self):
        system = build_system(read_feb_string(with_weight(cantilever(STEP))), device=DEVICE)
        with self.assertRaisesRegex(ValueError, "body force"):
            round_wire(system, "Wire", WIRE)

    def test_a_dynamic_analysis_is_refused(self):
        text = cantilever(ONE).replace("<analysis>STATIC</analysis>", "<analysis>DYNAMIC</analysis>")
        system = build_system(read_feb_string(text), device=DEVICE)
        with self.assertRaisesRegex(ValueError, "static analysis"):
            round_wire(system, "Wire", WIRE)


if __name__ == "__main__":
    unittest.main()
