"""Gradients for chord design (item G6 of docs/design/trusses_and_springs.md,
section 13): through a dynamic closure, with respect to where a chord is
anchored, and with a mass that follows the area.

Thread G, November 2026. FEBio has no adjoint, so the reference for every
gradient is a central difference of this code: the whole run twice per
scalar, on the device of the run (CPU and CUDA). The forward runs these
gradients are taken on are compared with FEBio 4.13.0 elsewhere
(`tests/test_truss_chordae.py`: `ch_truss_rest_length`,
`vl_fold_truss_chords`).

    anchors   The reference position of the ends of a truss is a parameter
              array. `move_anchor` attaches the trusses at a node somewhere
              else, with the rest lengths kept or following (the second is
              FEBio's model of the input with the node moved), and
              `anchor_gradient` gives the derivative of an output with
              respect to that position in both senses.
    mass      In a dynamic step the mass of a truss follows its area array,
              in a run and in the adjoint, as FEBio's follows the area of
              its input.
    closure   `vl_fold_truss_chords` with the smooth contact tier and the
              smooth tension-only truss: the tension of the trunk chord and
              the soft contact area at the end of the dynamic run, with
              respect to the modulus, area, rest length and anchor of the
              chords, through every time step.

Tolerances. The solver tolerance of the inputs is tightened to dtol 1e-11.
On the truss-only network adjoint and central difference are compared at
1e-5 of the larger, and at 1e-6 through its dynamic steps. In the closure
case they are compared at 1e-4, and how the difference is taken matters: the
chords sit inside the smoothing band of their law, where the tension at the
end of a vibrating run is strongly curved in a rest length. A plain central
difference in the trunk's rest length is off by 17 percent at a step of
1e-5 over 20 steps and converges at second order (3e-4 of the gradient at a
step of 1e-6, 1e-6 at 6e-8), so it meets 1e-4 only at steps so small that
the round-off of two runs is not far below (measured on the flap chord:
5e-7 at 6e-8). That would hold on one machine and not be sure on another.
Lengths and anchor positions are therefore differenced at two steps, 1e-6
and 5e-7, and extrapolated to step zero (Richardson: (4 D(h/2) - D(h)) / 3),
which removes the second-order term. Measured on CPU for three rest lengths
at 10 and 20 steps: 2e-7 of the gradient or better at those steps, and
within 5e-5 for every first step from 4e-6 down to 6e-8, so the result does
not hang on the step. The modulus and the areas, in which the outputs are
close to linear, take one central difference at 1e-5 of their value.
"""

import json
import pathlib
import unittest
import warnings

import numpy as np
import warp as wp
from support import (  # noqa: F401  (device for the module)
    DEVICE,
    all_tier,
    comprehensive_tier,
    setUpModule,
    tearDownModule,
)

from febio_warp.analysis.dynamics import lumped_mass
from febio_warp.analysis.steps import build_system, run
from febio_warp.assembly.system import State
from febio_warp.contact.objectives import coaptation_measures
from febio_warp.elements.line_builders import anchor_gradient, move_anchor, truss_ends_at
from febio_warp.elements.truss_domain import TrussDomain
from febio_warp.io import read_feb
from febio_warp.loads import body_force
from febio_warp.model import Record
from febio_warp.sensitivity.adjoint import parameter_gradient
from febio_warp.sensitivity.check import check_parameter_gradients
from febio_warp.sensitivity.chord_tension import chord_tension, chord_tension_gradient
from febio_warp.sensitivity.over_steps import run_gradient

wp.config.quiet = True

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"


def read(case, dynamic=False, density=None, steps=None, load_from_time_zero=False):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    model = read_feb(CASES / ref["input"])
    control = model.steps[0].control
    control.child("solver").set("dtol", 1e-11)
    if dynamic:
        control.set("analysis", "DYNAMIC")
    if steps is not None:
        control.set("time_steps", steps)
    if density is not None:
        model.material("chord").params.set("density", density)
    if load_from_time_zero:
        model.load_controller(1).points = np.array([[0.0, 1.0], [1.0, 1.0]])
    return model


def close(test, adjoint, difference, rtol, msg="", scale=0.0):
    scale = max(np.abs(adjoint).max(), np.abs(difference).max(), scale)
    test.assertGreater(scale, 0.0, msg=msg)
    np.testing.assert_allclose(adjoint, difference, atol=rtol * scale, rtol=0.0, err_msg=msg)


def junction_output(system):
    """u_z of the junction of `ch_truss_rest_length` (node 4), and its seed."""
    index = int(system.model.mesh.node_index([4])[0])
    entry = int(system.fields.entries_of("displacement", [index])[0])

    def output(u):
        dJ = np.zeros_like(u)
        dJ[entry, 2] = 1.0
        return float(u[entry, 2]), dJ

    return output


class AnchorTests(unittest.TestCase):
    """`ch_truss_rest_length`: three trusses from fixed anchors (nodes 1 to
    3) to a free junction (node 4), which no other element uses."""

    def gradients(self, system, output):
        _, states = run(system, keep_states=True)
        _, dJ_du = output(states[-1].u.numpy())
        return parameter_gradient(system, states[-1], dJ_du)[0]

    def difference(self, system, output, node, follows, h=1e-6):
        """Central differences of the output in the three components of the
        anchor position at `node`, by moving the anchor."""
        term, e, k = truss_ends_at(system, node)[0]
        base = term.X.numpy()[e, k].copy()
        out = np.zeros(3)
        for axis in range(3):
            values = []
            for sign in (1.0, -1.0):
                moved = base.copy()
                moved[axis] += sign * h
                move_anchor(system, node, moved, rest_length_follows=follows)
                values.append(output(run(system, keep_states=True)[1][-1].u.numpy())[0])
            out[axis] = (values[0] - values[1]) / (2 * h)
        move_anchor(system, node, base, rest_length_follows=follows)
        return out

    def test_gradient_with_respect_to_an_anchor_in_both_senses(self):
        for node in (1, 4):  # a fixed anchor, and the free junction
            for follows in (False, True):
                with self.subTest(node=node, rest_length_follows=follows):
                    system = build_system(read("ch_truss_rest_length"), device=DEVICE)
                    output = junction_output(system)
                    adjoint = anchor_gradient(system, self.gradients(system, output), node, rest_length_follows=follows)
                    close(self, adjoint, self.difference(system, output, node, follows), 1e-5)

    def test_moving_the_junction_with_its_chords_kept_changes_nothing_but_the_origin(self):
        """A free node that only trusses use, anchored elsewhere with the
        rest lengths kept: the same chords from the same fixed points, so
        the junction ends where it did, and its displacement is measured
        from the new position. This is the model G2 compares with FEBio."""
        system = build_system(read("ch_truss_rest_length"), device=DEVICE)
        base = run(system)
        index = int(system.model.mesh.node_index([4])[0])
        shift = np.array([0.3, -0.2, 0.4])
        move_anchor(system, 4, system.model.mesh.nodes[index] + shift)
        moved = run(system)
        np.testing.assert_allclose(
            moved.states[-1].displacement[index] + shift, base.states[-1].displacement[index], atol=1e-9
        )
        np.testing.assert_allclose(
            moved.states[-1].axial_force["Chords"], base.states[-1].axial_force["Chords"], rtol=1e-9
        )
        # The report of the run says that ends are not at their nodes.
        (row,) = [e for e in system.report.entries if e.febio_name == "reference position"]
        self.assertEqual(row.where, "part Chords")
        self.assertIn("3 of 6 truss ends", row.note)
        self.assertIn("Not a FEBio input", row.note)
        # With the rest lengths following it is another model: longer chords.
        move_anchor(system, 4, system.model.mesh.nodes[index] + shift, rest_length_follows=True)
        (term,) = [t for t in system.all_terms if isinstance(t, TrussDomain)]
        self.assertGreater(np.abs(term.rest_length.numpy() - term.geometric_length).min(), 0.05)
        # A kernel's length against NumPy's: two routes to one number.
        np.testing.assert_allclose(
            term.geometric_length, np.linalg.norm(np.diff(term.built_X, axis=1)[:, 0], axis=1), rtol=1e-13
        )
        # Back at the node, with the lengths following: the input again.
        move_anchor(system, 4, system.model.mesh.nodes[index], rest_length_follows=True)
        again = run(system)
        np.testing.assert_allclose(again.states[-1].displacement, base.states[-1].displacement, atol=1e-12)
        self.assertFalse([e for e in system.report.entries if e.febio_name in ("reference position", "rest length")])

    def test_a_node_other_elements_use_is_refused(self):
        ref = json.loads((CASES / "febio" / "vl_fold_truss_chords.json").read_text())
        system = build_system(read_feb(CASES / ref["input"]), device=DEVICE)
        leaflet = next(b for b in system.model.mesh.blocks if b.name == "Leaflet")
        (flap,) = [t for t in system.all_terms if t.name == "FlapChord"]
        # The flap chord runs from a tip that only it uses to a shell node.
        nodes = system.fields.entries_of("displacement", np.arange(len(system.model.mesh.nodes)))
        index = {int(entry): k for k, entry in enumerate(nodes)}
        ends = [index[int(e)] for e in flap.emap.numpy()[0]]
        on_shell = [k for k in ends if k in leaflet.connectivity]
        alone = [k for k in ends if k not in leaflet.connectivity]
        self.assertEqual((len(on_shell), len(alone)), (1, 1))
        ids = {int(system.model.mesh.node_index([i])[0]): i for i in range(1, len(nodes) + 1)}
        with self.assertRaisesRegex(ValueError, "also used by Leaflet"):
            move_anchor(system, ids[on_shell[0]], [0.0, 0.0, 0.0])
        self.assertEqual(truss_ends_at(system, ids[alone[0]]), [(flap, 0, ends.index(alone[0]))])


class MassFollowsAreaTests(unittest.TestCase):
    """`ch_truss_rest_length` as a dynamic step, with a density at which the
    inertia of the trusses matters."""

    DENSITY = 0.05

    def system(self, **kwargs):
        return build_system(read("ch_truss_rest_length", dynamic=True, density=self.DENSITY, **kwargs), device=DEVICE)

    def test_mass_follows_the_area_in_a_run(self):
        system = self.system()
        base = run(system)
        (term,) = [t for t in system.all_terms if isinstance(t, TrussDomain)]
        # The mass of the model: rho A L of each truss (FEBio's consistent
        # mass has the row sums of a lumped one).
        np.testing.assert_allclose(lumped_mass(system).sum(), self.DENSITY * term.geometric_length.sum(), rtol=1e-13)
        # The inertia matters in this case: the static answer is another.
        static = run(build_system(read("ch_truss_rest_length", density=self.DENSITY), device=DEVICE))
        index = int(system.model.mesh.node_index([4])[0])
        gap = np.abs(static.states[-1].displacement[index] - base.states[-1].displacement[index]).max()
        self.assertGreater(gap, 0.05 * np.abs(static.states[-1].displacement[index]).max())
        # Areas changed on the parameter array: the run is that of a system
        # built with those areas, mass included.
        areas = np.array([2.0, 0.5, 1.5])
        term.area.assign(areas)
        changed = run(system)
        np.testing.assert_allclose(
            lumped_mass(system).sum(), self.DENSITY * (areas * term.geometric_length).sum(), rtol=1e-13
        )
        fresh = self.system()
        next(t for t in fresh.all_terms if isinstance(t, TrussDomain)).area.assign(areas)
        np.testing.assert_allclose(
            changed.states[-1].displacement, run(fresh).states[-1].displacement, rtol=1e-12, atol=1e-14
        )
        # And with the stiffness held (E A the same), the mass alone moves it.
        term.params.assign(np.array([[150.0 / 2.0, 0.5]]))
        term.area.assign(np.full(3, 2.0))
        heavier = run(system)
        term.params.assign(np.array([[150.0, 0.5]]))
        term.area.assign(np.ones(3))
        self.assertGreater(np.abs(heavier.states[-1].displacement - base.states[-1].displacement).max(), 1e-3)

    def check(self, system, parameters=None):
        output = junction_output(system)
        rows = check_parameter_gradients(system, output, rel_step=1e-5, parameters=parameters)
        self.assertEqual(sum(r.parameter == "Chords.area" for r in rows), 3)
        # The limit is for the noise of the finite difference, not for the
        # gradient: at this step the error is that of the convergence of the
        # two runs it subtracts, and it grows as the step shrinks (1.5e-7 at
        # 1e-4, 1e-6 at 1e-5, 8e-6 at 1e-6). Measured at this step: up to
        # 4.5e-7 on CPU, 9.9e-7 on a GPU with the host solve and 1.18e-6
        # there with cuDSS, while the adjoint values of the three agree to
        # 11 digits (December 2026).
        for r in rows:
            self.assertLess(r.relative_error, 5e-6, msg=f"{r.parameter} {r.index}")
        return rows

    def test_gradient_with_respect_to_the_area_has_the_mass_in_it(self):
        rows = self.check(self.system())
        # The part through the mass is not small here: with the density at
        # the input's value (1e-6) the same gradient is another number.
        light = build_system(read("ch_truss_rest_length", dynamic=True), device=DEVICE)
        _, states = run(light, keep_states=True)
        _, dJ_du = junction_output(light)(states[-1].u.numpy())
        without = run_gradient(light, states, {-1: dJ_du})["Chords.area"]
        heavy = np.array([r.adjoint for r in rows if r.parameter == "Chords.area"])
        self.assertGreater(np.abs(heavy - without).max(), 0.05 * np.abs(without).max())

    def with_body_force(self, **kwargs):
        model = read("ch_truss_rest_length", density=self.DENSITY, **kwargs)
        load = Record("body_load", {"type": body_force.TYPE})
        load.children.append(Record("z", {}, value=5.0))
        model.loads.append(load)
        return build_system(model, device=DEVICE)

    def test_a_body_force_follows_the_area(self):
        """A body force acts through the mass of the part (rho A L / 2 at
        each end of a truss), so it follows the area array too, in a run
        and in the gradient, in a static and in a dynamic step."""
        for dynamic in (False, True):
            system = self.with_body_force(dynamic=dynamic)
            (term,) = [t for t in system.all_terms if isinstance(t, TrussDomain)]
            (load,) = [t for t in system.all_terms if isinstance(t, body_force.BodyForce)]
            self.assertEqual(load.followers, [term])
            # It matters here: without it the junction ends elsewhere.
            plain = run(
                build_system(read("ch_truss_rest_length", density=self.DENSITY, dynamic=dynamic), device=DEVICE)
            )
            index = int(system.model.mesh.node_index([4])[0])
            base = run(system).states[-1].displacement[index]
            self.assertGreater(np.abs(base - plain.states[-1].displacement[index]).max(), 1e-3)
            # The load on the nodes is that of the areas on the array.
            areas = np.array([2.0, 0.5, 1.5])
            term.area.assign(areas)
            state = State(0.0, wp.zeros(system.fields.count, dtype=wp.vec3d, device=DEVICE))
            load.update(state)
            R = wp.zeros(system.fields.count, dtype=wp.vec3d, device=DEVICE)
            load.residual(state, None, R)
            np.testing.assert_allclose(
                R.numpy()[:, 2].sum(), -5.0 * self.DENSITY * (areas * term.geometric_length).sum(), rtol=1e-12
            )
            term.area.assign(np.ones(3))
            self.check(system, parameters=["Chords.area"])

    def test_with_a_load_at_time_zero(self):
        """The run starts with M a = F, and a depends on the area through M.
        Four steps with an acceleration from the first: each tape of the
        reverse sweep holds one update, so one write of the mass."""
        system = self.system(load_from_time_zero=True, steps=4)
        _, states = run(system, keep_states=True)
        self.assertGreater(np.abs(states[0].a.numpy()).max(), 0.0)
        self.check(system)


class ClosureGradientTests(unittest.TestCase):
    """`vl_fold_truss_chords` with the smooth contact tier and the smooth
    tension-only truss: gradients of two outputs at the end of the dynamic
    run with respect to the chords' parameters, through every time step."""

    W = 1e-3  # smoothing strain: the chords end at strains of 0.5e-3 to 1e-3
    TIP = 1  # set in `build`: the node id of the first papillary tip
    LENGTH_STEP = 1e-6  # mm: the first of the two steps of a difference in a length or a position

    def build(self, steps=None):
        model = read("vl_fold_truss_chords", steps=steps)
        system = build_system(model, device=DEVICE, contact="smooth", trusses="smooth", truss_smoothing_strain=self.W)
        chords = next(t for t in system.all_terms if t.name == "Chords")
        # The papillary tip of the network: the node of the trunk (truss 0)
        # that no other truss of the part has.
        emap = chords.emap.numpy()
        tip_entry = next(int(e) for e in emap[0] if (emap == e).sum() == 1)
        entries = system.fields.entries_of("displacement", np.arange(len(model.mesh.nodes)))
        index = int(np.flatnonzero(entries == tip_entry)[0])
        ids = {int(model.mesh.node_index([i])[0]): i for i in range(1, len(model.mesh.nodes) + 1)}
        self.TIP = ids[index]
        return system

    def scalars(self, system, full):
        """(parameter array name, index) of the scalars checked."""
        chosen = [("Chords.material", (0, 0)), ("Chords.rest_length", (0,))]
        if full is not None:
            chosen += [("Chords.area", (1,))]
        if full:
            chosen += [("Chords.rest_length", (1,)), ("Chords.rest_length", (2,)), ("Chords.area", (0,))]
            chosen += [("Chords.area", (2,)), ("FlapChord.rest_length", (0,)), ("FlapChord.area", (0,))]
        return chosen

    @staticmethod
    def difference(move, values, h, extrapolate=False):
        """{output: dJ/dx} by central differences. `move(d)` sets the scalar
        to its value plus d. With `extrapolate`, from the steps h and h / 2
        to step zero (see "Tolerances" in the module docstring)."""

        def central(step):
            pair = []
            for sign in (1.0, -1.0):
                move(sign * step)
                pair.append(values())
            return {name: (pair[0][name] - pair[1][name]) / (2 * step) for name in pair[0]}

        coarse = central(h)
        if not extrapolate:
            return coarse
        fine = central(h / 2)
        return {name: (4.0 * fine[name] - coarse[name]) / 3.0 for name in coarse}

    def check(self, system, outputs, full, anchors=True):
        """outputs: {name: (value(states), gradients(states))}. Every scalar
        of `scalars` and, with `anchors`, the three components of the tip's
        anchor, each by runs that serve all outputs."""
        _, states = run(system, keep_states=True)
        adjoint = {name: gradient(states) for name, (_, gradient) in outputs.items()}
        params = system.parameters()

        def values():
            kept = run(system, keep_states=True)[1]
            return {name: value(kept) for name, (value, _) in outputs.items()}

        worst = dict.fromkeys(outputs, 0.0)
        for key, index in self.scalars(system, full):
            base = params[key].numpy().copy()
            length = "length" in key
            h = self.LENGTH_STEP * max(abs(base[index]), 1.0) if length else 1e-5 * abs(base[index])

            def move(d, key=key, index=index, base=base):
                trial = base.copy()
                trial[index] += d
                params[key].assign(trial)

            differences = self.difference(move, values, h, extrapolate=length)
            params[key].assign(base)
            for name in outputs:
                fd = differences[name]
                got = float(adjoint[name][key][index])
                scale = max(abs(fd), abs(got))
                self.assertGreater(scale, 0.0, msg=f"{name}: {key}{index}")
                worst[name] = max(worst[name], abs(got - fd) / scale)
                self.assertLess(abs(got - fd), 1e-4 * scale, msg=f"{name}: {key}{index}")
        # Where the network is anchored: the papillary tip, with the chords
        # kept and, in the comprehensive tier, as FEBio's model of the node moved.
        term, e, k = truss_ends_at(system, self.TIP)[0]
        base = term.X.numpy()[e, k].copy()
        for follows in ((False, True) if full else (False,)) if anchors else ():
            fd = {name: np.zeros(3) for name in outputs}
            for axis in range(3):

                def move(d, axis=axis, follows=follows):
                    moved = base.copy()
                    moved[axis] += d
                    move_anchor(system, self.TIP, moved, rest_length_follows=follows)

                differences = self.difference(move, values, self.LENGTH_STEP, extrapolate=True)
                for name in outputs:
                    fd[name][axis] = differences[name]
            move_anchor(system, self.TIP, base, rest_length_follows=follows)
            for name in outputs:
                got = anchor_gradient(system, adjoint[name], self.TIP, rest_length_follows=follows)
                # With the rest length following, the gradient is the sum of
                # two parts that nearly cancel along the trunk (for its
                # tension 1352 and -1357, leaving 3.6), so the comparison is
                # relative to the size of the parts.
                parts = np.abs(anchor_gradient(system, adjoint[name], self.TIP)).max()
                close(self, got, fd[name], 1e-4, msg=f"{name}: anchor, rest_length_follows={follows}", scale=parts)
        return states, adjoint, worst

    def tension(self, system):
        """The tension of the trunk chord at the end of the run."""
        weights = {"Chords": [1.0, 0.0, 0.0]}
        return (
            lambda states: chord_tension(system, states[-1], weights),
            lambda states: chord_tension_gradient(system, states, weights)[1],
        )

    def test_trunk_tension_through_ten_dynamic_steps(self):
        """The quick case: the first millisecond, with the trunk's modulus
        and rest length. (In the first six steps the trunk is slack.)"""
        system = self.build(steps=10)
        states, adjoint, _ = self.check(system, {"trunk tension": self.tension(system)}, full=None, anchors=False)
        self.assertEqual(len(states), 11)
        self.assertIsNotNone(states[-1].v)
        self.assertGreater(chord_tension(system, states[-1], {"Chords": [1.0, 0.0, 0.0]}), 1.0)
        self.assertLess(adjoint["trunk tension"]["Chords.rest_length"][0], 0.0)
        self.assertGreater(adjoint["trunk tension"]["Chords.material"][0, 0], 0.0)

    @comprehensive_tier("20 steps with an area and the anchor of the network; 12 s on CPU")
    def test_trunk_tension_through_twenty_dynamic_steps(self):
        """The first 2 ms, before the flaps meet."""
        system = self.build(steps=20)
        states, adjoint, _ = self.check(system, {"trunk tension": self.tension(system)}, full=False)
        self.assertEqual(len(states), 21)
        self.assertIsNotNone(states[-1].v)
        self.assertGreater(chord_tension(system, states[-1], {"Chords": [1.0, 0.0, 0.0]}), 1.0)
        # A longer trunk carries less; a stiffer one more.
        self.assertLess(adjoint["trunk tension"]["Chords.rest_length"][0], 0.0)
        self.assertGreater(adjoint["trunk tension"]["Chords.material"][0, 0], 0.0)

    @all_tier(
        "the whole closure, 60 steps with self-contact, two or four runs per scalar; 217 s on CPU, 145 s on a P100 (on reslnjolleyweb01, warm)"
    )
    def test_trunk_tension_and_contact_area_through_the_closure(self):
        system = self.build()
        _, states = run(system, keep_states=True)
        measures = coaptation_measures(system, 1.0)
        self.assertGreater(measures.values(states[-1].u.numpy())["pairs"], 0)
        potential = measures.term.potential
        t = np.linalg.norm(potential.point_forces(), axis=1) / potential.points.weight
        measures.traction_scale = float(np.median(t[t > 0]))
        with warnings.catch_warnings():
            # The measure's direct dependence on kc of the interface is not
            # in the adjoint; kc is not among the scalars checked.
            warnings.simplefilter("ignore", UserWarning)
            area = measures.output("soft contact area")
        outputs = {
            "trunk tension": self.tension(system),
            "soft contact area": (
                lambda kept: area(kept[-1].u.numpy())[0],
                lambda kept: run_gradient(system, kept, {-1: area(kept[-1].u.numpy())[1]}),
            ),
        }
        states, adjoint, worst = self.check(system, outputs, full=True)
        self.assertEqual(len(states), 61)
        # The flap chord is slack at the end, and both outputs still depend
        # on it: it carried load earlier in the run, and it has mass.
        self.assertNotEqual(adjoint["soft contact area"]["FlapChord.rest_length"][0], 0.0)
        self.assertLess(max(worst.values()), 1e-4)


if __name__ == "__main__":
    unittest.main()
