"""Gradients through trusses, one table: every truss law, every parameter,
through a static solve and through dynamic steps; and what the gradient
functions and the truss input refuse.

Thread G, November 2026. The table of docs/design/trusses_and_springs.md,
section 13 ("Extent of the gradients"), states what is held here.

FEBio has no adjoint, so the reference for a gradient is a central
difference of this code: the whole run twice per scalar, on the device of
the run (CPU and CUDA).

The case is `ch_truss_rest_length`: three trusses from fixed anchors to a
free junction that no other element uses, with a nodal load that stretches
two of them and shortens the third. Its forward run is compared with FEBio
4.13.0 in `tests/test_truss_chordae.py`. Here its material type is replaced
by each of the six truss laws, and the step is run as static and as dynamic
(with a density at which the inertia of the trusses matters).

    law          linear truss (FEBio's), tension-only, smooth tension-only,
                 and the three Ogden forms.
    parameter    the material row (E and v, or c1 ... c6 and m1 ... m6; the smoothing
                 strain of a smooth law), the area, the rest length, the
                 reference position of both ends of every truss (the anchor
                 of a chord, with its rest length kept), and the loads.
    output       a displacement of the junction, and a weighted sum of the
                 axial forces at the end of the run (the chord tension,
                 which depends on the truss parameters directly too).
    analysis     STATIC: the adjoint of the solve at the last state.
                 DYNAMIC: the reverse sweep through the ten time steps.

What the rows are in.
    The smooth laws run with a smoothing strain of 0.05, so the two
    stretched trusses (strains of 0.01 to 0.05) end inside the band, where
    the smoothing strain enters the force. The third is slack.

    A tension-only law has a corner at zero strain, and the trusses of this
    input start exactly there. A static step from that state can be solved
    as long as no chord is made slack: a central difference in a rest
    length or in an anchor position does make one slack (the junction is
    then held by two unstressed trusses and the matrix is singular), so for
    the tension-only laws the static row starts from a pretension (rest
    lengths 2 percent short) and a load that keeps all three taut. Without
    the pretension the run is solved and such a difference is refused with
    the node named, which is tested too. In a dynamic step the mass holds
    the junction and the input's own load is used: the shortened truss is
    slack at the end.

Tolerances. The solver tolerance of the input is tightened to dtol 1e-11.
Adjoint and difference are compared at 1e-6 of the largest gradient within
the same parameter array (measured over both outputs, every law and every
scalar: 1.5e-7 or better on CPU and on CUDA). The scale is that of the array
and not of the scalar because the parameters of a slack truss have a
gradient of exactly zero in a static step, where the difference of two runs
is round-off (1e-10) and not zero.
"""

import pathlib
import unittest

import numpy as np
import warp as wp
from support import DEVICE, all_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.coverage import CoverageError
from febio_warp.elements.truss_domain import TrussDomain
from febio_warp.io import read_feb
from febio_warp.model import Record
from febio_warp.sensitivity.adjoint import parameter_gradient, solve_on_tape
from febio_warp.sensitivity.check import check_parameter_gradients
from febio_warp.sensitivity.chord_tension import chord_tension, chord_tension_gradient
from febio_warp.sensitivity.over_steps import run_gradient
from febio_warp.solvers.nonlinear.newton import SolveError

wp.config.quiet = True

ROOT = pathlib.Path(__file__).resolve().parents[1]
INPUTS = ROOT / "references" / "small_problems" / "inputs"

LAWS = (
    "linear truss",
    "tension-only linear truss",
    "smooth tension-only linear truss",
    "Ogden truss",
    "tension-only Ogden truss",
    "smooth tension-only Ogden truss",
)
W = 0.05  # smoothing strain of the smooth laws
DENSITY = 0.05  # of the dynamic rows
TAUT = {"pull_x.scale": 1.0, "pull_y.scale": -0.5, "pull_z.scale": 8.0}  # a load that stretches all three
PRETENSION = 0.98  # rest length over node distance, with TAUT
SLACK = 1  # the truss the input's load shortens
RTOL = 1e-6


def network(law, dynamic=False):
    """`ch_truss_rest_length` with the truss law named."""
    model = read_feb(INPUTS / "ch_truss_rest_length.feb")
    control = model.steps[0].control
    control.child("solver").set("dtol", 1e-11)
    params = model.material("chord").params
    params.attrs["type"] = law
    if dynamic:
        control.set("analysis", "DYNAMIC")
        params.set("density", DENSITY)
    if "Ogden" in law:
        # c1 = 100 has the small-strain modulus of the input's E = 150.
        params.children[:] = [c for c in params.children if c.tag != "E"]
        params.children.append(Record("c1", {}, value=100.0))
        params.children.append(Record("m1", {}, value=12.0))
    if law.startswith("smooth"):
        params.children.append(Record("smoothing_strain", {}, value=W))
    return model


def build(law, dynamic=False, taut=False):
    system = build_system(network(law, dynamic), device=DEVICE)
    if taut:
        params = system.parameters()
        for key, value in TAUT.items():
            params[key].assign(np.full(params[key].shape, value))
        (term,) = trusses(system)
        term.rest_length.assign(PRETENSION * term.rest_length.numpy())
    return system


def trusses(system):
    return [t for t in system.all_terms if isinstance(t, TrussDomain)]


def junction_output(system):
    """A combination of the three displacements of the junction (node 4)."""
    index = int(system.model.mesh.node_index([4])[0])
    entry = int(system.fields.entries_of("displacement", [index])[0])
    weights = np.array([1.0, 0.7, -0.4])

    def output(u):
        dJ = np.zeros_like(u)
        dJ[entry] = weights
        return float(u[entry] @ weights), dJ

    return output


def strains(system, state):
    """Logarithmic strain of each truss at `state`."""
    (term,) = trusses(system)
    u, emap, X = state.u.numpy(), term.emap.numpy(), term.X.numpy()
    x = X + u[emap]
    return np.log(np.linalg.norm(x[:, 1] - x[:, 0], axis=1) / term.rest_length.numpy())


TENSION = {"Chords": [1.0, 0.5, 0.25]}  # weights of the chord tension output


def gradients_and_differences(system, scalars=None, tension=False):
    """{parameter array: (adjoint, central difference, indices checked, the
    whole adjoint array)} and the states of the run. scalars: {key: [index,
    ...]} to difference, or None for every scalar of every parameter array.
    The output is the junction's displacement or, with `tension`, a weighted
    sum of the axial forces at the end, which depends on the truss
    parameters directly too (`chord_tension_gradient`)."""
    displacement = junction_output(system)

    def states():
        return run(system, keep_states=True)[1]

    def value(kept):
        if tension:
            return chord_tension(system, kept[-1], TENSION)
        return displacement(kept[-1].u.numpy())[0]

    kept = states()
    _, dJ_du = displacement(kept[-1].u.numpy())
    if tension:
        J, adjoint = chord_tension_gradient(system, kept, TENSION)
        assert abs(J - value(kept)) <= 1e-12 * abs(J)
    elif kept[-1].v is not None:
        adjoint = run_gradient(system, kept, {-1: dJ_du})
    else:
        adjoint, _ = parameter_gradient(system, kept[-1], dJ_du)
    out = {}
    for key, array in system.parameters().items():
        if scalars is not None and key not in scalars:
            continue
        base = array.numpy().copy()
        length = key.endswith(("reference_position", "rest_length"))
        chosen = list(np.ndindex(base.shape)) if scalars is None else [tuple(i) for i in scalars[key]]
        fd = np.zeros(len(chosen))
        for n, index in enumerate(chosen):
            # A position or a length: 1e-6 of its value and 1e-6 (mm) at
            # least, since a coordinate may be zero. The rest (moduli,
            # areas, loads, the smoothing strain): 1e-4 of the value.
            # An entry that is exactly zero (an Ogden term the input does
            # not give has c = 0) is stepped by the size of its array:
            # 1e-7 would leave only round-off in the difference.
            size = abs(base[index]) if base[index] != 0.0 else np.abs(base).max()
            h = 1e-6 * max(abs(base[index]), 1.0) if length else 1e-4 * max(size, 1e-3)
            pair = []
            for sign in (1.0, -1.0):
                trial = base.copy()
                trial[index] += sign * h
                array.assign(trial)
                pair.append(value(states()))
            fd[n] = (pair[0] - pair[1]) / (2 * h)
        array.assign(base)
        out[key] = (np.array([adjoint[key][index] for index in chosen]), fd, chosen, adjoint[key])
    return out, kept


def quick_scalars(law):
    """A few scalars of each kind of parameter: every material value, and
    for the first truss its area, its rest length and one component of each
    of its ends (a fixed anchor and the junction)."""
    # The Ogden row is c1 ... c6, m1 ... m6: the term the input gives is
    # entries 0 and 6. The smoothing strain is the last entry of a smooth row.
    material = [0, 6] if "Ogden" in law else [0, 1]
    if law.startswith("smooth"):
        material.append(12 if "Ogden" in law else 2)
    return {
        "Chords.material": [(0, k) for k in material],
        "Chords.area": [(0,)],
        "Chords.rest_length": [(0,)],
        "Chords.reference_position": [(0, 0, 0), (0, 1, 2)],
        "pull_z.scale": [(0,)],
    }


class TrussGradientTableTests(unittest.TestCase):
    """Adjoint against central differences, law by law."""

    def row(self, law, dynamic, every, tension=False):
        taut = not dynamic and law.startswith("tension-only")
        system = build(law, dynamic=dynamic, taut=taut)
        rows, states = gradients_and_differences(system, None if every else quick_scalars(law), tension=tension)
        tag = f"{law}, {'dynamic' if dynamic else 'static'}, {'chord tension' if tension else 'displacement'}"
        self.assertEqual(len(states), 11, msg=tag)
        self.assertEqual(states[-1].v is not None, dynamic, msg=tag)
        for key, (adjoint, difference, _, whole) in rows.items():
            scale = np.abs(whole).max()
            if key == "Chords.material" and "Ogden" not in law:
                # v does not enter the force of a linear truss.
                self.assertEqual(whole[0, 1], 0.0, msg=tag)
            self.assertGreater(scale, 0.0, msg=f"{tag}: {key}")
            np.testing.assert_allclose(adjoint, difference, atol=RTOL * scale, rtol=0.0, err_msg=f"{tag}: {key}")
        # What state the row is in.
        strain = strains(system, states[-1])
        whole = {key: value[3] for key, value in rows.items()}
        if taut:
            self.assertGreater(strain.min(), 0.0, msg=tag)
            return
        self.assertLess(strain[SLACK], -0.04, msg=tag)
        if law in ("linear truss", "Ogden truss"):
            return  # the shortened truss is compressed, and its parameters matter
        if law.startswith("smooth"):
            # The stretched trusses are inside the band, so the smoothing
            # strain enters the output.
            self.assertTrue(np.all((np.delete(strain, SLACK) > 0.0) & (np.delete(strain, SLACK) < W)), msg=tag)
            self.assertNotEqual(whole["Chords.material"][0, -1], 0.0, msg=tag)
        if dynamic:
            # A truss that is slack at the end carried load earlier in the
            # run and has mass: its area and its rest length still matter.
            self.assertNotEqual(whole["Chords.area"][SLACK], 0.0, msg=tag)
            if every:
                self.assertNotEqual(whole["Chords.rest_length"][SLACK], 0.0, msg=tag)
        elif every:
            # In a static step a slack truss is not there: exact zeros.
            self.assertEqual(whole["Chords.area"][SLACK], 0.0, msg=tag)
            self.assertEqual(whole["Chords.rest_length"][SLACK], 0.0, msg=tag)
            self.assertEqual(np.abs(whole["Chords.reference_position"][SLACK]).max(), 0.0, msg=tag)

    def table(self, dynamic, every, tension=False, laws=LAWS):
        for law in laws:
            with self.subTest(law=law):
                self.row(law, dynamic, every, tension)

    def test_static_a_few_scalars_of_each_parameter(self):
        self.table(dynamic=False, every=False)

    def test_dynamic_a_few_scalars_of_each_parameter(self):
        self.table(dynamic=True, every=False)

    @all_tier(
        "every scalar of every parameter array for the six laws; 22 s on CPU, 49 s on a P100 (on reslnjolleyweb01, warm)"
    )
    def test_static_every_scalar(self):
        self.table(dynamic=False, every=True)

    @all_tier(
        "every scalar of every parameter array for the six laws through ten steps; 22 s on CPU, 48 s on a P100 (on reslnjolleyweb01, warm)"
    )
    def test_dynamic_every_scalar(self):
        self.table(dynamic=True, every=True)

    def test_chord_tension_a_few_scalars(self):
        """The output with a direct dependence on the truss parameters, for
        the two laws no other test has it for."""
        self.table(dynamic=False, every=False, tension=True, laws=("tension-only Ogden truss",))
        self.table(dynamic=True, every=False, tension=True, laws=("smooth tension-only Ogden truss",))

    @all_tier(
        "the chord tension output for the six laws, static and dynamic, every scalar; 49 s on CPU, 101 s on a P100 (on reslnjolleyweb01, warm)"
    )
    def test_chord_tension_every_scalar(self):
        self.table(dynamic=False, every=True, tension=True)
        self.table(dynamic=True, every=True, tension=True)

    def test_a_difference_across_the_corner_is_refused(self):
        """A tension-only law has a corner at zero strain, and the trusses
        of the input start exactly there. The static run itself is solved:
        with the load that keeps all three taut its adjoint is that of the
        linear truss (the law is the same in tension), and with the input's
        load the shortened truss carries nothing. A central difference in a
        rest length is not available in either: the truss made longer
        starts slack, the junction is on two unstressed trusses in the
        first iteration, and the step is refused with the node named. So
        the gradient at zero strain is one-sided, on the taut side, and the
        static rows of the table start from a pretension."""
        systems = {}
        for law in ("linear truss", "tension-only linear truss"):
            system = systems[law] = build_system(network(law), device=DEVICE)
            params = system.parameters()
            for key, value in TAUT.items():
                params[key].assign(np.full(params[key].shape, value))
        output = junction_output(systems["linear truss"])
        got = {}
        for law, system in systems.items():
            _, states = run(system, keep_states=True)
            got[law], _ = parameter_gradient(system, states[-1], output(states[-1].u.numpy())[1])
        for key in ("Chords.material", "Chords.area", "Chords.rest_length", "Chords.reference_position"):
            scale = np.abs(got["linear truss"][key]).max()
            self.assertGreater(scale, 0.0)
            np.testing.assert_allclose(
                got["tension-only linear truss"][key], got["linear truss"][key], atol=1e-9 * scale, rtol=0.0
            )
        for law in ("tension-only linear truss", "tension-only Ogden truss"):
            with self.subTest(law=law):
                system = build(law)
                results = run(system)
                self.assertEqual(results.states[-1].axial_force["Chords"][SLACK], 0.0)
                (term,) = trusses(system)
                lengths = term.rest_length.numpy()
                lengths[0] *= 1.0 + 1e-6
                term.rest_length.assign(lengths)
                with self.assertRaisesRegex(SolveError, r"held only by slack tension-only trusses \(node 4\)"):
                    run(system)


class GradientFunctionRefusalTests(unittest.TestCase):
    """What the gradient functions refuse, and what they say."""

    def test_chord_tension_gradient_is_for_truss_parts(self):
        system = build_system(read_feb(INPUTS / "ch_spring_chords.feb"), device=DEVICE)
        _, states = run(system, keep_states=True)
        with self.assertRaisesRegex(KeyError, r"not truss parts of this system: \['tension_only'\]; it has \[\]"):
            chord_tension_gradient(system, states, {"tension_only": 1.0})
        system = build("linear truss")
        _, states = run(system, keep_states=True)
        with self.assertRaisesRegex(KeyError, r"not truss parts of this system: \['Cords'\]; it has \['Chords'\]"):
            chord_tension_gradient(system, states, {"Cords": 1.0})

    def test_run_gradient_needs_a_dynamic_run_with_every_state(self):
        static = build("linear truss")
        _, states = run(static, keep_states=True)
        seed = np.zeros((static.n, 3))
        with self.assertRaisesRegex(ValueError, "run_gradient is for a run with a dynamic step"):
            run_gradient(static, states, {-1: seed})
        dynamic = build("linear truss", dynamic=True)
        _, states = run(dynamic, keep_states=True)
        with self.assertRaisesRegex(ValueError, "a state was not kept"):
            run_gradient(dynamic, [*states[:4], *states[5:]], {-1: seed})

    def test_solve_on_tape_is_called_outside_the_tape(self):
        system = build("linear truss")
        tape = wp.Tape()
        with tape:
            with self.assertRaisesRegex(RuntimeError, "outside a `with tape:` block"):
                solve_on_tape(system, tape)
        tape.zero()

    def test_the_check_names_an_unknown_parameter(self):
        system = build("linear truss")
        with self.assertRaisesRegex(KeyError, r"not parameters of this system: \['Chords.modulus'\]; it has \["):
            check_parameter_gradients(system, junction_output(system), parameters=["Chords.modulus"])


class TrussInputRefusalTests(unittest.TestCase):
    """Truss (and smooth spring) input that the coverage report refuses:
    the model is not runnable and the row names the parameter."""

    def refused(self, model, name, note):
        report = inspect_model(model)
        self.assertFalse(report.runnable, msg=name)
        rows = [e for e in report.missing() if e.febio_name == name]
        self.assertEqual(len(rows), 1, msg=f"{name}: {[e.febio_name for e in report.missing()]}")
        self.assertIn(note, rows[0].note)
        with self.assertRaisesRegex(CoverageError, "not yet runnable"):
            build_system(model, device=DEVICE)

    def test_the_input_itself_is_runnable(self):
        for law in LAWS:
            self.assertTrue(inspect_model(network(law)).runnable, msg=law)

    def test_modulus_and_poisson_ratio(self):
        for law in LAWS[:3]:
            for name, value, note in (
                ("E", 0.0, "E must be positive"),
                ("E", -150.0, "E must be positive"),
                ("E", None, "E must be positive"),
                ("v", 0.6, "v must be in [-1, 0.5]"),
                ("v", -1.1, "v must be in [-1, 0.5]"),
            ):
                with self.subTest(law=law, name=name, value=value):
                    model = network(law)
                    params = model.material("chord").params
                    params.children[:] = [c for c in params.children if c.tag != name]
                    if value is not None:
                        params.children.append(Record(name, {}, value=value))
                    self.refused(model, f"{law}.{name}", note)

    def test_negative_smoothing_strain(self):
        for law in ("smooth tension-only linear truss", "smooth tension-only Ogden truss"):
            with self.subTest(law=law):
                model = network(law)
                model.material("chord").params.set("smoothing_strain", -1e-3)
                self.refused(model, f"{law}.smoothing_strain", "must not be negative")

    def test_a_load_curve_on_a_parameter(self):
        for law, name in (("linear truss", "E"), ("smooth tension-only linear truss", "smoothing_strain")):
            with self.subTest(law=law):
                model = network(law)
                model.material("chord").params.child(name).attrs["lc"] = "1"
                self.refused(model, f"{law}.{name}", "load curve on a parameter")
        for law in ("Ogden truss", "tension-only Ogden truss"):
            with self.subTest(law=law):
                model = network(law)
                model.material("chord").params.child("c1").attrs["lc"] = "1"
                self.refused(model, f"{law}.c1", "load curve on a parameter")

    def test_a_part_without_a_positive_area(self):
        for value in (None, 0.0, -1.0):
            with self.subTest(area=value):
                model = network("linear truss")
                (domain,) = [d for d in model.domains if d.name == "Chords"]
                domain.params.children[:] = [c for c in domain.params.children if c.tag != "cross_sectional_area"]
                if value is not None:
                    domain.params.children.append(Record("cross_sectional_area", {}, value=value))
                self.refused(model, "cross_sectional_area", "must be positive")

    def test_smooth_spring_smoothing_length_and_load_curve(self):
        def spring_model():
            model = read_feb(INPUTS / "ch_spring_chords.feb")
            section = next(s for s in model.other_sections if s.tag == "Discrete")
            record = next(
                r for r in section.all("discrete_material") if r.attrs["type"] == "tension-only linear spring"
            )
            record.attrs["type"] = "smooth tension-only linear spring"
            record.set("smoothing_length", 0.01)
            return model, record

        model, record = spring_model()
        self.assertTrue(inspect_model(model).runnable)
        record.set("smoothing_length", -0.01)
        self.refused(model, "smooth tension-only linear spring.smoothing_length", "must not be negative")
        model, record = spring_model()
        record.child("E").attrs["lc"] = "1"
        self.refused(model, "smooth tension-only linear spring.E", "load curve on a parameter")


if __name__ == "__main__":
    unittest.main()
