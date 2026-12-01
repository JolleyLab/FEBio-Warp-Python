"""Springs: FEBio's outputs where a length is zero, gradients through dynamic
steps, the strain and stretch measures of the nonlinear spring, and a
discrete set without springs.

Thread G, November 2026. The follow-up to the truss work
(docs/design/trusses_and_springs.md, section 13, "Extent of the gradients").

    zero lengths    FEBio guards a spring of zero current length in its
                    stiffness only (FESpringMaterial::Stiffness and
                    FENonlinearSpringMaterial::Stiffness: F = 0, Lt = 1,
                    e = (1, 1, 1)). Its plot variables (FEBioMechPlot.cpp,
                    FEPlotDiscreteElement*) and log variables
                    (FEBioMechData.cpp, FELogDiscreteElement*) are computed
                    from the node positions with no guard. So a collapsed
                    spring has length 0, elongation -L0, stretch 0, percent
                    elongation -1 and direction (0, 0, 0), and a spring of
                    zero rest length has a stretch and a percent elongation
                    of inf, or NaN while its length is zero too. Those are
                    FEBio's values and are written on purpose, with no
                    warning. `ch_spring_zero_lengths` holds both springs;
                    its reference is FEBio 4.13.0 (log data to 12 digits,
                    plot file in single precision).
    gradients       `ch_spring_chords` (a block on four spring chords of
                    FEBio's three spring types) run as a dynamic step: the
                    adjoint through its ten time steps against central
                    differences, for the laws of the input and for the
                    smooth tension-only spring with its smoothing length.
    measures        The nonlinear spring with `measure` strain and stretch
                    in a DiscreteDomain: force and stiffness against the
                    closed form of FEBio's source (tests/febio_closed_forms),
                    the rest length gradient against differences, and in a
                    run the same law written in the three measures.

Tolerances. Against FEBio's log data 1e-10 of the largest value (12
digits); against its plot file 1e-6 (single precision). Gradients: the
solver tolerance of the input is tightened to dtol 1e-11, and adjoint and
central difference (steps of 1e-5 of the value) are compared at 1e-5 of the
largest gradient of the same parameter array (measured: 2e-7 or better on
CPU and on CUDA).
"""

import json
import os
import pathlib
import tempfile
import unittest
import warnings

import febio_closed_forms as closed
import numpy as np
import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.assembly.system import State
from febio_warp.coverage import CoverageError
from febio_warp.elements.discrete_domain import DiscreteDomain
from febio_warp.io import read_feb, read_xplt, write_vtkhdf, write_xplt
from febio_warp.materials.models.linear_spring import LINEAR_SPRING
from febio_warp.materials.models.nonlinear_spring import nonlinear_spring
from febio_warp.model import Record
from febio_warp.output.logdata import write_logfile
from febio_warp.sensitivity.adjoint import parameter_gradient
from febio_warp.sensitivity.over_steps import run_gradient

wp.config.quiet = True

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = ROOT / "references" / "small_problems"
# A checkout of https://github.com/febiosoftware/TestSuite (see
# tests/test_truss_and_spring_elements.py).
SUITE = os.environ.get("FEBIO_TEST_SUITE")

PLOT_VARIABLES = (
    "discrete element force",
    "discrete element signed force",
    "discrete element elongation",
    "discrete element stretch",
    "discrete element percent elongation",
    "discrete element length",
    "discrete element direction",
)


def one_spring(law, row, X, u, rest_length=None):
    """A domain of one spring between two nodes, updated at displacement u."""
    X = np.asarray(X, dtype=np.float64)
    rest = None if rest_length is None else [rest_length]
    term = DiscreteDomain("one", law, X[None], np.array([[0, 1]]), [row], 2, DEVICE, rest_length=rest)
    state = State(0.0, wp.array(np.asarray(u, dtype=np.float64), dtype=wp.vec3d, device=DEVICE))
    term.bind_blocks(
        wp.zeros(term.block_count, dtype=wp.int32, device=DEVICE),
        wp.zeros(term.block_count, dtype=wp.int32, device=DEVICE),
        wp.zeros(term.block_count, dtype=wp.mat33d, device=DEVICE),
    )
    status = term.update(state)
    return term, state, status


def force_and_block(term, state):
    """The force on the second node and the 3x3 block K[1, 1] of one spring."""
    R = wp.zeros(2, dtype=wp.vec3d, device=DEVICE)
    term.residual(state, None, R)
    term.linearize(state, None)
    K = np.zeros((2, 3, 2, 3))
    np.add.at(K, (term.rows.numpy(), slice(None), term.cols.numpy(), slice(None)), term.vals.numpy())
    return R.numpy()[1], K[1, :, 1, :]


class no_runtime_warning(warnings.catch_warnings):
    """A block in which a NumPy RuntimeWarning (a division by zero, an
    invalid value) is an error."""

    def __enter__(self):
        super().__enter__()
        warnings.simplefilter("error", RuntimeWarning)
        return self


class ZeroLengthOutputTests(unittest.TestCase):
    """What a spring reports where its current or its rest length is zero."""

    E = 7.0

    def values(self, term):
        with no_runtime_warning():
            return {name: term.plot(name) for name in PLOT_VARIABLES}

    def test_a_collapsed_spring_by_closed_form(self):
        """L0 = 1 and Lt = 0. FEBio: Lt = 0, Lt - L0 = -1, Lt / L0 = 0,
        (Lt - L0) / L0 = -1, and unit() of a zero vector is the zero
        vector. The guard stays where FEBio has it: no force, and the
        stiffness block E e (x) e with e = (1, 1, 1)."""
        term, state, status = one_spring(
            LINEAR_SPRING, [self.E], [[0.0, 0, 0], [1.0, 0, 0]], [[0.0, 0, 0], [-1.0, 0, 0]]
        )
        self.assertEqual(status, 0)
        got = self.values(term)
        self.assertEqual(got["discrete element length"].tolist(), [0.0])
        self.assertEqual(got["discrete element elongation"].tolist(), [-1.0])
        self.assertEqual(got["discrete element stretch"].tolist(), [0.0])
        self.assertEqual(got["discrete element percent elongation"].tolist(), [-1.0])
        self.assertEqual(got["discrete element direction"].tolist(), [[0.0, 0.0, 0.0]])
        self.assertEqual(got["discrete element signed force"].tolist(), [0.0])
        self.assertEqual(np.abs(got["discrete element force"]).max(), 0.0)
        force, block = force_and_block(term, state)
        self.assertEqual(np.abs(force).max(), 0.0)
        np.testing.assert_allclose(block, self.E * np.ones((3, 3)), rtol=1e-14)

    def test_a_spring_that_is_not_collapsed_is_unchanged(self):
        X, u = [[0.0, 0, 0], [3.0, 4.0, 0]], [[0.0, 0, 0], [3.0, 4.0, 0]]  # L0 = 5, Lt = 10
        term, _, _ = one_spring(LINEAR_SPRING, [self.E], X, u)
        got = self.values(term)
        np.testing.assert_allclose(got["discrete element length"], [10.0], rtol=1e-14)
        np.testing.assert_allclose(got["discrete element elongation"], [5.0], rtol=1e-14)
        np.testing.assert_allclose(got["discrete element stretch"], [2.0], rtol=1e-14)
        np.testing.assert_allclose(got["discrete element percent elongation"], [1.0], rtol=1e-14)
        np.testing.assert_allclose(got["discrete element direction"], [[0.6, 0.8, 0.0]], rtol=1e-14)
        np.testing.assert_allclose(got["discrete element signed force"], [5.0 * self.E], rtol=1e-14)
        np.testing.assert_allclose(got["discrete element force"], [[3.0 * self.E, 4.0 * self.E, 0.0]], rtol=1e-14)

    def test_a_spring_of_zero_rest_length_by_closed_form(self):
        """Coincident nodes, L0 = 0. At Lt = 0: 0 / 0, NaN. At Lt = 0.5:
        0.5 / 0, inf. The elongation, the length and the force are finite,
        and nothing warns."""
        X = np.zeros((2, 3))
        term, _, status = one_spring(LINEAR_SPRING, [self.E], X, np.zeros((2, 3)))
        self.assertEqual(status, 0)
        got = self.values(term)
        self.assertTrue(np.isnan(got["discrete element stretch"]).all())
        self.assertTrue(np.isnan(got["discrete element percent elongation"]).all())
        self.assertEqual(got["discrete element length"].tolist(), [0.0])
        self.assertEqual(got["discrete element elongation"].tolist(), [0.0])
        self.assertEqual(got["discrete element direction"].tolist(), [[0.0, 0.0, 0.0]])
        self.assertEqual(got["discrete element signed force"].tolist(), [0.0])
        term, _, status = one_spring(LINEAR_SPRING, [self.E], X, [[0.0, 0, 0], [0.5, 0, 0]])
        self.assertEqual(status, 0)
        got = self.values(term)
        self.assertEqual(got["discrete element stretch"].tolist(), [np.inf])
        self.assertEqual(got["discrete element percent elongation"].tolist(), [np.inf])
        self.assertEqual(got["discrete element length"].tolist(), [0.5])
        self.assertEqual(got["discrete element elongation"].tolist(), [0.5])
        self.assertEqual(got["discrete element direction"].tolist(), [[1.0, 0.0, 0.0]])
        np.testing.assert_allclose(got["discrete element force"], [[0.5 * self.E, 0.0, 0.0]], rtol=1e-14)


class ZeroLengthCaseTests(unittest.TestCase):
    """`ch_spring_zero_lengths` against FEBio 4.13.0: a spring closed to
    zero length, a spring of zero rest length, and an ordinary one."""

    CASE = "ch_spring_zero_lengths"

    @classmethod
    def setUpClass(cls):
        cls.ref = json.loads((CASES / "febio" / f"{cls.CASE}.json").read_text())
        cls.model = read_feb(CASES / cls.ref["input"])
        with no_runtime_warning():
            cls.results = run(build_system(cls.model, device=DEVICE))

    def test_what_febio_wrote(self):
        """The reference holds the values this case is about."""
        records = {tuple(r["items"]): np.array(r["values"])[:, 0] for r in self.ref["records"][1:]}
        self.assertEqual(
            self.ref["records"][1]["data"][:2], ["discrete element elongation", "discrete element stretch"]
        )
        self.assertEqual(records[(2,)][-1, :2].tolist(), [-1.0, 0.0])  # collapsed at time 1
        self.assertTrue(np.isnan(records[(3,)][0, 1]))  # zero rest length, at time 0
        self.assertTrue(np.isinf(records[(3,)][1:, 1]).all())
        np.testing.assert_allclose(records[(4,)][-1], [2.0 / 7.0, 1.0 + 2.0 / 7.0, 2.0], rtol=1e-11)

    def test_log_data_equals_febio(self):
        names = {"discrete element force": "discrete element signed force"}
        for record, set_name in zip(self.ref["records"][1:], ("collapsing", "zero_rest_length", "loaded")):
            want = np.array(record["values"])[:, 0]
            got = np.array(
                [[s.discrete[set_name][names.get(d, d)][0] for d in record["data"]] for s in self.results.states]
            )
            # NaN and inf are compared as equal to themselves.
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-10 * 5.25, err_msg=set_name)
        want = np.array(self.ref["records"][0]["values"])[:, :, 0]
        index = self.model.mesh.node_index(self.ref["records"][0]["items"])
        got = np.array([s.displacement[index, 0] for s in self.results.states])
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-10)

    def test_plot_variables_equal_febio_plot_file(self):
        febio = read_xplt(CASES / "febio" / f"{self.CASE}.xplt")
        names = [item.name for item in febio.dictionary["domain"]]
        for variable in PLOT_VARIABLES:
            self.assertIn(variable, names)
        self.assertEqual(len(febio.states), len(self.results.states))
        sets = ("collapsing", "zero_rest_length", "loaded")
        seen = set()
        for theirs, ours in zip(febio.states, self.results.states):
            for name, items in zip(names, theirs.data["domain"]):
                if name not in PLOT_VARIABLES:
                    continue
                # One discrete domain per set, in file order, after the block.
                for set_name, value in zip(sets, [items[k] for k in sorted(items)][-3:]):
                    got = np.asarray(ours.discrete[set_name][name]).ravel()
                    np.testing.assert_allclose(
                        got, np.asarray(value, dtype=np.float64), rtol=0, atol=1e-6 * 5.25, err_msg=f"{set_name} {name}"
                    )
                    seen.update(("nan",) if np.isnan(got).any() else ())
                    seen.update(("inf",) if np.isinf(got).any() else ())
        self.assertEqual(seen, {"nan", "inf"})
        last = self.results.states[-1].discrete
        self.assertEqual(last["collapsing"]["discrete element length"].tolist(), [0.0])
        self.assertEqual(np.abs(last["collapsing"]["discrete element direction"]).max(), 0.0)
        self.assertEqual(last["collapsing"]["discrete element percent elongation"].tolist(), [-1.0])

    def test_the_writers_carry_inf_and_nan(self):
        """The plot file, the log file and the VTKHDF file hold inf and NaN
        where FEBio's files do, and writing them does not warn."""
        with tempfile.TemporaryDirectory() as made, no_runtime_warning():
            folder = pathlib.Path(made)
            write_xplt(self.model, self.results, folder / "out.xplt")
            write_logfile(self.model, self.results, folder / "out.log", overwrite=True)
            write_vtkhdf(self.model, self.results, folder / "out.vtkhdf")
            ours = read_xplt(folder / "out.xplt")
            febio = read_xplt(CASES / "febio" / f"{self.CASE}.xplt")
            names = [item.name for item in ours.dictionary["domain"]]
            theirs = [item.name for item in febio.dictionary["domain"]]
            for variable in ("discrete element stretch", "discrete element percent elongation"):
                for k in (0, -1):
                    a = ours.states[k].data["domain"][names.index(variable)]
                    b = febio.states[k].data["domain"][theirs.index(variable)]
                    self.assertEqual(sorted(a), sorted(b))
                    for item in a:
                        np.testing.assert_allclose(a[item], b[item], rtol=1e-6, err_msg=f"{variable}, state {k}")
            text = (folder / "out.log").read_text()
            # FEBio prints "-nan" (the sign bit of 0 / 0 in its build); the
            # value is NaN in both.
            self.assertIn("3,0,nan,0", text)
            self.assertIn("3,0.5,inf,3.5", text)
            self.assertIn("2,-1,0,0", text)
            import h5py

            with h5py.File(folder / "out.vtkhdf") as f:
                stretch = np.asarray(f["VTKHDF/CellData/discrete element stretch"])
            self.assertEqual(int(np.isnan(stretch).sum()), 1)
            self.assertEqual(int(np.isinf(stretch).sum()), 4)

    @unittest.skipUnless(SUITE, "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite")
    def test_suite_di01_runs_without_a_warning(self):
        """Verify/di01.feb has a spring between two coincident nodes (set
        Spring01). Its stretch is NaN at time 0 and inf after, as in FEBio,
        and the run raises no RuntimeWarning."""
        with no_runtime_warning():
            results = run(build_system(read_feb(pathlib.Path(SUITE) / "Verify" / "di01.feb"), device=DEVICE))
        first, last = (results.states[k].discrete["Spring01"] for k in (0, -1))
        self.assertTrue(np.isnan(first["discrete element stretch"]).all())
        self.assertTrue(np.isinf(last["discrete element stretch"]).all())
        self.assertTrue(np.isinf(last["discrete element percent elongation"]).all())
        self.assertGreater(last["discrete element length"][0], 0.0)
        np.testing.assert_allclose(
            last["discrete element elongation"], last["discrete element length"], rtol=1e-14
        )  # L0 = 0
        np.testing.assert_allclose(
            last["discrete element signed force"], 0.1 * last["discrete element length"], rtol=1e-12
        )


class SpringGradientsThroughDynamicStepsTests(unittest.TestCase):
    """`ch_spring_chords` as a dynamic step: the adjoint through the ten time
    steps against central differences, for every spring parameter."""

    RTOL = 1e-5
    W = 0.3  # smoothing length: the springs end 0.19 to 0.22 past their slack length, inside the band

    def system(self, dynamic, **choices):
        model = read_feb(CASES / "inputs" / "ch_spring_chords.feb")
        control = model.steps[0].control
        control.child("solver").set("dtol", 1e-11)
        if dynamic:
            control.set("analysis", "DYNAMIC")
        return build_system(model, device=DEVICE, **choices)

    def check(self, system, dynamic):
        def states():
            return run(system, keep_states=True)[1]

        kept = states()
        self.assertEqual(len(kept), 11)
        self.assertEqual(kept[-1].v is not None, dynamic)
        u = kept[-1].u.numpy()
        k = np.unravel_index(np.argmax(np.abs(u) * system.fields.free), u.shape)
        dJ_du = np.zeros_like(u)
        dJ_du[k] = 1.0
        if dynamic:
            adjoint = run_gradient(system, kept, {-1: dJ_du})
        else:
            adjoint, _ = parameter_gradient(system, kept[-1], dJ_du)
        sets = ("linear", "tension_only", "curve")
        keys = [f"{name}.{kind}" for name in sets for kind in ("material", "rest_length")]
        params = system.parameters()
        self.assertTrue(set(keys) <= set(params))
        for key in keys:
            base = params[key].numpy().copy()
            difference = np.zeros(base.shape)
            for index in np.ndindex(base.shape):
                h = 1e-5 * max(abs(base[index]), 1e-2)
                pair = []
                for sign in (1.0, -1.0):
                    trial = base.copy()
                    trial[index] += sign * h
                    params[key].assign(trial)
                    pair.append(states()[-1].u.numpy()[k])
                difference[index] = (pair[0] - pair[1]) / (2 * h)
            params[key].assign(base)
            scale = np.abs(adjoint[key]).max()
            self.assertGreater(scale, 0.0, msg=key)
            np.testing.assert_allclose(adjoint[key], difference, rtol=0, atol=self.RTOL * scale, err_msg=key)
        return adjoint

    def test_laws_of_the_input(self):
        """Linear, tension-only linear and the nonlinear spring with the
        three-point chord curve (scale and every point of the curve)."""
        adjoint = self.check(self.system(dynamic=True), dynamic=True)
        self.assertEqual(adjoint["curve.material"].shape, (1, 7))
        self.assertNotEqual(adjoint["tension_only.material"][0, 1], 0.0)  # the slack length

    def test_smooth_tension_only_spring_with_its_smoothing_length(self):
        """`springs="smooth"`: the tension-only set and the chord curve run
        as the smooth law. Static and dynamic; the smoothing length is the
        third value of the row and enters both."""
        for dynamic in (False, True):
            with self.subTest(dynamic=dynamic):
                system = self.system(dynamic, springs="smooth", spring_smoothing_length=self.W)
                adjoint = self.check(system, dynamic)
                for name in ("tension_only", "curve"):
                    self.assertEqual(adjoint[f"{name}.material"].shape, (1, 3))
                    self.assertNotEqual(adjoint[f"{name}.material"][0, 2], 0.0, msg=name)
                elongation = run(system).states[-1].discrete["tension_only"]["discrete element elongation"]
                self.assertTrue(np.all(np.abs(elongation - 0.05) < self.W))


class NonlinearSpringMeasureTests(unittest.TestCase):
    """The nonlinear spring with FEBio's three deformation measures in a
    DiscreteDomain (FENonlinearSpringMaterial: s = Lt - L0, (Lt - L0) / L0
    or Lt / L0)."""

    SCALE = 2.0
    L0 = 2.0
    # (s, f) points whose range holds the measure at the lengths tried.
    POINTS = {
        "elongation": [(-1.0, -3.0), (0.0, 0.0), (0.5, 1.0), (2.0, 7.0)],
        "strain": [(-0.5, -3.0), (0.0, 0.0), (0.25, 1.0), (1.0, 7.0)],
        "stretch": [(0.5, -3.0), (1.0, 0.0), (1.25, 1.0), (2.0, 7.0)],
    }
    DIRECTION = np.array([2.0, -1.0, 2.0]) / 3.0

    def spring(self, measure, extend, length, rest_length=None):
        law = nonlinear_spring(len(self.POINTS[measure]), measure, extend)
        row = [self.SCALE, *np.ravel(self.POINTS[measure])]
        X = np.array([np.zeros(3), self.L0 * self.DIRECTION])
        u = np.array([np.zeros(3), (length - self.L0) * self.DIRECTION])
        return one_spring(law, row, X, u, rest_length=rest_length)

    def test_force_and_stiffness_equal_febio_source(self):
        for measure in self.POINTS:
            for extend in ("extrapolate", "constant"):
                for length in (1.2, 1.9, 2.3, 2.8, 3.6, 4.4):  # every segment, and past the last point
                    with self.subTest(measure=measure, extend=extend, length=length):
                        term, state, status = self.spring(measure, extend, length)
                        self.assertEqual(status, 0)
                        F, K, s = closed.nonlinear_spring(
                            self.L0 * self.DIRECTION,
                            length * self.DIRECTION,
                            self.SCALE,
                            self.POINTS[measure],
                            measure,
                            extend,
                        )
                        # The term's residual is the internal force: on the
                        # second node, the spring pulls back with -F e.
                        force, block = force_and_block(term, state)
                        scale = max(np.abs(F).max(), 1.0)
                        np.testing.assert_allclose(-force, F, rtol=0, atol=1e-12 * scale)
                        np.testing.assert_allclose(block, K, rtol=0, atol=1e-12 * np.abs(K).max())
                        np.testing.assert_allclose(term.data["measure"].numpy(), [s], rtol=1e-13, atol=1e-15)
                        np.testing.assert_allclose(
                            term.plot("discrete element signed force"), [F @ self.DIRECTION], rtol=0, atol=1e-12 * scale
                        )

    def test_stiffness_is_the_derivative_of_the_force(self):
        h = 1e-6
        for measure in self.POINTS:
            for length in (1.2, 2.3, 3.6):
                with self.subTest(measure=measure, length=length):
                    values = [
                        self.spring(measure, "extrapolate", length + d)[0].data["axial_force"].numpy()[0]
                        for d in (h, -h)
                    ]
                    term, _, _ = self.spring(measure, "extrapolate", length)
                    slope = term.data["axial_tangent"].numpy()[0]
                    self.assertNotEqual(slope, 0.0)
                    self.assertAlmostEqual(slope, (values[0] - values[1]) / (2 * h), delta=1e-8 * abs(slope))

    def test_rest_length_gradient(self):
        """dF/dL0 from a reverse pass of the kernel against central
        differences. For the strain and the stretch the rest length enters
        the measure itself: ds/dL0 = -Lt / L0^2."""
        h = 1e-6
        for measure in self.POINTS:
            for length, rest in ((2.3, 2.0), (3.1, 1.7), (1.5, 2.2)):
                with self.subTest(measure=measure, length=length, rest_length=rest):
                    term, state, _ = self.spring(measure, "extrapolate", length, rest_length=rest)
                    tape = wp.Tape()
                    with tape:
                        N = term.axial_force(state)
                    tape.backward(grads={N: wp.ones(1, dtype=wp.float64, device=DEVICE)})
                    adjoint = float(term.rest_length.grad.numpy()[0])
                    tape.zero()
                    values = [
                        self.spring(measure, "extrapolate", length, rest_length=rest + d)[0]
                        .data["axial_force"]
                        .numpy()[0]
                        for d in (h, -h)
                    ]
                    difference = (values[0] - values[1]) / (2 * h)
                    self.assertNotEqual(adjoint, 0.0)
                    self.assertAlmostEqual(adjoint, difference, delta=1e-8 * abs(adjoint))

    def curve_in(self, measure):
        """`ch_spring_chords` with the chord curve of its set "curve"
        written in the measure named: the same law, since the set has one
        spring and so one rest length."""
        model = read_feb(CASES / "inputs" / "ch_spring_chords.feb")
        model.steps[0].control.child("solver").set("dtol", 1e-11)
        if measure == "elongation":
            return model
        (L0,) = build_system(model, device=DEVICE).parameters()["curve.rest_length"].numpy()
        section = next(s for s in model.other_sections if s.tag == "Discrete")
        record = next(r for r in section.all("discrete_material") if r.attrs["type"] == "nonlinear spring")
        record.set("measure", measure)
        points = record.child("force").child("points")
        new = []
        for pt in points.all("pt"):
            x, y = np.atleast_1d(pt.value)
            new.append(Record("pt", {}, value=np.array([x / L0 + (1.0 if measure == "stretch" else 0.0), y])))
        points.children[:] = new
        return model

    def test_one_law_in_three_measures_gives_one_run(self):
        """The three inputs are one law at the rest length of the spring,
        so the runs agree. They are not one function of the rest length
        (in the strain and the stretch it enters the measure), so the
        gradient of an output with respect to it differs between them, and
        each equals its own central difference through the solve."""
        runs, gradients = {}, {}
        for measure in ("elongation", "strain", "stretch"):
            model = self.curve_in(measure)
            self.assertTrue(inspect_model(model).runnable, msg=measure)
            system = build_system(model, device=DEVICE)
            _, states = run(system, keep_states=True)
            u = states[-1].u.numpy()
            runs[measure] = u
            k = np.unravel_index(np.argmax(np.abs(runs["elongation"]) * system.fields.free), u.shape)
            dJ_du = np.zeros_like(u)
            dJ_du[k] = 1.0
            adjoint, _ = parameter_gradient(system, states[-1], dJ_du)
            array = system.parameters()["curve.rest_length"]
            base = array.numpy().copy()
            pair = []
            for sign in (1.0, -1.0):
                array.assign(base + sign * 1e-5)
                pair.append(run(system, keep_states=True)[1][-1].u.numpy()[k])
            array.assign(base)
            difference = (pair[0] - pair[1]) / 2e-5
            gradients[measure] = float(adjoint["curve.rest_length"][0])
            self.assertNotEqual(gradients[measure], 0.0)
            self.assertAlmostEqual(gradients[measure], difference, delta=1e-6 * abs(difference), msg=measure)
        scale = np.abs(runs["elongation"]).max()
        for measure in ("strain", "stretch"):
            np.testing.assert_allclose(runs[measure], runs["elongation"], rtol=0, atol=1e-10 * scale, err_msg=measure)
            self.assertGreater(abs(gradients[measure] - gradients["elongation"]), 1e-3 * abs(gradients["elongation"]))


class EmptyDiscreteSetTests(unittest.TestCase):
    """A discrete set without springs. FEBio 4.13.0 does not read such an
    input (its reader stops at the tag after the empty DiscreteSet). Here
    it used to drop the set names of every set with the same law without a
    word; it is refused with a message."""

    def model(self):
        model = read_feb(CASES / "inputs" / "ch_spring_chords.feb")
        empty = Record("DiscreteSet", {"name": "none"})
        model.mesh.other.append(empty)
        section = next(s for s in model.other_sections if s.tag == "Discrete")
        section.children.append(Record("discrete", {"dmat": "1", "discrete_set": "none"}))
        return model

    def test_an_input_with_an_empty_set_is_refused(self):
        model = self.model()
        report = inspect_model(model)
        self.assertFalse(report.runnable)
        (row,) = [e for e in report.missing() if e.where == "discrete set none"]
        self.assertIn("has no springs", row.note)
        with self.assertRaisesRegex(CoverageError, "not yet runnable"):
            build_system(model, device=DEVICE)

    def test_a_domain_with_an_empty_set_is_refused(self):
        X = np.array([[0.0, 0, 0], [1.0, 0, 0]])
        with self.assertRaisesRegex(ValueError, r"discrete set\(s\) \['b'\] have no springs"):
            DiscreteDomain(
                "springs",
                LINEAR_SPRING,
                X[None],
                np.array([[0, 1]]),
                [[7.0], [9.0]],
                2,
                DEVICE,
                region=[0],
                set_names=("a", "b"),
            )

    def test_named_sets_keep_their_parameters_and_outputs(self):
        system = build_system(read_feb(CASES / "inputs" / "ch_spring_chords.feb"), device=DEVICE)
        for name in ("linear", "tension_only", "curve"):
            self.assertIn(f"{name}.material", system.parameters())
        self.assertEqual(sorted(run(system).states[-1].discrete), ["curve", "linear", "tension_only"])


if __name__ == "__main__":
    unittest.main()
