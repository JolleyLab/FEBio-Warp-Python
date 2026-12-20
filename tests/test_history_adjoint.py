# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Gradients through the history of a material: the reverse sweep over the
steps of a run (sensitivity/over_steps.py, `run_gradient`) and the forward
sweep (sensitivity/forward.py, `run_sensitivity`).

FEBio counterpart: none. FEBio has no adjoint. The forward runs these
gradients belong to are held against FEBio in tests/test_viscoelastic.py.

Unverified against FEBio: there is nothing to compare with. What is tested
is consistency: every gradient against central differences of the whole run
(each difference is two runs from virgin material), on FEBio's
"viscoelastic" material, which is smooth, so no switch is involved.

    static, displacement driven   ve_block_relax: an output of the state in
                                  the middle of the hold and of the last one
    static, force driven          ve_block_creep: the same, with the nodal
                                  forces as parameters
    dynamic                       ve_block_creep with its analysis made
                                  dynamic: the history lines beside those of
                                  the velocity and the acceleration
    an output of the history      the history the last state ended with
    cut time steps                ve_block_creep_cut: two failed time steps
                                  and converged ones of several sizes

And that the lines of the sweep that carry the history are needed (without
them the gradient is wrong by far more than the tolerance), that a state
left out is noticed, and that the adjoint and the forward sensitivity of one
state refuse a part with history.

The forward sweep: its columns du/dp, contracted with the weights of the
output, against the gradient of the reverse sweep (the two share the tangent
and nothing else: one differences the residual and the update along a
direction, the other replays a tape), and a column against a difference of
runs; static, dynamic and through cut time steps.
"""

import pathlib
import tempfile
import unittest
import warnings
from unittest import mock

import numpy as np
from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.choices import FEBIO_4_13
from febio_warp.analysis.steps import build_system, run
from febio_warp.io import read_feb_string
from febio_warp.io.state_file import read_state, write_state
from febio_warp.sensitivity import forward, over_steps
from febio_warp.sensitivity.adjoint import parameter_gradient
from febio_warp.sensitivity.forward import (
    displacement_jacobian,
    parameter_sensitivity,
    run_sensitivity,
    unit_directions,
)
from febio_warp.sensitivity.over_steps import run_gradient

INPUTS = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems" / "inputs"
#: The state in the middle of the run that the outputs read beside the last.
MIDDLE = 6


def build(case, dynamic=False):
    text = (INPUTS / f"{case}.feb").read_text()
    if dynamic:
        assert "<analysis>STATIC</analysis>" in text
        text = text.replace("<analysis>STATIC</analysis>", "<analysis>DYNAMIC</analysis>")
    return build_system(read_feb_string(text), device=DEVICE, **FEBIO_4_13)


class Problem:
    """A run, an output J = W . u_last + W / 2 . u_middle of it, and the
    central difference of J with respect to one entry of a parameter array."""

    def __init__(self, case, dynamic=False):
        self.system = build(case, dynamic)
        self.weights = np.random.default_rng(0).standard_normal((self.system.n, 3))
        self.domain = next(t for t in self.system.terms if getattr(t, "history", False))

    def run(self):
        _, states = run(self.system, keep_states=True)
        return states

    def output(self, states):
        return float((self.weights * (states[-1].u.numpy() + 0.5 * states[MIDDLE].u.numpy())).sum())

    def seeds(self):
        return {-1: self.weights, MIDDLE: 0.5 * self.weights}

    def difference(self, key, index, output=None, relative=1e-5):
        output = output or self.output
        array = self.system.parameters()[key]
        base = array.numpy().copy()
        h = relative * max(abs(base.reshape(-1)[index]), 1e-2)
        values = []
        try:
            for sign in (1.0, -1.0):
                moved = base.copy()
                moved.reshape(-1)[index] += sign * h
                array.assign(moved)
                values.append(output(self.run()))
        finally:
            array.assign(base)
        return (values[0] - values[1]) / (2.0 * h)

    def compare(self, test, gradients, output=None, rtol=1e-6, entries=None):
        """Every entry of every parameter array (or `entries` of each)
        against differences. The scale is the largest entry of the array's
        gradient, so that an entry that is zero is held to zero."""
        checked = 0
        for key in self.system.parameters():
            found = np.asarray(gradients[key], dtype=np.float64).reshape(-1)
            indices = range(found.size) if entries is None else [i for i in entries if i < found.size]
            expected = np.array([self.difference(key, i, output) for i in indices])
            scale = max(abs(expected).max(), abs(found).max())
            test.assertGreater(scale, 0.0, key)
            np.testing.assert_allclose(found[list(indices)], expected, rtol=0, atol=rtol * scale, err_msg=key)
            checked += len(expected)
        return checked


class StaticRuns(unittest.TestCase):
    def test_a_block_stretched_and_held(self):
        """Twelve static time steps; the output reads two states. The
        parameters are g0, two coefficients, two relaxation times and the
        child's E and v. E has no effect on the displacements here (the
        block is driven by displacements and E scales every stress), and
        its gradient is held to zero."""
        problem = Problem("ve_block_relax")
        states = problem.run()
        gradients = run_gradient(problem.system, states, problem.seeds())
        self.assertEqual(problem.compare(self, gradients), 7)
        material = np.asarray(gradients[f"{problem.domain.name}.material"]).reshape(-1)
        self.assertLess(abs(material[5]), 1e-9 * abs(material).max())  # E

    def test_a_block_under_a_held_force(self):
        """The same block creeping under nodal forces: the material's seven
        parameters and the nine forces."""
        problem = Problem("ve_block_creep")
        states = problem.run()
        gradients = run_gradient(problem.system, states, problem.seeds())
        self.assertEqual(problem.compare(self, gradients), 16)

    def test_through_time_steps_that_were_cut(self):
        """The creep block with four times the force and FEBio's time
        stepper: two time steps fail and are cut, and the 16 that converge
        are of several sizes. The gradient is that of the steps taken
        (decision S3); the differences take the same steps."""
        problem = Problem("ve_block_creep_cut")
        states = problem.run()
        self.assertEqual(len(states), 17)
        self.assertGreater(len({round(s.dt, 9) for s in states[1:]}), 1)
        gradients = run_gradient(problem.system, states, problem.seeds())
        problem.compare(self, gradients, entries=(0, 3, 6))

    def test_an_output_that_reads_the_history(self):
        """J = W . q, with q the history the last state ended with. It
        reaches the parameters through dQ/dp of the last step and through
        every step before it."""
        problem = Problem("ve_block_creep")
        name = problem.domain.name
        states = problem.run()
        end = states[-1].history[name][1].numpy()
        weights = np.random.default_rng(1).standard_normal(end.shape)

        def output(states):
            return float((weights * states[-1].history[name][1].numpy()).sum())

        gradients = run_gradient(problem.system, states, {}, dJ_dq={-1: {name: weights}})
        problem.compare(self, gradients, output, entries=(0, 1, 3, 5, 6))

    def test_the_states_must_be_those_of_the_run(self):
        problem = Problem("ve_block_relax")
        states = problem.run()
        with self.assertRaisesRegex(ValueError, "history"):
            run_gradient(problem.system, [*states[:4], *states[5:]], problem.seeds())

    def test_one_state_alone_is_refused(self):
        """The adjoint and the forward sensitivity of one state hold the
        history it started from fixed; the sweeps over the run carry it."""
        problem = Problem("ve_block_relax")
        states = problem.run()
        with self.assertRaisesRegex(NotImplementedError, "run_gradient"):
            parameter_gradient(problem.system, states[-1], problem.weights)
        with self.assertRaisesRegex(NotImplementedError, "run_sensitivity"):
            parameter_sensitivity(problem.system, states[-1], unit_directions(problem.system))


class DynamicRuns(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problem = Problem("ve_block_creep", dynamic=True)
        cls.states = cls.problem.run()

    def test_it_is_a_dynamic_run(self):
        self.assertTrue(all(s.v is not None for s in self.states[1:]))
        self.assertGreater(abs(self.states[-1].v.numpy()).max(), 0.0)

    def test_a_block_under_a_held_force(self):
        """The force is applied in one time step, so the block rings while
        it creeps. Material parameters and a sample of the forces."""
        gradients = run_gradient(self.problem.system, self.states, self.problem.seeds())
        self.problem.compare(self, gradients, entries=(0, 1, 2, 3, 4, 5, 6))

    def test_without_the_history_lines_the_gradient_is_wrong(self):
        """The sweep as it was before it carried history (no term taken to
        have any): the relaxation times, which act through the history
        alone, lose most of their gradient."""
        system, states, seeds = self.problem.system, self.states, self.problem.seeds()
        key = f"{self.problem.domain.name}.material"
        right = np.asarray(run_gradient(system, states, seeds)[key]).reshape(-1)
        with mock.patch.object(over_steps, "_history_terms", lambda system: []):
            without = np.asarray(run_gradient(system, states, seeds)[key]).reshape(-1)
        times = slice(3, 5)  # t1, t2
        self.assertGreater(abs(without[times] - right[times]).max(), 0.1 * abs(right[times]).max())


class ForwardSweep(unittest.TestCase):
    """`run_sensitivity` with a part with history."""

    def against_the_adjoint(self, problem, states, rtol=1e-7):
        """W . du/dp for every direction against the reverse sweep's
        gradient of J = W . u_last + W / 2 . u_middle. Returns the columns
        at the last state."""
        system = problem.system
        directions, labels = unit_directions(system)
        columns = run_sensitivity(system, states, directions, at=(-1, MIDDLE))
        gradients = run_gradient(system, states, problem.seeds())
        both = columns[-1] + 0.5 * columns[MIDDLE]
        found = np.array([(problem.weights * column).sum() for column in both])
        expected = np.array([np.asarray(gradients[key])[index] for key, index in labels])
        np.testing.assert_allclose(found, expected, rtol=0, atol=rtol * abs(expected).max())
        return columns[-1], labels

    def against_runs(self, problem, column, label, rtol=1e-6):
        """One column at the last state against a central difference of runs."""
        key, index = label
        array = problem.system.parameters()[key]
        base = array.numpy().copy()
        h = 1e-5 * max(abs(base[index]), 1e-2)
        ends = []
        try:
            for sign in (1.0, -1.0):
                moved = base.copy()
                moved[index] += sign * h
                array.assign(moved)
                ends.append(problem.run()[-1].u.numpy())
        finally:
            array.assign(base)
        expected = (ends[0] - ends[1]) / (2.0 * h)
        np.testing.assert_allclose(column, expected, rtol=0, atol=rtol * abs(expected).max())

    def test_a_block_stretched_and_held(self):
        problem = Problem("ve_block_relax")
        states = problem.run()
        columns, labels = self.against_the_adjoint(problem, states)
        self.assertEqual(len(labels), 7)
        self.against_runs(problem, columns[4], labels[4])  # t2: through the history alone

    def test_a_block_under_a_held_force(self):
        problem = Problem("ve_block_creep")
        states = problem.run()
        columns, labels = self.against_the_adjoint(problem, states)
        self.assertEqual(len(labels), 16)
        self.against_runs(problem, columns[3], labels[3])  # t1
        self.against_runs(problem, columns[-1], labels[-1])  # a nodal force

    def test_through_time_steps_that_were_cut(self):
        problem = Problem("ve_block_creep_cut")
        states = problem.run()
        columns, labels = self.against_the_adjoint(problem, states)
        self.against_runs(problem, columns[3], labels[3])

    def test_a_dynamic_run(self):
        problem = Problem("ve_block_creep", dynamic=True)
        states = problem.run()
        columns, labels = self.against_the_adjoint(problem, states)
        self.against_runs(problem, columns[4], labels[4])

    def test_without_the_history_lines_the_columns_are_wrong(self):
        problem = Problem("ve_block_creep", dynamic=True)
        states = problem.run()
        directions, _ = unit_directions(problem.system, entries=5)
        t2 = directions[4:5]
        right = run_sensitivity(problem.system, states, t2)[-1]
        with mock.patch.object(forward, "_history_terms", lambda system: []):
            without = run_sensitivity(problem.system, states, t2)[-1]
        self.assertGreater(abs(without - right).max(), 0.1 * abs(right).max())

    def test_the_jacobian_of_a_static_run_goes_through_the_steps(self):
        """`displacement_jacobian` takes the state alone for a static run;
        with a part with history it takes the sweep.

        What is held is that the sweep is called, over all the states, and
        that the Jacobian is its columns at the last state, exactly. A
        second call of the sweep is not compared with: on a GPU two calls do
        not repeat (the forward run repeats to rounding, about 1e-16, and
        the difference of the residual with a relative step of 1e-5 makes
        1e-8 to 1e-7 of that; measured on a Tesla P100, where the same call
        four times differed by up to 1.5e-7 of the largest entry)."""
        problem = Problem("ve_block_relax")
        states = problem.run()
        directions, _ = unit_directions(problem.system, entries=5)
        swept = []

        def sweep(*args, **kwargs):
            swept.append(run_sensitivity(*args, **kwargs))
            return swept[-1]

        with mock.patch.object(forward, "run_sensitivity", side_effect=sweep) as called:
            jacobian = displacement_jacobian(problem.system, states, directions[3:5])
        called.assert_called_once()
        self.assertIs(called.call_args.args[1], states)
        expected = np.asarray(swept[0][-1]).reshape(2, -1).T
        self.assertGreater(abs(expected).max(), 0.0)
        np.testing.assert_array_equal(jacobian, expected)

    def test_the_states_must_be_those_of_the_run(self):
        problem = Problem("ve_block_relax")
        states = problem.run()
        directions, _ = unit_directions(problem.system, entries=1)
        with self.assertRaisesRegex(ValueError, "history"):
            run_sensitivity(problem.system, [*states[:4], *states[5:]], directions)


class AcrossARestart(unittest.TestCase):
    """D9 of docs/design/restart.md: the reverse sweep over States that span a restart,
    or that came from a file, with a material that has history. A continued
    run starts from history restored by value (`set_restart_data`), so the
    sweep cannot carry the derivative back across the restart, and a State
    read from a file holds no history at all. Gradients across a restart are
    not built (docs/design/restart.md); the sweep refuses them and says what
    to do. Before the refusal the first case raised that a state was missing,
    which it was not, and the second returned a gradient that left out the
    time steps before the restart."""

    def setUp(self):
        self.problem = Problem("ve_block_relax")
        self.system = self.problem.system
        self.states = self.problem.run()

    def assert_refused(self, states):
        with self.assertRaisesRegex(NotImplementedError, r"restart(.|\n)*keep_states=True") as caught:
            run_gradient(self.system, states, self.problem.seeds())
        self.assertIn(repr(self.problem.domain.name), str(caught.exception))

    def test_states_that_span_a_restart(self):
        _, continued = run(self.system, start=self.states[MIDDLE - 2], keep_states=True)
        self.assertEqual(len(continued), len(self.states) - (MIDDLE - 1))
        self.assert_refused([*self.states[: MIDDLE - 1], *continued])

    def test_states_from_a_file(self):
        # A file with the structure of the system (state file version 2), and
        # one without (read with the checks of version 1).
        for system in (self.system, None):
            with self.subTest(fingerprint=system is not None), tempfile.TemporaryDirectory() as tmp:
                path = pathlib.Path(tmp) / "state.npz"
                write_state(path, self.states[MIDDLE - 2], system)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    start = read_state(path, self.system)
                _, continued = run(self.system, start=start, keep_states=True)
                # In place of the State it was written from, and as the first State.
                self.assert_refused([*self.states[: MIDDLE - 2], start, *continued])
                self.assert_refused([start, *continued])

    def test_an_uninterrupted_run_is_not_refused(self):
        """A second run of the same system is not a restart (the domain
        returns to virgin material and the States hold new arrays)."""
        states = self.problem.run()
        run_gradient(self.system, states, self.problem.seeds())


class ForwardAcrossARestart(unittest.TestCase):
    """R12 of docs/design/restart.md: the forward sweep (`run_sensitivity`)
    over the same States as `AcrossARestart`, refused by the same check
    (`_check_history_passes`) and with the same message.

    Before the refusal (measured on the CPU, the column of t2 on
    `ve_block_relax`, whose largest entry at the last state is 1.031e-4 from
    the uninterrupted run, held to 1e-6 against a difference of runs in
    `ForwardSweep`): a list with a State read from a file in place of the one
    it was written from returned a column with largest entry 8.81e-5, off by
    1.51e-5 (15 %), and a list starting at that State returned one of
    7.07e-6, off by 1.05e-4; both without a word, the sweep going on from
    the file's State as from virgin material. A list across a restart in
    memory raised that a State was left out, which none was."""

    def setUp(self):
        self.problem = Problem("ve_block_relax")
        self.system = self.problem.system
        self.states = self.problem.run()
        directions, _ = unit_directions(self.system)
        self.t2 = directions[4:5]

    def assert_refused(self, states):
        with self.assertRaisesRegex(NotImplementedError, r"run_sensitivity(.|\n)*restart(.|\n)*keep_states=True") as c:
            run_sensitivity(self.system, states, self.t2)
        self.assertIn(repr(self.problem.domain.name), str(c.exception))

    def test_states_that_span_a_restart(self):
        _, continued = run(self.system, start=self.states[MIDDLE - 2], keep_states=True)
        self.assert_refused([*self.states[: MIDDLE - 1], *continued])
        self.assert_refused(continued)

    def test_states_from_a_file(self):
        for system in (self.system, None):
            with self.subTest(fingerprint=system is not None), tempfile.TemporaryDirectory() as tmp:
                path = pathlib.Path(tmp) / "state.npz"
                write_state(path, self.states[MIDDLE - 2], system)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    start = read_state(path, self.system)
                _, continued = run(self.system, start=start, keep_states=True)
                self.assert_refused([*self.states[: MIDDLE - 2], start, *continued])
                self.assert_refused([start, *continued])

    def test_an_uninterrupted_run_is_not_refused(self):
        """And its column is that of a first run, to 1e-12 of its largest
        entry on the CPU and 1e-6 on a GPU."""
        right = run_sensitivity(self.system, self.states, self.t2)[-1]
        again = run_sensitivity(self.system, self.problem.run(), self.t2)[-1]
        self.assertGreater(abs(right).max(), 0.0)
        # On a GPU two runs repeat to rounding only, and the difference of
        # the residual in the forward sweep magnifies it: the columns of two
        # runs repeat to about 2e-7 of their largest entry (measured on a
        # Quadro RTX 8000: 1.9e-11 against 1.03e-4; see
        # `ForwardSweep.test_the_jacobian_of_a_static_run_goes_through_the_steps`).
        tolerance = 1e-12 if str(DEVICE) == "cpu" else 1e-6
        np.testing.assert_allclose(again, right, rtol=0, atol=tolerance * abs(right).max())


class HistoryKeys(unittest.TestCase):
    """The check of both sweeps (`_check_history_passes`) reads the history
    of a State and its restart record the way each is keyed: `State.history`
    by the term's name, as the domains write it, and the record by the
    term's key (`System.restart_keys`), which is the name with " #2" and on
    for a repeat (R7 of docs/design/restart.md).

    Before: the record was read by the name. Where the key is not the name,
    the record of a State read from a file was not found, and a list with
    it in place of the State it was written from was refused as one with a
    State left out, not as one across a restart. And two parts with history
    of one name share one entry of `State.history`, the last one's, so the
    check compared one part's history with the other's record: the same
    list was refused as one with a State left out."""

    def file_in_place(self, system, states):
        """The States of the run with the one before the middle read back
        from a file, and the run continued from it."""
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "state.npz"
            write_state(path, states[MIDDLE - 2], system)
            start = read_state(path, system)
        _, continued = run(system, start=start, keep_states=True)
        return [*states[: MIDDLE - 2], start, *continued]

    def test_the_record_is_read_by_its_key(self):
        """Every key made to differ from its name: the record, its file and
        the check all read `restart_keys`, so the run is the same."""
        keys = over_steps.System.restart_keys
        with mock.patch.object(
            over_steps.System, "restart_keys", lambda system: {i: f"{k} (key)" for i, k in keys(system).items()}
        ):
            problem = Problem("ve_block_relax")
            states = problem.run()
            self.assertIn(f"{problem.domain.name} (key)", states[MIDDLE].restart.terms)
            listed = self.file_in_place(problem.system, states)
            directions, _ = unit_directions(problem.system, entries=5)
            for sweep in (
                lambda: run_gradient(problem.system, listed, problem.seeds()),
                lambda: run_sensitivity(problem.system, listed, directions[4:5]),
            ):
                with self.assertRaisesRegex(NotImplementedError, "span a restart"):
                    sweep()

    def test_two_parts_with_history_of_one_name(self):
        text = (INPUTS / "ve_block_relax.feb").read_text()
        text = text.replace(
            '\t\t\t<elem id="7">', '\t\t</Elements>\n\t\t<Elements type="hex8" name="Part1">\n\t\t\t<elem id="7">'
        )
        text = text.replace('<SolidDomain name="Part1" mat="m"/>', '<SolidDomain name="Part1" mat="m"/>' * 2)
        # The reader refuses two parts of one name, as FEBio does ("Duplicate
        # part name found", FEBioMeshSection4.cpp; tests/test_name_keys.py).
        # A model built in code does not pass the reader, so the sweeps keep
        # their own check: drop the reader's issue to reach it.
        model = read_feb_string(text)
        repeated = [i for i in model.issues if i.message == "part name used more than once"]
        self.assertEqual(len(repeated), 1)
        model.issues.remove(repeated[0])
        system = build_system(model, device=DEVICE, **FEBIO_4_13)
        parts = over_steps._history_terms(system)
        self.assertEqual([t.name for t in parts], ["Part1", "Part1"])
        _, states = run(system, keep_states=True)
        self.assertEqual(list(states[MIDDLE].history), ["Part1"])  # one entry for the two
        listed = self.file_in_place(system, states)
        for sweep in (
            lambda: run_gradient(system, listed, {-1: np.ones((system.n, 3))}),
            lambda: run_sensitivity(system, listed, [{}]),
        ):
            with self.assertRaisesRegex(ValueError, "two terms with history are named 'Part1'"):
                sweep()


if __name__ == "__main__":
    unittest.main()
