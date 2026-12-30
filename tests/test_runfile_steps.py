# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Per-step control of a run file and of the command line: [step.N],
`--dtol` and its like, and their order (src/febio_warp/runfile.py, `apply`;
docs/design/run_path.md, section 2). [step.N] is the input edited by hand:
a run with it is held to a run of that input. A run file without any of it
gives the Model, the arguments of `run`, the States and the counts of
[control] alone."""

import json
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401
from three_step_case import command, edit_by_hand, three_steps

from febio_warp import runfile
from febio_warp.first_step import first_size
from febio_warp.io import read_feb
from febio_warp.runfile import STEP_KEYS, RunFile, RunFileError, apply, apply_control, load

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "examples" / "tpvr" / "small_deploy.toml"

#: Every key of [step.N], and the same as edits of the input's text.
TABLES = {
    2: dict(dtol=0.001, etol=1e-13, rtol=0.001, dtmax=0.02, dtmin=0.002, max_retries=5, first_step=0.02),
    3: dict(dtol=0.005, dtmax=0.05, first_step=0.04),
}
BY_HAND = {
    2: [
        ("dtol", "0.01", "0.001"),
        ("etol", "1e-12", "1e-13"),
        ("rtol", "0", "0.001"),
        ("dtmax", "0.01", "0.02"),
        ("dtmin", "0.001", "0.002"),
        ("max_retries", "10", "5"),
        ("time_steps", "20", "10"),
        ("step_size", "0.01", "0.02"),
    ],
    3: [("dtol", "0.01", "0.005"), ("dtmax", "0.01", "0.05"), ("time_steps", "20", "5"), ("step_size", "0.01", "0.04")],
}


def toml_tables(tables) -> str:
    return "".join(
        f"[step.{n}]\n" + "".join(f"{k} = {json.dumps(v)}\n" for k, v in table.items()) for n, table in tables.items()
    )


class ThreeSteps(unittest.TestCase):
    """The generated input of three steps (three_step_case.py) in a folder of the class."""

    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.dir = pathlib.Path(folder.name)
        cls.text = three_steps()
        cls.feb = cls.dir / "three.feb"
        cls.feb.write_text(cls.text)

    def write(self, name, text="", feb=None):
        path = self.dir / f"{name}.toml"
        path.write_text(
            f'input = "{pathlib.Path(feb or self.feb).as_posix()}"\npreset = "febio_warp"\ndevice = "{DEVICE}"\n{text}'
        )
        return path

    def model(self):
        return read_feb(str(self.feb))

    def refused(self, text, name="x"):
        with self.assertRaises(RunFileError) as caught:
            apply(self.model(), load(self.write(name, text)))
        return str(caught.exception)

    def assert_same_controls(self, a, b):
        self.assertEqual([s.id for s in a.steps], [s.id for s in b.steps])
        for x, y in zip(a.steps, b.steps, strict=True):
            self.assertTrue(x.control.equals(y.control), f"step {x.id}")

    def assert_same_end(self, a, b):
        """The last State of two runs, in FP64: the same equations and the same steps."""
        (time_a, u_a), (time_b, u_b) = a.states[-1], b.states[-1]
        self.assertAlmostEqual(time_a, time_b)
        np.testing.assert_allclose(u_a, u_b, rtol=0, atol=1e-12 * np.abs(u_b).max())


class Unchanged(ThreeSteps):
    CONTROL = "[control]\ndtol = 1e-4\ndtmax = 0.02\nlast_step = 2\n"

    def test_a_run_file_with_none_of_the_new_keys(self):
        """The Model, the arguments of `run`, the States and the counts are
        those of `apply_control` alone, run by hand."""
        from febio_warp.analysis.choices import PRESETS, linear_settings
        from febio_warp.analysis.steps import build_system, run

        path = self.write("plain", self.CONTROL)
        ran = command(["run", path])
        self.assertEqual(ran.code, 0, ran.text)
        model = self.model()
        said = apply_control(model, load(path).control)
        self.assert_same_controls(ran.model, model)
        self.assertEqual(
            [line for line in ran.text.splitlines() if line.startswith("Run file [")],
            [f"Run file [control]: {line}" for line in said],
        )
        self.assertNotIn("Command line:", ran.text)
        settings = linear_settings(None, {}, PRESETS["febio_warp"]["contact_pattern"])
        given = {k: v for k, v in ran.arguments.items() if k not in ("log", "results")}
        self.assertEqual(given, {"start": None, "on_state": None, **settings.run_arguments()})

        results, states = run(
            build_system(model, device=DEVICE, **PRESETS["febio_warp"]), keep_states=True, **settings.run_arguments()
        )
        self.assertEqual(ran.counts, [(c.step, c.time_steps, c.iterations, c.retries) for c in results.counts])
        self.assertEqual(ran.results.iterations, results.iterations)
        self.assertEqual(len(ran.states), len(states))
        for (time, u), state in zip(ran.states, states, strict=True):
            self.assertAlmostEqual(time, state.time)
            other = state.u.numpy()
            np.testing.assert_allclose(u, other, rtol=0, atol=1e-12 * max(np.abs(other).max(), 1.0))

    def test_the_deployment_examples(self):
        """The run files of examples/tpvr give their input as it is read."""
        for path in (DEPLOY, DEPLOY.with_name("small_deploy_full.toml")):
            run_file = load(path)
            self.assertEqual(run_file.steps, {})
            model = read_feb(str(run_file.input))
            self.assertEqual(apply(model, run_file, {"dtol": None}), [])
            self.assert_same_controls(model, read_feb(str(run_file.input)))


class StepTables(ThreeSteps):
    def test_a_run_is_the_input_edited_by_hand(self):
        """Every key of [step.N]: the Model and the run of the input with
        the same edits in its text."""
        self.assertEqual(set(TABLES[2]), set(STEP_KEYS))
        edited = self.dir / "edited.feb"
        edited.write_text(edit_by_hand(self.text, BY_HAND))
        ran = command(["run", self.write("tables", toml_tables(TABLES))])
        hand = command(["run", self.write("hand", feb=edited)])
        self.assertEqual((ran.code, hand.code), (0, 0), ran.text + hand.text)
        self.assert_same_controls(ran.model, hand.model)
        self.assertEqual(ran.counts, hand.counts)
        self.assertEqual([c[1] for c in ran.counts], [5, 10, 5])  # the input as it is: 5, 20, 20
        self.assert_same_end(ran, hand)
        said = [line for line in ran.text.splitlines() if line.startswith("Run file [step.")]
        self.assertEqual(len(said), sum(len(table) for table in TABLES.values()))
        self.assertIn("Run file [step.2]: step 2 (s2): first_step = 0.02 (10 time steps of it, length 0.2)", said)

    def test_the_deployment_input(self):
        """[step.2] of the small deployment: the values of step 2 and no other's."""
        run_file = load(DEPLOY)
        plain, model = read_feb(str(run_file.input)), read_feb(str(run_file.input))
        run_file.steps = {2: {"dtol": 1e-4, "dtmax": 0.05}}
        self.assertEqual(len(apply(model, run_file)), 2)
        self.assertTrue(model.steps[0].control.equals(plain.steps[0].control))
        control = model.steps[1].control
        self.assertEqual(control.child("solver").get("dtol"), 1e-4)
        self.assertEqual(control.child("time_stepper").get("dtmax"), 0.05)

    def test_n_is_the_id_in_the_input(self):
        """Not the place: after last_step, and where the ids are not 1, 2, 3."""
        text = self.text
        for n in (3, 2, 1):
            text = text.replace(f'<step id="{n}"', f'<step id="{n + 4}"')
        feb = self.dir / "ids.feb"
        feb.write_text(text)
        model = read_feb(str(feb))
        self.assertEqual([s.id for s in model.steps], [5, 6, 7])
        apply(model, RunFile(feb, feb, steps={6: {"dtol": 1e-5}}))
        self.assertEqual([s.control.child("solver").get("dtol") for s in model.steps], [1e-8, 1e-5, 0.01])
        with self.assertRaisesRegex(RunFileError, r"no step of id 2; it has \[5, 6, 7\]"):
            apply(model, RunFile(feb, feb, steps={2: {"dtol": 1e-5}}))

    def test_refused(self):
        for text, said in {
            "[step.2]\ndtoll = 0.01\n": "unknown [step.2] keys ['dtoll']",
            "[step.4]\ndtol = 0.001\n": "no step of id 4; it has [1, 2, 3]",
            "[control]\nlast_step = 2\n[step.3]\ndtol = 0.001\n": "no step of id 3; it has [1, 2]",
            "step = 2\n": "give tables",
            "[step.two]\ndtol = 0.001\n": "give tables",
            "[step.02]\ndtol = 0.001\n": "no leading zero",
            "[step.2]\ndtmax = 0.0\n": "above zero",
            "[step.2]\nfirst_step = 0\n": "above zero",
            "[step.2]\ndtol = -1.0\n": "zero or more",
            '[step.2]\ndtol = "0.01"\n': "must be a number",
            "[step.2]\netol = true\n": "must be a number",
            "[step.2]\ndtmax = inf\n": "finite",
            "[step.2]\nmax_retries = 2.5\n": "a whole number",
            "[step.1]\ndtmax = 0.1\n": "the step has no time stepper",
            "[step.1]\ndtmin = 0.1\n": "the step has no time stepper",
            "[step.2]\nfirst_step = 0.03\n": "not a whole number of them",
            "[step.2]\nfirst_step = 0.0005\n": "below the step's dtmin 0.001",
            "[step.2]\nfirst_step = 0.01\ndtmin = 0.02\ndtmax = 0.02\n": "below the step's dtmin 0.02",
            "[step.2]\nfirst_step = 0.02\n": "the time stepper starts the step with 0.01 (dtmax 0.01)",
            "[step.2]\nfirst_step = 0.05\ndtmax = 0.02\n": "the time stepper starts the step with 0.02 (dtmax 0.02)",
            "[control]\ndtmax = 0.005\n[step.2]\nfirst_step = 0.01\n": "starts the step with 0.005 (dtmax 0.005)",
            "[control]\nfixed_grid = true\n[step.2]\ndtmax = 0.02\n": "dtmax has no effect with fixed_grid",
            "[control]\nfixed_grid = true\n[step.2]\ndtmin = 0.002\n": "dtmin has no effect with fixed_grid",
            "[control]\nfixed_grid = true\n[step.2]\nmax_retries = 2\n": "max_retries has no effect with fixed_grid",
        }.items():
            with self.subTest(text=text):
                self.assertIn(said, self.refused(text))
        # Said by the command, which ends before the run.
        ran = command(["run", self.write("no_step", "[step.4]\ndtol = 0.001\n")])
        self.assertEqual((ran.code, ran.arguments), (2, None))
        self.assertIn("no step of id 4", ran.text)

    def test_a_dtmin_that_limits_nothing(self):
        """Refused where the table's own dtmin is above the dtmax in force
        (0 is no limit) or dtforce sets the size; said where a dtmax given
        leaves the input's dtmin without effect."""
        above = "dtmin = 0.05 would not act: it is above the step's dtmax 0.01"
        self.assertIn(above, self.refused("[step.2]\ndtmin = 0.05\n"))
        self.assertIn(above, self.refused("[step.2]\ndtmin = 0.05\ndtmax = 0.01\n"))
        forced = self.dir / "forced.feb"
        forced.write_text(self.text.replace("<dtforce>0<", "<dtforce>1<"))
        no_limit = self.dir / "no_limit.feb"
        no_limit.write_text(self.text.replace("<dtmax>0.01<", "<dtmax>0<"))
        run_file = load(self.write("dtmin", "[step.2]\ndtmin = 0.005\n"))
        with self.assertRaisesRegex(RunFileError, "dtforce takes dtmax for every time step"):
            apply(read_feb(str(forced)), run_file)
        run_file = load(self.write("dtmin", "[step.2]\ndtmin = 0.05\n"))
        self.assertEqual(len(apply(read_feb(str(no_limit)), run_file)), 1)
        model = self.model()  # its dtmax on a load curve, of at most 0.02
        model.steps[1].control.child("time_stepper").child("dtmax").attrs["lc"] = "1"
        model.load_controller(1).points[:, 1] = np.linspace(0.01, 0.02, len(model.load_controller(1).points))
        with self.assertRaisesRegex(RunFileError, "dtmax, a load curve of at most 0.02"):
            apply(model, run_file)
        for text in ("[step.2]\ndtmin = 0.05\ndtmax = 0.05\n", "[step.2]\ndtmax = 0.02\ndtmin = 0.01\n"):
            self.assertEqual(len(apply(self.model(), load(self.write("dtmin", text)))), 2)

        said = "its dtmin 0.001 has no effect: it is above the step's dtmax 0.0005, which limits every time step"
        table = load(self.write("dtmax", "[step.2]\ndtmax = 0.0005\n"))
        self.assertEqual(apply(self.model(), table)[1:], [f"step 2: {said}"])
        lines = apply(self.model(), None, {"dtmax": 0.0005})
        self.assertEqual([line for line in lines if "no effect" in line], [f"step {n}: {said}" for n in (2, 3)])
        # a table's dtmin that a flag leaves idle, with dtmax back at the input's value
        table = load(self.write("dtmax", "[step.2]\ndtmax = 0.05\ndtmin = 0.03\n"))
        lines = apply(self.model(), table, {"dtmax": 0.01})
        self.assertEqual(len([line for line in lines if "step 2: its dtmin 0.03 has no effect" in line]), 1)

    def test_an_id_that_two_steps_have(self):
        """A step without an id has its place as one, which may be taken."""
        twice = self.dir / "twice.feb"
        run_file = load(self.write("twice", "[step.2]\ndtol = 0.001\n"))
        for old, new in (('<step id="3"', '<step id="2"'), ('<step id="1"', '<step id="2"')):
            twice.write_text(self.text.replace(old, new))
            with self.assertRaisesRegex(RunFileError, r"\[step.2\]: 2 steps of the input have the id 2"):
                apply(read_feb(str(twice)), run_file)
        twice.write_text(
            self.text.replace('<step id="1"', '<step id="3"').replace('<step id="3" name="s3"', '<step name="s3"')
        )
        with self.assertRaisesRegex(RunFileError, r"have the id 3 .* \[3, 2, 3\]"):
            apply(read_feb(str(twice)), load(self.write("twice", "[step.3]\ndtol = 0.001\n")))
        self.assertEqual(len(apply(read_feb(str(twice)), run_file)), 1)  # the other ids stay usable

    def test_a_first_step_in_a_short_step(self):
        """That it divides the length is asked relative to the length."""
        short = self.dir / "short.feb"
        short.write_text(self.text.replace("<step_size>0.2<", "<step_size>2e-10<"))
        for value, whole in ((7e-10, False), (5e-10, True)):
            run_file = load(self.write("short", f"[step.1]\nfirst_step = {value}\n"))
            if whole:
                self.assertEqual(len(apply(read_feb(str(short)), run_file)), 1)
            else:
                with self.assertRaisesRegex(RunFileError, "not a whole number of them"):
                    apply(read_feb(str(short)), run_file)

    def test_a_dtmax_on_a_load_curve(self):
        """Refused for [step.N], passed with a line for the flag."""
        model = self.model()
        model.steps[1].control.child("time_stepper").child("dtmax").attrs["lc"] = "1"
        with self.assertRaisesRegex(RunFileError, "load curve"):
            apply(model, RunFile(self.feb, self.feb, steps={2: {"dtmax": 0.02}}))
        said = apply(model, None, {"dtmax": 0.02})
        self.assertTrue(any("step 2: --dtmax not used (dtmax has a load curve" in line for line in said))
        self.assertEqual(model.steps[1].control.child("time_stepper").child("dtmax").value, 0.01)
        self.assertEqual(model.steps[2].control.child("time_stepper").get("dtmax"), 0.02)

    def test_a_first_step_the_time_stepper_does_not_take(self):
        """dtforce, a load curve on dtmax and a must point before its end:
        refused in a table, passed by the flag in that step, which says the
        size; what is taken is accepted, and the run starts with it."""

        def stepped(points=None, **values):
            model = self.model()
            stepper = model.steps[1].control.child("time_stepper")
            for name, value in values.items():
                stepper.set(name, value)
            if points is not None:
                stepper.child("dtmax").attrs["lc"] = str(model.load_controllers[0].id)
                model.load_controllers[0].points = np.asarray(points, dtype=float)
            return model

        wide = [[0.0, 0.05], [3.0, 0.05]]
        for model, value, size, said in (
            (lambda: stepped(dtforce=1, dtmax=0.04), 0.02, "0.04", "by dtforce"),
            (lambda: stepped([[0.0, 0.01], [3.0, 0.01]]), 0.02, "0.01", "load curve"),
            (lambda: stepped([[0.0, 0.05], [1.005, 0.05], [3.0, 0.05]]), 0.02, "0.005", "must point"),
        ):
            with self.subTest(said=said):
                with self.assertRaises(RunFileError) as caught:
                    apply(model(), RunFile(self.feb, self.feb, steps={2: {"first_step": value}}))
                self.assertIn(f"starts the step with {size} (", str(caught.exception))
                self.assertIn(said, str(caught.exception))
                lines = apply(model(), None, {"first_step": value})
                self.assertTrue(any("step 2: --first-step not used" in line and size in line for line in lines), lines)
        for model, value in ((stepped(wide), 0.02), (stepped(dtforce=1, dtmax=0.04), 0.04)):
            apply(model, RunFile(self.feb, self.feb, steps={2: {"first_step": value}}))
            self.assertAlmostEqual(first_size(model, 1), value)

    def test_the_first_size_after_a_start(self):
        """A continued step keeps its end time, from which the next begins:
        here 1.5, where the input's step 1 ends at 1."""
        start = {"step": 0, "time": 1.5, "step_end": 1.5, "completed": 5}
        for must, taken in ((1.505, False), (1.005, True)):
            model = self.model()
            model.steps[1].control.child("time_stepper").child("dtmax").attrs["lc"] = str(model.load_controllers[0].id)
            model.load_controllers[0].points = np.array([[0.0, 0.05], [must, 0.05], [3.0, 0.05]])
            with mock.patch.object(runfile, "start_of", return_value=start):
                try:
                    apply(model, RunFile(self.feb, self.feb, steps={2: {"first_step": 0.02}}), start="s.npz")
                except RunFileError as err:
                    self.assertFalse(taken, err)
                    self.assertIn("starts the step with 0.005", str(err))
                else:
                    self.assertTrue(taken)

    def test_the_first_size_is_the_runs(self):
        """first_step.py against the first time step of each step in a run."""
        for table in ("", "[step.2]\ndtmax = 0.005\n[step.3]\ndtmax = 0.02\nfirst_step = 0.02\n"):
            ran = command(["run", self.write("sizes", table)])
            self.assertEqual(ran.code, 0, ran.text)
            times = np.array([t for t, _ in ran.states])
            for i, start in enumerate((0.0, 1.0, 1.2)):
                first = times[times > start + 1e-9][0] - start
                self.assertAlmostEqual(first_size(ran.model, i), first, places=9, msg=table)

    def test_with_fixed_grid(self):
        """The tolerances act and first_step sets the grid."""
        text = "[control]\nfixed_grid = true\n[step.2]\nfirst_step = 0.05\ndtol = 0.001\n"
        ran = command(["run", self.write("fixed", text)])
        self.assertEqual(ran.code, 0, ran.text)
        self.assertEqual([c[1] for c in ran.counts], [5, 4, 20])
        self.assertEqual(ran.model.steps[1].control.child("solver").get("dtol"), 0.001)


class Order(ThreeSteps):
    def tolerances(self, model):
        return [s.control.child("solver").get("dtol") for s in model.steps]

    def test_control_then_step_then_flags(self):
        run_file = load(self.write("order", "[control]\ndtol = 1e-3\n[step.2]\ndtol = 1e-4\n"))
        model = self.model()
        said = apply(model, run_file)
        self.assertEqual(self.tolerances(model), [1e-3, 1e-4, 1e-3])
        self.assertEqual([line.split(":")[0] for line in said], ["Run file [control]"] * 3 + ["Run file [step.2]"])
        model = self.model()
        said = apply(model, run_file, {"dtol": 1e-5})
        self.assertEqual(self.tolerances(model), [1e-5] * 3)
        self.assertEqual([line.split(":")[0] for line in said[-3:]], ["Command line"] * 3)

    def test_a_dtmax_flag_below_a_tables_first_step(self):
        """The flag comes over the table, and the size taken is said."""
        run_file = load(self.write("over", "[step.2]\ndtmax = 0.02\nfirst_step = 0.02\n"))
        model = self.model()
        said = apply(model, run_file, {"dtmax": 0.01})
        self.assertIn("step 2: --dtmax takes the place of first_step = 0.02", said[-1])
        self.assertIn("the first time step is 0.01", said[-1])
        self.assertAlmostEqual(first_size(model, 1), 0.01)
        for flags in ({"dtmax": 0.04}, {"dtmax": 0.01, "first_step": 0.01}, {}):
            self.assertFalse(any("takes the place" in line for line in apply(self.model(), run_file, flags)), flags)

    def test_the_flags_on_an_input_by_itself(self):
        """A .feb changes by the flags, in the steps where they can act; the
        run is that of the same [step.N] tables."""
        flags = ["--dtol", "1e-4", "--etol", "1e-13", "--rtol", "1e-3", "--dtmax", "0.02", "--first-step", "0.02"]
        out = ["-o", self.dir / "f.xplt", "--device", DEVICE, "--preset", "febio_warp"]
        ran = command(["run", self.feb, *out, *flags])
        self.assertEqual(ran.code, 0, ran.text)
        self.assertIn("Command line: step 1: --dtmax not used (the step has no time stepper)", ran.text)
        values = dict(dtol=1e-4, etol=1e-13, rtol=1e-3, first_step=0.02)
        tables = {1: values, 2: {**values, "dtmax": 0.02}, 3: {**values, "dtmax": 0.02}}
        same = command(["run", self.write("same", toml_tables(tables))])
        self.assert_same_controls(ran.model, same.model)
        self.assertEqual(ran.counts, same.counts)
        self.assert_same_end(ran, same)

    def test_a_flag_that_acts_nowhere_is_refused(self):
        fixed = self.write("nowhere", "[control]\nfixed_grid = true\n")
        ran = command(["run", fixed, "--dtmax", "0.02"])
        self.assertEqual((ran.code, ran.arguments), (2, None))
        self.assertIn("--dtmax 0.02 acts in no step of the run", ran.text)
        ran = command(["run", self.feb, "--first-step", "0.7", "--device", DEVICE])
        self.assertEqual((ran.code, ran.arguments), (2, None))
        ran = command(["run", self.feb, "--dtmax", "0", "--device", DEVICE])
        self.assertEqual(ran.code, 2)
        self.assertIn("must be above zero", ran.text)


class FromAStart(ThreeSteps):
    """[step.N] and the flags of a run that continues from a State."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from febio_warp.analysis.choices import PRESETS
        from febio_warp.analysis.steps import build_system, run
        from febio_warp.io.state_file import write_state

        system = build_system(read_feb(str(cls.feb)), device=DEVICE, **PRESETS["febio_warp"])
        _, states = run(system, keep_states=True)
        for name, time in (("end", 1.0), ("inside", 1.1)):
            state = min(states, key=lambda s: abs(s.time - time))
            write_state(cls.dir / f"{name}.npz", state, system)

    def test_a_step_the_start_has_passed(self):
        for state, table, said in (
            ("end", "[step.1]\ndtol = 1e-9\n", "at or after the end of the step"),
            ("inside", "[step.1]\ndtol = 1e-9\n", "at or after the end of the step"),
            ("inside", "[step.2]\nfirst_step = 0.02\n", "goes on with that State's time step"),
        ):
            with self.subTest(state=state, table=table):
                ran = command(["run", self.write("passed", f'restart = "{state}.npz"\n{table}')])
                self.assertEqual((ran.code, ran.arguments), (2, None))
                self.assertIn(said, ran.text)
                # The start of the command line is the one that counts.
                ran = command(["run", self.write("passed", table), "--restart", self.dir / f"{state}.npz"])
                self.assertEqual((ran.code, ran.arguments), (2, None))

    def test_the_step_the_start_is_inside(self):
        """Its other keys act on the time steps left, as the input edited by hand."""
        table = "[step.2]\ndtol = 0.001\ndtmax = 0.02\nmax_retries = 5\n"
        edited = self.dir / "inside.feb"
        edits = [("dtol", "0.01", "0.001"), ("dtmax", "0.01", "0.02"), ("max_retries", "10", "5")]
        edited.write_text(edit_by_hand(self.text, {2: edits}))
        start = ["--restart", self.dir / "inside.npz"]
        ran = command(["run", self.write("in", table), *start])
        hand = command(["run", self.write("in_hand", feb=edited), *start])
        self.assertEqual((ran.code, hand.code), (0, 0), ran.text + hand.text)
        self.assertEqual(ran.counts, hand.counts)
        self.assertLess(ran.counts[0][1], 10)  # as the input is: 10 more time steps
        self.assert_same_end(ran, hand)

    def test_a_flag_passes_the_steps_before_the_start(self):
        ran = command(
            ["run", self.write("flag", "[step.3]\ndtmax = 0.02\n"), "--restart", self.dir / "inside.npz"]
            + ["--first-step", "0.02"]
        )
        self.assertEqual(ran.code, 0, ran.text)
        self.assertIn("Command line: step 1: --first-step not used (the run starts at time 1.1", ran.text)
        self.assertIn("Command line: step 2: --first-step not used (the run starts inside the step", ran.text)
        self.assertEqual(ran.model.steps[2].control.get("step_size"), 0.02)
        ran = command(
            ["run", self.write("flag2", "[control]\nlast_step = 2\n"), "--restart", self.dir / "inside.npz"]
            + ["--first-step", "0.02"]
        )
        self.assertEqual((ran.code, ran.arguments), (2, None))


class Sweep(ThreeSteps):
    """The gradient sweep takes [step.N] of the run file, under --tol."""

    def test_step_tables_under_tol_and_the_fixed_grid(self):
        from febio_warp.sensitivity.sweep import prepared_model

        steps = {2: {"dtol": 0.005, "rtol": 0.001, "dtmax": 0.02, "first_step": 0.02}}
        model, control, said = prepared_model(self.feb, None, True, {"dtol": 0.002}, steps)
        self.assertEqual([s.control.child("solver").get("dtol") for s in model.steps], [0.002, 0.005, 0.002])
        self.assertEqual(model.steps[1].control.get("step_size"), 0.02)
        self.assertIsNone(model.steps[1].control.child("time_stepper"))
        self.assertIn("[step.2] dtmax of the run file not used", said[0])
        self.assertIn("dtmax", steps[2])  # the caller's table is not changed
        model, control, _ = prepared_model(self.feb, 1e-9, False, {"dtol": 0.002}, steps)
        self.assertEqual([s.control.child("solver").get("dtol") for s in model.steps], [1e-9] * 3)
        self.assertEqual(model.steps[1].control.child("time_stepper").get("dtmax"), 0.02)
        self.assertEqual(control["dtol"], 1e-9)

    def test_the_sweep_reads_the_table(self):
        from febio_warp.sensitivity import sweep

        out = self.dir / "s.json"
        path = self.write("sweep", "[step.2]\nfirst_step = 0.05\n[step.3]\nfirst_step = 0.05\n")
        sweep.main(["fd", str(path), str(out), "--output", "Top"])
        info = json.loads(out.read_text())
        self.assertEqual(info["time steps"], 5 + 4 + 4)
        self.assertEqual(info["steps"], {"2": {"first_step": 0.05}, "3": {"first_step": 0.05}})


if __name__ == "__main__":
    unittest.main()
