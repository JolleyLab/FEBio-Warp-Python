# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The record of a run file's run and the gradient guard (src/febio_warp/run_record.py),
the count of time step sizes taken from an iteration count
(analysis/static.py, `TimeStepController.auto`), and the guard in the
gradient sweep (docs/design/run_path.md, section 2)."""

import contextlib
import io
import json
import os
import pathlib
import re
import tempfile
import unittest
from unittest import mock

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401
from three_step_case import JUMP, command, edit_by_hand, three_steps

from febio_warp.analysis.choices import linear_settings
from febio_warp.exit_codes import FILE_MISSING, NOT_RUN
from febio_warp.io import read_feb
from febio_warp.io.state_file import read_provenance
from febio_warp.results import StepCounts
from febio_warp.run_record import (
    DIRECT,
    _Paths,
    add_block,
    gradient_refusals,
    held_fixed,
    shareable,
    start_effect,
    step_values,
)
from febio_warp.runfile import sha256

ROOT = pathlib.Path(__file__).resolve().parents[1]
RETRY = ROOT / "references" / "small_problems" / "inputs" / "bm_retry_one_element.feb"
ON_GPU = str(DEVICE).startswith("cuda")


class Controller(unittest.TestCase):
    """Which sizes `auto` counts as taken from an iteration count."""

    def controller(self, dt0=0.01, tend=1.0, curve=None, extend="CONSTANT", **values):
        from febio_warp.analysis.static import TimeStepController
        from febio_warp.model.model import Record

        record = Record("time_stepper")
        for name, value in {"opt_iter": 10, "dtmin": 0.001, "dtmax": 0.05, **values}.items():
            record.set(name, value)
        model = None
        if curve is not None:
            record.child("dtmax").attrs["lc"] = "1"
            points = np.asarray(curve)
            value = lambda t: float(np.interp(t, points[:, 0], points[:, 1]))
            controller = mock.Mock(points=points, value=value, extend=extend)
            model = mock.Mock(load_controller=lambda _: controller)
        return TimeStepController(record, model, dt0, tend)

    def test_the_first_size_is_the_inputs(self):
        c = self.controller()
        self.assertEqual((c.auto(0, 0.0, 0.01), c.sizes_from_iterations), (0.01, 0))

    def test_growth_and_reduction_are_counted(self):
        c = self.controller()
        self.assertGreater(c.auto(5, 0.01, 0.01), 0.01)
        self.assertEqual(c.sizes_from_iterations, 1)
        self.assertLess(c.auto(40, 0.03, 0.01), 0.018)
        self.assertEqual(c.sizes_from_iterations, 2)

    def test_dtmax_sets_the_size(self):
        c = self.controller(dt0=0.05)
        self.assertEqual((c.auto(5, 0.05, 0.05), c.sizes_from_iterations), (0.05, 0))
        self.assertLess(c.auto(40, 0.1, 0.05), 0.05)  # below it again, by the count
        self.assertEqual(c.sizes_from_iterations, 1)

    def test_dtmin_sets_the_size(self):
        """Held at a dtmin above 0; a dtmin of 0 sets nothing."""
        c = self.controller(dt0=0.001, dtmax=0.0)
        self.assertEqual((c.auto(10**6, 0.01, 0.001), c.sizes_from_iterations), (0.001, 0))
        self.assertGreater(c.auto(40, 0.02, 0.01), 0.0)
        self.assertEqual(c.sizes_from_iterations, 0)
        c.dtp = 0.01
        self.assertGreater(c.auto(40, 0.03, 0.01), 0.001)  # above it, by the count
        self.assertEqual(c.sizes_from_iterations, 1)
        c = self.controller(dtmin=0.0)
        self.assertGreater(c.auto(40, 0.01, 0.01), 0.0)
        self.assertEqual(c.sizes_from_iterations, 1)

    def test_a_load_curve_on_dtmax_and_its_must_points(self):
        c = self.controller(dt0=0.05, curve=[[0.0, 0.05], [0.5, 0.05], [1.0, 0.05]])
        self.assertEqual((c.auto(5, 0.05, 0.05), c.sizes_from_iterations), (0.05, 0))
        c = self.controller(dt0=0.01, curve=[[0.0, 0.2], [0.105, 0.2], [1.0, 0.2]])
        self.assertAlmostEqual(c.auto(5, 0.1, 0.01), 0.005)  # cut at the must point
        self.assertEqual((c.at_must, c.sizes_from_iterations), (True, 0))
        c.auto(5, 0.105, 0.005)
        self.assertEqual(c.sizes_from_iterations, 1)

    def test_must_points_that_repeat(self):
        """Each pass adds the time of the last point (0.3), for a REPEAT
        curve alone; a controller that starts later finds the pass it is in;
        a must point that failed is met again."""
        curve = [[0.1, 1.0], [0.3, 1.0]]
        for extend, start, expected in (
            ("REPEAT", 0.0, [0.1, 0.3, 0.4, 0.6, 0.7, 0.9, 1.0]),
            ("REPEAT", 0.65, [0.7, 0.9, 1.0]),
            ("REPEAT OFFSET", 0.0, [0.1, 0.3, 1.0]),
            ("CONSTANT", 0.0, [0.1, 0.3, 1.0]),
        ):
            with self.subTest(extend=extend, start=start):
                c = self.controller(dt0=1.0, dtmax=1.0, curve=curve, extend=extend)
                times = [start]
                while times[-1] < 1.0 - 1e-9:
                    times.append(times[-1] + c.auto(10, times[-1], 1.0))
                np.testing.assert_allclose(times[1:], expected, atol=1e-12)
        c = self.controller(dt0=1.0, dtmax=1.0, curve=curve, extend="REPEAT")
        self.assertAlmostEqual(c.auto(10, 0.3, 1.0), 0.1)  # to 0.4, in the second pass
        self.assertLess(c.retry(0.1), 0.1)
        c.dtp = 1.0
        self.assertAlmostEqual(c.auto(10, 0.35, 1.0), 0.05)
        self.assertTrue(c.at_must)
        # A last point at zero: passed once (FEBio's search would not end).
        c = self.controller(dt0=0.2, dtmax=0.2, curve=[[-1.0, 0.2], [0.0, 0.2]], extend="REPEAT")
        self.assertAlmostEqual(c.auto(10, 0.1, 0.2), 0.2)

    def test_dtforce_and_the_end_of_the_step(self):
        c = self.controller(dtforce=1)
        self.assertEqual((c.auto(5, 0.01, 0.01), c.sizes_from_iterations), (0.05, 0))
        c = self.controller()
        self.assertAlmostEqual(c.auto(5, 0.995, 0.01), 0.005)
        self.assertEqual(c.sizes_from_iterations, 0)


class Refusals(unittest.TestCase):
    STEP = dict(dtol=0.001, etol=0.01, rtol=0.0)

    def why(self, **given):
        return gradient_refusals(linear_settings(None, given))

    def test_the_linear_solve(self):
        for solver in DIRECT:
            self.assertEqual(self.why(linear_solver=solver), [], solver)
        self.assertEqual(self.why(linear_solver="cudss", symmetric=True, refine=1), [])
        self.assertEqual(self.why(linear_solver="cudss-lazy", analysis_gate=0.0, pattern_pad="keep_last"), [])
        for given, said in (
            (dict(linear_solver="cg"), "not one of the direct solvers"),
            (dict(linear_solver="mine"), "not one of the direct solvers"),
            (dict(linear_solver="cudss", factor_dtype="float32"), "FP32 factors"),
            (dict(linear_solver="cudss", pivot="NONE"), "pivot 'NONE'"),
            (dict(linear_solver="cudss-lazy", analysis_gate=0.1), "analysis_gate 0.1"),
        ):
            with self.subTest(**given):
                self.assertEqual(len(self.why(**given)), 1)
                self.assertIn(said, self.why(**given)[0])
        self.assertEqual(len(self.why(linear_solver="cudss", factor_dtype="float32", refine="stagnation")), 2)
        # The strategy "reuse" has a linear solver of its own.
        self.assertEqual(gradient_refusals(linear_settings(None, {"linear_solver": "cg"}), "reuse"), [])

    def test_the_guard_and_the_adjoint_refuse_the_same(self):
        """Every combination of the factor settings: refused here where
        `refuse_gradient_without_pivoting` raises, with the same words."""
        from febio_warp.solvers.linear import cudss
        from febio_warp.solvers.linear.warp_linear import cudss_factors

        for dtype, refine in (
            ("float64", 0),
            ("float64", 1),
            ("float32", 1),
            ("float32", "auto"),
            ("float32", "stagnation"),
        ):
            for pivot in ("AUTO", "NONE"):
                for gate in (0.0, 0.1):
                    with self.subTest(dtype=dtype, refine=refine, pivot=pivot, gate=gate):
                        why = self.why(
                            linear_solver="cudss-lazy",
                            factor_dtype=dtype,
                            refine=refine,
                            pivot=pivot,
                            analysis_gate=gate,
                        )
                        raised = None
                        with cudss_factors(dtype, refine, pivot, False, gate):
                            try:
                                cudss.refuse_gradient_without_pivoting("a gradient")
                            except cudss.CudssNumericalError as err:
                                raised = str(err)
                        self.assertEqual(raised, why[0] if why else None)

    def test_the_tolerances(self):
        def why(before, after):
            return gradient_refusals(before={2: {**self.STEP, **before}}, as_run={2: {**self.STEP, **before, **after}})

        self.assertEqual(why({}, {}), [])
        self.assertEqual(why({}, dict(dtol=1e-4, etol=1e-6)), [])
        self.assertIn("step 2: rtol 0.9 is above the input's 0.001", why(dict(rtol=1e-3), dict(rtol=0.9))[0])
        self.assertEqual(why(dict(dtol=0.0), dict(dtol=0.1)), [])  # the input has no such test
        self.assertIn("step 2: dtol 0.01 is above the input's 0.001", why({}, dict(dtol=0.01))[0])
        self.assertIn("step 2: etol 0 switches off", why({}, dict(etol=0.0))[0])

    def test_the_time_steps_and_the_ends_of_the_run(self):
        self.assertEqual(gradient_refusals(counts=[StepCounts(1, 5, 20)]), [])
        self.assertIn("step 2: 3 time step(s) retried", gradient_refusals(counts=[StepCounts(2, retries=3)])[0])
        why = gradient_refusals(counts=[StepCounts(3, sizes_from_iterations=4)])
        self.assertIn("step 3: 4 time step size(s) taken from an iteration count", why[0])
        self.assertEqual(gradient_refusals(completed=False), ["the run did not complete"])
        self.assertIn("material history (Part1, Part2)", gradient_refusals(start_history=["Part1", "Part2"])[0])


class Folder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.dir = pathlib.Path(folder.name).resolve()
        cls.feb = cls.dir / "three.feb"
        cls.feb.write_text(three_steps())
        cls.jump = cls.dir / "jump.feb"
        text = edit_by_hand(three_steps(), {2: [("max_retries", "10", "0")]})
        assert JUMP[0] in text
        cls.jump.write_text(text.replace(*JUMP))

    def write(self, name, text="", feb=None):
        path = self.dir / f"{name}.toml"
        path.write_text(
            f'input = "{pathlib.Path(feb or self.feb).as_posix()}"\npreset = "febio_warp"\ndevice = "{DEVICE}"\n{text}'
        )
        return path

    def record(self, name):
        return json.loads((self.dir / f"{name}.run.json").read_text())

    def run_file(self, name, text="", feb=None, options=(), fails=None):
        ran = command(["run", self.write(name, text, feb), *options], fails=fails)
        if fails is None:
            self.assertEqual(ran.code, 0, ran.text)
        return ran, self.record(name)


class Records(Folder):
    def test_a_run(self):
        """The input's own time steps at dtmax, and a tighter dtol: allowed."""
        ran, record = self.run_file("plain", "[control]\ndtol = 1e-9\n")
        self.assertIn(f"wrote {self.dir / 'plain.run.json'}", ran.text)
        for key, path in (
            ("run_file", self.dir / "plain.toml"),
            ("input", self.feb),
            ("output", self.dir / "plain.xplt"),
        ):
            self.assertEqual(record[key], {"path": path.name, "sha256": sha256(path)}, key)
        self.assertEqual((record["start"], record["kept"], record["failed"]), (None, {}, None))
        self.assertEqual((record["completed"], record["device"]), (True, str(DEVICE)))
        self.assertEqual((record["gradients"], record["gradients_refused_because"]), ("allowed", []))
        self.assertEqual(
            [(c["step"], c["time_steps"], c["iterations"], c["retries"]) for c in record["counts"]], ran.counts
        )
        self.assertEqual([c["sizes_from_iterations"] for c in record["counts"]], [0, 0, 0])
        self.assertGreater(record["seconds"], 0.0)
        settings = record["settings"]
        self.assertEqual(settings["written"]["run_file"]["control"], {"dtol": 1e-9})
        self.assertEqual(settings["written"]["options"], {})
        self.assertEqual(settings["run"]["preset"], "febio_warp")
        self.assertEqual(settings["run"]["arguments"]["linear_solver"], "auto")
        later = dict(dtol=1e-9, etol=1e-12, rtol=0.0, dtmax=0.01, dtmin=0.001, max_retries=10, first_step=0.01)
        first = {**later, "dtmax": None, "dtmin": None, "max_retries": None, "first_step": 0.2}
        self.assertEqual(settings["run"]["steps"], {"1": first, "2": later, "3": later})
        self.assertIn("warp", record["versions"])
        self.assertIn("commit", record["versions"])
        if ON_GPU and record["linear_solver"] == "cudss":
            self.assertGreater(record["cudss"]["solves"]["checked_columns"], 0)
        else:
            self.assertIsNone(record["cudss"])

    def test_the_options_of_the_command_line(self):
        _, record = self.run_file("options", "[control]\nlast_step = 1\n", options=["--linear-solver", "direct"])
        self.assertEqual(record["settings"]["written"]["options"], {"linear_solver": "direct"})
        self.assertEqual(record["linear_solver"], "direct")
        self.assertEqual(list(record["settings"]["run"]["steps"]), ["1"])

    def test_what_refuses_gradients(self):
        """A looser tolerance by [control]; the input's own stepper given
        room to grow; and an input that needs retries."""
        _, record = self.run_file("loose", "[control]\ndtol = 0.005\n")
        self.assertEqual(record["gradients"], "refused")
        self.assertEqual(len(record["gradients_refused_because"]), 1)  # steps 2 and 3 have 0.01
        self.assertIn("step 1: dtol 0.005 is above the input's 1e-08", record["gradients_refused_because"][0])
        ran, record = self.run_file("grow", "[control]\ndtmax = 0.05\n")
        self.assertLess(ran.counts[1][1], 20)
        self.assertEqual(len(record["gradients_refused_because"]), 2)
        self.assertIn("taken from an iteration count", record["gradients_refused_because"][0])
        self.assertGreater(record["counts"][1]["sizes_from_iterations"], 0)
        ran, record = self.run_file("retry", feb=RETRY)
        self.assertGreater(ran.counts[0][3], 0)
        self.assertIn(f"{ran.counts[0][3]} time step(s) retried", record["gradients_refused_because"][0])

    def test_a_run_that_fails_and_one_from_its_state(self):
        from febio_warp.assembly.system import SolveError

        ran, record = self.run_file("jump", feb=self.jump, fails=SolveError)
        self.assertIsNone(ran.code)
        self.assertIn("jump.run.json", ran.text)
        self.assertGreater(record["seconds"], 0.0)
        plot = self.dir / "jump.xplt"
        self.assertEqual(record["output"], {"path": plot.name, "sha256": sha256(plot)})
        self.assertFalse(record["completed"])
        failed, state = record["failed"], self.dir / "jump.failed.npz"
        self.assertAlmostEqual(failed["failed_time"], 1.06)
        self.assertAlmostEqual(failed["converged_time"], 1.05)
        self.assertEqual(failed["error_type"], "SolveError")
        self.assertTrue(failed["error"])
        self.assertEqual(failed["state"], {"path": state.name, "sha256": sha256(state)})
        self.assertEqual(record["gradients_refused_because"], ["the run did not complete"])
        self.assertEqual([c["time_steps"] for c in record["counts"]], [5, 5])
        # From its State on the input without the jump: allowed, as from any other (R10).
        _, record = self.run_file("again", f'restart = "{state.as_posix()}"\noutput = "again.xplt"\n')
        self.assertTrue(record["completed"])
        self.assertEqual((record["start"]["path"], record["start"]["sha256"]), (state.name, sha256(state)))
        self.assertEqual(record["start"]["provenance"], read_provenance(state))
        self.assertTrue(record["start"]["provenance"]["failed"])
        self.assertAlmostEqual(record["start"]["time"], 1.05)
        # Its step 1 is passed and it goes on inside step 2.
        steps = record["settings"]["run"]["steps"]
        self.assertEqual([steps[n]["first_step"] for n in "123"], [None, None, 0.01])
        self.assertEqual((record["gradients"], record["gradients_refused_because"]), ("allowed", []))

    def test_what_a_start_does_to_gradients(self):
        """A static run that takes nothing from its
        start, after a run whose own gradient is refused; a dynamic run,
        and a static one whose last step has a `relative` condition; and a
        material with history, refused with the term's name."""
        cases = (
            ("static", None, "dump = 1\n[control]\ndtmax = 0.05\nlast_step = 2\n", "allowed", 1.2),
            ("dynamic", "bk_initial_velocity", "dump = 11\n", "partial", 0.55),
            (
                "carried",
                "sh_relative_hold_ring_static",
                "dump = 10\n[control]\nlast_step = 1\n",
                "partial",
                1.0,
            ),
            ("history", "ve_block_relax", "dump = 7\n", "refused", None),
        )
        for name, case, text, gradients, time in cases:
            with self.subTest(name):
                feb = RETRY.with_name(f"{case}.feb") if case else None
                _, first = self.run_file(name, text, feb)
                self.assertEqual(first["gradients"], "refused" if name == "static" else "allowed")
                self.assertIsNone(first["start"])
                start = self.dir / f"{name}.dump.npz"
                _, record = self.run_file(f"{name}2", f'restart = "{start.name}"\noutput = "{name}2.xplt"\n', feb)
                self.assertEqual(record["gradients"], gradients)
                self.assertEqual(record["gradients_held"], ["start"] if gradients == "partial" else [])
                self.assertEqual(record["start"]["provenance"], read_provenance(start))
                self.assertEqual(record["start"]["sha256"], sha256(start))
                if time is not None:
                    self.assertAlmostEqual(record["start"]["time"], time)
                    self.assertEqual(record["gradients_refused_because"], [])
                else:
                    self.assertEqual(len(record["gradients_refused_because"]), 1)
                    self.assertIn("material history (", record["gradients_refused_because"][0])

    def test_what_of_a_start_the_end_depends_on(self):
        """`start_effect` against the run: a start made with another Poisson
        ratio moves the end just where it says so. The three steps are static;
        a condition with `relative` reads the state its step starts from, of
        which the restart record of a start before the step has nothing."""
        from febio_warp.analysis.steps import build_system, run

        hold = (
            '<Boundary><bc name="Hold" node_set="Top" type="prescribed displacement"><dof>x</dof>'
            '<value lc="1">0</value><relative>{}</relative></bc></Boundary>'
        )
        tight = three_steps().replace("<dtol>0.01<", "<dtol>1e-9<").replace("<time_steps>20<", "<time_steps>2<")
        for name, holds, relative, step, held in (
            ("no condition", (), 1, 0, False),
            ("in every step to come", (2, 3), 1, 0, True),
            ("in the last step, the start inside it", (3,), 1, 2, True),
            ("in the last step, two steps after the start", (3,), 1, 0, False),
            ("in step 2, released in step 3", (2,), 1, 0, False),
            ("not relative", (2, 3), 0, 0, False),
        ):
            with self.subTest(name):
                text = tight
                for i in holds:
                    at = f'<step id="{i}" name="s{i}">\n'
                    self.assertIn(at, text)
                    text = text.replace(at, at + hold.format(relative))
                path = self.dir / "depends.feb"
                path.write_text(text)
                system = build_system(read_feb(str(path)), device=DEVICE)
                ends = []
                for ratio in (0.3, 0.1):
                    other = self.dir / "other.feb"
                    other.write_text(text.replace("<v>0.3</v>", f"<v>{ratio}</v>"))
                    softer = build_system(read_feb(str(other)), device=DEVICE)
                    _, states = run(softer, keep_states=True)
                    start = [s for s in states if s.step == step][-1 if step == 0 else 0]
                    self.assertEqual(start_effect(system, start), (held, []))
                    _, states = run(system, start=start, keep_states=True)
                    ends.append(states[-1].u.numpy())
                moved = np.abs(ends[1] - ends[0]).max()
                self.assertGreater(moved, 1e-3) if held else self.assertLess(moved, 1e-6)

    def test_the_terms_and_steps_a_start_reaches(self):
        """`start_effect`, one part at a time: a dynamic step passed or to
        come, and a term that takes the state its step starts from (a sticky
        contact), acting before the start alone, or still to act."""
        from febio_warp.assembly.system import Term
        from febio_warp.contact.anchored import AT_ACTIVATION, ON_CROSSING, AnchoredPoints

        def start(step=0, time=1.0, end=1.0, rotation_total=None):
            restart = mock.Mock(step_end=end, equilibrated=False)
            return mock.Mock(
                step=step,
                time=time,
                v=None,
                v_material=None,
                u=mock.Mock(numpy=lambda: np.zeros(3)),
                restart=restart,
                rotation_total=rotation_total,
            )

        def system(terms=(), dynamic=None):
            model = read_feb(str(self.feb))
            if dynamic is not None:
                model.steps[dynamic].control.set("analysis", "DYNAMIC")
            return mock.Mock(
                model=model,
                all_terms=list(terms),
                augmentations=[],
                fields=mock.Mock(steps=[mock.Mock(prescribed=[])] * 3),
            )

        def term(kind, steps, history=False, chosen=ON_CROSSING, augmented=0):
            made = kind.__new__(kind)
            made.name, made.steps, made.history = "Part1", steps, history
            made.has_history = lambda: False
            made.chosen, made.augmented = chosen, augmented
            return made

        for i, held in ((0, False), (1, False), (2, True)):  # step 3 is static, or hands on what step 2 gave it
            self.assertEqual(start_effect(system(dynamic=i), start()), (held, []), i)
        for steps, held in (((0,), False), ((1,), False), ((2,), False), ((1, 2), True), (None, True)):
            self.assertEqual(start_effect(system([term(AnchoredPoints, steps)]), start()), (held, []), steps)
        # The anchors of a sticky contact count in the steps the end depends on, with a start and without.
        for steps, held in (((0,), False), ((1,), False), ((2,), True), ((1, 2), True), (None, True)):
            sticky = system([term(AnchoredPoints, steps)])
            anchors = ["anchors"] if held else []
            self.assertEqual(held_fixed(sticky), anchors, steps)
            self.assertEqual([name for name in held_fixed(sticky, start()) if name != "start"], anchors, steps)
        self.assertEqual(held_fixed(system([term(AnchoredPoints, None, chosen=AT_ACTIVATION)])), [])
        self.assertEqual(held_fixed(system([term(AnchoredPoints, (0,), augmented=1)]), start()), [])  # it has ended
        augmented = system([term(AnchoredPoints, None, augmented=1)])
        self.assertEqual(held_fixed(augmented), ["anchors", "multipliers"])
        self.assertEqual(held_fixed(augmented, start()), ["start", "anchors", "multipliers"])
        self.assertEqual(start_effect(system(dynamic=2), start(time=0.5)), (True, []))
        self.assertEqual(start_effect(system([term(Term, None)]), start()), (False, []))
        self.assertEqual(start_effect(system(), start(rotation_total=1)), (True, []))
        history = [term(Term, None, history=True)]
        self.assertEqual(start_effect(system(history), start())[1], ["Part1"])
        self.assertEqual(start_effect(system(history), start(time=0.0))[1], [])

    def test_what_is_held_fixed(self):
        """What the record names as held, and that it is held: the gradient
        of the whole run is another number, of the other sign for one, and
        for anchors alone that of the run from a State with them in place.
        One output (a fixed weighting of the free displacements) against the
        stiffness of one part."""
        from febio_warp.analysis.steps import build_system, run
        from febio_warp.sensitivity.adjoint import parameter_gradient

        for case, held, part, ratio, from_late in (
            ("st_block_on_slab", ["anchors"], "Slab", 0.78, 1.0),
            ("st_block_on_slab", ["anchors"], "Block", 1.47, 1.0),
            ("sa_block_on_slab", ["anchors", "multipliers"], "Block", -0.64, -0.86),
        ):
            with self.subTest(case, part=part):
                feb = RETRY.with_name(f"{case}.feb")
                _, record = self.run_file(f"{case}_{part}", feb=feb)
                self.assertEqual((record["gradients"], record["gradients_held"]), ("partial", held))
                system = build_system(read_feb(str(feb)), device=DEVICE)
                _, states = run(system, keep_states=True)
                seed = np.random.default_rng(0).standard_normal(states[-1].u.shape + (3,)) * system.fields.free
                key = f"{part}.material"
                params = system.parameters()[key]
                stiffness = np.zeros_like(params.numpy())  # (parts, 2): E and nu
                stiffness[..., 0] = params.numpy()[..., 0]
                gradient = parameter_gradient(system, states[-1], seed, "direct")[0][key]
                adjoint = float((gradient * stiffness).sum())
                as_given, late = params.numpy().copy(), states[len(states) * 3 // 4]  # every node is attached by then

                def difference(**start):
                    ends = []
                    for h in (1e-3, -1e-3):
                        params.assign(as_given + h * stiffness)
                        ends.append(float((seed * run(system, keep_states=True, **start)[1][-1].u.numpy()).sum()))
                    params.assign(as_given)
                    return (ends[0] - ends[1]) / 2e-3

                self.assertAlmostEqual(adjoint / difference(), ratio, delta=0.03)
                self.assertAlmostEqual(
                    adjoint / difference(start=late), from_late, delta=0.03 if from_late < 0 else 1e-3
                )

    def test_prestrain_corrections_are_held(self):
        """Those this run updates, and those its start brings with the
        update off now, on which the end rests: without that start the mesh
        moves. A start with none (the identity) brings nothing."""
        two = RETRY.with_name("ps_gpa_block.feb").read_text()
        for a, b in (("<time_steps>1<", "<time_steps>2<"), ("<step_size>1<", "<step_size>0.5<")):
            self.assertIn(a, two)
            two = two.replace(a, b)
        on, off = self.dir / "gpa_on.feb", self.dir / "gpa_off.feb"
        on.write_text(two)
        off.write_text(two.replace("<update>1<", "<update>0<"))
        self.assertNotEqual(on.read_text(), off.read_text())
        held = lambda record: (record["gradients"], record["gradients_held"])
        partial = ("partial", ["prestrain corrections"])
        ran_on, record = self.run_file("gpa_on", "keep = [0.5]\n", on)
        self.assertEqual(held(record), partial)
        ran_off, record = self.run_file("gpa_off", "keep = [0.5]\n", off)
        self.assertEqual(held(record), ("allowed", []))
        again = 'restart = "{}_state_t0.5.npz"\noutput = "{}.xplt"\n'
        rerun, record = self.run_file("gpa_rerun", again.format("gpa_on", "gpa_rerun"), off)
        self.assertEqual(held(record), partial)
        largest = [np.abs(ran.states[-1][1]).max() for ran in (rerun, ran_off)]
        self.assertLess(largest[0], 1e-2 * largest[1])
        _, record = self.run_file("gpa_plain", again.format("gpa_off", "gpa_plain"), off)
        self.assertEqual(held(record), ("allowed", []))

    def test_a_start_with_anchors_and_multipliers(self):
        """Judged by the contact that acts, whatever it is set to: one that
        acts before the start alone brings the end nothing. A State with
        multipliers is not read by a contact without them."""
        feb = RETRY.with_name("sa_block_on_slab.feb")
        self.run_file("sa_on", "dump = 15\n", feb)
        again = 'restart = "sa_on.dump.npz"\noutput = "{}.xplt"\n'
        _, record = self.run_file("sa_again", again.format("sa_again"), feb)
        self.assertEqual(record["gradients_held"], ["start", "anchors", "multipliers"])
        plain = self.dir / "sa_plain.feb"
        plain.write_text(feb.read_text().replace("<laugon>AUGLAG<", "<laugon>PENALTY<"))
        ran = command(["run", self.write("sa_plain", again.format("sa_plain"), plain)])
        self.assertEqual((ran.code, ran.arguments), (NOT_RUN, None))
        self.assertIn("is a StickyAugmented in the state and a Sticky here", ran.text)

    def test_paths_as_windows_writes_them(self):
        """The patterns of Windows, on every platform: what is read as a path
        in a text, and a folder with a space in its name, in either slash."""
        paths = _Paths(windows=True)
        for text, found in (
            (r"no room in C:\Users\Jane\x.npz (N/mm)", r"C:\Users\Jane\x.npz"),
            ("no room in c:/Users/Jane/x.npz, stopped", "c:/Users/Jane/x.npz"),
            (r"cache \\?\C:\Users\Jane\x", r"\\?\C:\Users\Jane\x"),
            (r"cache \\?\UNC\server\Jane\x", r"\\?\UNC\server\Jane\x"),
            (r"on \\server\Jane\x: full", r"\\server\Jane\x"),
            ("see https://febio.org/a", None),
        ):
            match = paths.bare.search(text)
            self.assertEqual(match and match[0], found, text)
        quoted = paths.quoted.search(r"in '\\?\C:\Users\Jane Doe\x'")
        self.assertEqual(quoted["path"], r"\\?\C:\Users\Jane Doe\x")
        inside, itself = paths.below(r"C:\Users\Jane Doe")
        for text, said in (
            ("in C:/Users/Jane Doe/run/a.feb", "in run/a.feb"),
            (r"in c:\users\jane doe\run\a.feb", r"in run\a.feb"),
            (r"in \\?\C:\Users\Jane Doe\run\a.feb", r"in run\a.feb"),
            (r"no room in C:\Users\Jane Doe.", "no room in ~."),
            ("no room in C:/Users/Jane Doe/ now", "no room in ~ now"),
            (r"in C:\Users\Jane Doedel\a.feb", r"in C:\Users\Jane Doedel\a.feb"),
        ):
            self.assertEqual(itself.sub("~", inside.sub("", text)), said, text)
        inside, _ = paths.below(r"\\srv\homes\Jane Doe")
        for text in (r"in \\srv\homes\Jane Doe\a.feb", r"in \\?\UNC\srv\homes\Jane Doe\a.feb"):
            self.assertEqual(inside.sub("", text), "in a.feb", text)
        for path, plain in (
            (r"\\?\C:\Users\Jane\x", r"C:\Users\Jane\x"),
            (r"\\?\unc\server\Jane\x", r"\\server\Jane\x"),
            (r"\\?\Volume{12-ab}\Users\Jane\x", r"\\?\Volume{12-ab}\Users\Jane\x"),
            (r"C:\Users\Jane\x", r"C:\Users\Jane\x"),
        ):
            self.assertEqual(paths.plain(path), plain)

    def test_a_home_whose_name_ends_a_bare_path(self):
        for name in ("Jane Doe", "O'Brien"):
            home = self.dir / "users" / name
            with mock.patch.object(pathlib.Path, "home", return_value=home):
                for given, said in (
                    (f"no room in {home}.", "no room in ~."),
                    (f"no room in {home}, stopped", "no room in ~, stopped"),
                    (f"in {home}/run/a.feb", "in run/a.feb"),
                ):
                    self.assertEqual(shareable(given, pathlib.Path("/elsewhere")), said, given)

    def test_no_private_path(self):
        """No absolute path and not the home folder, whatever the options,
        the folders and the error: a record is shared with results."""
        home = str(pathlib.Path.home())
        text = f"[Errno 28] No space left: '{home}/some one/a.npz', in {self.dir}/x y/b.npz (/scratch/jo/c.feb:12) N/mm"
        said = shareable({"error": text, home: [pathlib.Path(home) / "d.feb"]}, self.dir)
        self.assertEqual(said["error"], "[Errno 28] No space left: 'a.npz', in x y/b.npz (c.feb:12) N/mm")
        self.assertEqual(list(said.values())[1], ["d.feb"])
        self.assertEqual(shareable("see https://febio.org/a", self.dir), "see https://febio.org/a")
        # The home folder itself: its name is the user's.
        for given, said in (
            (home, "~"),
            (home + "/", "~"),
            (pathlib.Path(home), "~"),
            (f"'{home}'", "'~'"),
            (f'"{home}/"', '"~"'),
            (f"no room in {home}.", "no room in ~."),
            (f"no room in {home}, stopped", "no room in ~, stopped"),
            (f"{home}: full", "~: full"),
            (f"/scratch/{pathlib.Path(home).name}/ is full", "~ is full"),
            (f"in {home}/some one/d.feb", "in some one/d.feb"),
            (f"in {home}@lab.org/study/d.feb", "in d.feb"),
        ):
            for folder in (self.dir, pathlib.Path(home) / "a study"):
                self.assertEqual(shareable(given, folder), said, given)
        self.assertNotIn(pathlib.Path(home).name, shareable(f"'{home}' {home} {home}/", pathlib.Path(home)))
        self.assertNotIn(home, list(said)[1])
        (self.dir / "sub").mkdir()

        def private(value):
            if isinstance(value, dict):
                return private(list(value)) + private(list(value.values()))
            if isinstance(value, list):
                return [found for v in value for found in private(v)]
            text = value if isinstance(value, str) else ""
            bad = (
                home in text
                or str(self.dir) in text
                or text.startswith("/")
                or re.search(r"\b[A-Za-z]:[\\/]", text)  # a drive of Windows
                or any(b in text for b in (" /", "'/", '"/'))
            )
            return [text] if bad else []

        out, vtk = self.dir / "sub" / "a.xplt", "../elsewhere.vtkhdf"
        path = self.write(
            "private", f'reference = "{RETRY.as_posix()}"\ndump = 1\nkeep = [1.0]\n[control]\nlast_step = 1\n'
        )
        with (
            mock.patch("febio_warp.io.write_vtkhdf"),
            mock.patch("febio_warp.runfile.compare_plot_files", return_value=[]),
        ):
            ran = command(["run", path, "-o", out, "--vtkhdf", vtk])
        self.assertEqual(ran.code, 0, ran.text)
        record = json.loads(out.with_suffix(".run.json").read_text())
        self.assertEqual(private(record), [])
        self.assertEqual(record["settings"]["written"]["options"], {"output": "a.xplt", "vtkhdf": "elsewhere.vtkhdf"})
        self.assertEqual((record["run_file"]["path"], record["output"]["path"]), ("private.toml", "a.xplt"))
        self.assertEqual(record["settings"]["written"]["run_file"]["reference"], RETRY.name)

        failure = OSError(28, "No space left on device", f"{home}/some one/x.npz")
        with mock.patch("febio_warp.io.state_file.write_state", side_effect=failure):
            command(["run", self.write("private_failed", "dump = 1\n")], fails=OSError)
        record = self.record("private_failed")
        self.assertEqual(private(record), [])
        self.assertEqual(record["failed"]["error"], "[Errno 28] No space left on device: 'x.npz'")

    def test_no_record_beside_a_device(self):
        path = self.write("nowhere", "[control]\nlast_step = 1\n", self.no_log())
        ran = command(["run", path, "-o", os.devnull])
        self.assertEqual(ran.code, 0, ran.text)
        self.assertNotIn("record", ran.text)

    def no_log(self):
        """The input without log data."""
        feb = self.dir / "no_log.feb"
        feb.write_text(re.sub(r"\t\t<logfile>.*?</logfile>\n", "", three_steps(), flags=re.S))
        return feb

    def test_the_record_and_the_gradient_functions_refuse_the_same(self):
        """`run_refusals`, which the record asks, against `run_gradient` and
        `parameter_gradient` on the States of the run: the first reason of the
        one is the error of the other, and none means a gradient."""
        from febio_warp.analysis.steps import build_system, run
        from febio_warp.sensitivity.adjoint import parameter_gradient
        from febio_warp.sensitivity.over_steps import run_gradient, run_refusals

        for case, why in (
            ("bk_rigid_lid_joint", "dependent entries"),
            ("bk_rigid_lid_released", "dependent entries"),
            ("bk_linear_constraint_set", "its history is not kept"),
            ("bk_hgo_three_field", "augmented Lagrangian"),
            ("te_blocks", "gradients through this term are not built"),
            ("bk_node_distance", "its history is not kept"),
            ("bk_two_step_fix", None),
            ("bk_initial_velocity", None),
        ):
            with self.subTest(case):
                system = build_system(read_feb(str(RETRY.with_name(f"{case}.feb"))), device=DEVICE)
                refused = run_refusals(system)
                _, states = run(system, keep_states=True)
                seed = np.where(system.fields.free, 1.0, 0.0)
                raised = {}
                # A State of a dynamic step is for `run_gradient` only.
                dynamic = system.time_integration is not None
                for name, gradient in (
                    ("one state", lambda: parameter_gradient(system, states[-1], seed, "direct")),
                    ("run", lambda: run_gradient(system, states, {-1: seed}, linear_solver="direct")),
                )[dynamic:]:
                    try:
                        gradient()
                    except NotImplementedError as err:
                        raised[name] = str(err)
                    except ValueError as err:
                        self.assertIn("parameter_gradient", str(err))  # a static run is left to it
                if why is None:
                    self.assertEqual((refused, raised), ([], {}))
                else:
                    self.assertTrue(any(why in text for text in refused), refused)
                    self.assertTrue(set(refused) & set(raised.values()), (refused, raised))
        # What the record of such a run says.
        feb = RETRY.with_name("bk_linear_constraint_set.feb")
        _, record = self.run_file("constrained", feb=feb)
        self.assertEqual(record["gradients"], "refused")
        self.assertIn("its history is not kept", " ".join(record["gradients_refused_because"]))

    def test_contact_with_the_weights_of_4_13(self):
        """Refused by the gradient functions at a State with pairs only
        (tests/test_gradient_refusals.py), so known when the run is over."""
        feb = RETRY.with_name("sh_self_contact_fold.feb")
        _, record = self.run_file("weights", '[choices]\ncontact = "febio-4.13"\n', feb)
        self.assertEqual(record["gradients"], "refused")
        self.assertIn('gradients through contact="febio-4.13" are not built', record["gradients_refused_because"][0])
        _, record = self.run_file("weights_dev", '[choices]\ncontact = "febio-dev"\n', feb)
        self.assertNotIn("4.13", "".join(record["gradients_refused_because"]))

    def test_the_tolerances_of_a_step_the_start_has_passed(self):
        """Step 1 (dtol 1e-8) is behind the start; steps 2 and 3 ask 0.01."""
        self.run_file("first", "dump = 1\n[control]\nlast_step = 1\n")
        text = 'restart = "first.dump.npz"\noutput = "{}.xplt"\n[control]\ndtol = {}\n'
        _, record = self.run_file("passed", text.format("passed", 0.005))
        self.assertEqual((record["gradients"], record["gradients_refused_because"]), ("allowed", []))
        _, record = self.run_file("passed2", text.format("passed2", 0.05))
        self.assertEqual([w[:7] for w in record["gradients_refused_because"]], ["step 2:", "step 3:"])

    def test_the_states_kept_are_in_the_record(self):
        """Of a run that completes, one that fails and one with no State at
        one of the times, which ends with an exit code of its own and has its record."""
        from febio_warp.assembly.system import SolveError

        for name, feb, times, fails, code in (
            ("kept", None, "[1.0, 1.1]", None, 0),
            ("kept_jump", self.jump, "[1.0, 1.1]", SolveError, None),
            ("kept_none", None, "[1.0, 1.105]", None, FILE_MISSING),
        ):
            with self.subTest(name):
                ran = command(["run", self.write(name, f"keep = {times}\n", feb)], fails=fails)
                self.assertEqual(ran.code, code, ran.text)
                record = self.record(name)
                expected = {
                    t: {"path": path.name, "sha256": sha256(path)}
                    for t, path in (
                        ("1", self.dir / f"{name}_state_t1.npz"),
                        ("1.1", self.dir / f"{name}_state_t1.1.npz"),
                    )
                    if name == "kept" or t == "1"
                }
                self.assertEqual(record["kept"], expected)
                self.assertEqual(record["completed"], fails is None)

    def test_a_looser_tolerance_of_a_step_table_or_a_flag(self):
        """Held against the input as read, not as [step.N] or a flag left it."""
        _, record = self.run_file("table", "[step.2]\ndtol = 0.05\n")
        self.assertEqual(len(record["gradients_refused_because"]), 1)
        self.assertIn("step 2: dtol 0.05 is above the input's 0.01", record["gradients_refused_because"][0])
        _, record = self.run_file("flag", options=["--dtol", "0.005"])
        self.assertEqual(len(record["gradients_refused_because"]), 1)
        self.assertIn("step 1: dtol 0.005 is above the input's 1e-08", record["gradients_refused_because"][0])
        self.assertEqual(record["settings"]["written"]["options"], {"dtol": 0.005})
        with self.assertRaisesRegex(SystemExit, "step 2: dtol 0.05 is above"):
            Sweep.grad(self, "table_sweep", "[step.2]\ndtol = 0.05\n")

    def test_a_first_step_the_run_does_not_take(self):
        """dtmax below the step size: the size recorded is the one taken."""
        ran, record = self.run_file("short", "[control]\ndtmax = 0.005\nlast_step = 2\n")
        self.assertAlmostEqual(min(t for t, _ in ran.states if t > 1.0 + 1e-9), 1.005)
        self.assertAlmostEqual(record["settings"]["run"]["steps"]["2"]["first_step"], 0.005)

    def test_a_plot_file_of_another_run_is_not_named(self):
        """A run that fails at once has no states and writes no plot file:
        the one in its place is an earlier run's."""
        from febio_warp.assembly.system import SolveError

        self.run_file("first", feb=self.jump, fails=SolveError)
        stale = self.dir / "stale.xplt"
        stale.write_bytes(b"an earlier run's")
        _, record = self.run_file(
            "stale", 'restart = "first.failed.npz"\noutput = "stale.xplt"\n', feb=self.jump, fails=SolveError
        )
        self.assertEqual(stale.read_bytes(), b"an earlier run's")
        self.assertIsNone(record["output"])
        self.assertFalse(record["completed"])
        self.assertGreater(record["seconds"], 0.0)

    def test_an_error_after_the_run_leaves_its_record(self):
        """The plot file, then the comparison with a reference, cannot be
        written or made: a completed run in the record, and not the older
        record that was there."""
        from febio_warp import io as febio_io
        from febio_warp import runfile

        older = self.dir / "after.run.json"
        for text, module, name, wrote in (
            ("", febio_io, "write_xplt", False),
            (f'reference = "{self.feb.name}"\n', runfile, "compare_plot_files", True),
        ):
            older.write_text('{"older": true}')
            with mock.patch.object(module, name, side_effect=OSError("no space")):
                _, record = self.run_file("after", text, fails=OSError)
            self.assertNotIn("older", record)
            self.assertTrue(record["completed"])
            self.assertEqual(len(record["counts"]), 3)
            self.assertGreater(record["seconds"], 0.0)
            self.assertEqual(record["output"] is not None, wrote, name)

    def test_a_run_that_is_killed_leaves_no_older_record(self):
        """What is there while the run goes on: not completed, no failure."""
        import febio_warp.__main__ as command_line
        from febio_warp.assembly.system import SolveError

        (self.dir / "killed.run.json").write_text('{"older": true}')
        with mock.patch.object(command_line, "write_partial"):  # as a kill, which writes nothing
            _, record = self.run_file("killed", feb=self.jump, fails=SolveError)
        self.assertEqual((record["completed"], record["failed"], record["output"]), (False, None, None))
        self.assertEqual(record["gradients_refused_because"], ["the run did not complete"])

    def test_a_record_that_cannot_be_written_at_the_end(self):
        """Said, with the exit code of a file that is missing; the plot file is written."""
        from febio_warp.run_record import RunRecord

        real = RunRecord.make

        def make(record, results=None, error=None, failed_state=None):
            if results is not None:
                raise OSError("no space")
            return real(record)

        with mock.patch.object(RunRecord, "make", make):
            ran = command(["run", self.write("unwritten")])
        self.assertEqual(ran.code, FILE_MISSING)
        self.assertIn("no record: OSError('no space')", ran.text)
        self.assertTrue((self.dir / "unwritten.xplt").is_file())

    def test_the_error_goes_on_where_the_record_cannot_be_written(self):
        from febio_warp.assembly.system import SolveError
        from febio_warp.run_record import RunRecord

        real = RunRecord.make

        def make(record, results=None, error=None, failed_state=None):
            if error is not None:
                raise OSError("no space")
            return real(record, results, error, failed_state)

        with mock.patch.object(RunRecord, "make", make):
            ran = command(["run", self.write("full", feb=self.jump)], fails=SolveError)
        self.assertIn("no record: OSError('no space')", ran.text)
        self.assertFalse(self.record("full")["completed"])  # the one of its start

    def test_an_input_by_itself_has_none(self):
        out = self.dir / "alone.xplt"
        ran = command(["run", RETRY, "-o", out, "--device", DEVICE])
        self.assertEqual(ran.code, 0, ran.text)
        self.assertTrue(out.is_file())
        self.assertFalse((self.dir / "alone.run.json").exists())
        self.assertNotIn("run.json", ran.text)

    def test_a_block_of_a_caller(self):
        self.run_file("block", "[control]\nlast_step = 1\n")
        path = self.dir / "block.run.json"
        before = self.record("block")
        add_block(path, "mine", {"bar": 0.1})
        self.assertEqual(self.record("block"), {**before, "mine": {"bar": 0.1}})
        for name in ("mine", "counts"):
            with self.assertRaisesRegex(ValueError, "another name"):
                add_block(path, name, 1)

    def test_two_steps_of_one_id(self):
        """Each has its values, so that a tolerance loosened in the first of them is seen."""
        model = read_feb(str(self.feb))
        model.steps[1].id = 3
        before = step_values(model)
        self.assertEqual(list(before), [1, 3, "3 (place 3)"])
        model.steps[1].control.child("solver").set("dtol", 0.05)
        self.assertRegex("".join(gradient_refusals(before=before, as_run=step_values(model))), "^step 3: dtol")
        del model.steps[2]  # `last_step`
        self.assertEqual(list(step_values(model)), [1, 3])

    def test_the_record_of_the_run_before_is_kept(self):
        """Also where that run left no plot file."""
        self.run_file("solo", "dump = 5\n")
        (self.dir / "solo.xplt").unlink()
        (self.dir / "solo.log").unlink()
        ran = command(["run", self.write("solo2", 'restart = "solo.dump.npz"\noutput = "solo.xplt"\n')])
        self.assertEqual((ran.code, ran.arguments), (NOT_RUN, None))
        self.assertIn("the record would be written over the record of the run before", ran.text)

    def test_step_values_of_a_load_curve(self):
        model = read_feb(str(self.feb))
        model.steps[1].control.child("time_stepper").child("dtmax").attrs["lc"] = "1"
        self.assertEqual(step_values(model)[2]["dtmax"], "load curve 1")


class Sweep(Folder):
    """The gradient sweep refuses with the guard's reasons: before the
    forward run what is known then, after it what the time steps say."""

    def grad(self, name, text="", options=()):
        from febio_warp.sensitivity import sweep

        out = self.dir / f"{name}.json"
        sweep.main(
            ["grad", str(self.write(name, text)), str(out), "--output", "Top", "--parameter", "Part1.", *options]
        )
        return json.loads(out.read_text())

    def refused(self, name, text="", options=(), forward=False):
        from febio_warp.sensitivity import sweep

        real, ran = sweep.run, []

        def run(*args, **kwargs):
            ran.append(1)
            return real(*args, **kwargs)

        reverse = mock.Mock(side_effect=AssertionError("the reverse sweep ran"))
        with (
            mock.patch.object(sweep, "run", run),
            mock.patch.object(sweep, "run_gradient", reverse),
            self.assertRaises(SystemExit) as caught,
        ):
            self.grad(name, text, options)
        self.assertEqual(bool(ran), forward)
        return str(caught.exception)

    def test_refused_before_the_forward_run(self):
        self.assertIn("step 1: dtol 0.001 is above the input's 1e-08", self.refused("tol", options=["--tol", "1e-3"]))
        self.assertIn("FP32 factors", self.refused("fp32", 'linear_preset = "fp32-refine1"\n'))
        self.assertIn('"cg" is not one of the direct solvers', self.refused("cg", 'linear_solver = "cg"\n'))

    def test_what_is_held_is_said(self):
        """As the record's "partial" (`held_fixed`)."""
        from febio_warp.sensitivity import sweep

        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(self.grad("whole")["held fixed"], [])
            self.assertNotIn("partial", out.getvalue())
            with mock.patch.object(sweep, "held_fixed", return_value=["anchors", "multipliers"]):
                self.assertEqual(self.grad("held")["held fixed"], ["anchors", "multipliers"])
        self.assertIn("a partial gradient: held fixed as the run found them: anchors, multipliers", out.getvalue())

    def test_a_restart_of_the_run_file_is_not_used(self):
        """The sweep runs from time zero: said, and no reason to refuse."""
        info = {}
        with contextlib.redirect_stdout(io.StringIO()) as out:
            for name, text in (("without", ""), ("with", 'restart = "none.failed.npz"\n')):
                info[name] = self.grad(name, text, ["--choice", "nonlinear=newton"])
        self.assertIn("runs from time zero: restart", out.getvalue())
        self.assertEqual(info["with"]["time steps"], info["without"]["time steps"])

    def test_a_size_from_an_iteration_count(self):
        said = self.refused("grow", "[control]\ndtmax = 0.05\n", ["--keep-steppers"], forward=True)
        self.assertIn("step 2: ", said)
        self.assertIn("taken from an iteration count", said)

    def test_the_inputs_steppers_at_dtmax_are_allowed(self):
        """The same time steps with the steppers kept and removed: the same gradient."""
        kept = self.grad("kept", options=["--tol", "1e-12", "--keep-steppers", "--choice", "nonlinear=newton"])
        fixed = self.grad("fixed", options=["--tol", "1e-12", "--choice", "nonlinear=newton"])
        self.assertEqual((kept["time steps"], fixed["time steps"]), (45, 45))
        a, b = (np.concatenate(list(info["gradients"]["Top"].values())) for info in (kept, fixed))
        self.assertGreater(np.abs(b).max(), 0.0)
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-9 * np.abs(b).max())

    def test_differences_are_not_refused(self):
        from febio_warp.sensitivity import sweep

        out = self.dir / "fd.json"
        sweep.main(["fd", str(self.write("fd")), str(out), "--output", "Top", "--tol", "1e-3"])
        self.assertTrue(json.loads(out.read_text())["J"]["Top"] > 0.0)


if __name__ == "__main__":
    unittest.main()
