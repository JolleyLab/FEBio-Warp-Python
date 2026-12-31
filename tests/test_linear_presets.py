# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The linear presets (analysis/choices.py, LINEAR_PRESETS): named sets of
the linear solve, beside the physics preset.

    expand      each name gives its six settings, as a new dict, each with
                cuDSS's own pivoting ("AUTO") and the general type
                (symmetric False) but those named symmetric; "fp64" is
                "auto", which runs on a CPU; an old name gives its new
                one's; an unknown name is refused
    info        each preset has a status of three and a use, outside its keys
    registered  register_linear_preset: a base and keys over it, under a
                name of its own, checked; usable on the command line, in a
                run file and by expand, and named with what it stands for
    precedence  the physics preset < the linear preset < a setting given by
                itself; a precision given over a preset brings its own
                refinement; without a preset a run is as before
    refused     a cuDSS preset on a CPU run, a preset beside
                nonlinear="reuse", FP32 factors with a solver that is not
                cuDSS, run arguments other than the preset's
    run file    the key `linear_preset`, checked; `linear_solver` not given
                is None, so a preset can supply it
    command     --linear-preset and --linear-solver, the command line over
                the run file, and the one line every run logs
    registered  a solver added by name (warp_linear.register): the line
                names the precision it declares, or says it is its own, not
                the run's; its drop_fallen_back() is called at a run's start
"""

import contextlib
import io
import pathlib
import tempfile
import unittest
from unittest import mock

import warp as wp
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401

from febio_warp.__main__ import main
from febio_warp.analysis import choices
from febio_warp.analysis.choices import (
    DEFAULTS,
    LINEAR_KEYS,
    LINEAR_OPTIONAL_KEYS,
    LINEAR_PRESET_ALIASES,
    LINEAR_PRESET_INFO,
    LINEAR_PRESET_STATUSES,
    LINEAR_PRESETS,
    LinearSettings,
    _unregister_linear_preset,
    expand,
    linear_line,
    linear_preset_names,
    linear_settings,
    register_linear_preset,
    registered_linear_presets,
)
from febio_warp.analysis.steps import build_system, run
from febio_warp.io import read_feb
from febio_warp.runfile import RunFileError, load
from febio_warp.solvers.linear import cudss, warp_linear

ROOT = pathlib.Path(__file__).resolve().parents[1]
PRESSURE = ROOT / "references" / "single_element" / "hex8_pressure.feb"
wp.config.quiet = True
#: The keys a preset leaves unset unless it lists them: None in `expand`.
UNSET = dict.fromkeys(LINEAR_OPTIONAL_KEYS)


def call(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main(argv)
    return code, out.getvalue()


def lines_of(text, start=("linear preset:", "linear solve:")):
    return [line for line in text.splitlines() if line.startswith(start)]


def has_cudss_here() -> bool:
    return wp.get_device(DEVICE).is_cuda and warp_linear.cudss_installed()


class Expand(unittest.TestCase):
    def test_the_table(self):
        self.assertEqual(
            list(LINEAR_PRESETS),
            [
                "fp64",
                "fp64-lazy",
                "fp64-lazy-symmetric",
                "fp32-refine1",
                "fp32-auto",
                "fp32-stagnation-symmetric",
                "fp32-refine0-gated",
                "fp32-refine0-gated-symmetric",
            ],
        )
        self.assertEqual(
            expand("fp64"),
            {
                "linear_solver": "auto",
                "contact_pattern": "pairs",
                "factor_dtype": "float64",
                "refine": 0,
                "pivot": "AUTO",
                "symmetric": False,
                **UNSET,
            },
        )
        self.assertEqual(
            expand("fp64-lazy"),
            {
                "linear_solver": "cudss-lazy",
                "contact_pattern": "neighbours",
                "factor_dtype": "float64",
                "refine": 0,
                "pivot": "AUTO",
                "symmetric": False,
                **UNSET,
            },
        )
        self.assertEqual(expand("fp64-lazy-symmetric"), {**expand("fp64-lazy"), "symmetric": True})
        self.assertEqual(
            expand("fp32-refine1"),
            {
                "linear_solver": "cudss-lazy",
                "contact_pattern": "neighbours",
                "factor_dtype": "float32",
                "refine": 1,
                "pivot": "AUTO",
                "symmetric": False,
                **UNSET,
            },
        )
        self.assertEqual(
            expand("fp32-auto"),
            {
                "linear_solver": "cudss-lazy",
                "contact_pattern": "neighbours",
                "factor_dtype": "float32",
                "refine": "auto",
                "pivot": "AUTO",
                "symmetric": False,
                **UNSET,
            },
        )
        self.assertEqual(
            expand("fp32-stagnation-symmetric"),
            {
                "linear_solver": "cudss-lazy",
                "contact_pattern": "neighbours",
                "factor_dtype": "float32",
                "refine": "stagnation",
                "pivot": "AUTO",
                "symmetric": True,
                **UNSET,
            },
        )
        self.assertEqual(
            expand("fp32-refine0-gated"),
            {
                "linear_solver": "cudss-lazy",
                "contact_pattern": "neighbours",
                "factor_dtype": "float32",
                "refine": 0,
                "pivot": "AUTO",
                "symmetric": False,
                "analysis_gate": 0.1,
                "pattern_pad": "keep_last",
                "stagnation_fp64_after": None,
                "nd_nlevels": None,
                "constrained_rows": None,
            },
        )
        self.assertEqual(expand("fp32-refine0-gated-symmetric"), {**expand("fp32-refine0-gated"), "symmetric": True})
        for name in LINEAR_PRESETS:
            self.assertEqual(tuple(expand(name)), LINEAR_KEYS)

    def test_the_old_names(self):
        """An old name expands to exactly its new one's settings, and is
        accepted where a name is; the table names each old one once."""
        self.assertEqual(
            LINEAR_PRESET_ALIASES,
            {
                "fp32-copy-fp64-refine": "fp32-refine1",
                "fp32-copy-fp64-auto": "fp32-auto",
                "fp32-copy-fp64-stagnation-symmetric": "fp32-stagnation-symmetric",
            },
        )
        for old, new in LINEAR_PRESET_ALIASES.items():
            with self.subTest(old=old):
                self.assertEqual(expand(old), expand(new))
                self.assertIn(old, linear_preset_names())
                self.assertNotIn(old, LINEAR_PRESETS)
                self.assertEqual(linear_settings(old).run_arguments(), linear_settings(new).run_arguments())

    def test_status_and_use(self):
        """Every preset has a status of the three and a use, outside its
        keys; fp64 is the default, the FP32 ones are exploration only."""
        self.assertEqual(list(LINEAR_PRESET_INFO), list(LINEAR_PRESETS))
        for name, info in LINEAR_PRESET_INFO.items():
            with self.subTest(name=name):
                self.assertIn(info.status, LINEAR_PRESET_STATUSES)
                self.assertTrue(info.when)
                self.assertEqual(info.status == "exploration only", name.startswith("fp32"))
                # The rule a registered preset is held to holds for the built-in ones.
                if choices._exploration_only(LINEAR_PRESETS[name]):
                    self.assertEqual(info.status, "exploration only")
        self.assertEqual(LINEAR_PRESET_INFO["fp64"].status, "default")
        self.assertEqual(LINEAR_PRESET_INFO["fp64-lazy-symmetric"].status, "supported")

    def test_the_exploration_keys_are_inert_unless_listed(self):
        """A preset that does not list analysis_gate, pattern_pad or
        stagnation_fp64_after leaves them None, and a run takes None as the
        defaults: gate 0 and "none" (the lazy rule, exact) and the module's
        count; the line says nothing of them, and the key of a kept solver
        is that of a run that never names them."""
        for name in LINEAR_PRESETS:
            settings = linear_settings(name)
            for key in LINEAR_OPTIONAL_KEYS:
                if key in LINEAR_PRESETS[name]:
                    continue
                with self.subTest(name=name, key=key):
                    self.assertIsNone(expand(name)[key])
                    self.assertIsNone(settings.run_arguments()[key])
            gate = LINEAR_PRESETS[name].get("analysis_gate")
            pad = LINEAR_PRESETS[name].get("pattern_pad")
            if gate is None and pad is None:
                with self.subTest(name=name):
                    self.assertEqual(cudss.gate_label(), "")
                    self.assertNotIn("gate", linear_line(settings, "cudss-lazy", "float64", 0))
        self.assertEqual(cudss.gate_in_force(), (cudss.ANALYSIS_GATE, cudss.PATTERN_PAD))
        self.assertEqual((cudss.ANALYSIS_GATE, cudss.PATTERN_PAD), (0.0, "none"))
        self.assertEqual(
            linear_line(linear_settings("fp64"), "auto", "float64", 0),
            'linear preset: fp64 \u2192 linear_solver "auto", contact_pattern "pairs", FP64 factors, refine 0 '
            "(overrides: none)",
        )

    def test_a_new_dict(self):
        settings = expand("fp64")
        settings["linear_solver"] = "cudss"
        self.assertEqual(expand("fp64")["linear_solver"], "auto")

    def test_fp64_is_the_solve_without_a_preset(self):
        """fp64 is "auto" (not "cudss", which would refuse a CPU run) and the
        defaults of a run without a preset, once resolved."""
        without = linear_settings(None)
        resolved = cudss.resolve_factor_options(without.factor_dtype, without.refine)
        self.assertEqual(
            {**without.run_arguments(), "contact_pattern": without.contact_pattern, "factor_dtype": resolved[0]}
            | {"refine": resolved[1], "pivot": cudss.pivot_in_force(), "symmetric": cudss.symmetric_in_force()},
            expand("fp64"),
        )

    def test_unknown(self):
        with self.assertRaisesRegex(ValueError, "fp64-lazy"):
            expand("fp16")


class Precedence(unittest.TestCase):
    def test_without_a_preset_as_before(self):
        settings = linear_settings(None, {"linear_solver": None, "refine": None})
        self.assertEqual(settings, LinearSettings(None, "auto", "pairs", None, None, ()))
        # The pattern of the physics preset stays where nothing else is given.
        self.assertEqual(linear_settings(None, contact_pattern="neighbours").contact_pattern, "neighbours")

    def test_the_preset_over_the_physics_preset(self):
        self.assertEqual(linear_settings("fp64-lazy", contact_pattern="pairs").contact_pattern, "neighbours")
        self.assertEqual(linear_settings("fp64", contact_pattern="neighbours").contact_pattern, "pairs")

    def test_a_setting_given_over_the_preset(self):
        settings = linear_settings("fp64-lazy", {"linear_solver": "cudss", "contact_pattern": "pairs"})
        self.assertEqual((settings.linear_solver, settings.contact_pattern), ("cudss", "pairs"))
        self.assertEqual(settings.overrides, (("linear_solver", "cudss"), ("contact_pattern", "pairs")))
        self.assertEqual((settings.factor_dtype, settings.refine), ("float64", 0))
        self.assertEqual(linear_settings("fp64-lazy").overrides, ())

    def test_a_precision_brings_its_refinement(self):
        """FP32 over fp64-lazy refines once (not the preset's 0); FP64 over
        the FP32 preset does not refine (not its 1); a refinement given is kept."""
        up = linear_settings("fp64-lazy", {"factor_dtype": "float32"})
        self.assertEqual((up.factor_dtype, up.refine), ("float32", None))
        self.assertEqual(cudss.resolve_factor_options(up.factor_dtype, up.refine), ("float32", 1))
        down = linear_settings("fp32-refine1", {"factor_dtype": "float64"})
        self.assertEqual(cudss.resolve_factor_options(down.factor_dtype, down.refine), ("float64", 0))
        kept = linear_settings("fp64-lazy", {"factor_dtype": "float32", "refine": 0})
        self.assertEqual((kept.factor_dtype, kept.refine), ("float32", 0))
        only = linear_settings("fp32-refine1", {"refine": 0})
        self.assertEqual((only.factor_dtype, only.refine), ("float32", 0))

    def test_a_pivoting_given_over_the_preset(self):
        """pivot is given by itself over any preset, named among the
        overrides, and passed to run; without one it is None (not given)."""
        settings = linear_settings("fp64-lazy", {"pivot": "NONE"})
        self.assertEqual(settings.pivot, "NONE")
        self.assertEqual(settings.overrides, (("pivot", "NONE"),))
        self.assertEqual(settings.run_arguments()["pivot"], "NONE")
        self.assertEqual(linear_settings("fp64-lazy").pivot, "AUTO")
        self.assertIsNone(linear_settings(None).pivot)
        self.assertEqual(linear_settings(None, {"pivot": "NONE"}).run_arguments()["pivot"], "NONE")

    def test_the_symmetric_type_given_over_the_preset(self):
        """symmetric is given by itself over any preset, named among the
        overrides, and passed to run; every preset but those named
        symmetric has False; without a
        preset it is None (not given)."""
        settings = linear_settings("fp32-refine1", {"symmetric": True})
        self.assertIs(settings.symmetric, True)
        self.assertEqual(settings.overrides, (("symmetric", True),))
        self.assertIs(settings.run_arguments()["symmetric"], True)
        for name in LINEAR_PRESETS:
            self.assertIs(linear_settings(name).symmetric, name.endswith("-symmetric"))
        self.assertIsNone(linear_settings(None).symmetric)
        self.assertIs(linear_settings(None, {"symmetric": True}).run_arguments()["symmetric"], True)

    def test_refused(self):
        with self.assertRaisesRegex(ValueError, "symmetric is 'yes'; it is true or false"):
            linear_settings("fp64", {"symmetric": "yes"})
        with self.assertRaisesRegex(ValueError, "pivot is 'PIVOT_NONE'; it is one of AUTO, NONE"):
            linear_settings("fp64", {"pivot": "PIVOT_NONE"})
        with self.assertRaisesRegex(ValueError, "not settings of the linear solve"):
            linear_settings("fp64", {"solver": "cudss"})
        with self.assertRaisesRegex(ValueError, "contact_pattern must be one of"):
            linear_settings("fp64", {"contact_pattern": "union"})
        with self.assertRaises(ValueError):
            linear_settings("fp16")


class Refused(unittest.TestCase):
    def test_a_preset_beside_reuse(self):
        """nonlinear="reuse" solves with "cudss-reuse" whatever is asked: a
        preset beside it is refused, unless "cudss-reuse" is given over it;
        without a preset the run is as before."""
        for name in LINEAR_PRESETS:
            with self.assertRaisesRegex(ValueError, 'nonlinear="reuse"'):
                linear_settings(name).check("reuse")
            linear_settings(name).check("newton")
            linear_settings(name, {"linear_solver": "cudss-reuse"}).check("reuse")
        linear_settings(None).check("reuse")

    def test_a_preset_beside_reuse_in_run(self):
        system = build_system(read_feb(PRESSURE), device=DEVICE, nonlinear="reuse")
        system.linear_settings = linear_settings("fp64")
        with self.assertRaisesRegex(ValueError, 'nonlinear="reuse"'):
            run(system, **system.linear_settings.run_arguments())

    def test_a_preset_beside_reuse_on_the_command_line(self):
        code, text = call(
            ["run", str(PRESSURE), "--device", DEVICE, "--nonlinear", "reuse", "--linear-preset", "fp64"]
            + ["-o", str(pathlib.Path(self.tmp.name) / "p.xplt")]
        )
        self.assertEqual(code, 2, text)
        self.assertIn('nonlinear="reuse" solves with the linear solver "cudss-reuse"', text)
        self.assertEqual(lines_of(text), [], "refused before the run")

    def test_fp32_with_a_solver_that_is_not_cudss(self):
        for method in ("direct", "cg", "mine"):
            with self.assertRaisesRegex(ValueError, "choices of the cuDSS linear solvers"):
                warp_linear.check_cudss_factors(method, "float32", 1)
        code, text = call(
            ["run", str(PRESSURE), "--device", DEVICE, "--linear-preset", "fp32-refine1"]
            + ["--linear-solver", "direct", "-o", str(pathlib.Path(self.tmp.name) / "p.xplt")]
        )
        self.assertEqual(code, 2)
        self.assertIn("choices of the cuDSS linear solvers", text)

    def test_a_cudss_preset_on_a_cpu_run(self):
        """On the CPU device, cuDSS installed or not, before the run."""
        for name in ("fp64-lazy", "fp64-lazy-symmetric", "fp32-refine1"):
            code, text = call(
                ["run", str(PRESSURE), "--device", "cpu", "--linear-preset", name]
                + ["-o", str(pathlib.Path(self.tmp.name) / "p.xplt")]
            )
            self.assertEqual(code, 2, text)
            # The prefix of both messages: not installed (the dev extra alone),
            # and installed on a device that is not CUDA.
            self.assertIn('the "cudss" linear solver', text)
            self.assertEqual(lines_of(text), [], "refused before the run")

    def test_a_cudss_preset_where_cudss_is_not_installed(self):
        missing = cudss.CudssUnavailable("cuDSS is not installed")
        with mock.patch.object(cudss, "check_installed", side_effect=missing):
            code, text = call(
                ["run", str(PRESSURE), "--device", DEVICE, "--linear-preset", "fp64-lazy"]
                + ["-o", str(pathlib.Path(self.tmp.name) / "p.xplt")]
            )
        self.assertEqual(code, 2)
        self.assertIn("cuDSS is not installed", text)

    def test_no_pivoting_with_a_solver_that_is_not_cudss(self):
        system = build_system(read_feb(PRESSURE), device=DEVICE)
        with self.assertRaisesRegex(ValueError, "pivot='NONE' is a choice of the cuDSS linear solvers"):
            run(system, linear_solver="direct", pivot="NONE")
        with self.assertRaisesRegex(ValueError, "pivot is 'none'"):
            run(system, linear_solver="direct", pivot="none")
        code, text = call(["run", str(PRESSURE), "--device", DEVICE, "--linear-solver", "direct", "--pivot", "NONE"])
        self.assertEqual(code, 2)
        self.assertIn("pivot='NONE' is a choice of the cuDSS linear solvers", text)
        code, text = call(["run", str(PRESSURE), "--device", DEVICE, "--pivot", "SOME"])
        self.assertEqual(code, 2)
        self.assertIn("pivot is 'SOME'; it is one of AUTO, NONE", text)

    def test_the_symmetric_type_with_a_solver_that_is_not_cudss(self):
        system = build_system(read_feb(PRESSURE), device=DEVICE)
        with self.assertRaisesRegex(ValueError, r"symmetric=True \(LDL\^T\) is a choice of the cuDSS linear solvers"):
            run(system, linear_solver="direct", symmetric=True)
        code, text = call(["run", str(PRESSURE), "--device", DEVICE, "--linear-solver", "direct", "--symmetric"])
        self.assertEqual(code, 2)
        self.assertIn("symmetric=True (LDL^T) is a choice of the cuDSS linear solvers", text)

    def test_run_arguments_other_than_the_preset(self):
        system = build_system(read_feb(PRESSURE), device=DEVICE)
        system.linear_settings = linear_settings("fp64")
        with self.assertRaisesRegex(ValueError, "system.linear_settings"):
            run(system, linear_solver="direct", factor_dtype="float64", refine=0)
        system.linear_settings = linear_settings("fp64-lazy")
        with self.assertRaisesRegex(ValueError, 'contact_pattern "pairs"'):
            run(system, **system.linear_settings.run_arguments())

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)


class RunFile(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write(self, body: str) -> pathlib.Path:
        path = pathlib.Path(self.tmp.name) / "r.toml"
        path.write_text(f'input = "{PRESSURE.as_posix()}"\noutput = "out/r.xplt"\n{body}')
        return path

    def test_the_key(self):
        run_file = load(self.write('linear_preset = "fp64-lazy"\n'))
        self.assertEqual((run_file.linear_preset, run_file.linear_solver), ("fp64-lazy", None))
        self.assertEqual((load(self.write("")).linear_preset, load(self.write("")).linear_solver), (None, None))

    def test_the_pivot_key(self):
        self.assertEqual(load(self.write('pivot = "NONE"\n')).pivot, "NONE")
        self.assertIsNone(load(self.write("")).pivot)
        with self.assertRaisesRegex(RunFileError, "pivot is 'off'; it is one of AUTO, NONE"):
            load(self.write('pivot = "off"\n'))

    def test_the_symmetric_key(self):
        """symmetric: read when given, None when not, a bool only; refused
        at load beside a linear solver that is not cuDSS, which the run
        would refuse; the command line's --no-symmetric comes over the run
        file's true."""
        self.assertIs(load(self.write("symmetric = true\n")).symmetric, True)
        self.assertIsNone(load(self.write("")).symmetric)
        with self.assertRaisesRegex(RunFileError, "symmetric must be true or false"):
            load(self.write('symmetric = "yes"\n'))
        with self.assertRaisesRegex(RunFileError, "symmetric=True .* is a choice of the cuDSS linear solvers"):
            load(self.write('symmetric = true\nlinear_solver = "direct"\n'))
        path = self.write("symmetric = true\n")
        code, text = call(["run", str(path), "--device", DEVICE, "--linear-solver", "direct"])
        self.assertEqual(code, 2)
        self.assertIn("symmetric=True (LDL^T) is a choice of the cuDSS linear solvers", text)
        code, text = call(["run", str(path), "--device", DEVICE, "--linear-solver", "direct", "--no-symmetric"])
        self.assertEqual(code, 0, text)
        self.assertEqual(
            lines_of(text),
            [
                'linear solve: linear_solver "direct", contact_pattern "pairs", FP64 factors, refine 0 (no linear preset)'
            ],
        )

    def test_refused(self):
        with self.assertRaisesRegex(RunFileError, "linear_preset 'fp16' is not one of"):
            load(self.write('linear_preset = "fp16"\n'))
        with self.assertRaisesRegex(RunFileError, "linear_preset must be a string"):
            load(self.write("linear_preset = 1\n"))

    def test_the_command_line_over_the_run_file(self):
        """The run file's preset gives way to the command line's; its
        linear_solver and [choices] contact_pattern, given by themselves,
        come over either preset; the command line's --linear-solver over
        the run file's."""
        path = self.write(
            'linear_preset = "fp64-lazy"\nlinear_solver = "direct"\n[choices]\ncontact_pattern = "pairs"\n'
        )
        code, text = call(["run", str(path), "--device", DEVICE, "--linear-preset", "fp64"])
        self.assertEqual(code, 0, text)
        self.assertEqual(
            lines_of(text),
            [
                'linear preset: fp64 \u2192 linear_solver "direct", contact_pattern "pairs", FP64 factors, refine 0 '
                '(overrides: linear_solver "direct", contact_pattern "pairs")'
            ],
        )
        code, text = call(["run", str(path), "--device", DEVICE, "--linear-preset", "fp64", "--linear-solver", "auto"])
        self.assertEqual(code, 0, text)
        resolved = warp_linear.resolve("auto", DEVICE, warn=False)
        self.assertEqual(
            lines_of(text),
            [
                f'linear preset: fp64 \u2192 linear_solver "auto" ("{resolved}" in use), contact_pattern "pairs", '
                'FP64 factors, refine 0 (overrides: linear_solver "auto", contact_pattern "pairs")'
            ],
        )


class CommandLine(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = str(pathlib.Path(self.tmp.name) / "p.xplt")

    def test_no_preset_says_so(self):
        """A run without a preset logs the line too, with the solver "auto"
        stands for on its device."""
        code, text = call(["run", str(PRESSURE), "--device", DEVICE, "-o", self.out])
        self.assertEqual(code, 0, text)
        resolved = warp_linear.resolve("auto", DEVICE, warn=False)
        self.assertEqual(
            lines_of(text),
            [
                f'linear solve: linear_solver "auto" ("{resolved}" in use), contact_pattern "pairs", FP64 factors, '
                "refine 0 (no linear preset)"
            ],
        )

    def test_linear_solver_flag(self):
        code, text = call(["run", str(PRESSURE), "--device", DEVICE, "--linear-solver", "direct", "-o", self.out])
        self.assertEqual(code, 0, text)
        self.assertEqual(
            lines_of(text),
            [
                'linear solve: linear_solver "direct", contact_pattern "pairs", FP64 factors, refine 0 (no linear preset)'
            ],
        )
        code, text = call(["run", str(PRESSURE), "--device", DEVICE, "--linear-solver", "bogus", "-o", self.out])
        self.assertEqual(code, 2)
        self.assertIn("linear_solver 'bogus' is not one of", text)

    def test_the_physics_preset_beside(self):
        """--preset febio_warp and a linear preset: each sets its own."""
        code, text = call(
            ["run", str(PRESSURE), "--device", DEVICE, "--preset", "febio_warp", "--linear-preset", "fp64"]
            + ["-o", self.out]
        )
        self.assertEqual(code, 0, text)
        self.assertIn("Settings of this run: preset febio_warp.", text)
        self.assertEqual(len(lines_of(text, "linear preset: fp64 \u2192")), 1)

    def test_the_line_on_a_screen_without_its_arrow(self):
        """A standard output whose encoding lacks the arrow of the line (a
        file or a pipe on Windows): the run goes on, and the arrow is printed
        as its escape."""
        screen = io.TextIOWrapper(io.BytesIO(), encoding="ascii")
        with contextlib.redirect_stdout(screen):
            code = main(["run", str(PRESSURE), "--device", DEVICE, "--linear-preset", "fp64", "-o", self.out])
        screen.flush()
        self.assertEqual(code, 0)
        self.assertIn(b"linear preset: fp64 \\u2192 ", screen.buffer.getvalue())

    @unittest.skipUnless(has_cudss_here(), "needs a CUDA device and cuDSS (the gpu extra)")
    def test_cudss_presets_on_the_device(self):
        """fp64-lazy, fp64-lazy-symmetric and fp32-refine1 run, and say so
        (the FP32 one "exploration only"; an old name with its new one), and
        a refinement given over a preset is named among the overrides."""
        for argv, line in (
            (
                ["--linear-preset", "fp64-lazy"],
                'linear preset: fp64-lazy \u2192 linear_solver "cudss-lazy", contact_pattern "neighbours", '
                "FP64 factors, refine 0 (overrides: none)",
            ),
            (
                ["--linear-preset", "fp64-lazy-symmetric"],
                'linear preset: fp64-lazy-symmetric \u2192 linear_solver "cudss-lazy", contact_pattern '
                '"neighbours", FP64 factors, refine 0, symmetric LDL^T (overrides: none)',
            ),
            (
                ["--linear-preset", "fp32-refine1"],
                'linear preset: fp32-refine1, exploration only \u2192 linear_solver "cudss-lazy", contact_pattern '
                '"neighbours", FP32 factors, refine 1 (overrides: none)',
            ),
            (
                ["--linear-preset", "fp32-copy-fp64-refine"],
                "linear preset: fp32-copy-fp64-refine (now fp32-refine1), exploration only \u2192 linear_solver "
                '"cudss-lazy", contact_pattern "neighbours", FP32 factors, refine 1 (overrides: none)',
            ),
            (
                ["--linear-preset", "fp64-lazy", "--factor-dtype", "float32"],
                'linear preset: fp64-lazy \u2192 linear_solver "cudss-lazy", contact_pattern "neighbours", '
                'FP32 factors, refine 1 (overrides: factor_dtype "float32")',
            ),
            (
                ["--linear-preset", "fp64-lazy", "--pivot", "NONE"],
                'linear preset: fp64-lazy \u2192 linear_solver "cudss-lazy", contact_pattern "neighbours", '
                'FP64 factors, refine 0, no pivoting, exploration only (overrides: pivot "NONE")',
            ),
            (
                ["--linear-preset", "fp32-refine1", "--symmetric"],
                'linear preset: fp32-refine1, exploration only \u2192 linear_solver "cudss-lazy", contact_pattern '
                '"neighbours", FP32 factors, refine 1, symmetric LDL^T (overrides: symmetric True)',
            ),
        ):
            with self.subTest(argv=argv):
                code, text = call(["run", str(PRESSURE), "--device", DEVICE, "-o", self.out, *argv])
                self.assertEqual(code, 0, text)
                self.assertEqual(lines_of(text), [line])


class Line(unittest.TestCase):
    def test_text(self):
        self.assertEqual(
            linear_line(linear_settings("fp64-lazy"), "cudss-lazy", "float64", 0),
            'linear preset: fp64-lazy \u2192 linear_solver "cudss-lazy", contact_pattern "neighbours", FP64 factors, '
            "refine 0 (overrides: none)",
        )
        self.assertEqual(
            linear_line(linear_settings("fp64", {"refine": 1, "linear_solver": "cudss"}), "cudss", "float64", 1),
            'linear preset: fp64 \u2192 linear_solver "cudss", contact_pattern "pairs", FP64 factors, refine 1 '
            '(overrides: linear_solver "cudss", refine 1)',
        )
        self.assertEqual(
            linear_line(linear_settings(None, {"pivot": "NONE"}), "cudss", "float64", 0, pivot="NONE"),
            'linear solve: linear_solver "auto" ("cudss" in use), contact_pattern "pairs", FP64 factors, '
            "refine 0, no pivoting, exploration only (no linear preset)",
        )
        self.assertEqual(
            linear_line(linear_settings(None), "cudss", "float32", 1, pivot="GLOBAL_ROW"),
            'linear solve: linear_solver "auto" ("cudss" in use), contact_pattern "pairs", FP32 factors, '
            'refine 1, pivot "GLOBAL_ROW", exploration only (no linear preset)',
        )
        self.assertEqual(
            linear_line(linear_settings(None, {"symmetric": True}), "cudss", "float64", 0, symmetric=True),
            'linear solve: linear_solver "auto" ("cudss" in use), contact_pattern "pairs", FP64 factors, '
            "refine 0, symmetric LDL^T (no linear preset)",
        )
        self.assertEqual(
            linear_line(linear_settings(None), "cudss-reuse", "float64", 0),
            'linear solve: linear_solver "auto" ("cudss-reuse" in use), contact_pattern "pairs", FP64 factors, '
            "refine 0 (no linear preset)",
        )

    def test_a_run_from_python_logs_it(self):
        """run() without linear_settings on the system: the line with "no
        linear preset", the settings it was given."""
        system = build_system(read_feb(PRESSURE), device=DEVICE)
        said = []
        run(system, log=said.append, linear_solver="direct")
        self.assertEqual(
            lines_of("\n".join(str(s) for s in said)),
            [
                'linear solve: linear_solver "direct", contact_pattern "pairs", FP64 factors, refine 0 (no linear preset)'
            ],
        )
        self.assertEqual(DEFAULTS["contact_pattern"], "pairs")


class Registration(unittest.TestCase):
    """register_linear_preset: a package's own preset, a built-in base with
    keys over it, checked when it is registered and usable wherever a name
    is."""

    NAME = "testpkg-direct"

    def register(self, name=NAME, base="fp64", overrides=None, status="supported", when="the tests"):
        register_linear_preset(
            name, base, {"linear_solver": "direct"} if overrides is None else overrides, status=status, when=when
        )
        self.addCleanup(_unregister_linear_preset, name)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = str(pathlib.Path(self.tmp.name) / "p.xplt")

    def test_expands_to_its_base_and_keys(self):
        self.register()
        self.assertEqual(expand(self.NAME), {**expand("fp64"), "linear_solver": "direct"})
        self.assertIn(self.NAME, linear_preset_names())
        self.assertNotIn(self.NAME, LINEAR_PRESETS, "the built-in presets stay as they are")
        settings = linear_settings(self.NAME, {"refine": 0})
        self.assertEqual((settings.linear_solver, settings.overrides), ("direct", (("refine", 0),)))
        # The same content again does nothing; other content is refused.
        self.register()
        with self.assertRaisesRegex(ValueError, 'registered already, as fp64 \\+ linear_solver="direct"'):
            register_linear_preset(self.NAME, "fp64-lazy", status="supported", when="the tests")

    def test_refused(self):
        for args, kwargs, message in (
            (("fp64-direct", "fp64"), {}, "starting with fp32, fp64 are those of the built-in names"),
            (("fp32x", "fp64"), {}, "named <prefix>-<rest>"),
            (("testpkg", "fp64"), {}, "named <prefix>-<rest>"),
            (("testpkg-", "fp64"), {}, "named <prefix>-<rest>"),
            (("fp32-copy-fp64-refine", "fp64"), {}, "starting with fp32, fp64"),
            (("fp64x-a", "fp64"), {}, "starting with fp32, fp64"),
            (("FP64-a", "fp64"), {}, "starting with fp32, fp64"),
            (("fp32_gated-a", "fp64"), {}, "starting with fp32, fp64"),
            (("testpkg-x", "testpkg-y"), {}, "the base of linear preset"),
            (("testpkg-x", "fp64"), {"status": "reported"}, "status is 'reported'; it is one of default"),
            (("testpkg-x", "fp64"), {"when": " "}, "says when to use it"),
            (("testpkg-x", "fp64", {"solver": "cudss"}), {}, "not settings of the linear solve"),
            (("testpkg-x", "fp64", {"pivot": "none"}), {}, "pivot is 'none'"),
            (("testpkg-x", "fp64", {"symmetric": 1}), {}, "symmetric is 1; it is true or false"),
            (("testpkg-x", "fp64", {"contact_pattern": "union"}), {}, "contact_pattern must be one of"),
            (("testpkg-x", "fp64", {"factor_dtype": "float16"}), {}, "factor_dtype is 'float16'"),
            (("testpkg-x", "fp64", {"refine": "auto"}), {}, 'refine "auto" is a choice of FP32 factors'),
        ):
            with self.subTest(args=args, kwargs=kwargs), self.assertRaisesRegex(ValueError, message):
                register_linear_preset(*args, **{"status": "supported", "when": "the tests", **kwargs})
        self.assertNotIn("testpkg-x", linear_preset_names())

    def test_the_line_says_what_it_stands_for(self):
        """ "exploration only" is said once, by the preset's label, not again
        by the pivoting."""
        self.register("testpkg-reported", "fp64-lazy-symmetric", {"pivot": "NONE"}, status="exploration only")
        self.assertEqual(
            linear_line(linear_settings("testpkg-reported"), "cudss-lazy", "float64", 0, pivot="NONE", symmetric=True),
            'linear preset: testpkg-reported = fp64-lazy-symmetric + pivot="NONE", exploration only \u2192 '
            'linear_solver "cudss-lazy", contact_pattern "neighbours", FP64 factors, refine 0, no pivoting, '
            "symmetric LDL^T (overrides: none)",
        )
        line = linear_line(linear_settings("fp32-refine1", {"pivot": "NONE"}), "cudss-lazy", "float32", 1, pivot="NONE")
        self.assertEqual(line.count("exploration only"), 1, line)
        line = linear_line(linear_settings("fp64-lazy", {"pivot": "NONE"}), "cudss-lazy", "float64", 0, pivot="NONE")
        self.assertEqual(line.count("exploration only"), 1, line)

    def test_the_status(self):
        """Not "default"; not above the base's; "exploration only" where the
        keys make it so (FP32 factors, a pivot other than AUTO)."""
        for base, overrides, status, message in (
            ("fp64", {}, "default", 'status "default" is the solve of a run without a preset'),
            ("fp32-refine1", {}, "supported", 'status "supported" is above its base fp32-refine1\'s'),
            ("fp32-refine1", {"factor_dtype": "float64"}, "supported", "is above its base fp32-refine1's"),
            ("fp64-lazy", {"pivot": "NONE"}, "supported", 'make it "exploration only", not "supported"'),
            ("fp64-lazy", {"pivot": "GLOBAL_ROW"}, "supported", 'make it "exploration only"'),
            ("fp64-lazy", {"factor_dtype": "float32"}, "supported", 'make it "exploration only"'),
        ):
            with self.subTest(base=base, overrides=overrides), self.assertRaisesRegex(ValueError, message):
                register_linear_preset("testpkg-x", base, overrides, status=status, when="the tests")
        self.assertNotIn("testpkg-x", linear_preset_names())
        self.register("testpkg-sym", "fp64-lazy", {"symmetric": True}, status="supported")
        self.register("testpkg-lower", "fp64", {"linear_solver": "direct"}, status="exploration only")
        self.register("testpkg-nopivot", "fp64-lazy", {"pivot": "NONE"}, status="exploration only")
        self.register("testpkg-auto", "fp64-lazy", {"pivot": "AUTO"}, status="supported")

    def test_the_gate_keys(self):
        """analysis_gate, pattern_pad and stagnation_fp64_after over a base
        are each checked as given by themselves, and a gate above 0 or the
        "keep_last" padding make the preset "exploration only"."""
        for base, overrides, message in (
            ("fp64-lazy", {"analysis_gate": -1.0}, "analysis_gate is -1.0; it is a number >= 0"),
            ("fp64-lazy", {"analysis_gate": True}, "analysis_gate is True"),
            ("fp64-lazy", {"pattern_pad": "all"}, "pattern_pad is 'all'; it is one of none, keep_last"),
            ("fp64-lazy", {"stagnation_fp64_after": 0}, "stagnation_fp64_after is 0; it is a whole number >= 1"),
            ("fp64", {"analysis_gate": 0.1}, 'choices of the linear solver "cudss-lazy"'),
            ("fp64-lazy", {"stagnation_fp64_after": 3}, 'a choice of refine "stagnation"'),
        ):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, message):
                register_linear_preset("testpkg-x", base, overrides, status="exploration only", when="the tests")
        for overrides in ({"analysis_gate": 0.1}, {"analysis_gate": 0.1, "pattern_pad": "keep_last"}):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, 'make it "exploration only"'):
                register_linear_preset("testpkg-x", "fp64-lazy", overrides, status="supported", when="the tests")
        self.assertNotIn("testpkg-x", linear_preset_names())
        self.register("testpkg-exact", "fp64-lazy", {"analysis_gate": 0.0, "pattern_pad": "none"}, status="supported")
        # The padding alone adds zero blocks: the tangent still, so not exploration only.
        self.register("testpkg-padded", "fp64-lazy", {"pattern_pad": "keep_last"}, status="supported")
        line = linear_line(linear_settings("testpkg-padded"), "cudss-lazy", "float64", 0, pattern_pad="keep_last")
        self.assertNotIn("exploration only", line)
        self.register("testpkg-gated", "fp64-lazy", {"analysis_gate": 0.1}, status="exploration only")
        self.assertEqual(expand("testpkg-gated"), {**expand("fp64-lazy"), "analysis_gate": 0.1})
        self.register(
            "testpkg-count", "fp32-stagnation-symmetric", {"stagnation_fp64_after": 3}, status="exploration only"
        )
        line = linear_line(linear_settings("testpkg-gated"), "cudss-lazy", "float64", 0, analysis_gate=0.1)
        self.assertEqual(line.count("exploration only"), 1, line)
        self.assertIn("analysis gate 0.1", line)
        line = linear_line(
            linear_settings("fp64-lazy", {"pivot": "NONE", "analysis_gate": 0.1}),
            "cudss-lazy",
            "float64",
            0,
            pivot="NONE",
            analysis_gate=0.1,
        )
        self.assertEqual(line.count("exploration only"), 1, line)

    def test_an_old_name_as_the_base(self):
        self.register("testpkg-old", "fp32-copy-fp64-refine", {}, status="exploration only")
        self.assertEqual(expand("testpkg-old"), expand("fp32-refine1"))
        self.assertEqual(registered_linear_presets()["testpkg-old"].base, "fp32-refine1")

    def test_a_precision_means_what_it_means_by_itself(self):
        """factor_dtype without refine takes the refinement that goes with
        it, as on the command line, not the base's."""
        for base, dtype in (("fp64-lazy", "float32"), ("fp32-refine1", "float64"), ("fp32-auto", "float64")):
            name = f"testpkg-{dtype}-over-{base}"
            self.register(name, base, {"factor_dtype": dtype}, status="exploration only")
            given = linear_settings(base, {"factor_dtype": dtype})
            settings = linear_settings(name)
            with self.subTest(base=base, dtype=dtype):
                self.assertEqual(
                    (settings.factor_dtype, settings.refine),
                    cudss.resolve_factor_options(given.factor_dtype, given.refine),
                )
        self.assertEqual(expand("testpkg-float32-over-fp64-lazy")["refine"], 1)
        self.register("testpkg-kept", "fp64-lazy", {"factor_dtype": "float32", "refine": 0}, status="exploration only")
        self.assertEqual(expand("testpkg-kept")["refine"], 0)

    def test_on_the_command_line_and_in_a_run_file(self):
        """A parser made before the preset is registered takes it: the
        choices are read when the arguments are parsed."""
        import argparse

        from febio_warp.analysis.choices import LINEAR_PRESET_CHOICES

        parser = argparse.ArgumentParser()
        parser.add_argument("--linear-preset", choices=LINEAR_PRESET_CHOICES)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["--linear-preset", self.NAME])
        self.register()
        self.assertEqual(parser.parse_args(["--linear-preset", self.NAME]).linear_preset, self.NAME)
        line = (
            f'linear preset: {self.NAME} = fp64 + linear_solver="direct" \u2192 linear_solver "direct", '
            'contact_pattern "pairs", FP64 factors, refine 0 (overrides: none)'
        )
        code, text = call(["run", str(PRESSURE), "--device", DEVICE, "--linear-preset", self.NAME, "-o", self.out])
        self.assertEqual(code, 0, text)
        self.assertEqual(lines_of(text), [line])
        path = pathlib.Path(self.tmp.name) / "r.toml"
        path.write_text(f'input = "{PRESSURE.as_posix()}"\noutput = "out/r.xplt"\nlinear_preset = "{self.NAME}"\n')
        self.assertEqual(load(path).linear_preset, self.NAME)
        code, text = call(["run", str(path), "--device", DEVICE])
        self.assertEqual(code, 0, text)
        self.assertEqual(lines_of(text), [line])


class _DeclaredFP32(warp_linear.Factors):
    """A stand-in for a registered solver of another precision than the
    run's: it declares FP32 factors with one refinement (it factors with the
    sparse LU of SciPy; what matters is what it declares). The run's own
    settings are FP64 factors, no refinement."""

    factor_dtype, refine = "float32", 1
    dropped = 0

    def __init__(self, A, columns):
        self.lu = warp_linear.sparse_host_factor(A, "sparse")

    def _back_solve(self, b):
        x = self.lu.solve(b.numpy().reshape(-1))
        return wp.array(x.reshape(-1, 3), dtype=wp.vec3d, device=b.device)

    @classmethod
    def drop_fallen_back(cls):
        cls.dropped += 1


class _Undeclared(_DeclaredFP32):
    """A registered solver that declares no precision."""

    factor_dtype = refine = None


class Registered(unittest.TestCase):
    """A solver added by name (warp_linear.register) whose precision is not
    the run's: the line names what it declares (registered_precision), or
    says the precision is its own, never the run's FP64 that does not reach
    it; and a run's start calls its drop_fallen_back()."""

    NAME = "test-declared-fp32"

    def register(self, factory):
        warp_linear.register(self.NAME, factory)
        self.addCleanup(warp_linear.unregister, self.NAME)

    def logged(self, settings=None):
        system = build_system(read_feb(PRESSURE), device=DEVICE)
        system.linear_settings = settings
        said = []
        arguments = settings.run_arguments() if settings else {"linear_solver": self.NAME}
        run(system, log=said.append, **arguments)
        return lines_of("\n".join(str(s) for s in said))

    def test_the_line_names_the_declared_precision(self):
        self.register(_DeclaredFP32)
        self.assertEqual(warp_linear.registered_precision(self.NAME), ("float32", 1))
        self.assertEqual(
            self.logged(),
            [
                f'linear solve: linear_solver "{self.NAME}", contact_pattern "pairs", FP32 factors, refine 1 '
                "(as the registered solver declares) (no linear preset)"
            ],
        )
        self.assertEqual(
            self.logged(linear_settings("fp64", {"linear_solver": self.NAME})),
            [
                f'linear preset: fp64 \u2192 linear_solver "{self.NAME}", contact_pattern "pairs", FP32 factors, '
                f'refine 1 (as the registered solver declares) (overrides: linear_solver "{self.NAME}")'
            ],
        )

    def test_without_a_declaration_the_precision_is_the_solvers_own(self):
        self.register(_Undeclared)
        self.assertIsNone(warp_linear.registered_precision(self.NAME))
        self.assertEqual(
            self.logged(),
            [
                f'linear solve: linear_solver "{self.NAME}", contact_pattern "pairs", '
                "the registered solver's own precision (not declared) (no linear preset)"
            ],
        )

    def test_a_declared_refinement_follows_the_precision_and_bad_ones_are_refused(self):
        factory = mock.Mock(factor_dtype="float32", refine=None)
        self.register(factory)
        self.assertEqual(warp_linear.registered_precision(self.NAME), ("float32", 1))
        for factor_dtype, refine in (("float16", 0), ("float32", -1), ("float32", True), ("float32", "twice")):
            with self.subTest(factor_dtype=factor_dtype, refine=refine):
                factory.factor_dtype, factory.refine = factor_dtype, refine
                with self.assertRaises(ValueError):
                    warp_linear.registered_precision(self.NAME)

    def test_a_run_start_calls_drop_fallen_back(self):
        """The start of a run drops the solvers that fell back to FP64 factors
        under refine="auto" (warp_linear.cudss_factors): the package's own,
        and through drop_fallen_back() those a registered solver keeps."""
        self.register(_DeclaredFP32)
        _DeclaredFP32.dropped = 0
        with warp_linear.cudss_factors():
            pass
        self.assertEqual(_DeclaredFP32.dropped, 1)
        self.logged()
        self.assertEqual(_DeclaredFP32.dropped, 2)


if __name__ == "__main__":
    unittest.main()
