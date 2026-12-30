# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Run files (src/febio_warp/runfile.py): reading and checking one, inputs
of the FEBio model repository, [control], and `febio_warp run` on one."""

import contextlib
import hashlib
import io
import os
import pathlib
import tempfile
import unittest
from unittest import mock

from support import DEVICE, setUpModule, tearDownModule  # noqa: F401

from febio_warp.__main__ import main
from febio_warp.io import read_feb
from febio_warp.runfile import (
    RunFileError,
    apply_control,
    compare_plot_files,
    load,
    matches_sha256,
    resolve_device,
    sha256,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
INPUTS = ROOT / "references" / "small_problems" / "inputs"
RETRY = INPUTS / "bm_retry_one_element.feb"  # one step with a time stepper, dtmax 0.05
PRESSURE = ROOT / "references" / "single_element" / "hex8_pressure.feb"
EXAMPLE = ROOT / "examples" / "tpvr" / "small_deploy.toml"
SHORT = INPUTS / "tv_small_deploy_short.feb"  # two steps


def call(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main(argv)
    return code, out.getvalue()


class Load(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        # As `load` gives its paths: Windows may name the folder by a short name (RUNNER~1).
        self.dir = pathlib.Path(self.tmp.name).resolve()

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, text, name="run.toml"):
        path = self.dir / name
        path.write_text(text)
        return path

    def test_reads_every_key(self):
        sha = hashlib.sha256(RETRY.read_bytes()).hexdigest()
        path = self.write(
            f'input = "{RETRY.as_posix()}"\ninput_sha256 = "{sha}"\npreset = "febio_warp"\ndevice = "cpu"\n'
            'linear_solver = "direct"\noutput = "out/r.xplt"\n'
            '[choices]\nbeams = "febio"\n[control]\ndtol = 1e-4\netol = 1e-4\ndtmax = 0.02\n'
        )
        run = load(path)
        self.assertEqual(run.input, RETRY)
        self.assertEqual((run.preset, run.device, run.linear_solver), ("febio_warp", "cpu", "direct"))
        self.assertEqual(run.choices, {"beams": "febio"})
        self.assertEqual(run.control, {"dtol": 1e-4, "etol": 1e-4, "dtmax": 0.02})
        self.assertEqual(run.output, self.dir / "out" / "r.xplt")

    def test_dump_and_restart(self):
        """--dump and --restart as keys: a stride (true for 1), and a State
        file relative to the run file."""
        run = load(self.write(f'input = "{RETRY.as_posix()}"\ndump = true\nrestart = "out/r.dump.npz"\n'))
        self.assertEqual((run.dump, run.restart), (1, self.dir / "out" / "r.dump.npz"))
        self.assertEqual(load(self.write(f'input = "{RETRY.as_posix()}"\ndump = 5\n')).dump, 5)
        self.assertIsNone(load(self.write(f'input = "{RETRY.as_posix()}"\ndump = false\n')).dump)
        for text in (f'input = "{RETRY.as_posix()}"\ndump = 0\n', f'input = "{RETRY.as_posix()}"\ndump = "often"\n'):
            with self.assertRaisesRegex(RunFileError, "dump must be"):
                load(self.write(text))
        with self.assertRaisesRegex(RunFileError, "restart must be a string"):
            load(self.write(f'input = "{RETRY.as_posix()}"\nrestart = 3\n'))

    def test_factor_dtype_and_refine(self):
        """The precision of a cuDSS solver's factors and its refinement: read
        when given, None when not, refused when not one of the values."""
        run = load(self.write(f'input = "{RETRY.as_posix()}"\nfactor_dtype = "float32"\nrefine = 1\n'))
        self.assertEqual((run.factor_dtype, run.refine), ("float32", 1))
        run = load(self.write(f'input = "{RETRY.as_posix()}"\n'))
        self.assertEqual((run.factor_dtype, run.refine), (None, None))
        for text in ('factor_dtype = "float16"\n', "factor_dtype = 32\n"):
            with self.subTest(text=text), self.assertRaisesRegex(RunFileError, "factor_dtype must be"):
                load(self.write(f'input = "{RETRY.as_posix()}"\n' + text))
        for text in (
            "refine = 2\n",
            "refine = true\n",
            'refine = "1"\n',
            'refine = "Auto"\n',
            'refine = "Stagnation"\n',
        ):
            with (
                self.subTest(text=text),
                self.assertRaisesRegex(RunFileError, 'refine must be 0, 1, "auto" or "stagnation"'),
            ):
                load(self.write(f'input = "{RETRY.as_posix()}"\n' + text))
        run = load(self.write(f'input = "{RETRY.as_posix()}"\nfactor_dtype = "float32"\nrefine = "stagnation"\n'))
        self.assertEqual((run.factor_dtype, run.refine), ("float32", "stagnation"))

    def test_pivot(self):
        """cuDSS's pivoting: read when given, None when not, refused when not
        a name of cudss.PIVOTS."""
        self.assertEqual(load(self.write(f'input = "{RETRY.as_posix()}"\npivot = "NONE"\n')).pivot, "NONE")
        self.assertIsNone(load(self.write(f'input = "{RETRY.as_posix()}"\n')).pivot)
        for text in ('pivot = "PIVOT_NONE"\n', "pivot = 0\n"):
            with self.subTest(text=text), self.assertRaisesRegex(RunFileError, "pivot is .*; it is one of AUTO"):
                load(self.write(f'input = "{RETRY.as_posix()}"\n' + text))
        # Other than AUTO with FP32 factors, every refinement: exploration only.
        text = f'input = "{RETRY.as_posix()}"\nfactor_dtype = "float32"\n'
        for refine in ("", "refine = 0\n", "refine = 1\n", 'refine = "auto"\n'):
            with self.subTest(refine=refine):
                self.assertEqual(load(self.write(text + refine + 'pivot = "NONE"\n')).pivot, "NONE")

    def test_refused_where_the_run_would_refuse(self):
        """A linear preset with settings over it, or beside a choice, that
        the run would refuse whatever the device is refused at load, with
        the run's message (LinearSettings.check and check_factors)."""
        head = f'input = "{RETRY.as_posix()}"\n'
        for text, message in (
            (
                'linear_preset = "fp32-refine1"\nlinear_solver = "direct"\n',
                "factor_dtype='float32' and refine=1 are choices of the cuDSS linear solvers",
            ),
            (
                'linear_preset = "fp64-lazy"\nlinear_solver = "direct"\npivot = "NONE"\n',
                "pivot='NONE' is a choice of the cuDSS linear solvers",
            ),
            (
                'linear_preset = "fp64"\nlinear_solver = "sparse"\nsymmetric = true\n',
                r"symmetric=True \(LDL\^T\) is a choice of the cuDSS linear solvers",
            ),
            ('linear_preset = "fp64"\nrefine = "auto"\n', 'refine "auto" is a choice of FP32 factors'),
            (
                'linear_preset = "fp64-lazy"\n[choices]\nnonlinear = "reuse"\n',
                'nonlinear="reuse" solves with the linear solver "cudss-reuse"',
            ),
            ('linear_solver = "direct"\nfactor_dtype = "float32"\n', "are choices of the cuDSS linear solvers"),
        ):
            with self.subTest(text=text), self.assertRaisesRegex(RunFileError, message):
                load(self.write(head + text))
        # What the run takes is read, an old name of a preset too.
        for text in (
            'linear_preset = "fp32-copy-fp64-refine"\npivot = "NONE"\nrefine = 0\n',
            'linear_preset = "fp64-lazy"\nsymmetric = true\n',
            'linear_preset = "fp64"\npivot = "NONE"\n',
            'linear_preset = "fp64-lazy"\nlinear_solver = "cudss-reuse"\n[choices]\nnonlinear = "reuse"\n',
        ):
            with self.subTest(text=text):
                self.assertEqual(load(self.write(head + text)).input, RETRY)

    def test_symmetric(self):
        """cuDSS's symmetric type: read when given, None when not, a bool only."""
        self.assertIs(load(self.write(f'input = "{RETRY.as_posix()}"\nsymmetric = false\n')).symmetric, False)
        self.assertIsNone(load(self.write(f'input = "{RETRY.as_posix()}"\n')).symmetric)
        for text in ('symmetric = "true"\n', "symmetric = 1\n"):
            with self.subTest(text=text), self.assertRaisesRegex(RunFileError, "symmetric must be true or false"):
                load(self.write(f'input = "{RETRY.as_posix()}"\n' + text))

    def test_the_gate_keys(self):
        """analysis_gate, pattern_pad and stagnation_fp64_after: read when
        given, None when not, each checked by itself as on the command line,
        and refused at load where the run would refuse them (a gate or
        padding without "cudss-lazy", a count without refine "stagnation")."""
        from febio_warp.analysis.choices import LINEAR_KEYS
        from febio_warp.runfile import LINEAR_FILE_KEYS

        # Every key of the linear solve is a key of a run file ([choices] has contact_pattern).
        self.assertEqual(set(LINEAR_FILE_KEYS), set(LINEAR_KEYS) - {"contact_pattern"})
        head = f'input = "{RETRY.as_posix()}"\n'
        run = load(self.write(head))
        self.assertEqual((run.analysis_gate, run.pattern_pad, run.stagnation_fp64_after), (None, None, None))
        run = load(self.write(head + 'linear_preset = "fp64-lazy"\nanalysis_gate = 0.1\npattern_pad = "keep_last"\n'))
        self.assertEqual((run.analysis_gate, run.pattern_pad), (0.1, "keep_last"))
        run = load(self.write(head + 'linear_preset = "fp32-stagnation-symmetric"\nstagnation_fp64_after = 3\n'))
        self.assertEqual(run.stagnation_fp64_after, 3)
        # The defaults given by themselves are the lazy rule: any solver takes them.
        run = load(self.write(head + 'linear_solver = "direct"\nanalysis_gate = 0\npattern_pad = "none"\n'))
        self.assertEqual((run.analysis_gate, run.pattern_pad), (0, "none"))
        for text, message in (
            ("analysis_gate = -0.1\n", "analysis_gate is -0.1; it is a number >= 0"),
            ('analysis_gate = "0.1"\n', "analysis_gate is '0.1'; it is a number >= 0"),
            ("analysis_gate = true\n", "analysis_gate is True"),
            ('pattern_pad = "all"\n', "pattern_pad is 'all'; it is one of none, keep_last"),
            ("stagnation_fp64_after = 0\n", "stagnation_fp64_after is 0; it is a whole number >= 1"),
            ("stagnation_fp64_after = 1.5\n", "stagnation_fp64_after is 1.5"),
            ('linear_preset = "fp64"\nanalysis_gate = 0.1\n', 'choices of the linear solver "cudss-lazy"'),
            ('linear_preset = "fp64-lazy"\nlinear_solver = "cudss"\npattern_pad = "keep_last"\n', '"cudss-lazy"'),
            ('linear_preset = "fp32-refine1"\nstagnation_fp64_after = 3\n', 'a choice of refine "stagnation"'),
        ):
            with self.subTest(text=text), self.assertRaisesRegex(RunFileError, message):
                load(self.write(head + text))

    def test_relative_input(self):
        """A path from the folder of the run file. The input is beside it: on
        Windows no relative path leads to another drive."""
        for folder in ("inputs", "runs"):
            (self.dir / folder).mkdir()
        feb = self.dir / "inputs" / RETRY.name
        feb.write_bytes(RETRY.read_bytes())
        self.assertEqual(load(self.write(f'input = "../inputs/{feb.name}"\n', "runs/run.toml")).input, feb)

    def test_refusals(self):
        cases = {
            f'input = "{RETRY.as_posix()}"\nthreads = 4\n': "unknown keys",
            'preset = "febio"\n': "no input",
            f'input = "{RETRY.as_posix()}"\npreset = "fast"\n': "preset 'fast'",
            f'input = "{RETRY.as_posix()}"\n[choices]\nbeams = "exact"\n': "beams must be one of",
            f'input = "{RETRY.as_posix()}"\n[choices]\ncolour = "red"\n': "'colour' is not a choice",
            f'input = "{RETRY.as_posix()}"\n[control]\nmaxref = 5\n': "unknown [control] keys",
            f'input = "{RETRY.as_posix()}"\n[control]\ndtol = "small"\n': "dtol must be a number",
            f'input = "{RETRY.as_posix()}"\n[control]\nfixed_grid = true\ndtmax = 0.1\n': "no effect with fixed_grid",
            f'input = "{RETRY.as_posix()}"\ninput_sha256 = "{"0" * 64}"\n': "another version of the file",
            'input = "missing.feb"\n': "not found",
            "input = \n": "not TOML",
        }
        for text, said in cases.items():
            with self.subTest(said=said), self.assertRaises(RunFileError) as caught:
                load(self.write(text))
            self.assertIn(said, str(caught.exception))

    def test_input_sha256_ignores_line_endings(self):
        """An LF file and its CRLF copy match the hash of either content they
        can stand for; a changed character does not; `sha256` stays that of
        the bytes, which binary State files are checked by."""
        text = b"<febio_spec>\n  <Module/>\n</febio_spec>\n"
        lf, crlf, other = (self.dir / name for name in ("lf.feb", "crlf.feb", "other.feb"))
        lf.write_bytes(text)
        crlf.write_bytes(text.replace(b"\n", b"\r\n"))
        other.write_bytes(crlf.read_bytes().replace(b"Module", b"module"))
        digest = hashlib.sha256(text).hexdigest()
        self.assertTrue(matches_sha256(lf, digest))
        self.assertTrue(matches_sha256(crlf, digest.upper()))
        self.assertTrue(matches_sha256(crlf, hashlib.sha256(crlf.read_bytes()).hexdigest()))
        self.assertFalse(matches_sha256(other, digest))
        self.assertEqual(load(self.write(f'input = "crlf.feb"\ninput_sha256 = "{digest}"\n')).input, crlf.resolve())
        with self.assertRaisesRegex(RunFileError, "another version of the file"):
            load(self.write(f'input = "other.feb"\ninput_sha256 = "{digest}"\n'))
        state = self.dir / "state.npz"
        state.write_bytes(b"PK\x03\x04\r\n\x00\n")
        self.assertEqual(sha256(state), hashlib.sha256(b"PK\x03\x04\r\n\x00\n").hexdigest())

    def test_model_repository(self):
        """`model_repository:` resolves under FEBIO_MODEL_REPOSITORY; a missing
        file says where to put it and where to get it."""
        folder = self.dir / "repo" / "project_152"
        folder.mkdir(parents=True)
        (folder / "a.feb").write_bytes(RETRY.read_bytes())
        path = self.write('input = "model_repository:project_152/a.feb"\n')
        with mock.patch.dict(os.environ, {"FEBIO_MODEL_REPOSITORY": str(self.dir / "repo")}):
            self.assertEqual(load(path).input, folder / "a.feb")
            missing = self.write(
                'input = "model_repository:project_152/b.feb"\n'
                'input_help = "Make it with tools/remesh_frame.py --check MANIFEST."\n',
                "missing.toml",
            )
            with self.assertRaises(RunFileError) as caught:
                load(missing)
        text = str(caught.exception)
        self.assertIn("https://repo.febio.org/modelRepo", text)
        self.assertIn("project_152", text)
        self.assertIn("FEBIO_MODEL_REPOSITORY", text)
        self.assertIn("remesh_frame.py --check", text)

    def test_example_reads(self):
        for path in (EXAMPLE, EXAMPLE.with_name("small_deploy_full.toml")):
            run = load(path)
            self.assertTrue(run.input.is_file() and run.reference.is_file())
            self.assertEqual((run.preset, run.device), (None, "auto"))


class Control(unittest.TestCase):
    def test_tolerances_and_dtmax(self):
        model = read_feb(str(RETRY))
        said = apply_control(model, {"dtol": 1e-3, "etol": 1e-2, "dtmax": 0.02})
        control = model.steps[0].control
        self.assertEqual(control.child("solver").get("dtol"), 1e-3)
        self.assertEqual(control.child("solver").get("etol"), 1e-2)
        self.assertEqual(control.child("time_stepper").get("dtmax"), 0.02)
        self.assertEqual(len(said), 3)

    def test_fixed_grid(self):
        model = read_feb(str(RETRY))
        apply_control(model, {"fixed_grid": True})
        self.assertIsNone(model.steps[0].control.child("time_stepper"))

    def test_last_step(self):
        model = read_feb(str(SHORT))
        self.assertEqual(len(model.steps), 2)
        apply_control(model, {"last_step": 1})
        self.assertEqual(len(model.steps), 1)
        with self.assertRaises(RunFileError):
            apply_control(model, {"last_step": 2})

    def test_reference(self):
        """The comparison with a plot file, here FEBio's against itself."""
        ref = INPUTS.parent / "febio" / "tv_small_deploy_short.xplt"
        lines = compare_plot_files(ref, ref)
        self.assertEqual(len(lines), 2)  # t = 1 and 1.3
        self.assertIn("largest difference of the displacement 0, 0 %", lines[-1])

    def test_dtmax_with_a_load_curve_is_refused(self):
        model = read_feb(str(RETRY))
        model.steps[0].control.child("time_stepper").child("dtmax").attrs["lc"] = "1"
        with self.assertRaises(RunFileError):
            apply_control(model, {"dtmax": 0.02})


class Command(unittest.TestCase):
    def test_device(self):
        self.assertEqual(resolve_device("cpu"), "cpu")
        self.assertIn(resolve_device("auto").split(":")[0], ("cpu", "cuda"))

    def test_auto_falls_back_to_the_cpu_on_an_unsupported_gpu(self):
        """A GPU this Warp cannot compile for (CUDA 13 on sm_60) gives the CPU and one warning."""
        import warp as wp

        class Old:
            is_cuda = True
            alias = "cuda:0"

            def get_cuda_compile_arch(self):
                raise RuntimeError("CUDA 13.4 requires sm_75 or higher, but sm_60 (device cuda:0) was specified")

        said = []
        with mock.patch.object(wp, "get_preferred_device", return_value=Old()):
            self.assertEqual(resolve_device("auto", warn=said.append), "cpu")
        self.assertEqual(len(said), 1)
        self.assertIn("sm_60", said[0])

    def test_run_a_run_file(self):
        """`febio_warp run FILE.toml`: the file's preset and [control], the
        command line's device and output after it."""
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "p.toml"
            path.write_text(f'input = "{PRESSURE.as_posix()}"\npreset = "febio_warp"\n[control]\ndtol = 1e-4\n')
            code, text = call(["run", str(path), "--device", DEVICE, "-o", str(pathlib.Path(tmp) / "p.xplt")])
            self.assertEqual(code, 0, text)
            self.assertIn("Settings of this run: preset febio_warp.", text)
            self.assertIn("Run file [control]: step", text)
            self.assertTrue((pathlib.Path(tmp) / "p.xplt").is_file())
            path.write_text('input = "model_repository:project_0/none.feb"\n')
            code, text = call(["run", str(path)])
            self.assertEqual(code, 2)
            self.assertIn("not found", text)

    def test_command_line_after_the_file(self):
        """The command line's preset and choices come after the file's, the
        file's output is relative to it, and a bad linear solver stops before
        the model is built."""
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "p.toml"
            path.write_text(
                f'input = "{PRESSURE.as_posix()}"\npreset = "febio_warp"\ndevice = "{DEVICE}"\noutput = "out/q.xplt"\n'
                '[choices]\nbeams = "febio"\n'
            )
            code, text = call(["run", str(path), "--preset", "febio", "--beams", "invariant"])
            self.assertEqual(code, 0, text)
            self.assertIn('Settings of this run: preset febio, with beams="invariant".', text)
            self.assertTrue((pathlib.Path(tmp) / "out" / "q.xplt").is_file())
            path.write_text(f'input = "{PRESSURE.as_posix()}"\nlinear_solver = "bogus"\n')
            code, text = call(["run", str(path)])
            self.assertEqual(code, 2)
            self.assertIn("bogus", text)

    def test_the_gate_keys_under_the_command_line(self):
        """The command line's --analysis-gate comes over the run file's
        analysis_gate, as every key of the linear solve: the file's gate is
        refused beside the command line's linear solver, and taken back to
        0 it runs."""
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "p.toml"
            path.write_text(
                f'input = "{PRESSURE.as_posix()}"\ndevice = "{DEVICE}"\noutput = "p.xplt"\n'
                'linear_preset = "fp64-lazy"\nanalysis_gate = 0.1\n'
            )
            code, text = call(["run", str(path), "--linear-solver", "direct"])
            self.assertEqual(code, 2)
            self.assertIn('choices of the linear solver "cudss-lazy"', text)
            code, text = call(["run", str(path), "--linear-solver", "direct", "--analysis-gate", "0"])
            self.assertEqual(code, 0, text)
            line = next(s for s in text.splitlines() if s.startswith("linear preset:"))
            self.assertIn("analysis_gate 0.0", line)
            self.assertNotIn("analysis gate", line)

    def test_inspect_takes_the_files_beam(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "p.toml"
            feb = EXAMPLE.parent / "../../references/small_problems/inputs/tv_small_deploy_line2_L05.feb"
            path.write_text(f'input = "{feb.as_posix()}"\n[choices]\nbeams = "invariant"\n')
            code, text = call(["inspect", str(path)])
        self.assertIn("invariant-beam", text)


class Refusals(unittest.TestCase):
    def test_wrong_types_and_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "p.toml"
            for body in (
                "input = 3\n",
                f'input = "{PRESSURE.as_posix()}"\nchoices = "x"\n',
                f'input = "{PRESSURE.as_posix()}"\ncontrol = 3\n',
                f'input = "{PRESSURE.as_posix()}"\npreset = ["a"]\n',
                f'input = "{PRESSURE.as_posix()}"\ninput_sha256 = 1\n',
                f'input = "{PRESSURE.as_posix()}"\n[control]\ndtol = -1\n',
                'input = "model_repository:../x.feb"\n',
            ):
                path.write_text(body)
                with self.subTest(body=body), self.assertRaises(RunFileError):
                    load(path)
            with self.assertRaises(RunFileError):
                load(pathlib.Path(tmp) / "none.toml")


if __name__ == "__main__":
    unittest.main()
