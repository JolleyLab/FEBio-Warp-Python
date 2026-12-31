# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""febio_warp.sensitivity.sweep (tools/gradient_sweep.py) on `bk_mass_damping`: the adjoint of the sum of |u|
over a node set at the end of the run, against a central difference of two
runs of the tool's own `fd` mode (docs/design/sensitivity.md, section 15)."""

import contextlib
import importlib
import io
import json
import pathlib
import tempfile
import unittest

from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401

ROOT = pathlib.Path(__file__).resolve().parents[1]
INPUT = ROOT / "references" / "small_problems" / "inputs" / "bk_mass_damping.feb"


def tool():
    return importlib.import_module("febio_warp.sensitivity.sweep")


@comprehensive_tier("the tool's grad mode and two fd runs: about 9 s on one core")
class GradientSweep(unittest.TestCase):
    def test_adjoint_against_differences(self):
        """Measured 1.1e-8 apart (relative); held to 1e-6. The tolerance is
        the input's etol: a looser one is refused (run_record.py)."""
        main = tool().main
        common = ["--preset", "febio_warp", "--device", DEVICE, "--tol", "1e-12", "--output", "y0"]
        with tempfile.TemporaryDirectory() as d:
            out = pathlib.Path(d)
            main(["grad", str(INPUT), str(out / "g.json"), *common, "--residual-after", "0", "--parameter", "Part1."])
            grad = json.loads((out / "g.json").read_text())
            values = []
            for sign in ("1", "-1"):
                main(["fd", str(INPUT), str(out / "f.json"), *common, "--move", "Part1.material", "0", "1e-4", sign])
                values.append(json.loads((out / "f.json").read_text())["J"]["y0"])
        E = grad["values"]["Part1.material"][0]
        expected = (values[0] - values[1]) / (2e-4 * E)
        found = grad["gradients"]["y0"]["Part1.material"][0]
        self.assertGreater(abs(expected), 0.0)
        self.assertLess(abs(found - expected), 1e-6 * abs(expected))
        self.assertLess(grad["residual (t, max |R| free, |R| free)"][-1][1], 1e-9)
        self.assertTrue(all(k.startswith("Part1.") for k in grad["values"]))


class Arguments(unittest.TestCase):
    """The tool's refusals and `--node-sets`, without a run where it can refuse first."""

    def test_node_sets_from_a_file(self):
        """A set the input lacks, named by node ids in a JSON file, gives the
        output of the input's own set."""
        from febio_warp.io import read_feb

        model = read_feb(str(INPUT))
        ids = [int(model.mesh.node_ids[i]) for i in model.mesh.node_set_indices("y0")]
        main = tool().main
        with tempfile.TemporaryDirectory() as d:
            out = pathlib.Path(d)
            (out / "sets.json").write_text(json.dumps({"same": ids}))
            common = ["--preset", "febio", "--device", DEVICE, "--tol", "1e-10"]
            main(["fd", str(INPUT), str(out / "a.json"), *common, "--output", "y0"])
            main(
                [
                    "fd",
                    str(INPUT),
                    str(out / "b.json"),
                    *common,
                    "--output",
                    "same",
                    "--node-sets",
                    str(out / "sets.json"),
                ]
            )
            a = json.loads((out / "a.json").read_text())["J"]["y0"]
            b = json.loads((out / "b.json").read_text())["J"]["same"]
        self.assertEqual(a, b)

    def test_a_run_file(self):
        """A run file gives the input, the preset and [control]: the same
        output as the input with the options."""
        main = tool().main
        with tempfile.TemporaryDirectory() as d:
            out = pathlib.Path(d)
            (out / "r.toml").write_text(
                f'input = "{INPUT.as_posix()}"\npreset = "febio"\n[control]\ndtol = 1e-10\netol = 1e-10\n'
            )
            main(
                [
                    "fd",
                    str(INPUT),
                    str(out / "a.json"),
                    "--preset",
                    "febio",
                    "--device",
                    DEVICE,
                    "--tol",
                    "1e-10",
                    "--output",
                    "y0",
                ]
            )
            main(["fd", str(out / "r.toml"), str(out / "b.json"), "--device", DEVICE, "--output", "y0"])
            a = json.loads((out / "a.json").read_text())["J"]["y0"]
            b = json.loads((out / "b.json").read_text())["J"]["y0"]
        self.assertEqual(a, b)

    def test_a_linear_preset_of_the_run_file(self):
        """The run file's linear_preset, under --linear-preset of the
        command line: the record names the one used, and its log line."""
        main = tool().main
        with tempfile.TemporaryDirectory() as d:
            out = pathlib.Path(d)
            (out / "r.toml").write_text(
                f'input = "{INPUT.as_posix()}"\npreset = "febio"\nlinear_preset = "fp64-lazy"\n'
            )
            common = ["--device", DEVICE, "--tol", "1e-10", "--output", "y0"]
            # A standard output whose encoding lacks the arrow of the line (a
            # file or a pipe on Windows): it is printed as its escape.
            screen = io.TextIOWrapper(io.BytesIO(), encoding="ascii")
            with contextlib.redirect_stdout(screen):
                main(["fd", str(out / "r.toml"), str(out / "a.json"), *common, "--linear-preset", "fp64"])
            screen.flush()
            self.assertIn(b"linear preset: fp64 \\u2192 ", screen.buffer.getvalue())
            info = json.loads((out / "a.json").read_text())
        self.assertEqual((info["linear_preset"], info["linear_solver"]), ("fp64", "auto"))
        self.assertEqual(info["pivot"], "AUTO")
        self.assertIs(info["symmetric"], False)
        self.assertEqual(info["choices"]["contact_pattern"], "pairs")
        self.assertTrue(info["linear solve"].startswith("linear preset: fp64 \u2192"), info["linear solve"])

    def test_the_symmetric_type_of_the_run_file(self):
        """The run file's symmetric with a linear solver that is not cuDSS
        is refused when the file is read; without one named it reaches the
        forward run, which refuses it on the CPU ("auto" is the sparse LU
        there)."""
        main = tool().main
        with tempfile.TemporaryDirectory() as d:
            out = pathlib.Path(d)
            common = ["--tol", "1e-10", "--output", "y0"]
            (out / "r.toml").write_text(
                f'input = "{INPUT.as_posix()}"\npreset = "febio"\nlinear_solver = "direct"\nsymmetric = true\n'
            )
            with self.assertRaisesRegex(SystemExit, "symmetric=True .* is a choice of the cuDSS linear solvers"):
                main(["fd", str(out / "r.toml"), str(out / "a.json"), "--device", DEVICE, *common])
            (out / "r.toml").write_text(f'input = "{INPUT.as_posix()}"\npreset = "febio"\nsymmetric = true\n')
            with self.assertRaisesRegex(ValueError, "symmetric=True .* is a choice of the cuDSS linear solvers"):
                main(["fd", str(out / "r.toml"), str(out / "a.json"), "--device", "cpu", *common])

    def test_the_gate_keys_of_the_run_file(self):
        """The run file's analysis_gate, pattern_pad and
        stagnation_fp64_after reach the sweep as its other keys of the
        linear solve: refused where the run would refuse them, here where
        --linear-preset takes the solve off "cudss-lazy"."""
        main = tool().main
        with tempfile.TemporaryDirectory() as d:
            out = pathlib.Path(d)
            common = ["--device", DEVICE, "--tol", "1e-10", "--output", "y0"]
            (out / "r.toml").write_text(f'input = "{INPUT.as_posix()}"\npreset = "febio"\nanalysis_gate = 0.1\n')
            with self.assertRaisesRegex(SystemExit, 'choices of the linear solver "cudss-lazy"'):
                main(["fd", str(out / "r.toml"), str(out / "a.json"), *common])
            (out / "r.toml").write_text(
                f'input = "{INPUT.as_posix()}"\npreset = "febio"\nlinear_preset = "fp64-lazy"\npattern_pad = "keep_last"\n'
            )
            with self.assertRaisesRegex(SystemExit, 'choices of the linear solver "cudss-lazy"'):
                main(["fd", str(out / "r.toml"), str(out / "a.json"), *common, "--linear-preset", "fp64"])
            (out / "r.toml").write_text(
                f'input = "{INPUT.as_posix()}"\npreset = "febio"\nlinear_preset = "fp32-refine1"\nstagnation_fp64_after = 2\n'
            )
            with self.assertRaisesRegex(SystemExit, 'a choice of refine "stagnation"'):
                main(["fd", str(out / "r.toml"), str(out / "a.json"), *common])
            (out / "r.toml").write_text(
                f'input = "{INPUT.as_posix()}"\npreset = "febio"\nlinear_solver = "direct"\nanalysis_gate = 0\n'
            )
            main(["fd", str(out / "r.toml"), str(out / "a.json"), *common])
            info = json.loads((out / "a.json").read_text())
        self.assertEqual((info["analysis_gate"], info["pattern_pad"], info["stagnation_fp64_after"]), (0, None, None))

    def test_keep_steppers_over_the_run_file(self):
        """--keep-steppers keeps a time stepper that the run file's fixed_grid would remove."""
        retry = INPUT.parent / "bm_retry_one_element.feb"
        model, control, _ = tool().prepared_model(retry, None, False, {"fixed_grid": True, "dtmax": 0.02})
        self.assertNotIn("fixed_grid", control)
        self.assertEqual(model.steps[0].control.child("time_stepper").get("dtmax"), 0.02)
        model, control, said = tool().prepared_model(retry, None, True, {"dtmax": 0.02})
        self.assertIsNone(model.steps[0].control.child("time_stepper"))
        self.assertIn("dtmax of the run file not used", said[0])

    def test_refusals(self):
        main = tool().main
        base = ["fd", str(INPUT), "x.json", "--preset", "febio", "--device", DEVICE, "--output", "y0"]
        for extra in (
            ["--choice", "beams"],
            ["--choice", "beams=zzz"],
            ["--move", "nothing.material", "0", "1e-3", "1"],
            ["--move", "Part1.material", "99", "1e-3", "1"],
            ["--move", "Part1.material", "0", "1e-3", "0.5"],
            ["--parameter", "zzz"],
            ["--output", "no_such_set"],
        ):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                main([*base, *extra])


if __name__ == "__main__":
    unittest.main()
