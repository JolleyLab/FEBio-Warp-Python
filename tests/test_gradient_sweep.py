# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""tools/gradient_sweep.py on `bk_mass_damping`: the adjoint of the sum of |u|
over a node set at the end of the run, against a central difference of two
runs of the tool's own `fd` mode (docs/design/sensitivity.md, section 15)."""

import importlib.util
import json
import pathlib
import tempfile
import unittest

from support import DEVICE, comprehensive_tier, setUpModule, tearDownModule  # noqa: F401

ROOT = pathlib.Path(__file__).resolve().parents[1]
INPUT = ROOT / "references" / "small_problems" / "inputs" / "bk_mass_damping.feb"


def tool():
    spec = importlib.util.spec_from_file_location("gradient_sweep", ROOT / "tools" / "gradient_sweep.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@comprehensive_tier("the tool's grad mode and two fd runs: about 9 s on one core")
class GradientSweep(unittest.TestCase):
    def test_adjoint_against_differences(self):
        """Measured 1e-8 apart (relative); held to 1e-6."""
        main = tool().main
        common = ["--preset", "febio_warp", "--device", DEVICE, "--tol", "1e-10", "--output", "y0"]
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

    def test_tolerance_tags(self):
        """A commented-out tag is not counted; a self-closing time stepper goes without taking a step with it."""
        prepared = tool().prepared_text
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "in.feb"
            path.write_text(
                "<febio_spec><Control><time_stepper/><solver><!-- <dtol>1</dtol> --><etol>1</etol></solver></Control>"
                "<Step><step><Control><time_stepper><dtmax>1</dtmax></time_stepper><solver><dtol>1</dtol>"
                "<etol>1</etol></solver></Control></step></Step></febio_spec>"
            )
            with self.assertRaises(SystemExit):
                prepared(path, 1e-4, True)  # the first solver has no dtol
            text = prepared(path, None, True)
        self.assertNotIn("time_stepper", text)
        self.assertIn("<step><Control><solver><dtol>1</dtol>", text.replace("\n", "").replace(" ", ""))


if __name__ == "__main__":
    unittest.main()
