# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""tools/compare_with_reference.py: its measures and its reading of a run.

Without the model repository: the measures of `differences` on a made-up last
state of a small input with two truss parts (references/small_problems,
vl_fold_truss_chords), the round trip of the axial force through the files that
`run --axial-force` writes (output/truss_force.py), and the refusal of a run
that is not of the input given. The comparison of a whole run with FEBio is in
tests/test_model_repository.py, which uses the same measures.
"""

import importlib.util
import pathlib
import tempfile
import types
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.io import read_feb
from febio_warp.output.truss_force import write_axial_force

ROOT = pathlib.Path(__file__).resolve().parents[1]
DECK = ROOT / "references" / "small_problems" / "inputs" / "vl_fold_truss_chords.feb"

# tools/ is not a package: load the script as a module.
_spec = importlib.util.spec_from_file_location("compare_with_reference", ROOT / "tools" / "compare_with_reference.py")
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)


def reference_of(model, u, forces):
    """A reference record of the shape make_reference.py writes, from a state."""
    every = model.mesh.node_ids[::2]
    norms = np.linalg.norm(u, axis=1)
    return {
        "displacement": {
            "node_ids": [int(i) for i in every],
            "values": u[model.mesh.node_index(every)].tolist(),
            "largest": float(norms.max()),
            "root_mean_square": float(np.sqrt((norms**2).mean())),
        },
        "axial_force": {part: values.tolist() for part, values in forces.items()},
    }


class CompareWithReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = read_feb(DECK)
        rng = np.random.default_rng(7)
        cls.u = rng.normal(size=(len(cls.model.mesh.node_ids), 3))
        cls.trusses = [b for b in cls.model.mesh.blocks if b.febio_type == "line2"]
        cls.forces = {b.name: rng.uniform(1.0, 10.0, size=len(b.ids)) for b in cls.trusses}
        cls.ref = reference_of(cls.model, cls.u, cls.forces)

    def test_input_has_two_truss_parts(self):
        self.assertEqual(len(self.trusses), 2)

    def test_same_state_differs_by_nothing(self):
        found = tool.differences(self.model, self.ref, self.u, self.forces)
        for key in ("largest", "root_mean_square", "at_nodes"):
            self.assertLess(found["displacement"][key], 1e-15, key)
        self.assertEqual(set(found["axial_force"]), set(self.forces))
        for part, value in found["axial_force"].items():
            self.assertEqual(value, 0.0, part)

    def test_measures_are_fractions_of_the_reference_largest(self):
        scale = self.ref["displacement"]["largest"]
        u = self.u.copy()
        node = self.model.mesh.node_index([self.ref["displacement"]["node_ids"][0]])[0]
        u[node, 0] += 0.01 * scale
        part = self.trusses[0].name
        forces = dict(self.forces)
        forces[part] = forces[part].copy()
        forces[part][0] += 0.02 * np.abs(self.forces[part]).max()
        found = tool.differences(self.model, self.ref, u, forces)
        self.assertAlmostEqual(found["displacement"]["at_nodes"], 0.01, places=12)
        self.assertAlmostEqual(found["axial_force"][part], 0.02, places=12)
        self.assertEqual(found["axial_force"][self.trusses[1].name], 0.0)

    def test_axial_force_round_trip_through_the_files_of_a_run(self):
        states = [
            types.SimpleNamespace(time=t, time_step=k, axial_force={n: s * f for n, f in self.forces.items()})
            for k, (t, s) in enumerate([(0.5, 0.5), (1.0, 1.0)])
        ]
        with tempfile.TemporaryDirectory() as folder:
            plot = pathlib.Path(folder) / "run.xplt"
            written = write_axial_force(self.model, types.SimpleNamespace(states=states), plot.with_suffix(""))
            self.assertEqual(len(written), 2)
            read = tool.read_axial_force(self.model, plot)
        self.assertEqual(set(read), set(self.forces))
        for part, values in self.forces.items():
            # Written with 12 significant digits.
            np.testing.assert_allclose(read[part], values, rtol=1e-11, err_msg=part)

    def test_a_run_of_another_input_is_refused(self):
        with self.assertRaisesRegex(ValueError, "nodes"):
            tool.differences(self.model, self.ref, self.u[:-1], self.forces)
        part = self.trusses[0].name
        short = dict(self.forces)
        short[part] = short[part][:-1]
        with self.assertRaisesRegex(ValueError, "trusses"):
            tool.differences(self.model, self.ref, self.u, short)
        ref = reference_of(self.model, self.u, self.forces)
        ref["displacement"]["node_ids"][0] = int(self.model.mesh.node_ids.max()) + 1
        with self.assertRaisesRegex(ValueError, "nodes the input does not have"):
            tool.differences(self.model, ref, self.u, self.forces)


if __name__ == "__main__":
    unittest.main()
