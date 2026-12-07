# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Outputs of the material points against FEBio develop (Handoff AG, piece AG1).

What is checked (docs/design/output.md, sections 3.1 and 3.3):

    1a  log element_data Fxx ... Fzz: the mean of FEBio's m_F over the
        points, at alpha_f x + (1 - alpha_f) x_n in a dynamic step with
        alpha_f below 1, through the thickness of a shell, the identity on a
        rigid part
    1b  log element_data x, y, z: the mean of m_rt, the same way; the
        reference position on a rigid part, and the mean of the nodes of a
        shell at time zero
    1g  plot `velocity` and `acceleration` (element means of m_v and m_a:
        alpha_f v + (1 - alpha_f) v_n and alpha_m a + (1 - alpha_m) a_n,
        zero at time zero and in a static step, kept in a static step after
        a dynamic one; not on a rigid part) and log node_data ax, ay, az
    1h  plot `strain energy density`: solid parts only, no value for a shell

Against the six `oe_` inputs of references/small_problems
(generate_element_outputs.py), FEBio develop at a2a2bdac (`febio_dev/`, the
log records and the plot file kept with each):

    oe_block_rhoi05          one hex8, dynamic, alpha_f 2/3
    oe_truss_chords_rhoi05   a hex8 block held by four linear trusses,
                             dynamic, alpha_f 2/3: F of a truss is the
                             identity (FELinearTrussDomain::Update never
                             sets m_F), its position the middle of its ends
                             at alpha_f x + (1 - alpha_f) x_n
    oe_block_midpoint        one hex8, dynamic, alpha_f = alpha_m = 1/2
    oe_shell_dynamic_static  36 quad4 shells, dynamic at alpha_f 2/3, then
                             static
    oe_three_field_dynamic_static
                             one three-field hex8, dynamic then static
    oe_strip_rigid_block     a quad4 shell strip, static, and a rigid hex8
                             block the input moves

and, with FEBIO_TEST_SUITE set, suite problems dy10 (one hex8) and dy14
(one quad4 shell), which request `velocity`, `acceleration` and `strain
energy density`, against values of FEBio develop's plot file of the
unmodified input (the suite stores no plot file).

Tolerances. The log has 12 digits and the two codes converge separately: a
column at 5e-7 of its largest value, with a floor of 1e-9 of the largest
value of the record for a column that holds round-off only (the shears of
F in the block). Measured, the new names: 1.8e-9 of the largest value of a
column or better, but 3e-7 on the three-field block, whose static step
converges linearly (FEBio's damping stiffness), so that both codes stop at
dtol and its displacement differs by as much. The plot file is single
precision: 1e-5 of the largest value of a variable; measured: `velocity`,
`acceleration` and `strain energy density` equal after rounding but 3e-7
on the three-field block, 5e-8 or better for the rest.
"""

import hashlib
import json
import os
import pathlib
import tempfile
import unittest

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.io import read_feb
from febio_warp.model import Record
from febio_warp.output import registry
from febio_warp.output.logdata import log_records

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"
SUITE = os.environ.get("FEBIO_TEST_SUITE")
LOG_RTOL = 5e-7
PLOT_RTOL = 1e-5

try:
    import warp as wp

    wp.config.quiet = True
    HAVE_WARP = True
except ImportError:
    HAVE_WARP = False


def reference(case):
    """FEBio develop's log records and plot file of a case, with the input
    checked against the hash the reference was made from."""
    from febio_warp.io.xplt import read_xplt

    ref = json.loads((CASES / "febio_dev" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_xplt(CASES / "febio_dev" / f"{case}.xplt")


def run_case(model, folder):
    """Run a model with FEBio's value in every area; write and read back its
    plot file and log. Returns (log records, plot file)."""
    from febio_warp.analysis.choices import FEBIO
    from febio_warp.analysis.steps import build_system, run
    from febio_warp.io import write_xplt
    from febio_warp.io.xplt import read_xplt
    from febio_warp.output.logdata import read_log_records, write_logfile

    results = run(build_system(model, device=DEVICE, **FEBIO))
    write_xplt(model, results, folder / "out.xplt")
    write_logfile(model, results, folder / "out.log", overwrite=True)
    return read_log_records((folder / "out.log").read_text()), read_xplt(folder / "out.xplt")


def by_name(plot, category):
    """[{variable: {part number (or 0 for nodal data): values}}] per state."""
    names = [item.name for item in plot.dictionary.get(category, [])]
    out = []
    for state in plot.states:
        values = {}
        for k, name in enumerate(names):
            data = state.data[category][k]
            values[name] = data if isinstance(data, dict) else {0: data}
        out.append(values)
    return out


@unittest.skipUnless(HAVE_WARP, "Warp is not installed (pip install 'febio_warp[warp]')")
class AgainstFebioDevelop(unittest.TestCase):
    def compare(self, case):
        ref, theirs = reference(case)
        model = read_feb(CASES / ref["input"])
        with tempfile.TemporaryDirectory() as tmp:
            ours, plot = run_case(model, pathlib.Path(tmp))
        self.assertEqual(len(ours), len(ref["records"]))
        for mine, febio in zip(ours, ref["records"]):
            with self.subTest(record=";".join(febio["data"])):
                self.assertEqual(mine["data"], febio["data"])
                self.assertEqual(mine["items"], febio["items"])
                np.testing.assert_allclose(mine["times"], febio["times"], rtol=1e-8)
                a, b = np.array(febio["values"]), np.array(mine["values"])
                self.assertEqual(b.shape, a.shape)
                floor = 1e-9 * np.abs(a).max()
                for j, name in enumerate(febio["data"]):
                    scale = np.abs(a[..., j]).max()
                    np.testing.assert_allclose(
                        b[..., j], a[..., j], rtol=0, atol=LOG_RTOL * scale + floor, err_msg=f"{case}: {name}"
                    )
        self.assertEqual(len(plot.states), len(theirs.states))
        for category in ("nodal", "domain"):
            self.assertEqual([i.name for i in plot.dictionary[category]], [i.name for i in theirs.dictionary[category]])
            sa, sb = by_name(theirs, category), by_name(plot, category)
            for variable in sa[0]:
                with self.subTest(variable=variable):
                    scale = max((np.abs(v).max() for s in sa for v in s[variable].values()), default=0.0) or 1.0
                    for k, (a, b) in enumerate(zip(sa, sb, strict=True)):
                        # The same parts carry the variable: none for a
                        # shell part (`strain energy density`), none for a
                        # rigid part (`velocity`, `acceleration`).
                        self.assertEqual(set(b[variable]), set(a[variable]), f"state {k}")
                        for item, values in a[variable].items():
                            np.testing.assert_allclose(
                                b[variable][item], values, rtol=0, atol=PLOT_RTOL * scale, err_msg=f"state {k}"
                            )
        return ref, theirs

    def test_block_at_alpha_f_two_thirds(self):
        ref, _ = self.compare("oe_block_rhoi05")
        # The comparison tells alpha_f from the end of the time step: the
        # element position FEBio logs is not the mean of its nodes at the
        # end of the time step, by far more than the tolerance.
        records = {tuple(r["data"]): np.array(r["values"]) for r in ref["records"]}
        nodes = records[("ux", "uy", "uz", "vx", "vy", "vz", "ax", "ay", "az")]
        z = records[("x", "y", "z", "J", "sed")][:, 0, 2]
        model = read_feb(CASES / ref["input"])
        end = model.mesh.nodes[:, 2].mean() + nodes[:, :, 2].mean(axis=1)
        self.assertGreater(np.abs(z - end).max(), 1e3 * LOG_RTOL * np.abs(z).max())

    def test_trusses_at_alpha_f_two_thirds(self):
        ref, _ = self.compare("oe_truss_chords_rhoi05")
        # FELinearTrussDomain::Update never sets m_F: F of a truss is the
        # identity, while its position moves with the ends.
        model = read_feb(CASES / ref["input"])
        chords = model.mesh.block("Chords")
        rows = [ref["records"][1]["items"].index(int(i)) for i in chords.ids]
        F = np.array(ref["records"][1]["values"])[:, rows]
        np.testing.assert_array_equal(F, np.broadcast_to(np.eye(3).ravel(), F.shape))
        x = np.array(ref["records"][2]["values"])[:, rows, :3]
        self.assertGreater(np.abs(x[-1] - x[0]).max(), 0.0)

    def test_block_at_the_midpoint(self):
        self.compare("oe_block_midpoint")

    def test_shell_dynamic_then_static(self):
        _, theirs = self.compare("oe_shell_dynamic_static")
        # A static step after the dynamic one: the material points keep the
        # velocity of the last dynamic update, in FEBio's file and here.
        velocity = by_name(theirs, "domain")
        last_dynamic, static = velocity[10]["velocity"][1], velocity[13]["velocity"][1]
        np.testing.assert_array_equal(static, last_dynamic)
        self.assertGreater(np.abs(static).max(), 0.0)

    def test_three_field_dynamic_then_static(self):
        _, theirs = self.compare("oe_three_field_dynamic_static")
        # The three-field solid sets m_v from the nodes in a static step
        # too: FEBio's predictor turns the velocity round in every time step.
        velocity = by_name(theirs, "domain")
        last_dynamic, first_static = velocity[10]["velocity"][1], velocity[11]["velocity"][1]
        self.assertLess(float(np.dot(np.ravel(first_static), np.ravel(last_dynamic))), 0.0)

    def test_shell_strip_and_rigid_block(self):
        ref, _ = self.compare("oe_strip_rigid_block")
        # FEBio never updates the material points of a rigid part: F is the
        # identity and the position the reference one, while the block moves.
        model = read_feb(CASES / ref["input"])
        block = model.mesh.block("Block")
        rows = [ref["records"][1]["items"].index(int(i)) for i in block.ids]
        F = np.array(ref["records"][1]["values"])[:, rows]
        np.testing.assert_array_equal(F, np.broadcast_to(np.eye(3).ravel(), F.shape))
        x = np.array(ref["records"][2]["values"])[:, rows, :3]
        np.testing.assert_allclose(x, np.broadcast_to(model.mesh.nodes[block.connectivity].mean(axis=1), x.shape))


class Registry(unittest.TestCase):
    """Names, types and formats as in FEBio develop's plot file dictionary;
    a record that asks for F on a truss is written. No device."""

    def test_types_are_febio(self):
        _, plot = reference("oe_block_rhoi05")
        febio = {i.name: (i.type, i.fmt) for i in plot.dictionary["domain"]}
        for name, cls in (
            ("velocity", "FEPlotElementVelocity"),
            ("acceleration", "FEPlotElementAcceleration"),
            ("strain energy density", "FEPlotStrainEnergyDensity"),
        ):
            variable = registry.plot_variable(name)
            self.assertEqual(variable.febio_class, cls)
            self.assertEqual(variable.category, "domain")
            self.assertEqual((variable.type, variable.fmt), febio[name])

    def test_f_and_position_on_a_truss_are_written(self):
        model = read_feb(CASES / "inputs" / "ch_truss_chords.feb")
        logfile = model.output.child("logfile")
        logfile.children.append(Record("element_data", {"data": "Fxx;J"}))
        logfile.children.append(Record("element_data", {"data": "x;sx", "elem_set": "Block"}))
        records = log_records(model)
        self.assertEqual(records[-2].problem, "")
        self.assertEqual(records[-1].problem, "")


@unittest.skipUnless(SUITE and HAVE_WARP, "set FEBIO_TEST_SUITE to a checkout of the FEBio test suite")
class SuiteProblems(unittest.TestCase):
    """dy10 (one hex8, isotropic elastic) and dy14 (one quad4 shell,
    neo-Hookean), rhoi = 1, a body force, 80 time steps. Values of FEBio
    develop's plot file of the unmodified input (a2a2bdac, MKL Pardiso, 8
    threads), typed in at single precision, at times 2 and 4. dy14 lists
    `strain energy density` and writes no value for the shell part. Measured
    on all 81 states: 1.1e-10 of the largest value or better."""

    FEBIO = {
        "dy10": {
            40: {
                "velocity": [5.551115123125783e-16, 0.0, 0.05334959179162979],
                "acceleration": [9.860761315262648e-32, -1.1102230246251565e-14, 0.6101155877113342],
                "strain energy density": [0.05159411579370499],
            },
            80: {
                "velocity": [-1.942890293094024e-15, 4.163336342344337e-16, -0.11803940683603287],
                "acceleration": [-1.1102230246251565e-14, 1.6653345369377348e-14, -0.38600030541419983],
                "strain energy density": [0.003103079041466117],
            },
        },
        "dy14": {
            40: {
                "velocity": [-8.35113023164505e-16, 1.5830427450131378e-15, 0.13429957628250122],
                "acceleration": [1.2656283712161398e-15, -1.0499869542075248e-14, -0.037679776549339294],
            },
            80: {
                "velocity": [-3.3328544188793857e-16, 6.56540700779318e-15, 0.027835410088300705],
                "acceleration": [-9.752305367882914e-15, 1.3439571077387708e-14, 0.7522213459014893],
            },
        },
    }

    def test_against_febio_plot_file(self):
        for case, states in self.FEBIO.items():
            model = read_feb(pathlib.Path(SUITE) / "Verify" / f"{case}.feb")
            with tempfile.TemporaryDirectory() as tmp:
                _, plot = run_case(model, pathlib.Path(tmp))
            values = by_name(plot, "domain")
            self.assertEqual(len(values), 81)
            for k, febio in states.items():
                for name, expected in febio.items():
                    with self.subTest(case=case, state=k, variable=name):
                        np.testing.assert_allclose(
                            values[k][name][1].ravel(), expected, rtol=0, atol=1e-6 * np.abs(expected).max()
                        )
                if case == "dy14":
                    self.assertEqual(values[k]["strain energy density"], {})


if __name__ == "__main__":
    unittest.main()
