# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""`<mat_axis type="local">`: one frame per element from three of its nodes
(materials/febio.py, `local_element_axes` and `element_maps`; Handoff AD2).

FEBio counterpart (read at e4df3f8): FEMat3dLocalElementMap,
FECore/FEMat3dValuator.cpp, parameter `local`. Init: all three node numbers
zero or less gives 1, 2, 4; the third zero or less takes the second. At a
point: a = x(n2) - x(n1), normalized; d = x(n3) - x(n1), or (0, 1, 0) when n3
is n2 (then (1, 0, 0) if |d . a| > 0.999); c = a x d, b = c x a; the frame is
the columns a, b, c, normalized, in the reference configuration. A part's
<ElementData type="mat_axis"> replaces it (ParseMaterialAxes), as in the TPVR
inputs of model repository project 152, and the report says so.

Against FEBio (4.13.0 at e4df3f8): a distorted 2 x 2 x 2 hex8 block of
uncoupled HGO with local 0,0,0 and with 2,7,4; sixteen distorted penta6 with
0,0,0; the hex8 block with a record as well.
"""

import hashlib
import json
import pathlib
import sys
import unittest
from dataclasses import replace

import numpy as np
from support import DEVICE, setUpModule, tearDownModule  # noqa: F401  (device for the module)

from febio_warp.analysis.steps import build_system, inspect_model, run
from febio_warp.io import read_feb
from febio_warp.materials.febio import (
    IMPLEMENTED,
    NO_EFFECT,
    NOT_SUPPORTED,
    _local_axes_nodes,
    bind_material,
    element_maps,
    local_element_axes,
)
from febio_warp.model.model import Record

CASES = pathlib.Path(__file__).resolve().parents[1] / "references" / "small_problems"


def load(case):
    ref = json.loads((CASES / "febio" / f"{case}.json").read_text())
    deck = CASES / ref["input"]
    assert hashlib.sha256(deck.read_bytes()).hexdigest() == ref["input_sha256"]
    return ref, read_feb(deck)


def axes_record(local):
    return Record("mat_axis", attrs={"type": "local"}, children=[Record("local", value=np.asarray(local, float))])


def rows(model):
    return {e.febio_name: (e.status, e.note) for e in inspect_model(model).entries}


class FrameTests(unittest.TestCase):
    def test_node_numbers(self):
        """FEMat3dLocalElementMap::Init."""
        self.assertEqual(_local_axes_nodes(axes_record([0, 0, 0]))[0], (1, 2, 4))
        self.assertEqual(_local_axes_nodes(axes_record([-1, 0, -3]))[0], (1, 2, 4))
        self.assertEqual(_local_axes_nodes(axes_record([2, 7, 4]))[0], (2, 7, 4))
        self.assertEqual(_local_axes_nodes(axes_record([1, 3, 0]))[0], (1, 3, 3))
        self.assertIsNone(_local_axes_nodes(axes_record([1, 1, 4]))[0])
        self.assertIsNone(_local_axes_nodes(axes_record([0, 2, 4]))[0])
        self.assertIsNone(_local_axes_nodes(axes_record([1, 2]))[0])

    def test_frame_written_out(self):
        """One element: a along x(2) - x(1), d to x(4); and the branch
        where n3 is n2, with (0, 1, 0), and (1, 0, 0) when a is within 0.999
        of y."""
        X = np.array([(0, 0, 0), (2, 0, 0), (2, 1, 0), (0.5, 3, 0)], dtype=float)
        conn = np.array([[0, 1, 2, 3]])
        Q = local_element_axes(X, conn, (1, 2, 4))[0]
        np.testing.assert_allclose(Q, np.eye(3), atol=1e-15)
        Q = local_element_axes(X, conn, (1, 3, 3))[0]
        a = np.array([2, 1, 0]) / np.sqrt(5)
        np.testing.assert_allclose(Q[:, 0], a, atol=1e-15)
        np.testing.assert_allclose(Q[:, 2], [0, 0, 1], atol=1e-15)
        np.testing.assert_allclose(Q[:, 1], np.cross([0, 0, 1], a), atol=1e-15)
        X = np.array([(0, 0, 0), (0, 1, 0.01)], dtype=float)
        Q = local_element_axes(X, np.array([[0, 1]]), (1, 2, 2))[0]
        self.assertAlmostEqual(abs(Q[:, 2] @ [0, 0, 1]), 1.0, places=3)  # d = (1, 0, 0), c = a x d along -z
        for q in (Q,):
            np.testing.assert_allclose(q.T @ q, np.eye(3), atol=1e-14)

    def test_nodes_on_one_line_are_an_error(self):
        X = np.array([(0, 0, 0), (1, 0, 0), (2, 0, 0)], dtype=float)
        with self.assertRaises(ValueError):
            local_element_axes(X, np.array([[0, 1, 2]]), (1, 2, 3))


class ReadingTests(unittest.TestCase):
    def test_frames_of_the_block(self):
        """One frame per element, a along the element's first edge."""
        _, model = load("bk_hgo_local_axes")
        block = model.mesh.blocks[0]
        bound, issues = bind_material(model.material(model.domain_of(block.name).material), model, uncoupled=True)
        self.assertIsNotNone(bound, issues)
        fields, issues = element_maps(model, block, bound)
        Q = fields["mat_axis"]
        self.assertEqual(Q.shape, (8, 3, 3))
        X = np.asarray(model.mesh.nodes, dtype=float)
        a = X[block.connectivity[:, 1]] - X[block.connectivity[:, 0]]
        np.testing.assert_allclose(Q[:, :, 0], a / np.linalg.norm(a, axis=1, keepdims=True), atol=1e-15)
        self.assertGreater(abs(Q[0] - Q[7]).max(), 0.03)
        self.assertEqual([i.status for i in issues], [IMPLEMENTED])
        self.assertEqual(rows(model)["mat_axis local 1,2,4, part Part1"][0], IMPLEMENTED)

    def test_a_record_wins_and_the_report_says_so(self):
        _, model = load("bk_hgo_local_axes_record")
        status, note = rows(model)["mat_axis local 1,2,4, part Part1"]
        self.assertEqual(status, NO_EFFECT)
        self.assertIn("replaced by the part's ElementData mat_axis record", note)
        self.assertEqual(rows(model)["ElementData mat_axis, part Part1"][0], IMPLEMENTED)
        self.assertTrue(inspect_model(model).runnable)

    def test_a_record_on_another_part_of_the_material_is_refused(self):
        """FEBio makes a part's mat_axis record the axes of the material on
        every part (ParseMaterialAxes); a second part of the material with
        no rows in it has undefined axes in FEBio, so it is refused."""
        _, model = load("bk_hgo_local_axes_record")
        record = next(r for r in model.mesh_data if r.attrs.get("type") == "mat_axis")
        record.attrs["elem_set"] = "Other"
        model.domains.append(replace(model.domains[0], name="Other"))
        block = next(b for b in model.mesh.blocks if b.name == "Part1")
        bound, _ = bind_material(model.material("vessel"), model, uncoupled=True)
        _, issues = element_maps(model, block, bound)
        status = [(i.status, i.note) for i in issues if i.febio_name.startswith("mat_axis local")]
        self.assertEqual(len(status), 1)
        self.assertEqual(status[0][0], NOT_SUPPORTED)
        self.assertIn("part Other of the same material", status[0][1])

    def test_what_is_refused(self):
        """A node number past the element's nodes (tri3 has no node 4), and
        the type inside a mixture, where FEBio would compose it with the
        mixture's frame."""
        _, model = load("bk_hgo_local_axes")
        material = model.material("vessel").params
        axis = material.child("mat_axis")
        axis.child("local").value = np.array([1.0, 2.0, 9.0])
        status, note = rows(model)["mat_axis local 1,2,9, part Part1"]
        self.assertEqual((status, note), (NOT_SUPPORTED, "the element has fewer nodes"))
        mixture = Record(
            "material",
            attrs={"type": "solid mixture"},
            children=[
                Record(
                    "solid",
                    attrs={"type": "HGO unconstrained"},
                    children=[
                        *(
                            Record(k, value=v)
                            for k, v in {"c": 1, "k1": 1, "k2": 1, "kappa": 0.1, "gamma": 10, "k": 10}.items()
                        ),
                        axes_record([0, 0, 0]),
                    ],
                ),
                Record("solid", attrs={"type": "neo-Hookean"}, children=[Record("E", value=1), Record("v", value=0.3)]),
            ],
        )
        bound, issues = bind_material(mixture)
        self.assertIsNone(bound)
        self.assertTrue(any("not inside a mixture" in i.note for i in issues if i.status == NOT_SUPPORTED))


# Newton iterations per time step: FEBio's, and this code's where its first
# time step differs. The first iterates of a time step that starts at the
# reference state depend on HGO's fiber switch (E >= 0 with E about 1e-16),
# which the rounding of each device decides at each point
# (docs/design/materials.md, section 4.3, AF5). Measured on CPU under Linux
# ("cpu") and under Windows ("cpu, windows", on the processor that gives the
# "cpu" counts under Linux) and on a Tesla P100 ("cuda"); another GPU may round
# otherwise.
ROUNDING = DEVICE.split(":")[0]
if ROUNDING == "cpu" and sys.platform == "win32":
    ROUNDING = "cpu, windows"
FEBIO_ITERATIONS = {
    "bk_hgo_local_axes": [5, 4, 4, 4, 4, 4, 4, 4, 4, 3],
    "bk_hgo_local_axes_triple": [7, 3, 3, 3, 3, 3, 3, 3, 3, 3],
    "bk_penta6_hgo_local_axes": [5, 4, 4, 4, 4, 4, 3, 3, 3, 3],
    "bk_hgo_local_axes_record": [5, 4, 4, 4, 4, 4, 4, 4, 4, 4],
}
FIRST_TIME_STEP = {
    ("bk_hgo_local_axes_triple", "cuda"): 6,
    ("bk_hgo_local_axes_triple", "cpu, windows"): 6,
    ("bk_penta6_hgo_local_axes", "cpu"): 6,
    ("bk_penta6_hgo_local_axes", "cpu, windows"): 6,
    ("bk_hgo_local_axes_record", "cpu"): 6,
    ("bk_hgo_local_axes_record", "cpu, windows"): 6,
    ("bk_hgo_local_axes_record", "cuda"): 6,
}


def expected_iterations(case):
    counts = list(FEBIO_ITERATIONS[case])
    counts[0] = FIRST_TIME_STEP.get((case, ROUNDING), counts[0])
    return counts


class FebioAgreementTests(unittest.TestCase):
    def check(self, case, model=None):
        ref, read = load(case)
        model = model or read
        results = run(build_system(model, device=DEVICE))
        records = {r["data"][0]: np.array(r["values"]) for r in ref["records"]}
        nodal = records["ux"]
        u = np.stack([s.displacement for s in results.states])
        R = np.stack([s.reaction_force for s in results.states])
        stress = np.stack([s.stress["Part1"] for s in results.states])
        for name, mine, logged in (
            ("u", u, nodal[..., :3]),
            ("R", R, nodal[..., 3:]),
            ("stress", stress, records["sx"]),
        ):
            with self.subTest(name):
                np.testing.assert_allclose(mine, logged, rtol=0, atol=1e-9 * abs(logged).max())
        self.assertEqual(results.iterations, expected_iterations(case))
        return results, nodal

    def test_hex8_local_0_0_0(self):
        """Displacement, reaction force and stress at every state to 1e-9 of
        the largest value (measured 5e-13, 1.4e-12 and 3.8e-12 on CPU), in
        FEBio's iterations in each time step. The free nodes move up to
        0.072 sideways, which is the frames' doing."""
        _, nodal = self.check("bk_hgo_local_axes")
        self.assertGreater(abs(nodal[..., 1:3]).max(), 0.07)

    def test_hex8_local_2_7_4(self):
        """The triple 2,7,4: the same tolerances (measured 5e-13, 3.5e-12,
        6.5e-13). FEBio's iterations on CPU under Linux; on a Tesla P100 and
        on CPU under Windows the first time step takes 6 against FEBio's 7
        (FIRST_TIME_STEP)."""
        self.check("bk_hgo_local_axes_triple")

    def test_penta6_local_0_0_0(self):
        """Sixteen penta6, nodes 1, 2, 4 of the wedge (measured 5e-13,
        1.6e-12, 3.0e-12). FEBio takes 5 iterations in the first time step,
        as a Tesla P100 does, and the CPU 6; the nine others are FEBio's on
        both (FIRST_TIME_STEP)."""
        self.check("bk_penta6_hgo_local_axes")

    def test_a_record_and_local_axes_is_the_record_alone(self):
        """With an ElementData record the local frames are not used: the
        run equals the same input without <mat_axis> to round-off, and both
        agree with FEBio's run of the input with both (measured 3.9e-12,
        3.1e-12, 5.7e-13), which is 0.19 of the largest reaction away from
        FEBio's run with the local frames alone. First time step: 6
        iterations on CPU and on a Tesla P100 against FEBio's 5."""
        both, nodal = self.check("bk_hgo_local_axes_record")
        _, model = load("bk_hgo_local_axes_record")
        material = model.material("vessel").params
        material.children = [c for c in material.children if c.tag != "mat_axis"]
        alone = run(build_system(model, device=DEVICE))
        for a, b in zip(both.states, alone.states, strict=True):
            np.testing.assert_allclose(a.displacement, b.displacement, rtol=0, atol=1e-14)
        local = np.array(next(r["values"] for r in load("bk_hgo_local_axes")[0]["records"] if r["data"][0] == "ux"))
        self.assertGreater(abs(local - nodal).max(), 0.1 * abs(nodal).max())


if __name__ == "__main__":
    unittest.main()
