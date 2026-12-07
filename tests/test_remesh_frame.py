# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""febio_warp.remesh (tools/remesh_frame.py) on the frame of `tv_small_deploy`: a line2 frame of
432 elements, 27 junctions, nine anchor nodes in eight node sets, one node set
of the whole frame (`FrameAll`, which the crimp moves) and the Edge list the
four interfaces use.

What is held: the input outside the frame is unchanged; junctions, the nodes
of the partial node sets and their positions are kept; the frame's length
along its struts is kept (straight struts here); the whole-frame set and the
Edge list are rewritten to the new frame; line3 elements put their middle
node at the middle of the arc; the result reads and is runnable. That FEBio
reads it too: the remeshed deployments tv_small_deploy_line2_L05, _line3_L05
and _sub2 have FEBio references of their own (tests/test_tpvr_small_deploy.py).
"""

import importlib
import pathlib
import re
import unittest

import numpy as np
from support import setUpModule, tearDownModule  # noqa: F401

from febio_warp.analysis.steps import inspect_model
from febio_warp.io import read_feb_string

ROOT = pathlib.Path(__file__).resolve().parents[1]
DECK = ROOT / "references" / "small_problems" / "inputs" / "tv_small_deploy.feb"


def tool():
    return importlib.import_module("febio_warp.remesh")


def frame_of(model):
    block = next(b for b in model.mesh.blocks if b.name == "Frame")
    return block, np.asarray(model.mesh.nodes)


def outside_frame(text):
    """The text with the sections the tool may change taken out."""
    for pat in (
        r"<Nodes.*?</Nodes>",
        r'<Elements type="line[23]" name="Frame">.*?</Elements>',
        r'<NodeSet name="FrameAll">.*?</NodeSet>',
        r'<Edge name="Beam">.*?</Edge>',
    ):
        text = re.sub(pat, "", text, flags=re.S)
    return text


class RemeshFrame(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.remesh = staticmethod(tool().remesh)
        cls.text = DECK.read_text()
        cls.model = read_feb_string(cls.text)

    def check(self, text, summary, element, length_rtol=1e-12):
        model = read_feb_string(text)
        self.assertEqual(outside_frame(text), outside_frame(self.text))
        report = inspect_model(model)
        self.assertTrue(report.runnable, msg=report.table())
        block, X = frame_of(model)
        old, X0 = frame_of(self.model)
        self.assertEqual(block.febio_type, element)
        self.assertEqual(len(block.connectivity), summary["elements_after"])
        # The nodes of the partial node sets keep their positions.
        for name, ids in self.model.mesh.node_sets.items():
            if name in ("FrameAll",) or not set(np.asarray(ids)) & set(old.connectivity.ravel()):
                continue
            np.testing.assert_allclose(X[model.mesh.node_set_indices(name)], X0[self.model.mesh.node_set_indices(name)])
        # The whole-frame set is the new frame.
        self.assertEqual(set(model.mesh.node_set_indices("FrameAll")), set(np.unique(block.connectivity)))
        # Junctions: the same count of nodes with four elements.
        ends = block.connectivity[:, :2]
        degree = np.bincount(ends.ravel())
        self.assertEqual(int((degree == 4).sum()), 27)
        # The length along the struts: kept where the frame is only refined.
        length = np.linalg.norm(X[ends[:, 1]] - X[ends[:, 0]], axis=1).sum()
        length0 = np.linalg.norm(X0[old.connectivity[:, 1]] - X0[old.connectivity[:, 0]], axis=1).sum()
        np.testing.assert_allclose(length, length0, rtol=length_rtol)
        if element == "line3":
            mid = 0.5 * (X[block.connectivity[:, 0]] + X[block.connectivity[:, 1]])
            np.testing.assert_allclose(X[block.connectivity[:, 2]], mid, atol=1e-12)
        return model

    def test_subdivided(self):
        text, summary = self.remesh(self.text, subdivide=2)
        model = self.check(text, summary, "line2")
        self.assertEqual(summary["elements_after"], 864)
        # Every original node is kept, at its place.
        block, X = frame_of(model)
        np.testing.assert_allclose(X[: len(self.model.mesh.nodes)], np.asarray(self.model.mesh.nodes))
        self.assertEqual(text.count("<line2 id="), 864)

    def test_by_length(self):
        text, summary = self.remesh(self.text, length=0.5)
        self.check(text, summary, "line2")
        self.assertLess(abs(summary["element_length"][1] - 0.5), 0.02)

    def test_line3(self):
        text, summary = self.remesh(self.text, subdivide=1, element="line3")
        self.check(text, summary, "line3")
        self.assertEqual(summary["elements_after"], 432)
        # The Edge list: two line2 segments of each line3 element.
        self.assertEqual(text.count("<line2 id="), 864)

    def test_an_edge_list_that_is_not_the_frame(self):
        """An Edge list with a frame element listed twice and one left out
        (as the published project 152 inputs have four of each): the new
        segments in each are listed as often; with edge="frame", once."""
        lines = re.findall(r'[ \t]*<line2 id="\d+">[^<]*</line2>\n', self.text)
        doubled, left_out = lines[10], lines[20]
        text = self.text.replace(left_out, "").replace(doubled, doubled + doubled.replace('id="11"', 'id="999"'))
        out, summary = self.remesh(text, subdivide=2)
        self.assertEqual(summary["edge_list_of_input"]["Beam"], "1 frame elements not listed, 1 listed more than once")
        self.assertEqual(out.count("<line2 id="), 864 - 2 + 2)
        pairs = re.findall(r"<line2 id=\"\d+\">(\d+),(\d+)</line2>", out)
        counts = {}
        for pair in pairs:
            counts[frozenset(pair)] = counts.get(frozenset(pair), 0) + 1
        self.assertEqual(sorted(counts.values()).count(2), 2)
        out, _ = self.remesh(text, subdivide=2, edge="frame")
        self.assertEqual(out.count("<line2 id="), 864)

    def test_references_it_does_not_rewrite_are_refused(self):
        """An element set of frame elements (every frame element gets a new
        id), and a discrete set on a frame node that a coarser frame drops."""
        frame = re.search(r'<Elements type="line2" name="Frame">(.*?)</Elements>', self.text, re.S).group(1)
        first = re.search(r'<elem id="(\d+)">', frame).group(1)
        with_set = self.text.replace("</Mesh>", f'<ElementSet name="few">{first}</ElementSet>\n\t</Mesh>', 1)
        with self.assertRaisesRegex(ValueError, "ElementSet 'few'"):
            self.remesh(with_set, subdivide=2)
        before = {int(v) for v in re.findall(r"\d+", re.sub(r'<elem id="\d+">', "", frame))}
        out, _ = self.remesh(self.text, length=3.0)
        gone = sorted(before - {int(v) for v in re.findall(r'<node id="(\d+)">', out)})
        self.assertTrue(gone)
        pair = f'<DiscreteSet name="spring"><delem>{gone[0]},{min(before)}</delem></DiscreteSet>'
        with_spring = self.text.replace("</Mesh>", pair + "\n\t</Mesh>", 1)
        with self.assertRaisesRegex(ValueError, "DiscreteSet 'spring'"):
            self.remesh(with_spring, length=3.0)
        self.remesh(with_spring, subdivide=2)  # no node is dropped

    def test_a_closed_chain_with_too_few_elements_is_refused(self):
        """A ring of 36 elements (bends of 10 degrees, below the corner angle)
        with no kept node: one line3 element, or two coincident line2 ones,
        would close it."""
        nodes = "".join(
            f'\n\t\t\t<node id="{i + 1}">{float(np.cos(i * np.pi / 18))!r},{float(np.sin(i * np.pi / 18))!r},0</node>'
            for i in range(36)
        )
        elems = "".join(f'\n\t\t\t<elem id="{i + 1}">{i + 1},{(i + 1) % 36 + 1}</elem>' for i in range(36))
        text = (
            '<febio_spec version="4.0"><Mesh><Nodes name="Ring">' + nodes + "\n\t\t</Nodes>"
            '<Elements type="line2" name="Ring">' + elems + "\n\t\t</Elements></Mesh>"
            '<MeshDomains><BeamDomain name="Ring" mat="m"/></MeshDomains></febio_spec>'
        )
        for element, length in (("line3", 100.0), ("line2", 3.0)):
            with self.assertRaisesRegex(ValueError, "too few elements"):
                self.remesh(text, length=length, element=element)
        self.remesh(text, length=0.5)

    def test_coarser(self):
        """Coarser than the input: chords of the polyline, the dropped nodes
        gone from the Nodes section."""
        text, summary = self.remesh(self.text, length=3.0)
        # Chords across the bends below the corner angle: a little shorter.
        model = self.check(text, summary, "line2", length_rtol=1e-3)
        self.assertLess(summary["elements_after"], 432)
        self.assertEqual(len(model.mesh.nodes), len(self.model.mesh.nodes) - (405 - summary["nodes_after"]))


class Manifest(unittest.TestCase):
    """--check regenerates a manifest's outputs byte for byte."""

    def test_check_of_a_small_manifest(self):
        import hashlib
        import json
        import tempfile

        rf = tool()
        raw = DECK.read_bytes()
        made = ROOT / "references" / "small_problems" / "inputs" / "tv_small_deploy_line3_L05.feb"
        entry = {
            "output": "x.feb",
            "source": "tv_small_deploy.feb",
            "source_sha256": hashlib.sha256(raw).hexdigest(),
            "args": ["--length", "0.5", "--element", "line3"],
            "output_sha256": hashlib.sha256(made.read_bytes()).hexdigest(),
        }
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d, "m.json")
            path.write_text(json.dumps({"outputs": [entry]}))
            self.assertEqual(rf.check(str(path), str(DECK.parent), d), [])
            self.assertEqual(pathlib.Path(d, "x.feb").read_bytes(), made.read_bytes())
            path.write_text(json.dumps({"outputs": [dict(entry, output_sha256="0" * 64)]}))
            self.assertEqual(len(rf.check(str(path), str(DECK.parent))), 1)
            path.write_text(json.dumps({"outputs": [dict(entry, source_sha256="0" * 64)]}))
            self.assertIn("source", rf.check(str(path), str(DECK.parent))[0])

    def test_the_tpvr_baseline_manifest(self):
        import os

        source = pathlib.Path(os.environ.get("FEBIO_MODEL_REPOSITORY", "/nonexistent"), "project_152")
        if not source.is_dir():
            self.skipTest("FEBIO_MODEL_REPOSITORY with project_152 is not here")
        self.assertEqual(tool().check(str(ROOT / "tools" / "remeshed_tpvr_baseline.json")), [])


class Wrapper(unittest.TestCase):
    def test_tools_script_runs_the_module(self):
        """`tools/remesh_frame.py` and `tools/gradient_sweep.py` run the package's modules."""
        import subprocess
        import sys

        for name in ("remesh_frame.py", "gradient_sweep.py"):
            done = subprocess.run(
                [sys.executable, str(ROOT / "tools" / name), "--help"], capture_output=True, text=True, timeout=300
            )
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("usage", done.stdout)


if __name__ == "__main__":
    unittest.main()
