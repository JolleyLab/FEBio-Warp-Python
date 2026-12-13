# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""The laid crimp of `febio_warp.crimp`: geometry only, no solve.

A small generated input (a frame of three rings of line2 elements joined by
struts, its middle ring held in z in step 1, inside a triangulated tube whose
facet normals point into the lumen) is crimped by the laid form from a shape
made here (every node on radius R, z unchanged). Held:

- on the straight centreline through the frame's axis the targets are the
  shape itself; on a parallel line, the shape moved by the offset;
- on a circular arc every target is at R from the arc (the section is laid in
  the arc's normal plane), and an arc of radius under 50 R is refused;
- the input's z hold is kept: no z prescribed on the held nodes, z on the rest;
- the lumen check refuses a frame laid into the wall of a narrowing, and
  passes it with the margin reported; the anchor must be in the lumen;
- the shape from a run: x and y at R in double precision, z from the run.
"""

import itertools
import math
import re
import unittest

import numpy as np

from febio_warp import crimp

R = 4.0  # crimp radius
WIRE = 0.2
RINGS = (-6.0, 0.0, 6.0)  # z of the frame's rings; the middle one is held in z
AROUND = 12


def tube_surface(nodes, radius_of_z, z0=-20.0, z1=20.0, around=24, along=40):
    """Triangles of a tube about z, normals toward the axis; appends its nodes."""
    ids = {}
    for k in range(along + 1):
        z = z0 + (z1 - z0) * k / along
        r = radius_of_z(z)
        for j in range(around):
            a = 2 * math.pi * j / around
            nodes.append((r * math.cos(a), r * math.sin(a), z))
            ids[j, k] = len(nodes)
    tris = []
    for k in range(along):
        for j in range(around):
            jn = (j + 1) % around
            q = [ids[j, k], ids[jn, k], ids[jn, k + 1], ids[j, k + 1]]
            # Counterclockwise seen from outside points out: reversed, the normal points to the axis.
            tris += [[q[0], q[2], q[1]], [q[0], q[3], q[2]]]
    return tris


def small_input(radius_of_z=lambda z: 7.0, frame_radius=6.0):
    nodes, rings, beams = [], [], []
    for z in RINGS:
        ring = []
        for j in range(AROUND):
            a = 2 * math.pi * j / AROUND
            nodes.append((frame_radius * math.cos(a), frame_radius * math.sin(a), z))
            ring.append(len(nodes))
        beams += [(ring[j], ring[(j + 1) % AROUND]) for j in range(AROUND)]
        rings.append(ring)
    for lo, hi in itertools.pairwise(rings):
        beams += list(zip(lo, hi))
    frame_count = len(nodes)
    tris = tube_surface(nodes, radius_of_z)

    def join(v):
        return ",".join(map(str, v))

    node_xml = "\n".join(f'\t\t\t<node id="{i + 1}">{join(p)}</node>' for i, p in enumerate(nodes))
    beam_xml = "\n".join(f'\t\t\t<elem id="{i + 1}">{a},{b}</elem>' for i, (a, b) in enumerate(beams))
    tri_xml = "\n".join(f'\t\t\t<tri3 id="{i + 1}">{join(t)}</tri3>' for i, t in enumerate(tris))
    text = f"""<?xml version="1.0" encoding="ISO-8859-1"?>
<febio_spec version="4.0">
\t<Module type="solid"/>
\t<Material>
\t\t<material id="1" name="Frame" type="linear-beam"><density>1</density><E>1</E><G>1</G><A>0.1</A><A1>0.1</A1><A2>0.1</A2><I1>0.001</I1><I2>0.001</I2></material>
\t</Material>
\t<Mesh>
\t\t<Nodes name="All">
{node_xml}
\t\t</Nodes>
\t\t<Elements type="line2" name="Frame">
{beam_xml}
\t\t</Elements>
\t\t<NodeSet name="Fix Stent Z">{join(rings[1])}</NodeSet>
\t\t<NodeSet name="Waist">{join(rings[1])}</NodeSet>
\t\t<Surface name="lumen">
{tri_xml}
\t\t</Surface>
\t</Mesh>
\t<MeshDomains>
\t\t<BeamDomain name="Frame" mat="Frame" type="linear-beam"/>
\t</MeshDomains>
\t<Boundary>
\t\t<bc name="Waist" node_set="Waist" type="zero rotation"><u_dof>1</u_dof><v_dof>1</v_dof><w_dof>1</w_dof></bc>
\t</Boundary>
\t<Step>
\t\t<step id="1" name="Step01">
\t\t\t<Control>
\t\t\t\t<analysis>STATIC</analysis>
\t\t\t\t<time_steps>10</time_steps>
\t\t\t\t<step_size>0.1</step_size>
\t\t\t</Control>
\t\t\t<Boundary>
\t\t\t\t<bc name="Fix Stent Z" node_set="Fix Stent Z" type="zero displacement">
\t\t\t\t\t<x_dof>0</x_dof>
\t\t\t\t\t<y_dof>0</y_dof>
\t\t\t\t\t<z_dof>1</z_dof>
\t\t\t\t</bc>
\t\t\t</Boundary>
\t\t</step>
\t</Step>
\t<LoadData>
\t\t<load_controller id="1" name="LC1" type="loadcurve"><points><pt>0,0</pt><pt>1,1</pt></points></load_controller>
\t</LoadData>
</febio_spec>
"""
    return text, frame_count


def made_shape(text, stretch=1.05):
    """Every frame node on radius R about z; z stretched about the held ring (a crimped frame lengthens)."""
    s = crimp.read_structure(text)
    _, ids = crimp.frame_nodes(s, None)
    X = np.array([s["nodes"][i] for i in ids])
    Y = X + crimp.onto_cylinder(X, (0.0, 0.0), R, "frame")
    Y[:, 2] = stretch * X[:, 2]
    return dict(ids=np.array(ids), X=X, Y=Y, radius=R, center=np.zeros(2))


def targets(text, **kw):
    """The laid targets of the frame nodes, from the written maps (reference + displacement)."""
    out, summary = crimp.crimp(text, R, "laid", shape=made_shape(text), **kw)
    return out, summary


def maps(out, name):
    m = re.search(rf'<NodeData name="{name}"[^>]*>(.*?)</NodeData>', out, re.S)
    return np.array([float(v) for v in re.findall(r">([^<]+)</node>", m.group(1))])


class LaidCrimpTests(unittest.TestCase):
    def setUp(self):
        self.text, self.n = small_input()
        self.shape = made_shape(self.text)

    def test_straight_line_gives_the_shape(self):
        out, summary = targets(self.text)
        np.testing.assert_allclose(summary["targets"], self.shape["Y"], rtol=0, atol=1e-12)
        dx = maps(out, "crimp_CrimpFrame_dx")
        np.testing.assert_allclose(dx, self.shape["Y"][:, 0] - self.shape["X"][:, 0], rtol=0, atol=1e-12)

    def test_parallel_line_translates(self):
        line = [(1.0, 0.5, -50.0), (1.0, 0.5, 50.0)]
        _, summary = targets(self.text, centreline=line)
        np.testing.assert_allclose(summary["targets"], self.shape["Y"] + [1.0, 0.5, 0.0], rtol=0, atol=1e-12)

    def test_arc_lays_each_section_in_its_normal_plane(self):
        rho = 60.0 * R  # above the 50 R limit
        a = np.linspace(-0.3, 0.3, 400)
        line = np.c_[rho * (1 - np.cos(a)), np.zeros_like(a), rho * np.sin(a)]  # through the origin, tangent z there
        _, summary = targets(self.text, centreline=line)
        P = summary["targets"]
        # Distance of each target to the arc's circle (center (rho, 0, 0), in the x-z plane).
        q = P - [rho, 0.0, 0.0]
        in_plane = np.hypot(q[:, 0], q[:, 2])
        d = np.hypot(in_plane - rho, q[:, 1])
        np.testing.assert_allclose(d, R, rtol=0, atol=1e-4)
        anchor = P[np.isclose(self.shape["X"][:, 2], 0.0)]
        np.testing.assert_allclose(anchor.mean(0), [0.0, 0.0, 0.0], atol=1e-9)

    def test_tight_arc_is_refused(self):
        rho = 20.0 * R
        a = np.linspace(-0.6, 0.6, 400)
        line = np.c_[rho * (1 - np.cos(a)), np.zeros_like(a), rho * np.sin(a)]
        with self.assertRaisesRegex(ValueError, "radius of curvature"):
            targets(self.text, centreline=line)

    def test_tilted_anchor_is_refused(self):
        line = [(-5.0, 0.0, -50.0), (5.0, 0.0, 50.0)]
        with self.assertRaisesRegex(ValueError, "turn|tilted"):
            targets(self.text, centreline=line)

    def test_z_hold_kept(self):
        out, _ = targets(self.text)
        self.assertIn('<bc name="Fix Stent Z"', out)
        held = set(crimp.read_structure(self.text)["node_sets"]["Fix Stent Z"])
        zset = re.search(r'<NodeSet name="CrimpFrameZ">(.*?)</NodeSet>', out, re.S).group(1)
        zids = {int(v) for v in re.findall(r"\d+", zset)}
        self.assertEqual(zids & held, set())
        self.assertEqual(len(zids), self.n - len(held))
        self.assertEqual(len(maps(out, "crimp_CrimpFrameZ_dz")), self.n - len(held))
        # The written input reads as the original: one step, three crimp conditions added.
        s = crimp.read_structure(out)
        self.assertEqual(
            [bc["name"] for bc in s["steps"][0]["bcs"]], ["Fix Stent Z", "CrimpFrameX", "CrimpFrameY", "CrimpFrameZ"]
        )

    def test_needs_the_anchor(self):
        text = self.text.replace("<z_dof>1</z_dof>", "<z_dof>0</z_dof>")
        with self.assertRaisesRegex(ValueError, "anchors"):
            crimp.crimp(text, R, "laid", shape=made_shape(text))

    def test_lumen_check_passes_with_margin(self):
        _, summary = targets(self.text, lumen=("lumen",), wire_radius=WIRE)
        self.assertIn("smallest clearance", summary["lumen"])
        # Lumen 7 against frame radius 4: the tube's chords are inside 7 by 7 (1 - cos(pi / 24)).
        smallest = float(re.search(r"smallest clearance ([-\d.e]+)", summary["lumen"]).group(1))
        self.assertAlmostEqual(smallest, 7.0 * math.cos(math.pi / 24) - R, delta=0.05)

    def test_lumen_check_refuses_a_narrowing(self):
        # The lumen narrows to 3.5 beyond z = 4: the distal ring (z 6.3 crimped) is in the wall.
        text, _ = small_input(lambda z: 7.0 if z < 3.0 else 3.5)
        with self.assertRaisesRegex(ValueError, r"refused: 12 frame nodes"):
            crimp.crimp(text, R, "laid", shape=made_shape(text), lumen=("lumen",), wire_radius=WIRE)

    def test_lumen_check_on_a_later_state(self):
        # The lumen's nodes moved out by 1 (a state of the run): the clearance grows by about 1.
        s = crimp.read_structure(self.text)
        moved = {n: x * [8.0 / 7.0, 8.0 / 7.0, 1.0] for n, x in s["nodes"].items() if n > self.n}
        P = made_shape(self.text)["Y"]
        before = crimp.lumen_check(self.text, ["lumen"], P, (0, 0, 0), WIRE)["smallest"]
        after = crimp.lumen_check(self.text, ["lumen"], P, (0, 0, 0), WIRE, positions=moved)["smallest"]
        self.assertAlmostEqual(
            after - before, 8.0 / 7.0 * 7.0 * math.cos(math.pi / 24) - 7.0 * math.cos(math.pi / 24), delta=1e-6
        )

    def test_lumen_check_needs_the_anchor_inside(self):
        # The facets reversed: their normals point out of the lumen.
        text = re.sub(r'<tri3 id="(\d+)">(\d+),(\d+),(\d+)</tri3>', r'<tri3 id="\1">\2,\4,\3</tri3>', self.text)
        with self.assertRaisesRegex(ValueError, "lumen side"):
            crimp.crimp(text, R, "laid", shape=made_shape(text), lumen=("lumen",), wire_radius=WIRE)


class ShapeFromRunTests(unittest.TestCase):
    def test_x_y_recomputed_z_taken(self):
        text, n = small_input()
        s = crimp.read_structure(text)
        X = np.array([s["nodes"][i] for i in sorted(s["nodes"])])
        U = np.zeros_like(X)
        U[:n] = crimp.onto_cylinder(X[:n], (0, 0), R, "frame").astype(np.float32)  # a plot file's precision
        U[:n, 2] = 0.01 * X[:n, 2]
        shape = crimp.shape_from_run(text, U, R)
        np.testing.assert_allclose(np.hypot(*shape["Y"][:, :2].T), R, rtol=0, atol=1e-12)
        np.testing.assert_allclose(shape["Y"][:, 2], 1.01 * shape["X"][:, 2], rtol=0, atol=1e-12)

    def test_not_a_radial_crimp_is_refused(self):
        text, _ = small_input()
        s = crimp.read_structure(text)
        U = np.zeros((len(s["nodes"]), 3))
        with self.assertRaisesRegex(ValueError, "not at radius"):
            crimp.shape_from_run(text, U, R)


class FrameAloneTests(unittest.TestCase):
    def test_keeps_the_frame_and_its_holds_only(self):
        text, n = small_input()
        alone = crimp.frame_alone(text)
        s = crimp.read_structure(alone)
        self.assertEqual(len(s["nodes"]), n)
        self.assertEqual(s["surfaces"], {})
        self.assertIn("STATIC", alone)
        self.assertEqual([bc["name"] for bc in s["steps"][0]["bcs"]], ["Fix Stent Z"])
        self.assertEqual([bc["name"] for bc in s["model_bcs"]], ["Waist"])


if __name__ == "__main__":
    unittest.main()
