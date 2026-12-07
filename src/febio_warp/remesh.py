# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Remesh the beam frame of a FEBio input: resample it along its struts.

    python -m febio_warp.remesh in.feb out.feb --length 0.5
    python -m febio_warp.remesh in.feb out.feb --subdivide 2 --element line3
    python -m febio_warp.remesh --check tools/remeshed_tpvr_baseline.json [--out DIR]

(`tools/remesh_frame.py` runs the same.)

A device frame is a line2 part of `linear-beam` (or `invariant-beam`)
elements. Its density is a choice of the input, not of the problem: FEBio's
two-node beam needs short elements, its three-node beam and the invariant
beam of this code far fewer (docs/design/beams.md). This module writes an
input that differs from the original in the frame only, so that FEBio reads
it as it reads the original and the two codes can be run at any density.

What is kept:

- Every node where the frame is not a simple chain: a junction (a node of
  more than two elements) and an end (a node of one); and every corner, a
  node where the frame turns by more than `--corner` degrees (15 by
  default: the apex of a zigzag of straight struts), so that a resampled
  strut keeps its shape.
- Every frame node that a node set of the input names, unless the set holds
  the whole frame (then the set is rewritten to the new frame nodes), and
  every node the frame shares with another part.
- Everything outside the frame, byte for byte, except the Nodes section
  (frame nodes dropped, new nodes appended with ids above the largest),
  the frame's Elements section (new elements with ids above the largest
  element id: FEBio wants ids ascending within a section and unique), node
  sets that hold the whole frame, and an Edge list that holds the frame's
  elements (rewritten to the new elements; with line3 elements as two line2
  segments each, so an edge-to-surface interface sees the same polyline).
  Each new segment is listed as many times as the original segment it lies
  in: the published project 152 inputs list four frame elements twice and
  leave four out, and FEBio weights an edge node by half the length of its
  listed segments. `--edge frame` lists the whole frame once instead.

The frame between kept nodes is a chain, a strut. Each chain is resampled
along its polyline: `--length` gives each chain round(length of chain /
target) elements of equal length (at least one), `--subdivide k` splits
every element into k. Line3 elements put their middle node at the middle
of the arc. The polyline of the original is the geometry: a coarser mesh
takes chords of it, a finer one points on it.

Refused: a frame element that is not line2; a node set that holds part of
the frame and a node of a chain that is dropped (cannot happen: such nodes
are kept); an Edge list with a segment that is not a frame element; a
closed chain that would get too few elements; a reference this tool does
not rewrite (a discrete set or a node_data log on a dropped frame node, an
element set, an element_data log or mesh data on frame elements, which all
get new ids).

FEBio counterpart: none (FEBio Studio has mesh refinement of a part, not of
a beam along its struts).
"""

from __future__ import annotations

import argparse
import itertools
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

import numpy as np


def refuse_outside_references(text, part, dropped, frame_elements):
    """Refuse an input that names frame nodes or elements where this tool
    does not rewrite them: a discrete set or a log list on a dropped node,
    an element set, a log list or mesh data on a frame element (every frame
    element gets a new id). Node sets, other parts and Edge lists are handled."""

    def ids(body):
        return {int(v) for v in re.findall(r"\d+", body)}

    problems = []
    for name, body in re.findall(r'<DiscreteSet name="([^"]*)"[^>]*>(.*?)</DiscreteSet>', text, re.S):
        if ids(body) & dropped:
            problems.append(f"DiscreteSet {name!r} names frame nodes that are dropped")
    for body in re.findall(r"<node_data\b[^>]*>([^<]*)</node_data>", text):
        if ids(body) & dropped:
            problems.append("a node_data log lists frame nodes that are dropped")
    for name, body in re.findall(r'<ElementSet name="([^"]*)"[^>]*>(.*?)</ElementSet>', text, re.S):
        if ids(body) & frame_elements:
            problems.append(f"ElementSet {name!r} names frame elements")
    for body in re.findall(r"<element_data\b[^>]*>([^<]*)</element_data>", text):
        if ids(body) & frame_elements:
            problems.append("an element_data log lists frame elements")
    for tag in re.findall(r"<ElementData\b[^>]*>", text):
        if f'elem_set="{part}"' in tag:
            problems.append(f"mesh data on the frame part {part!r}")
    if problems:
        raise ValueError("not remeshed: " + "; ".join(problems))


def _ints(text: str) -> list[int]:
    return [int(v) for v in re.split(r"[,\s]+", text.strip()) if v]


def read_structure(text: str) -> dict:
    """Nodes, line parts, node sets and edges of a FEBio 4 input, by id."""
    root = ET.fromstring(text)
    mesh = root.find("Mesh")
    if mesh is None:
        raise ValueError("no <Mesh> section (FEBio 4 format expected)")
    nodes = {}
    for block in mesh.findall("Nodes"):
        for nd in block.findall("node"):
            nodes[int(nd.get("id"))] = np.array([float(v) for v in nd.text.split(",")])
    parts, max_elem = {}, 0
    for block in mesh.findall("Elements"):
        conn = [(int(e.get("id")), _ints(e.text)) for e in block.findall("elem")]
        max_elem = max([max_elem] + [i for i, _ in conn])
        parts[block.get("name")] = (block.get("type"), conn)
    node_sets = {ns.get("name"): _ints(ns.text or "") for ns in mesh.findall("NodeSet")}
    edges = {e.get("name"): [(c.tag, _ints(c.text)) for c in e] for e in mesh.findall("Edge")}
    beam_parts = []
    domains = root.find("MeshDomains")
    if domains is not None:
        beam_parts = [d.get("name") for d in domains.findall("BeamDomain")]
    return dict(nodes=nodes, parts=parts, max_elem=max_elem, node_sets=node_sets, edges=edges, beam_parts=beam_parts)


def chains(conn: list[tuple[int, int]], kept: set[int]) -> list[list[int]]:
    """The frame split at its kept nodes into chains of node ids, each from a
    kept node to a kept node (the two may be one, for a closed loop that has
    one kept node). A loop with no kept node starts at its smallest id."""
    nbrs = defaultdict(list)
    for a, b in conn:
        nbrs[a].append(b)
        nbrs[b].append(a)
    stops = set(kept) | {n for n, v in nbrs.items() if len(v) != 2}
    used, out = set(), []

    def walk(start, nxt):
        path = [start, nxt]
        prev, cur = start, nxt
        used.add(frozenset((start, nxt)))
        while cur not in stops:
            a, b = nbrs[cur]
            step = b if a == prev else a
            if frozenset((cur, step)) in used:
                break
            used.add(frozenset((cur, step)))
            prev, cur = cur, step
            path.append(cur)
        return path

    for s in sorted(stops):
        for n in nbrs[s]:
            if frozenset((s, n)) not in used:
                out.append(walk(s, n))
    for a, b in conn:  # loops without a stop
        if frozenset((a, b)) not in used:
            stops.add(min(a, b))
            out.append(walk(min(a, b), b if a == min(a, b) else a))
    return out


def resample(points: np.ndarray, count: int, line3: bool) -> np.ndarray:
    """Points at equal arc length along a polyline: count + 1 ends, and with
    line3 the count middles between them (in the order end, middle, end, ...)."""
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    per = 2 if line3 else 1
    targets = np.linspace(0.0, s[-1], per * count + 1)
    return np.stack([np.interp(targets, s, points[:, k]) for k in range(3)], axis=1)


def corners(conn: list[tuple[int, int]], nodes: dict, angle: float) -> set[int]:
    """Nodes of two elements where the frame turns by more than `angle` degrees."""
    nbrs = defaultdict(list)
    for a, b in conn:
        nbrs[a].append(b)
        nbrs[b].append(a)
    out = set()
    for n, (a, b) in ((n, v) for n, v in nbrs.items() if len(v) == 2):
        u, w = nodes[n] - nodes[a], nodes[b] - nodes[n]
        cos = float(u @ w / (np.linalg.norm(u) * np.linalg.norm(w)))
        if np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))) > angle:
            out.add(n)
    return out


def remesh(
    text: str,
    part: str | None = None,
    length: float | None = None,
    subdivide: int | None = None,
    element="line2",
    corner: float = 15.0,
    edge: str = "input",
):
    """The input text with its frame remeshed, and a summary dict."""
    if (length is None) == (subdivide is None):
        raise ValueError("give one of length and subdivide")
    if edge not in ("input", "frame"):
        raise ValueError(f'edge must be "input" or "frame", got {edge!r}')
    if element not in ("line2", "line3"):
        raise ValueError(f"element must be line2 or line3, got {element!r}")
    st = read_structure(text)
    if part is None:
        candidates = [p for p in st["beam_parts"] if st["parts"].get(p, ("",))[0] in ("line2", "line3")]
        if len(candidates) != 1:
            raise ValueError(f"name the frame part with --part (beam parts: {candidates})")
        part = candidates[0]
    kind, elems = st["parts"][part]
    if kind != "line2":
        raise ValueError(f"part {part!r} is {kind}: only a line2 frame is remeshed")
    conn = [tuple(c) for _, c in elems]
    frame = {n for c in conn for n in c}
    nodes = st["nodes"]
    # Kept nodes: in a node set that does not hold the whole frame, or shared with another part.
    whole_sets, kept = [], set()
    for name, ids in st["node_sets"].items():
        inside = frame.intersection(ids)
        if not inside:
            continue
        if inside == frame:
            whole_sets.append(name)
        else:
            kept |= inside
    for other, (_, oconn) in st["parts"].items():
        if other != part:
            kept |= frame.intersection(n for _, c in oconn for n in c)
    kept |= corners(conn, nodes, corner)
    paths = chains(conn, kept)
    # The new frame.
    next_node = max(nodes) + 1
    new_nodes, new_elems, frame_nodes = {}, [], set()
    lengths = []
    # Each new segment between consecutive points of a chain (a line2
    # element, or half of a line3 element) and the original segment it lies
    # in, for the Edge lists.
    origin = []
    for path in paths:
        pts = np.array([nodes[n] for n in path])
        total = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        count = len(path) - 1
        if length is not None:
            count = max(1, int(round(total / length)))
        else:
            count *= subdivide
        line3 = element == "line3"
        if subdivide is not None:
            # Keep every original node, with its id: split each element into
            # k (line3: 2k pieces, every second point a middle node).
            per = subdivide * (2 if line3 else 1)
            ids = [path[0]]
            for a, b, nb in zip(pts[:-1], pts[1:], path[1:], strict=True):
                for j in range(1, per):
                    new_nodes[next_node] = a + (b - a) * j / per
                    ids.append(next_node)
                    next_node += 1
                ids.append(nb)
        else:
            sample = resample(pts, count, line3)
            ids = [path[0]]
            for p in sample[1:-1]:
                new_nodes[next_node] = p
                ids.append(next_node)
                next_node += 1
            ids.append(path[-1])
        # A closed chain with at most one kept node needs at least three
        # elements, or its elements repeat a node or each other.
        if path[0] == path[-1] and len(ids) - 1 < (6 if line3 else 3):
            raise ValueError(f"a closed chain at node {path[0]} would have too few elements: use a shorter length")
        frame_nodes.update(ids)
        # The original segment of each new one: the one that holds its middle,
        # by arc length (every new point lies on the original polyline).
        where = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        xs = np.array([new_nodes[n] if n in new_nodes else nodes[n] for n in ids])
        steps = np.linalg.norm(np.diff(xs, axis=0), axis=1)
        arc = np.concatenate([[0.0], np.cumsum(steps)]) * (total / max(float(steps.sum()), 1e-300))
        for k, (a, b) in enumerate(itertools.pairwise(ids)):
            i = int(np.clip(np.searchsorted(where, 0.5 * (arc[k] + arc[k + 1])) - 1, 0, len(path) - 2))
            origin.append(((a, b), frozenset((path[i], path[i + 1]))))
        if line3:
            for k in range(0, len(ids) - 1, 2):
                new_elems.append((ids[k], ids[k + 2], ids[k + 1]))
        else:
            new_elems.extend(itertools.pairwise(ids))
        lengths.append(total / count)
    dropped = sorted(frame - frame_nodes)
    refuse_outside_references(text, part, set(dropped), {i for i, _ in elems})
    # Text surgery, in the input's own line ends.
    nl = "\r\n" if "\r\n" in text else "\n"
    out = text
    # 1. Nodes: drop the frame nodes no chain keeps, append the new ones.
    if dropped:
        drop = set(dropped)
        out = re.sub(
            r'[ \t]*<node id="(\d+)">[^<]*</node>\r?\n',
            lambda m: "" if int(m.group(1)) in drop else m.group(0),
            out,
        )
    last_nodes = [m.start() for m in re.finditer(r"</Nodes>", out)][-1]
    indent = re.search(r"\n([ \t]*)<node id=", out).group(1)
    added = "".join(
        f'{indent}<node id="{i}">{",".join(repr(float(v)) for v in p)}</node>{nl}' for i, p in new_nodes.items()
    )
    line_start = out.rfind("\n", 0, last_nodes) + 1
    out = out[:line_start] + added + out[line_start:]
    # 2. The frame's Elements section.
    m = re.search(
        r'(<Elements type="line2" name="' + re.escape(part) + r'">)(.*?)(\r?\n([ \t]*)</Elements>)', out, re.S
    )
    if m is None:
        raise ValueError(f"cannot find the Elements section of {part!r}")
    eindent = re.search(r"\n([ \t]*)<elem ", m.group(2)).group(1)
    first = st["max_elem"] + 1
    body = "".join(
        f'{nl}{eindent}<elem id="{first + k}">{",".join(map(str, c))}</elem>' for k, c in enumerate(new_elems)
    )
    out = out[: m.start()] + f'<Elements type="{element}" name="{part}">' + body + m.group(3) + out[m.end() :]
    # 3. Node sets that hold the whole frame.
    for name in whole_sets:
        old = st["node_sets"][name]
        others = [n for n in old if n not in frame]
        ids = sorted(set(others) | frame_nodes)
        pat = re.compile(r'(<NodeSet name="' + re.escape(name) + r'">)(.*?)(</NodeSet>)', re.S)
        out = pat.sub(lambda mm, ids=ids: mm.group(1) + ",".join(map(str, ids)) + mm.group(3), out, count=1)
    # 4. Edge lists over the frame. A new segment is in the list as many
    # times as the original segment it lies in (FEBio weights an edge node by
    # half the length of its segments, so a segment listed twice or not at
    # all changes the contact there); with edge="frame", once each.
    frame_edges = {frozenset(c) for c in conn}
    rewritten, edge_notes = [], {}
    for name, items in st["edges"].items():
        listed = Counter(frozenset(c) for _, c in items)
        if not set(listed) & frame_edges:
            continue
        if set(listed) - frame_edges:
            raise ValueError(f"Edge {name!r} holds segments that are not elements of {part!r}: not remeshed")
        missing, doubled = len(frame_edges - set(listed)), sum(1 for v in listed.values() if v > 1)
        if missing or doubled:
            edge_notes[name] = f"{missing} frame elements not listed, {doubled} listed more than once"
        segments = []
        for seg, orig in origin:
            segments.extend([seg] * (1 if edge == "frame" else listed.get(orig, 0)))
        pat = re.compile(r'(<Edge name="' + re.escape(name) + r'">)(.*?)(\r?\n([ \t]*)</Edge>)', re.S)
        em = pat.search(out)
        lindent = re.search(r"\n([ \t]*)<line2 ", em.group(2)).group(1)
        body = "".join(f'{nl}{lindent}<line2 id="{k + 1}">{a},{b}</line2>' for k, (a, b) in enumerate(segments))
        out = out[: em.start()] + em.group(1) + body + em.group(3) + out[em.end() :]
        rewritten.append(name)
    summary = dict(
        part=part,
        element=element,
        chains=len(paths),
        kept_nodes=len(kept | {p[0] for p in paths} | {p[-1] for p in paths}),
        elements_before=len(conn),
        elements_after=len(new_elems),
        nodes_before=len(frame),
        nodes_after=len(frame_nodes),
        element_length=(float(np.min(lengths)), float(np.median(lengths)), float(np.max(lengths))),
        node_sets_rewritten=whole_sets,
        edges_rewritten=rewritten,
        edge_list_of_input=edge_notes or "the frame's elements, once each",
        edge_written="the frame, once each" if edge == "frame" else "as the input's, segment by segment",
    )
    return out, summary


def check(manifest: str, root: str | None = None, out: str | None = None) -> list[str]:
    """Regenerate every output of a manifest (a JSON file: "outputs", each
    with "source" relative to `root` (default $FEBIO_MODEL_REPOSITORY),
    "source_sha256", "args" and "output_sha256") and compare. Returns the
    problems found, empty when each source and output matches byte for byte.
    With `out`, each output is also written there."""
    import hashlib
    import json
    import os
    from pathlib import Path

    entries = json.loads(Path(manifest).read_text())["outputs"]
    base = Path(root or os.environ.get("FEBIO_MODEL_REPOSITORY", ""))
    problems = []
    for e in entries:
        source = base / e["source"]
        if not source.is_file():
            problems.append(f"{e['output']}: source {source} not found")
            continue
        raw = source.read_bytes()
        if hashlib.sha256(raw).hexdigest() != e["source_sha256"]:
            problems.append(f"{e['output']}: source {source} differs from the manifest's sha256")
            continue
        a = parse_args(["in.feb", "out.feb", *e["args"]])
        text, _ = remesh(raw.decode("latin-1"), a.part, a.length, a.subdivide, a.element, a.corner, a.edge)
        data = text.encode("latin-1")
        if hashlib.sha256(data).hexdigest() != e["output_sha256"]:
            problems.append(f"{e['output']}: regenerated output differs from the manifest's sha256")
        if out:
            Path(out, e["output"]).write_bytes(data)
    return problems


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--part", help="the frame part (default: the one line2 beam part)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--length", type=float, help="target element length along each strut")
    g.add_argument("--subdivide", type=int, help="split every element into this many")
    p.add_argument("--element", choices=["line2", "line3"], default="line2")
    p.add_argument("--corner", type=float, default=15.0, help="keep a node where the frame turns by more (degrees)")
    p.add_argument(
        "--edge",
        choices=["input", "frame"],
        default="input",
        help="an Edge list over the frame: as the input lists it, segment by segment (default), or the whole frame "
        "once each",
    )
    return p.parse_args(argv)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--check"]:
        # --check MANIFEST [--root DIR] [--out DIR]: regenerate and compare.
        c = argparse.ArgumentParser(prog="python -m febio_warp.remesh --check")
        c.add_argument("manifest")
        c.add_argument("--root", help="where the sources are (default $FEBIO_MODEL_REPOSITORY)")
        c.add_argument("--out", help="also write the outputs into this folder")
        k = c.parse_args(argv[1:])
        problems = check(k.manifest, k.root, k.out)
        for line in problems:
            print(line)
        print("all outputs match" if not problems else f"{len(problems)} problem(s)")
        return 1 if problems else 0
    a = parse_args(argv)
    # Bytes as they are: FEBio's inputs are often ISO-8859-1, with CRLF line ends.
    with open(a.input, encoding="latin-1", newline="") as f:
        text = f.read()
    out, summary = remesh(text, a.part, a.length, a.subdivide, a.element, a.corner, a.edge)
    with open(a.output, "w", encoding="latin-1", newline="") as f:
        f.write(out)
    for k, v in summary.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
