# SPDX-FileCopyrightText: Copyright (c) 2026 The FEBio-Warp-Python Authors
# SPDX-License-Identifier: Apache-2.0
"""Crimp the beam frame of a FEBio input by prescribed displacement, from its geometry alone.

    python -m febio_warp.crimp in.feb out.feb --radius 8.45
    python -m febio_warp.crimp in.feb out.feb --radius 6.6 --form affine --drop CrimpFrame

(`tools/crimp_frame.py` runs the same.)

A stent frame is deployed from its crimped state. In a FEBio input the frame
is drawn stress-free (expanded), so something must crimp it first. The
project 152 inputs of the FEBio model repository do it by contact: two tubes
close on the frame in step 1. This tool writes the crimp as boundary
conditions instead, computed from the frame's geometry, an axis and a target
radius; no earlier run is needed
(no design note yet: beams.md 13.4 lists the crimp, 13.6 the analytic
cylinder). The output is a FEBio 4 input that
FEBio reads as it reads the original.

The axis is the z axis through (`--center`) x, y (default 0, 0), as the
SlicerHeart export draws a frame. The crimp step is `--step` (default 1).
Two forms of the crimp:

- `radial` (default, "G1"): every frame node moves in x and y onto the
  cylinder of radius `--radius` about the axis, along its own radial line:
  `prescribed displacement` on x and on y, one value per node (NodeData
  maps on a load curve that rises from 0 to 1 over the step). z and the
  rotations are left free, so the frame finds its own length; a frame node
  the step already holds in z (the input's own `zero displacement` sets)
  stays held; if the step holds none, the frame node nearest mid-length is
  held in z for the step (nothing else stops the frame sliding along z).
  On the cylinder the frame lengthens (by a third on the project 152 TPVR);
  `--hold-z-end max|min` holds the nodes at one end instead (drop the
  input's own z hold with `--drop`), so that it lengthens toward the other,
  where a vessel narrows or branches beyond one end.
- `affine` ("G0"): the frame's `prescribed deformation` x = X + s (F - I) X,
  F = diag(f, f, `--fz`), about the origin, with f = `--radius` over the
  largest radius of a frame node, so that the whole frame ends inside the
  cylinder. With fz = 1 every strut keeps its axial extent and loses
  circumferential extent, so it is shortened along its own length
  (`references/small_problems/generate_tpvr_deploy.py` chooses fz to keep the
  length on a cylindrical frame). This prescribes every component of every
  frame node, z included.

- `laid`: the frame's own crimped shape laid along a centreline. Made in
  three commands: `--frame-alone` writes the frame alone (no other part, no
  contact, one static step) with the radial crimp; its run with febio_warp
  gives the crimped shape and length (the frame finds its own length;
  the project 152 frame goes from 52 to 68.6 mm at radius 8.45);
  `--shape-from PLOT` stores it (x, y recomputed in double precision, z from
  the run); `--form laid --shape FILE [--centreline FILE]` puts each node at
  arc length s = z - z_anchor along the centreline (default: the axis), its
  offsets in the section axes carried along the line without twist, and
  prescribes x, y and z, z only where the step does not hold it (the anchor,
  the input's z holds, keeps its hold). Refused: no z hold in the step; a
  centreline whose radius of curvature under the frame is below 50 R
  (laid by arc length the struts would stretch R / (radius of curvature));
  rotation-held frame nodes that would turn more than 1 degree; held nodes
  that would move in z. `--lumen SURFACE --wire-radius W` checks first that
  every crimped node is at least W inside the vessel's inner surface (signed
  distance, facet normals into the lumen) and writes nothing if not.

The tubes. The input's tubes, and every other condition, are left as the
input has them: a tube that closes on the frame by `normal displacement` in
the crimp step still does, and presses on the crimped frame where its own
shape at the end of the step lies inside the cylinder; it releases the frame
in later steps as before. The frame is held by its prescription until the step
ends, so the tubes' pressing does not move it in the step. This releases
cleanly where the tubes are round (`tv_small_deploy`). On the project 152
TPVR, whose tubes follow the outflow tract and are not round, a frame on a
cylinder does not release by those tubes: where a tube closes inside the
cylinder, contact must push the frame across at the first time step of the
release, and it fails. Reshaping the tubes was tried too (onto a cylinder they
fold their facets; scaled about the axis, their release fails) and dropped.

What is added: node sets `CrimpFrame` (and `CrimpFrameZ` when needed); NodeData
maps `crimp_CrimpFrame_dx|dy`; one load controller (LINEAR, CONSTANT, (t0, 0)
and (t1, 1), the times the step starts and ends); the boundary conditions,
in the step's Boundary section. What is removed: any condition of the
step named in `--drop` (an earlier crimp of the input). Everything else is kept byte for byte.

Refused: a frame node on the axis; an affine crimp with a center other than
the origin (FEBio's prescribed deformation is about the origin); a crimp step
that already holds a frame node in x or y; a name already in use.

FEBio counterpart: none (an input is crimped in FEBio Studio by a tool and
contact, or by hand-written conditions).
"""

from __future__ import annotations

import argparse
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np


def _ints(text: str) -> list[int]:
    return [int(v) for v in re.split(r"[,\s]+", (text or "").strip()) if v]


def read_structure(text: str) -> dict:
    """Nodes, beam parts, node sets, surfaces and steps of a FEBio 4 input."""
    root = ET.fromstring(text)
    mesh = root.find("Mesh")
    if mesh is None:
        raise ValueError("no <Mesh> section (FEBio 4 format expected)")
    nodes = {}
    for block in mesh.findall("Nodes"):
        for nd in block.findall("node"):
            nodes[int(nd.get("id"))] = np.array([float(v) for v in nd.text.split(",")])
    parts = {}
    for block in mesh.findall("Elements"):
        parts[block.get("name")] = (block.get("type"), [_ints(e.text) for e in block.findall("elem")])
    node_sets = {ns.get("name"): _ints(ns.text) for ns in mesh.findall("NodeSet")}
    surfaces = {s.get("name"): sorted({n for f in s for n in _ints(f.text)}) for s in mesh.findall("Surface")}
    domains = root.find("MeshDomains")
    beam_parts = [d.get("name") for d in domains.findall("BeamDomain")] if domains is not None else []
    steps = []
    t = 0.0
    for st in root.iter("step"):
        c = st.find("Control")
        n = int(c.findtext("time_steps"))
        dt = float(c.findtext("step_size"))
        bcs = []
        b = st.find("Boundary")
        if b is not None:
            for bc in b.findall("bc"):
                bcs.append(
                    dict(
                        name=bc.get("name"),
                        type=bc.get("type"),
                        node_set=bc.get("node_set"),
                        surface=bc.get("surface"),
                        dofs=_bc_dofs(bc),
                    )
                )
        steps.append(dict(id=st.get("id"), t0=t, t1=t + n * dt, bcs=bcs))
        t += n * dt
    lc_ids = [int(lc.get("id")) for lc in root.iter("load_controller")]
    model_bcs = []
    b = root.find("Boundary")
    if b is not None:
        model_bcs = [dict(name=bc.get("name"), type=bc.get("type"), node_set=bc.get("node_set")) for bc in b]
    return dict(
        model_bcs=model_bcs,
        nodes=nodes,
        parts=parts,
        node_sets=node_sets,
        surfaces=surfaces,
        beam_parts=beam_parts,
        steps=steps,
        lc_ids=lc_ids,
    )


def _bc_dofs(bc) -> set[str]:
    """The displacement components a boundary condition holds or prescribes."""
    kind = bc.get("type")
    if kind == "zero displacement":
        return {d for d in "xyz" if (bc.findtext(f"{d}_dof") or "0").strip() == "1"}
    if kind == "prescribed displacement":
        return {(bc.findtext("dof") or "").strip()}
    if kind in ("prescribed deformation", "normal displacement"):
        return {"x", "y", "z"}
    return set()


def frame_nodes(s: dict, part: str | None) -> tuple[str, list[int]]:
    """The frame part (default: the one beam part) and its node ids, sorted."""
    beams = [p for p in s["beam_parts"] if s["parts"].get(p, ("",))[0] in ("line2", "line3")]
    if part is None:
        if len(beams) != 1:
            raise ValueError(f"name the frame part (--frame): beam parts {beams}")
        part = beams[0]
    if part not in s["parts"]:
        raise ValueError(f"no part {part!r}")
    return part, sorted({n for e in s["parts"][part][1] for n in e})


def frame_alone(text: str, frame: str | None = None, step: int = 1) -> str:
    """The frame of `text` alone: its nodes, elements, material and conditions, and step `step` only, static.

    Everything that is not the frame goes (other parts, surfaces, contact, MeshData, other steps, the log);
    a node set keeps its frame nodes, and a condition on a set with none left goes. With the radial crimp
    applied (`crimp`), its run gives the frame's own crimped shape and length, with no vessel and no tubes.
    """
    s = read_structure(text)
    part, ids = frame_nodes(s, frame)
    keep = set(ids)
    root = ET.fromstring(text)
    mesh = root.find("Mesh")
    for block in mesh.findall("Nodes"):
        for nd in list(block):
            if int(nd.get("id")) not in keep:
                block.remove(nd)
    kept_sets = set()
    for child in list(mesh):
        if child.tag == "Elements" and child.get("name") != part:
            mesh.remove(child)
        elif child.tag == "NodeSet":
            left = [n for n in _ints(child.text) if n in keep]
            if left:
                child.text = ", ".join(map(str, left))
                kept_sets.add(child.get("name"))
            else:
                mesh.remove(child)
        elif child.tag in ("Surface", "Edge", "SurfacePair", "ElementSet", "DiscreteSet", "PartSet"):
            mesh.remove(child)
    domains = root.find("MeshDomains")
    mat = None
    for d in list(domains):
        if d.get("name") == part:
            mat = d.get("mat")
        else:
            domains.remove(d)
    materials = root.find("Material")
    for m in list(materials):
        if m.get("name") != mat and m.get("id") != mat:
            materials.remove(m)
    for tag in ("MeshData", "Constraints", "Contact", "Rigid", "Loads", "Initial", "Discrete"):
        for el in root.findall(tag):
            root.remove(el)

    def prune(boundary):
        if boundary is None:
            return
        for bc in list(boundary):
            if bc.get("surface") or (bc.get("node_set") and bc.get("node_set") not in kept_sets):
                boundary.remove(bc)

    prune(root.find("Boundary"))
    steps = root.find("Step")
    for i, st in enumerate(list(steps)):
        if i != step - 1:
            steps.remove(st)
            continue
        st.set("id", "1")
        st.find("Control").find("analysis").text = "STATIC"
        prune(st.find("Boundary"))
        for tag in ("Constraints", "Contact", "Loads", "Rigid"):
            for el in st.findall(tag):
                st.remove(el)
    out = root.find("Output")
    if out is not None:
        for lf in out.findall("logfile"):
            out.remove(lf)
        for pf in out.findall("plotfile"):
            for v in list(pf):
                if v.get("type") != "displacement":
                    pf.remove(v)
    ET.indent(root, "\t")
    return '<?xml version="1.0" encoding="ISO-8859-1"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def onto_cylinder(points: np.ndarray, center, radius: float, what: str) -> np.ndarray:
    """Displacement taking each point in x, y onto the cylinder about z through `center`; z unchanged."""
    rel = points[:, :2] - np.asarray(center, float)
    r = np.linalg.norm(rel, axis=1)
    if (r < 1e-9).any():
        raise ValueError(f"a {what} node is on the axis: no radial direction")
    d = np.zeros_like(points)
    d[:, :2] = rel * (radius / r - 1.0)[:, None]
    return d


#: The laid crimp refuses a centreline whose radius of curvature under the frame is below this many crimp
#: radii: laying by arc length stretches the outer side of the crimped frame by R / (radius of curvature),
#: which a prescription cannot ask of nearly axial struts (2 % at 50 R). A curved lumen needs a relaxed shape.
SMALLEST_CURVATURE_RADII = 50.0
#: ... and a rotation-held frame node whose section would turn more than this (degrees).
LARGEST_HELD_TURN = 1.0


def _laid(s, ids, X, st, held_z, shape, centreline, lumen, wire_radius, text, prescribed, mesh_sets, nodeset):
    """The laid form of `crimp`: x, y, z of every frame node, z left to the input where it holds it."""
    if shape is None:
        raise ValueError("the laid crimp needs the frame's crimped shape (--shape, from its frame-alone run)")
    if sorted(map(int, shape["ids"])) != ids:
        raise ValueError("the shape file is of another frame (its node ids differ)")
    order = {int(n): i for i, n in enumerate(shape["ids"])}
    rows = [order[i] for i in ids]
    sh = dict(shape, Y=np.asarray(shape["Y"], float)[rows], X=np.asarray(shape["X"], float)[rows])
    if np.abs(sh["X"] - X).max() > 1e-9:
        raise ValueError("the shape file's reference coordinates differ from the input's frame")
    if not held_z:
        raise ValueError("the laid crimp anchors at the frame nodes the crimp step holds in z; it holds none")
    anchor = [i for i, n in enumerate(ids) if n in held_z]
    anchor_z = float(X[anchor, 2].mean())
    centroid = X[anchor].mean(0)
    R, c = float(sh["radius"]), sh["center"]
    if centreline is None:
        lo, hi = X[:, 2].min() - 100.0, X[:, 2].max() + 100.0
        centreline = [(c[0], c[1], lo), (c[0], c[1], hi)]
    line = Centreline(centreline, centroid)
    if line.T0[2] < 0.5:
        raise ValueError(f"the centreline is {np.degrees(np.arccos(line.T0[2])):.1f} degrees from z at the anchor")
    sz = sh["Y"][:, 2] - anchor_z
    rc = line.smallest_radius_of_curvature(sz.min(), sz.max())
    if rc < SMALLEST_CURVATURE_RADII * R:
        raise ValueError(
            f"the centreline's radius of curvature under the frame is {rc:.3g} < {SMALLEST_CURVATURE_RADII:g} R: "
            "laid by arc length the struts would stretch; a curved lumen needs a relaxed shape (not built)"
        )
    P = lay(sh, line, anchor_z)
    U = P - X
    # Rotation holds on frame nodes (model level or the step): their section must not turn.
    rot = set()
    for bc in s["model_bcs"] + st["bcs"]:
        if bc["type"] == "zero rotation" and bc.get("node_set"):
            rot |= set(s["node_sets"].get(bc["node_set"], [])) & set(ids)
    if rot:
        _, T, _, _ = line.at(sz[[i for i, n in enumerate(ids) if n in rot]])
        turn = float(np.degrees(np.arccos(np.clip(T[:, 2], -1, 1))).max())
        if turn > LARGEST_HELD_TURN:
            raise ValueError(f"rotation-held frame nodes would turn {turn:.2f} degrees (> {LARGEST_HELD_TURN})")
    dz_held = float(np.abs(U[anchor, 2]).max())
    if dz_held > 1e-9:
        raise ValueError(f"the frame nodes held in z would move {dz_held:.3g} in z: the centreline is tilted there")
    out = dict(
        frame_z=f"prescribed, except on the {len(anchor)} nodes the step holds in z (the anchor, z {anchor_z:.6g})",
        crimped_length=f"{np.ptp(P[:, 2]):.4g} along z, s {sz.min():.4g}..{sz.max():.4g} from the anchor",
        centreline=f"{len(line.s)} samples, anchor {line.anchor_offset:.3g} from it, smallest radius of curvature "
        f"under the frame {rc:.4g}",
        largest_frame_displacement=f"{np.linalg.norm(U, axis=1).max():.4g}",
    )
    if lumen:
        if wire_radius is None:
            raise ValueError("a lumen check needs the wire radius")
        chk = lumen_check(text, lumen, P, centroid, wire_radius)
        where = np.flatnonzero(chk["distance"] < wire_radius)
        out["lumen"] = (
            f"{list(lumen)}: smallest clearance {chk['smallest']:.4g} (wire radius {wire_radius:g}), "
            f"{chk['below']} nodes below"
        )
        if chk["below"]:
            raise ValueError(
                f"refused: {chk['below']} frame nodes of the crimped frame are within {wire_radius:g} of the lumen's "
                f"surface or behind it (smallest {chk['smallest']:.4g}), at s {sz[where].min():.4g}..{sz[where].max():.4g} "
                "from the anchor; nothing written"
            )
    free = [n for n in ids if n not in held_z]
    prescribed("CrimpFrame", "CrimpFrame", "x", U[:, 0])
    prescribed("CrimpFrame", "CrimpFrame", "y", U[:, 1])
    mesh_sets.append(nodeset("CrimpFrameZ", free))
    prescribed("CrimpFrame", "CrimpFrameZ", "z", U[[i for i, n in enumerate(ids) if n not in held_z], 2])
    out["targets"] = P
    return out


def crimp(
    text: str,
    radius: float,
    form: str = "radial",
    frame: str | None = None,
    center=(0.0, 0.0),
    step: int = 1,
    fz: float = 1.0,
    drop: tuple[str, ...] = (),
    hold_z_end: str | None = None,
    shape: dict | None = None,
    centreline=None,
    lumen: tuple[str, ...] = (),
    wire_radius: float | None = None,
) -> tuple[str, dict]:
    """The input `text` with its frame crimped in step `step`; returns it and a summary."""
    if form not in ("radial", "affine", "laid"):
        raise ValueError(f"form {form!r}: radial, affine or laid")
    if radius <= 0:
        raise ValueError("radius must be positive")
    s = read_structure(text)
    part, ids = frame_nodes(s, frame)
    X = np.array([s["nodes"][i] for i in ids])
    if step < 1 or step > len(s["steps"]):
        raise ValueError(f"no step {step}")
    st = s["steps"][step - 1]
    frame_set = set(ids)

    # What the step holds already, other than what is dropped or replaced.
    removed = [bc["name"] for bc in st["bcs"] if bc["name"] in drop]
    missing = set(drop) - set(removed)
    if missing:
        raise ValueError(f"step {step} has no boundary condition {sorted(missing)}")
    held_z = set()
    for bc in st["bcs"]:
        if bc["name"] in drop:
            continue
        nodes = set(s["node_sets"].get(bc["node_set"], [])) if bc["node_set"] else set()
        if bc["surface"]:
            nodes |= set(s["surfaces"].get(bc["surface"], []))
        on_frame = nodes & frame_set
        if not on_frame:
            continue
        if bc["dofs"] & {"x", "y"}:
            raise ValueError(f"step {step} already holds frame nodes in x or y ({bc['name']!r}); --drop it")
        if "z" in bc["dofs"]:
            held_z |= on_frame
    names = set(s["node_sets"]) | set(s["surfaces"])
    new_sets = ["CrimpFrame", "CrimpFrameZ"]
    clash = [n for n in new_sets if n in names] + [n for n in new_sets if f'name="crimp_{n}_' in text]
    if clash:
        raise ValueError(f"names already in use: {clash}")

    nl = "\r\n" if "\r\n" in text else "\n"
    lc = max(s["lc_ids"], default=0) + 1
    mesh_sets, mesh_data, bcs = [], [], []

    def nodeset(name, nodes):
        rows = [", ".join(str(n) for n in nodes[i : i + 8]) for i in range(0, len(nodes), 8)]
        return (
            f'\t\t<NodeSet name="{name}">{nl}' + f",{nl}".join(f"\t\t\t{r}" for r in rows) + f"{nl}\t\t</NodeSet>{nl}"
        )

    def nodedata(name, nset, values):
        body = "".join(f'\t\t\t<node lid="{i + 1}">{float(v)!r}</node>{nl}' for i, v in enumerate(values))
        return f'\t\t<NodeData name="{name}" data_type="scalar" node_set="{nset}">{nl}{body}\t\t</NodeData>{nl}'

    def prescribed(name, nset, dof, values):
        mesh_data.append(nodedata(f"crimp_{nset}_d{dof}", nset, values))
        bcs.append(
            f'\t\t\t\t<bc name="{name}{dof.upper()}" node_set="{nset}" type="prescribed displacement">{nl}'
            f'\t\t\t\t\t<dof>{dof}</dof>{nl}\t\t\t\t\t<value lc="{lc}" type="map">crimp_{nset}_d{dof}</value>{nl}'
            f"\t\t\t\t\t<relative>0</relative>{nl}\t\t\t\t</bc>{nl}"
        )

    summary = dict(
        form=form,
        frame_part=part,
        frame_nodes=len(ids),
        frame_radius_before=f"{np.hypot(*(X[:, :2] - center).T).min():.4g}..{np.hypot(*(X[:, :2] - center).T).max():.4g}",
        radius=radius,
        step=f"{step} (t {st['t0']:g} to {st['t1']:g})",
        load_controller=lc,
    )
    mesh_sets.append(nodeset("CrimpFrame", ids))
    if form == "radial":
        d = onto_cylinder(X, center, radius, "frame")
        prescribed("CrimpFrame", "CrimpFrame", "x", d[:, 0])
        prescribed("CrimpFrame", "CrimpFrame", "y", d[:, 1])
        if hold_z_end is not None:
            if hold_z_end not in ("max", "min"):
                raise ValueError(f"hold_z_end {hold_z_end!r}: max or min")
            if held_z:
                raise ValueError(f"step {step} already holds {len(held_z)} frame nodes in z; --drop that condition")
            # The frame lengthens on the cylinder; held at one end it grows toward the other.
            zz = X[:, 2]
            end = zz.max() - 0.5 if hold_z_end == "max" else zz.min() + 0.5
            at_end = [ids[i] for i in np.flatnonzero(zz >= end if hold_z_end == "max" else zz <= end)]
            mesh_sets.append(nodeset("CrimpFrameZ", at_end))
            bcs.append(
                f'\t\t\t\t<bc name="CrimpFrameZ" node_set="CrimpFrameZ" type="zero displacement">{nl}'
                f"\t\t\t\t\t<x_dof>0</x_dof>{nl}\t\t\t\t\t<y_dof>0</y_dof>{nl}\t\t\t\t\t<z_dof>1</z_dof>{nl}\t\t\t\t</bc>{nl}"
            )
            summary["frame_z"] = (
                f"free; the {len(at_end)} frame nodes within 0.5 of z {hold_z_end} held in z in the crimp step"
            )
        elif not held_z:
            # With x and y prescribed, nothing need stop the frame translating in z
            # (contact need not): hold the frame node nearest mid-length.
            mid = int(np.argmin(np.abs(X[:, 2] - 0.5 * (X[:, 2].min() + X[:, 2].max()))))
            mesh_sets.append(nodeset("CrimpFrameZ", [ids[mid]]))
            bcs.append(
                f'\t\t\t\t<bc name="CrimpFrameZ" node_set="CrimpFrameZ" type="zero displacement">{nl}'
                f"\t\t\t\t\t<x_dof>0</x_dof>{nl}\t\t\t\t\t<y_dof>0</y_dof>{nl}\t\t\t\t\t<z_dof>1</z_dof>{nl}\t\t\t\t</bc>{nl}"
            )
            summary["frame_z"] = f"free; node {ids[mid]} held in z in the crimp step (the input holds none)"
        else:
            summary["frame_z"] = f"free ({len(held_z)} frame nodes held in z by the input)"
        summary["largest_frame_displacement"] = f"{np.linalg.norm(d, axis=1).max():.4g}"
    elif form == "laid":
        summary.update(
            _laid(s, ids, X, st, held_z, shape, centreline, lumen, wire_radius, text, prescribed, mesh_sets, nodeset)
        )
    else:
        if any(abs(c) > 0 for c in center):
            raise ValueError("an affine crimp is about the origin: --center must be 0,0")
        f = float(radius / np.hypot(X[:, 0], X[:, 1]).max())
        bcs.append(
            f'\t\t\t\t<bc name="CrimpFrame" node_set="CrimpFrame" type="prescribed deformation">{nl}'
            f'\t\t\t\t\t<scale lc="{lc}">1</scale>{nl}'
            f"\t\t\t\t\t<F>{f!r},0,0,0,{f!r},0,0,0,{float(fz)!r}</F>{nl}\t\t\t\t</bc>{nl}"
        )
        summary["F"] = f"diag({f:.6g}, {f:.6g}, {fz:g})"
        summary["frame_radius_after"] = f"{f * np.hypot(*X[:, :2].T).min():.4g}..{f * np.hypot(*X[:, :2].T).max():.4g}"
    summary["removed"] = ", ".join(removed) or "nothing"

    out = text
    # The step's Boundary section: remove the dropped conditions, add the crimp.
    m = re.search(rf'<step id="{re.escape(st["id"])}"', out)
    start = m.start()
    end = out.index("</step>", start)
    body = out[start:end]
    for name in removed:
        body, n = re.subn(rf'[ \t]*<bc name="{re.escape(name)}"[^>]*>.*?</bc>\r?\n', "", body, flags=re.S)
        if n != 1:
            raise ValueError(f"step {step}: {n} conditions named {name!r}")
    if "</Boundary>" in body:
        b = body.index("</Boundary>")
        b = body.rindex(nl, 0, b) + len(nl)
        body = body[:b] + "".join(bcs) + body[b:]
    else:
        c = body.index("</Control>")
        c = body.index(nl, c) + len(nl)
        body = body[:c] + f"\t\t\t<Boundary>{nl}" + "".join(bcs) + f"\t\t\t</Boundary>{nl}" + body[c:]
    out = out[:start] + body + out[end:]
    # Node sets at the end of the Mesh, maps at the end of MeshData (made after MeshDomains if missing).
    i = out.index("\t</Mesh>")
    out = out[:i] + "".join(mesh_sets) + out[i:]
    if mesh_data:
        if "\t</MeshData>" in out:
            i = out.index("\t</MeshData>")
            out = out[:i] + "".join(mesh_data) + out[i:]
        else:
            i = out.index("\t</MeshDomains>")
            i = out.index(nl, i) + len(nl)
            out = out[:i] + f"\t<MeshData>{nl}" + "".join(mesh_data) + f"\t</MeshData>{nl}" + out[i:]
    i = out.index("\t</LoadData>")
    out = (
        out[:i]
        + f'\t\t<load_controller id="{lc}" name="Crimp" type="loadcurve">{nl}'
        + f"\t\t\t<interpolate>LINEAR</interpolate>{nl}\t\t\t<extend>CONSTANT</extend>{nl}"
        + f"\t\t\t<points>{nl}\t\t\t\t<pt>{st['t0']!r},0</pt>{nl}\t\t\t\t<pt>{st['t1']!r},1</pt>{nl}\t\t\t</points>{nl}"
        + f"\t\t</load_controller>{nl}"
        + out[i:]
    )
    return out, summary


# ---------------------------------------------------------------------------
# The laid crimp: the frame's own crimped shape laid along a centreline.


def shape_from_run(frame_text: str, displacement: np.ndarray, radius: float, center=(0.0, 0.0)) -> dict:
    """The frame's crimped shape from the run of `frame_alone` + `crimp(radial)` (its last state).

    `displacement` holds the run's nodal displacement at the end of the crimp step, one row per node of
    `frame_text` in file order (a plot file stores it in single precision). x and y are not taken from it:
    they are the prescribed values, computed again in double precision (`onto_cylinder`); z is the run's.
    """
    s = read_structure(frame_text)
    _, ids = frame_nodes(s, None)
    order = list(s["nodes"])
    rows = [order.index(i) for i in ids] if order != ids else list(range(len(ids)))
    X = np.array([s["nodes"][i] for i in ids])
    U = np.asarray(displacement, float)[rows]
    Y = X + onto_cylinder(X, center, radius, "frame")
    Y[:, 2] = X[:, 2] + U[:, 2]
    off = np.abs(np.hypot(*(X[:, :2] + U[:, :2] - np.asarray(center, float)).T) - radius).max()
    if off > 1e-4 * max(radius, 1.0):
        raise ValueError(f"the run's frame is not at radius {radius} (off by {off:.3g}): not a radial crimp to it")
    return dict(ids=np.asarray(ids), X=X, Y=Y, radius=float(radius), center=np.asarray(center, float))


class Centreline:
    """A curve through points, by arc length: position, tangent and section axes (parallel transport).

    Cubic spline by chord length through the points (a straight line for two), sampled every `ds`; the
    section axes are carried from s0 (where the anchor is) without twist, E1(s0) the x axis less its
    component along T(s0). Arc length s is measured from s0, positive where T has z > 0 at s0.
    """

    def __init__(self, points, anchor, ds: float = 0.1):
        P = np.asarray(points, float)
        if P.ndim != 2 or P.shape[1] != 3 or len(P) < 2:
            raise ValueError("a centreline is at least two points x, y, z")
        chord = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        if (np.diff(chord) <= 0).any():
            raise ValueError("two consecutive centreline points coincide")
        n = int(np.ceil(chord[-1] / ds)) + 1
        u = np.linspace(0.0, chord[-1], n)
        if len(P) == 2:
            C = P[0] + (u / chord[-1])[:, None] * (P[1] - P[0])
        else:
            from scipy.interpolate import CubicSpline

            C = CubicSpline(chord, P, axis=0)(u)
        a = np.asarray(anchor, float)
        for _ in range(2):
            s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
            T = np.gradient(C, s, axis=0)
            T /= np.linalg.norm(T, axis=1)[:, None]
            # s0: the closest point of the polyline to the anchor (exact on a straight line).
            d = np.diff(C, axis=0)
            t = np.clip(((a - C[:-1]) * d).sum(1) / (d * d).sum(1), 0.0, 1.0)
            k = int(np.argmin(np.linalg.norm(C[:-1] + t[:, None] * d - a, axis=1)))
            s0 = s[k] + t[k] * (s[k + 1] - s[k])
            if np.interp(s0, s, T[:, 2]) >= 0:
                break
            C = C[::-1].copy()  # ordered the other way: s grows toward +z at the anchor
        self.s, self.C, self.T = s - s0, C, T
        self.anchor_offset = float(np.linalg.norm(C[k] + t[k] * (C[k + 1] - C[k]) - a))
        t0 = np.array([np.interp(0.0, self.s, T[:, i]) for i in range(3)])
        self.T0 = t0 / np.linalg.norm(t0)
        # Parallel transport both ways from s = 0.
        E1 = np.zeros_like(T)
        i0 = int(np.searchsorted(self.s, 0.0))
        i0 = min(max(i0, 0), len(s) - 1)
        e = np.array([1.0, 0.0, 0.0]) - self.T0[0] * self.T0
        if np.linalg.norm(e) < 1e-6:
            raise ValueError("the centreline is along x at the anchor")
        e /= np.linalg.norm(e)
        for rng in (range(i0, len(s)), range(i0 - 1, -1, -1)):
            prev = e
            for i in rng:
                v = prev - (prev @ T[i]) * T[i]
                prev = v / np.linalg.norm(v)
                E1[i] = prev
        self.E1, self.E2 = E1, np.cross(T, E1)

    def at(self, s):
        """Position, tangent and section axes at arc lengths `s`, linear between samples."""
        s = np.asarray(s, float)
        if s.min() < self.s[0] - 1e-9 or s.max() > self.s[-1] + 1e-9:
            raise ValueError(
                f"the frame spans s {s.min():.3f}..{s.max():.3f} from the anchor; "
                f"the centreline {self.s[0]:.3f}..{self.s[-1]:.3f} (no extrapolation)"
            )

        def f(A):
            return np.stack([np.interp(s, self.s, A[:, i]) for i in range(3)], axis=-1)

        return f(self.C), f(self.T), f(self.E1), f(self.E2)

    def smallest_radius_of_curvature(self, s_lo: float, s_hi: float) -> float:
        q = (self.s >= s_lo) & (self.s <= s_hi)
        if q.sum() < 3:
            return np.inf
        dT = np.gradient(self.T[q], self.s[q], axis=0)
        k = np.linalg.norm(dT, axis=1).max()
        return np.inf if k < 1e-12 else 1.0 / k


def lay(shape: dict, line: Centreline, anchor_z: float) -> np.ndarray:
    """Targets of the frame nodes: the straight crimped shape laid along the centreline by arc length.

    Node i at s_i = Y_z - anchor_z goes to c(s_i) + a E1(s_i) + b E2(s_i), a and b its offsets from the
    shape's axis. On the straight line through the shape's axis the targets are the shape itself.
    """
    Y, c = shape["Y"], shape["center"]
    C, _, E1, E2 = line.at(Y[:, 2] - anchor_z)
    return C + (Y[:, 0] - c[0])[:, None] * E1 + (Y[:, 1] - c[1])[:, None] * E2


def _closest_on_triangles(P, A, B, C):
    """Closest points of triangles (A, B, C) to points P (broadcast); Ericson, Real-Time Collision Detection 5.1.5."""
    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = P - B
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = P - C
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2

    def safe(x):
        return np.where(np.abs(x) < 1e-300, 1e-300, x)

    den = safe(va + vb + vc)
    Q = A + ab * (vb / den)[..., None] + ac * (vc / den)[..., None]
    cases = [
        (
            (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0),
            B + (C - B) * ((d4 - d3) / safe((d4 - d3) + (d5 - d6)))[..., None],
        ),
        ((vb <= 0) & (d2 >= 0) & (d6 <= 0), A + ac * (d2 / safe(d2 - d6))[..., None]),
        ((vc <= 0) & (d1 >= 0) & (d3 <= 0), A + ab * (d1 / safe(d1 - d3))[..., None]),
        ((d6 >= 0) & (d5 <= d6), C),
        ((d3 >= 0) & (d4 <= d3), B),
        ((d1 <= 0) & (d2 <= 0), A),
    ]
    for mask, val in cases:
        Q = np.where(mask[..., None], val, Q)
    return Q


def surface_triangles(text: str, names) -> np.ndarray:
    """Triangles (node ids) of the named surfaces of a FEBio 4 input; a quad4 facet as two triangles."""
    root = ET.fromstring(text)
    tris = []
    for name in names:
        surf = [x for x in root.find("Mesh").findall("Surface") if x.get("name") == name]
        if not surf:
            raise ValueError(f"no surface {name!r}")
        for f in surf[0]:
            v = _ints(f.text)
            if len(v) == 3:
                tris.append(v)
            elif len(v) == 4:
                tris += [[v[0], v[1], v[2]], [v[0], v[2], v[3]]]
            else:
                raise ValueError(f"surface {name!r}: facet of {len(v)} nodes")
    return np.unique(np.array(tris), axis=0)


def signed_distance(points, vertices, triangles, k: int = 16) -> np.ndarray:
    """Distance of each point to the closest facet, positive on the side the facet normal points to."""
    from scipy.spatial import cKDTree

    A, B, C = (vertices[triangles[:, i]] for i in range(3))
    N = np.cross(B - A, C - A)
    N /= np.linalg.norm(N, axis=1)[:, None]
    P = np.atleast_2d(np.asarray(points, float))
    k = min(k, len(triangles))
    _, j = cKDTree((A + B + C) / 3).query(P, k=k)
    j = j.reshape(len(P), k)
    Q = _closest_on_triangles(P[:, None, :], A[j], B[j], C[j])
    d = np.linalg.norm(Q - P[:, None, :], axis=-1)
    b = d.argmin(1)
    i = np.arange(len(P))
    side = np.sign(((P - Q[i, b]) * N[j[i, b]]).sum(1))
    # A point closest to an edge or a vertex: the side of the facet's plane can mislead on a convex
    # ridge; the lumen is mostly concave, and the check is a margin of the wire's radius.
    side[side == 0] = 1.0
    return side * d[i, b]


def lumen_check(text: str, surfaces, points, anchor, wire_radius: float, positions=None) -> dict:
    """Signed distance of `points` to the vessel's inner surface; positive in the lumen (facet normals).

    `positions` (node id -> x) gives the surface where it is not the input's reference (a later state).
    Refused (ValueError): the anchor centroid not on the lumen side (normals that point out of the lumen).
    Returns the distances, the count below `wire_radius` and the smallest.
    """
    s = read_structure(text)
    tris = surface_triangles(text, surfaces)
    ids = np.unique(tris)
    row = {n: i for i, n in enumerate(ids)}
    where = {**s["nodes"], **(positions or {})}
    V = np.array([where[n] for n in ids])
    T = np.vectorize(row.get)(tris)
    if signed_distance(anchor, V, T)[0] <= 0:
        raise ValueError(f"the anchor is not on the lumen side of {list(surfaces)} (its facet normals point out?)")
    d = signed_distance(points, V, T)
    return dict(distance=d, below=int((d < wire_radius).sum()), smallest=float(d.min()), wire_radius=wire_radius)


def save_shape(path, shape: dict, **provenance) -> None:
    """The crimped shape file (.npz): ids, X, Y, radius, center and where it came from."""
    np.savez_compressed(path, **{k: shape[k] for k in ("ids", "X", "Y", "radius", "center")}, **provenance)


def load_shape(path) -> dict:
    z = np.load(path)
    return {k: z[k] for k in z.files}


def read_centreline(path) -> np.ndarray:
    """x, y, z per line in the model's coordinates (comma or space separated; # comments)."""
    if str(path).lower().endswith(".json"):
        raise ValueError(
            "a Slicer markups file is in patient coordinates: write the curve's points in the model's coordinates "
            "as x,y,z lines"
        )
    rows = []
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if line:
                rows.append([float(v) for v in re.split(r"[,\s]+", line)])
    return np.array(rows)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog="The laid crimp in three commands: --frame-alone (write the frame's own crimp), run it with "
        "febio_warp, --shape-from (store its crimped shape), then --form laid --shape.",
    )
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--radius", type=float, required=True, help="radius of the crimped frame's nodes about the axis")
    p.add_argument("--form", choices=["radial", "affine", "laid"], default="radial")
    p.add_argument("--frame", help="the frame part (default: the one beam part)")
    p.add_argument("--center", default="0,0", help="x,y of the axis, which is parallel to z (default 0,0)")
    p.add_argument("--step", type=int, default=1, help="the crimp step (default 1)")
    p.add_argument(
        "--no-tubes", action="store_true", help="accepted for old commands; the tubes are always left as they are"
    )
    p.add_argument(
        "--hold-z-end",
        choices=["max", "min"],
        help="radial: hold the frame's nodes at this end in z, so it lengthens toward the other "
        "(default: the input's own z holds, or the node nearest mid-length)",
    )
    p.add_argument("--fz", type=float, default=1.0, help="affine: the axial stretch (default 1)")
    p.add_argument("--drop", action="append", default=[], help="a condition of the step to remove (repeat)")
    p.add_argument(
        "--frame-alone",
        action="store_true",
        help="write the frame alone (no other part, contact or later step; static) with the radial crimp, "
        "for the run that gives its crimped shape",
    )
    p.add_argument(
        "--shape-from",
        metavar="PLOT",
        help="INPUT is a --frame-alone input and PLOT its run's plot file: write the crimped shape to OUTPUT (.npz)",
    )
    p.add_argument("--shape", help="laid: the crimped shape file (--shape-from)")
    p.add_argument("--centreline", help="laid: x,y,z lines in the model's coordinates (default: the axis)")
    p.add_argument("--lumen", action="append", default=[], help="laid: the vessel's inner surface (repeat)")
    p.add_argument("--wire-radius", type=float, help="laid: the frame wire's radius, the lumen check's margin")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    with open(a.input, encoding="latin-1", newline="") as f:
        text = f.read()
    center = tuple(float(v) for v in a.center.split(","))
    if a.shape_from:
        import hashlib
        from pathlib import Path

        from .io.xplt import read_xplt

        plot = read_xplt(a.shape_from)
        shape = shape_from_run(text, plot.variable("displacement")[-1], a.radius, center)
        save_shape(
            a.output,
            shape,
            time=np.float64(plot.states[-1].time),
            frame_input_sha256=hashlib.sha256(Path(a.input).read_bytes()).hexdigest(),
            plot_sha256=hashlib.sha256(Path(a.shape_from).read_bytes()).hexdigest(),
        )
        Y = shape["Y"]
        print(
            f"{a.output}: {len(Y)} frame nodes at radius {a.radius:g}; crimped z {Y[:, 2].min():.6g}..{Y[:, 2].max():.6g}"
        )
        return 0
    if a.frame_alone:
        text = frame_alone(text, a.frame, a.step)
        out, summary = crimp(text, a.radius, "radial", a.frame, center, 1, drop=tuple(a.drop))
    else:
        out, summary = crimp(
            text, a.radius, a.form, a.frame, center, a.step, a.fz, tuple(a.drop), a.hold_z_end,
            shape=load_shape(a.shape) if a.shape else None,
            centreline=read_centreline(a.centreline) if a.centreline else None,
            lumen=tuple(a.lumen), wire_radius=a.wire_radius,
        )  # fmt: skip
    with open(a.output, "w", encoding="latin-1", newline="") as f:
        f.write(out)
    for k, v in summary.items():
        if not isinstance(v, np.ndarray):
            print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
