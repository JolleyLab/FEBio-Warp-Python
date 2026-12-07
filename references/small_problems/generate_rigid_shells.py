"""Rigid bodies made of shell elements, with open components (Handoff AG, piece AG3, December 2026).

FEBio reads a shell part of a rigid material as a `rigid-shell` domain
(FERigidShellDomain): its mass, center of mass and inertia come from the
shell area, its thickness and the density, and its nodes have no shell
unknowns. These cases take inputs of generate_clip.py whose rigid parts are
hex8 and replace a part by the tri3 shell of its outer surface, as a clip
surface from SlicerHeart would be (the hex8 is one element thick, so every
node is on the surface). Each outer quad face, outward, becomes two
triangles split on the diagonal from its first node; a facet of a surface
that lies on such a face is split the same way, keeping its own
orientation. The shell has the thickness SHELL_THICKNESS and the density of
the material (a placeholder: a clip surface has no thickness of its own,
and the bodies of these inputs declare their center of mass or have it
computed).

    rs_strip_moved_shell    cp_strip_moved_block with its block as a tri3
                            shell: a rigid shell part that the input moves
                            and turns, against a strip under a contact
                            potential
    rs_strip_joined_shell   cp_strip_joined_block, the same: a rigid shell
                            body with unknowns turned by a revolute joint
    rs_strip_joined_mixed   cp_strip_joined_block with the tri3 shell added
                            to the hex8 block, both of the block's
                            material: one body of a solid and a shell part
    rs_clip_<stage>         the mini clip (mc_clip_a to mc_clip_d) with its
                            two arms as tri3 shells: dynamic, revolute
                            joints, a contact potential on an arm, sticky
                            grasps with the arm as primary, the release
                            with locks and TARGET loads

The clip generator itself is not changed (Handoff AG: the clip geometry
waits for MJ).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

SHELL_THICKNESS = 1.0

# The six faces of a hex8 in FEBio's node order, each outward.
HEX_FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


def _ints(text):
    return [int(v) for v in text.replace(",", " ").split()]


def outer_faces(hexes):
    """The faces of a hex8 part that belong to one element, outward."""
    count = {}
    for h in hexes:
        for f in HEX_FACES:
            quad = tuple(h[i] for i in f)
            count.setdefault(frozenset(quad), []).append(quad)
    return [quads[0] for quads in count.values() if len(quads) == 1]


def to_shells(text: str, parts: list, mixed: bool = False, comment: str = "") -> str:
    """The input with each hex8 part named in `parts` replaced by the tri3
    shell of its outer surface (or, `mixed`, with that shell added as the
    part `<name>Skin` of the same material)."""
    root = ET.fromstring(text)
    mesh = root.find("Mesh")
    domains = root.find("MeshDomains")
    next_id = 1 + max(int(e.get("id")) for el in mesh.findall("Elements") for e in el)
    diagonal = {}  # frozenset of a quad -> its first node, where the split starts
    for name in parts:
        block = next(el for el in mesh.findall("Elements") if el.get("name") == name)
        assert block.get("type") == "hex8", name
        hexes = [_ints(e.text) for e in block]
        tri = ET.Element("Elements", {"type": "tri3", "name": name + "Skin" if mixed else name})
        for quad in outer_faces(hexes):
            diagonal[frozenset(quad)] = quad[0]
            for t in ((quad[0], quad[1], quad[2]), (quad[0], quad[2], quad[3])):
                e = ET.SubElement(tri, "elem", {"id": str(next_id)})
                e.text = ",".join(map(str, t))
                next_id += 1
        index = list(mesh).index(block)
        if mixed:
            mesh.insert(index + 1, tri)
        else:
            mesh.remove(block)
            mesh.insert(index, tri)
        solid = next(d for d in domains if d.get("name") == name)
        shell = ET.Element("ShellDomain", {"name": tri.get("name"), "mat": solid.get("mat")})
        ET.SubElement(shell, "shell_thickness").text = f"{SHELL_THICKNESS:g}"
        position = list(domains).index(solid)
        if mixed:
            domains.insert(position + 1, shell)
        else:
            domains.remove(solid)
            domains.insert(position, shell)
    # Facets of surfaces on the converted faces: two triangles each.
    for surface in mesh.findall("Surface"):
        facets = []
        for f in surface:
            nodes = _ints(f.text)
            first = diagonal.get(frozenset(nodes)) if f.tag == "quad4" else None
            if first is None:
                facets.append((f.tag, nodes))
                continue
            k = nodes.index(first)
            n = nodes[k:] + nodes[:k]
            facets += [("tri3", n[:3]), ("tri3", [n[0], n[2], n[3]])]
        for f in list(surface):
            surface.remove(f)
        for i, (tag, nodes) in enumerate(facets, start=1):
            ET.SubElement(surface, tag, {"id": str(i)}).text = ",".join(map(str, nodes))
    ET.indent(root, space="\t")
    body = ET.tostring(root, encoding="unicode")
    head = '<?xml version="1.0" encoding="ISO-8859-1"?>\n'
    note = f"<!--\n{comment}\n-->\n" if comment else ""
    return head + note + body + "\n"


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    from generate_clip import mini_clip, strip_joined_block, strip_moved_block

    note = (
        "Generated by generate_rigid_shells.py from {source}: {what}. Shell thickness "
        f"{SHELL_THICKNESS:g} (a placeholder), the density of the material."
    )
    out = {
        "rs_strip_moved_shell": (
            to_shells(strip_moved_block(), ["Block"], comment=note.format(
                source="cp_strip_moved_block", what="the block as the tri3 shell of its surface")),
            2, ["rigid shell", "rigid_displacement", "rigid_rotation", "contact potential"]),
        "rs_strip_joined_shell": (
            to_shells(strip_joined_block(), ["Block"], comment=note.format(
                source="cp_strip_joined_block", what="the block as the tri3 shell of its surface")),
            2, ["rigid shell", "rigid revolute joint", "contact potential"]),
        "rs_strip_joined_mixed": (
            to_shells(strip_joined_block(), ["Block"], mixed=True, comment=note.format(
                source="cp_strip_joined_block", what="the tri3 shell of its surface added to the block")),
            2, ["rigid shell", "rigid revolute joint", "contact potential", "mixed rigid body"]),
    }  # fmt: skip
    for stage, kwargs in (("a", {}), ("b", {}), ("c", {}), ("d", {"grasp": "model", "density": 0.01})):
        tags = ["rigid shell", "rigid revolute joint", "contact potential", "dynamic", "mass damping"]
        tags += ["sticky"] if stage in "cd" else []
        tags += ["rigid lock", "rigid_force TARGET", "rigid_moment TARGET"] if stage == "d" else []
        out[f"rs_clip_{stage}"] = (
            to_shells(mini_clip(stage, **kwargs), ["ArmA", "ArmP"], comment=note.format(
                source=f"mc_clip_{stage}", what="the two arms as tri3 shells of their surfaces")),
            2, tags)  # fmt: skip
    return out
