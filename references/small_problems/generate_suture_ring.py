"""A suture on a ring of shells, three ways to hold it; written by generate.py.

A suture annuloplasty (Aslan et al., arXiv:2509.22865, section 2.2.3) draws
the end node of a suture toward its start node along the annulus, stopping
short by a set distance, and holds it there while the valve is loaded. The
paper says it uses "a linear constraint boundary condition" and does not
give the FEBio form (docs/design/valve_workflow.md, section 4.2). These
cases put three forms FEBio has on one small ring, so that each can be
compared with FEBio step for step in seconds and the three set side by side
(docs/design/constraints.md, section 10).

The ring. 36 x 2 quad4 shells of the Lee-Sacks leaflet material of the
mitral model, thickness 0.396, between radii 6 and 10, a shallow cone (the
inner edge 1 above the outer). The outer edge is the annulus. The inner
edge is pinned, front and back face. The annulus is pinned, front and back
face, except an arc of eight nodes from 20 degrees before the start node to
20 degrees after the end node, which is free. The start node S is at 0
degrees and the end node E at 30 degrees, three element edges apart: a
chord of 5.176. Static, two steps of ten time steps.

    step 1  "draw": E is drawn toward S until the two are 3 apart
    step 2  "load": a pressure of 3 kPa on the ring, the suture held

Cases, one per form of the suture
    sh_two_step_suture_ring_prescribed   a prescribed displacement of E, at the top
                                level, on a curve that rises over step 1 and
                                is constant after: E is fixed in space in
                                step 2, wherever S goes
    sh_two_step_suture_ring_linear       three `linear constraint` boundary
                                conditions, u_E = u_S + offset per
                                component, the offset on the same curve: E
                                follows S in step 2, the vector between them
                                kept
    sh_two_step_suture_ring_distance     a `node distance` between S and E, relative
                                to their distance at the start, its target on
                                the same curve, augmented Lagrangian: the
                                distance between them kept, not the direction
"""

import inspect
import math

from generate import (
    S_VARS,
    THICKNESS,
    control,
    deck,
    load_curve,
    material_xml,
    nodeset,
    output,
    section,
    step_xml,
    surface,
)

AROUND = 36  # elements around
ACROSS = 2  # elements from the annulus to the inner edge
R_OUT, R_IN = 10.0, 6.0
RISE = 1.0  # the inner edge above the outer
START, END = 0, 3  # positions of S and E on the annulus
TIED = 4  # position of T, tied to E in the pinned cases
# The comment of the pinned cases, after the module docstring (kept out of it
# so that the three first inputs, and their references, stay as they are).
PINNED = """
Three more cases hold the suture as the annuloplasty project writes it on the
valve: S pinned, front and back face, and no shell dof (`sx`, `sy`, `sz`) the
parent of a `linear constraint`. FEBio 4.13.0 does not carry such a parent on
an `elastic-shell` (docs/design/open_questions.md, question 33): with the back
face of E as a parent, FEBio stopped the linear form of this ring at t 0.7 and
failed the node distance form in its first time step, where FEBio-Warp
completed both (December 4, 2026; not stored). T is the annulus node next to
E, past it, tied to E.
    sh_two_step_suture_ring_pinned_linear         u = u_S + offset on the front
                                face of E and T, the offset on the curve,
                                and their back faces drawn by the same
                                vector (`prescribed shell displacement`):
                                with S pinned, the same constraint on both
                                faces, written with front-face parents
    sh_two_step_suture_ring_pinned_distance       the `node distance` between S
                                and E, and E's front face following its back
                                face (parent x, child sx)
    sh_two_step_suture_ring_pinned_distance_tied  the same, and T's front face
                                following E's back face, T's back face
                                following E's by a Constraints-section
                                `linear constraint` set with the node
                                distance's penalty and tolerance
"""
FREE = range(-2, 6)  # positions of the free arc of the annulus, S and E included
STOP = 3.0  # distance at which E stops short of S
# 3 kPa: with the prescribed form, FEBio 4.13.0 diverges in step 2 at 6 and
# at 13.3 kPa (no time stepper in these inputs); the other two complete there.
PRESSURE = 3.0
NODE_DISTANCE_PENALTY = 1e4


def nid(i, j):
    """Node at position i around (0 at S) and ring j (0 the annulus)."""
    return 1 + i % AROUND + AROUND * j


def nodes():
    out = {}
    for j in range(ACROSS + 1):
        r = R_OUT + (R_IN - R_OUT) * j / ACROSS
        z = RISE * j / ACROSS
        for i in range(AROUND):
            a = 2 * math.pi * i / AROUND
            out[nid(i, j)] = (r * math.cos(a), r * math.sin(a), z)
    return out


def elements():
    return {
        1 + i + AROUND * j: [nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]
        for j in range(ACROSS)
        for i in range(AROUND)
    }


def draw():
    """The displacement of E that puts it STOP from S, both where they start."""
    X = nodes()
    s, e = X[nid(START, 0)], X[nid(END, 0)]
    d = [a - b for a, b in zip(s, e)]
    length = math.sqrt(sum(c * c for c in d))
    return [c * (1.0 - STOP / length) for c in d], length


def mesh_xml(start_pinned=False):
    rows = "\n".join(f'\t\t\t<node id="{i}">{x:.17g},{y:.17g},{z:.17g}</node>' for i, (x, y, z) in nodes().items())
    elems = "\n".join(f'\t\t\t<elem id="{i}">{",".join(map(str, c))}</elem>' for i, c in elements().items())
    free = {nid(i, 0) for i in FREE if not (start_pinned and i == START)}
    pinned = [nid(i, 0) for i in range(AROUND) if nid(i, 0) not in free] + [nid(i, ACROSS) for i in range(AROUND)]
    return section(
        "Mesh",
        f'\t\t<Nodes name="Object1">\n{rows}\n\t\t</Nodes>',
        f'\t\t<Elements type="quad4" name="Ring">\n{elems}\n\t\t</Elements>',
        nodeset("pinned", sorted(pinned)),
        nodeset("annulus", [nid(i, 0) for i in range(AROUND)]),
        nodeset("suture_end", [nid(END, 0)]),
        *([nodeset("suture_back", [nid(END, 0), nid(TIED, 0)])] if start_pinned else []),
        surface("face", list(elements().values())),
    )


def domain_xml():
    domain = section(
        "MeshDomains",
        '\t\t<ShellDomain name="Ring" mat="m" type="elastic-shell">\n'
        "\t\t\t<shell_thickness>0</shell_thickness>\n"
        "\t\t\t<shell_normal_nodal>1</shell_normal_nodal>\n\t\t</ShellDomain>",
    )
    t = ",".join([f"{THICKNESS:g}"] * 4)
    rows = "\n".join(f'\t\t\t<e lid="{i}">{t}</e>' for i in elements())
    data = section("MeshData", f'\t\t<ElementData type="shell thickness" elem_set="Ring">\n{rows}\n\t\t</ElementData>')
    return domain, data


def suture(form):
    """The Boundary rows and the Constraints section of one form."""
    d, length = draw()
    s, e = nid(START, 0), nid(END, 0)
    if form == "prescribed":
        rows = [
            f'\t\t<bc name="draw_{axis}" node_set="suture_end" type="prescribed displacement">\n'
            f"\t\t\t<dof>{axis}</dof>\n"
            f'\t\t\t<value lc="1">{value:.17g}</value>\n'
            "\t\t\t<relative>0</relative>\n\t\t</bc>"
            for axis, value in zip("xyz", d)
        ]
        return rows, ""
    if form == "linear":
        rows = []
        for axis, value in zip("xyz", d):
            offset = f'\t\t\t<offset lc="1">{value:.17g}</offset>\n' if value != 0.0 else "\t\t\t<offset>0</offset>\n"
            rows.append(
                f'\t\t<bc name="suture_{axis}" type="linear constraint">\n'
                f"\t\t\t<dof>{axis}</dof>\n\t\t\t<node>{e}</node>\n{offset}"
                f"\t\t\t<child_dof>\n\t\t\t\t<dof>{axis}</dof>\n\t\t\t\t<node>{s}</node>\n"
                "\t\t\t\t<value>1</value>\n\t\t\t</child_dof>\n\t\t</bc>"
            )
        return rows, ""
    if form == "distance":
        constraint = section(
            "Constraints",
            '\t\t<constraint name="suture" type="node distance">\n'
            "\t\t\t<laugon>1</laugon>\n\t\t\t<augtol>0.01</augtol>\n"
            f"\t\t\t<penalty>{NODE_DISTANCE_PENALTY:g}</penalty>\n\t\t\t<node>{s},{e}</node>\n"
            "\t\t\t<minaug>0</minaug>\n\t\t\t<maxaug>50</maxaug>\n"
            f'\t\t\t<target lc="1">{STOP - length:.17g}</target>\n'
            "\t\t\t<relative>1</relative>\n\t\t</constraint>",
        )
        return [], constraint
    if form.startswith("pinned_"):
        return pinned_suture(form)
    raise ValueError(form)


def linear_row(name, parent_dof, parent, child_dof, child, offset=0.0):
    """One `linear constraint` boundary condition: parent = offset + child."""
    value = f'\t\t\t<offset lc="1">{offset:.17g}</offset>\n' if offset != 0.0 else "\t\t\t<offset>0</offset>\n"
    return (
        f'\t\t<bc name="{name}" type="linear constraint">\n'
        f"\t\t\t<dof>{parent_dof}</dof>\n\t\t\t<node>{parent}</node>\n{value}"
        f"\t\t\t<child_dof>\n\t\t\t\t<dof>{child_dof}</dof>\n\t\t\t\t<node>{child}</node>\n"
        "\t\t\t\t<value>1</value>\n\t\t\t</child_dof>\n\t\t</bc>"
    )


def pinned_suture(form):
    """The Boundary rows and the Constraints section of a form with S pinned
    and no shell dof as a parent (the cases `sh_two_step_suture_ring_pinned_*`)."""
    d, _ = draw()
    s, e, t = nid(START, 0), nid(END, 0), nid(TIED, 0)
    if form == "pinned_linear":
        rows = [linear_row(f"suture_{n}_{axis}", axis, n, axis, s, value) for n in (e, t) for axis, value in zip("xyz", d)]
        rows += [
            f'\t\t<bc name="draw_s{axis}" node_set="suture_back" type="prescribed shell displacement">\n'
            f"\t\t\t<dof>s{axis}</dof>\n"
            f'\t\t\t<value lc="1">{value:.17g}</value>\n'
            "\t\t\t<relative>0</relative>\n\t\t</bc>"
            for axis, value in zip("xyz", d)
        ]
        return rows, ""
    _, constraint = suture("distance")
    rows = [linear_row(f"suture_{e}_{axis}", axis, e, f"s{axis}", e) for axis in "xyz"]
    if form == "pinned_distance":
        return rows, constraint
    if form != "pinned_distance_tied":
        raise ValueError(form)
    rows += [linear_row(f"suture_{t}_{axis}", axis, t, f"s{axis}", e) for axis in "xyz"]
    equations = "".join(
        f'\t\t\t<linear_constraint>\n\t\t\t\t<node id="{t}" bc="s{axis}">1</node>\n'
        f'\t\t\t\t<node id="{e}" bc="s{axis}">-1</node>\n\t\t\t</linear_constraint>\n'
        for axis in "xyz"
    )
    tied = (
        '\t\t<constraint name="tied_back" type="linear constraint">\n'
        "\t\t\t<laugon>1</laugon>\n\t\t\t<tol>0.01</tol>\n"
        f"\t\t\t<penalty>{NODE_DISTANCE_PENALTY:g}</penalty>\n\t\t\t<rhs>0</rhs>\n"
        "\t\t\t<minaug>0</minaug>\n\t\t\t<maxaug>50</maxaug>\n"
        f"{equations}\t\t</constraint>"
    )
    return rows, constraint.replace("\t\t</constraint>", "\t\t</constraint>\n" + tied, 1)


def ring(form):
    domain, data = domain_xml()
    rows, constraint = suture(form)
    pin = "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n"
    spin = "\t\t\t<sx_dof>1</sx_dof><sy_dof>1</sy_dof><sz_dof>1</sz_dof>\n"
    s, e = nid(START, 0), nid(END, 0)
    return deck(
        inspect.cleandoc(__doc__)
        + ("\n\n" + inspect.cleandoc(PINNED) if form.startswith("pinned_") else "")
        + f"\n\nThis input: the form `{form}`.",
        [
            section("Material", material_xml(1, "m", "lee_sacks")),
            mesh_xml(start_pinned=form.startswith("pinned_")),
            domain,
            data,
            section(
                "Boundary",
                f'\t\t<bc name="pin" node_set="pinned" type="zero displacement">\n{pin}\t\t</bc>',
                f'\t\t<bc name="pin_shell" node_set="pinned" type="zero shell displacement">\n{spin}\t\t</bc>',
                *rows,
            ),
            section(
                "Loads",
                '\t\t<surface_load name="p" surface="face" type="pressure">\n'
                f'\t\t\t<pressure lc="2">-{PRESSURE:g}</pressure>\n'
                "\t\t\t<symmetric_stiffness>1</symmetric_stiffness>\n"
                "\t\t\t<linear>0</linear>\n\t\t\t<shell_bottom>0</shell_bottom>\n"
                "\t\t</surface_load>",
            ),
            constraint,
            section(
                "Step",
                step_xml(1, "draw", control("STATIC", steps=10, dt=0.1)),
                step_xml(2, "load", control("STATIC", steps=10, dt=0.1)),
            ),
            section(
                "LoadData",
                load_curve(1, [(0, 0), (1, 1)]),
                load_curve(2, [(1, 0), (2, 1)]),
            ),
            output(
                '<node_data data="ux;uy;uz" delim=","/>',
                f'<node_data data="Rx;Ry;Rz" delim=",">{s},{e}</node_data>',
                f'<element_data data="{S_VARS}" delim=","/>',
            ),
        ],
    )


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    tags = ["suture", "several steps", "elastic-shell", "pressure"]
    return {
        "sh_two_step_suture_ring_prescribed": (ring("prescribed"), 2, [*tags, "prescribed displacement"]),
        "sh_two_step_suture_ring_linear": (ring("linear"), 2, [*tags, "linear constraint", "offset", "load curve"]),
        "sh_two_step_suture_ring_distance": (ring("distance"), 2, [*tags, "node distance", "target", "load curve"]),
        "sh_two_step_suture_ring_pinned_linear": (
            ring("pinned_linear"),
            2,
            [*tags, "linear constraint", "offset", "load curve", "prescribed shell displacement"],
        ),
        "sh_two_step_suture_ring_pinned_distance": (
            ring("pinned_distance"),
            2,
            [*tags, "node distance", "target", "load curve", "linear constraint"],
        ),
        "sh_two_step_suture_ring_pinned_distance_tied": (
            ring("pinned_distance_tied"),
            2,
            [*tags, "node distance", "target", "load curve", "linear constraint", "linear constraint set"],
        ),
    }
