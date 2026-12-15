"""A prestrain from a flat template on a tri3 shell, written by generate.py.

Handoff X, step X3, the prestrain route (docs/design/patch_planning.md,
section 6): the mesh is the planned 3D surface, and each element carries
the prestrain gradient F0 that takes its triangle in a flat template to its
triangle on the surface (materials/template_prestrain.py). The basics, on one
tri3 `elastic-shell` element of "prestrain elastic" around neo-Hookean, F0
as a map over the elements (<F0 type="map">, a "mat3" <ElementData>).

Cases
    tp_tri3_held    the element tipped out of the xy plane, every node held
                    on both faces, `ramp` from 0 to 1 on a load curve: the
                    stress is the child's at Fp = (1 - ramp) I + ramp F0
    tp_tri3_relax   the element in the xy plane, free to take the shape of
                    its template in that plane: the ramp from 0 to 1, and at
                    the end no stress and the template's shape

Stage 3 of the prestrain route (patch_planning.md, section 6, X3, the
restart plan), whether the route holds on a curved surface:

    tp_fold_free         3a: two tri3 folded by 20 degrees on their shared
                         edge, the template their exact unfolding, `ramp`
                         1, only rigid motions held: no displacement and no
                         stress
    tp_fold_scaled       3a: the same with the template scaled by 0.95,
                         both faces of every node held: neo-Hookean at each
                         element's F0
    tp_fold_scaled_ramp  3a: tp_fold_scaled with `ramp` from 0 to 1 on a
                         load curve, for the stress of the ramp's middle
    tp_cyl_strip_free    3b: a 90 degree strip of a cylinder of radius 10,
                         256 tri3, the template its chord-length unfolding,
                         only rigid motions held: no displacement and no
                         stress
    tp_cyl_strip_30mmHg  3c: the same strip at 30 mmHg on its inner face,
                         symmetry at the ends of the arc, held axially: a
                         hoop stress of about p R / h
"""

import inspect

import numpy as np
from generate import S_VARS, control, deck, load_curve, nodeset, output, section

from febio_warp.materials.template_prestrain import element_data_xml, template_prestrain_numpy

THICKNESS = 0.1
MATERIAL = (
    '\t\t<material id="1" name="m" type="prestrain elastic">\n\t\t\t<density>1</density>\n'
    '\t\t\t<elastic type="neo-Hookean">\n\t\t\t\t<density>1</density>\n'
    "\t\t\t\t<E>1</E>\n\t\t\t\t<v>0.3</v>\n\t\t\t</elastic>\n"
    '\t\t\t<prestrain type="prestrain gradient">\n'
    '\t\t\t\t<ramp lc="1">1</ramp>\n\t\t\t\t<F0 type="map">F0_map</F0>\n'
    "\t\t\t</prestrain>\n\t\t</material>"
)

#: tp_tri3_held: the surface is the element of the sm_tri3_ cases (tipped
#: out of the xy plane); the template is a triangle of other edge lengths
#: and angles, so that F0 has a rotation, two stretches and a shear.
HELD_SURFACE = np.array([[0.0, 0.0, 0.0], [1.0, 0.1, 0.1], [0.2, 1.0, 0.05]])
HELD_TEMPLATE = np.array([[0.0, 0.0], [0.9, 0.0], [0.1, 1.1]])

#: tp_tri3_relax: the surface is the right triangle with unit legs in the xy
#: plane; the template has node 2 on the x axis, so that the element can
#: take its shape with node 1 held and node 2 on y = 0.
RELAX_SURFACE = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
RELAX_TEMPLATE = np.array([[0.0, 0.0], [0.85, 0.0], [0.15, 1.1]])


def _shell(surface, template, doc, boundary):
    F0 = template_prestrain_numpy(surface, template, [[0, 1, 2]])
    node_rows = "\n".join(
        f'\t\t\t<node id="{i + 1}">{x:.17g},{y:.17g},{z:.17g}</node>' for i, (x, y, z) in enumerate(surface)
    )
    return deck(
        doc,
        [
            control(steps=10, dt=0.1),
            section("Material", MATERIAL),
            section(
                "Mesh",
                f'\t\t<Nodes name="Object1">\n{node_rows}\n\t\t</Nodes>',
                '\t\t<Elements type="tri3" name="Part1">\n\t\t\t<elem id="1">1,2,3</elem>\n\t\t</Elements>',
                nodeset("all", [1, 2, 3]),
                nodeset("n1", [1]),
                nodeset("n2", [2]),
            ),
            section(
                "MeshDomains",
                '\t\t<ShellDomain name="Part1" mat="m" type="elastic-shell">\n'
                f"\t\t\t<shell_thickness>{THICKNESS:g}</shell_thickness>\n\t\t</ShellDomain>",
            ),
            section("MeshData", element_data_xml(F0, "F0_map", "Part1")),
            section("Boundary", *boundary),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            output(
                '<node_data data="ux;uy;uz" delim=","/>',
                f'<element_data data="{S_VARS}" delim=","/>',
            ),
        ],
    )


def _fix(name, node_set, front, back):
    rows = []
    if front:
        rows.append(
            f'\t\t<bc name="{name}" node_set="{node_set}" type="zero displacement">\n'
            "\t\t\t" + "".join(f"<{d}_dof>1</{d}_dof>" for d in front) + "\n\t\t</bc>"
        )
    if back:
        rows.append(
            f'\t\t<bc name="{name}_back" node_set="{node_set}" type="zero shell displacement">\n'
            "\t\t\t" + "".join(f"<{d}_dof>1</{d}_dof>" for d in back) + "\n\t\t</bc>"
        )
    return rows


def held():
    """One tri3 `elastic-shell` element of "prestrain elastic", held.

    The element is tipped out of the xy plane (nodes at (0, 0, 0),
    (1, 0.1, 0.1) and (0.2, 1, 0.05)); its template is the flat triangle
    (0, 0), (0.9, 0), (0.1, 1.1). F0 = [s1 s2 n] [t1 t2 e3]^-1 takes the
    template's edges to the element's and e3 to its normal
    (materials/template_prestrain.py), given as a map over the elements.
    Every node is held on both faces, and `ramp` goes from 0 to 1 over ten
    static steps on a load curve, so F = I throughout and the stress is that
    of neo-Hookean (E = 1, v = 0.3) at Fp = (1 - ramp) I + ramp F0.
    Thickness {thickness:g} from the domain.
    """
    doc = inspect.cleandoc(held.__doc__).format(thickness=THICKNESS)
    return _shell(HELD_SURFACE, HELD_TEMPLATE, doc, _fix("hold", "all", "xyz", ("sx", "sy", "sz")))


def relax():
    """One tri3 `elastic-shell` element of "prestrain elastic", let go.

    The element is the right triangle (0, 0, 0), (1, 0, 0), (0, 1, 0); its
    template is (0, 0), (0.85, 0), (0.15, 1.1), with F0 as in tp_tri3_held.
    Node 1 is held in x and y on both faces, node 2 in y on both faces, and
    every node in z on both faces, which leaves the element free to deform in
    its plane and holds its rigid motions. `ramp` goes from 0 to 1 over ten
    static steps on a load curve. At the end the element has taken its
    template's shape, front and back faces alike: node 2 at (0.85, 0, 0),
    node 3 at (0.15, 1.1, 0), and the stress is zero. Neo-Hookean (E = 1,
    v = 0.3), thickness {thickness:g} from the domain.
    """
    doc = inspect.cleandoc(relax.__doc__).format(thickness=THICKNESS)
    boundary = (
        _fix("plane", "all", "z", ("sz",)) + _fix("n1", "n1", "xy", ("sx", "sy")) + _fix("n2", "n2", "y", ("sy",))
    )
    return _shell(RELAX_SURFACE, RELAX_TEMPLATE, doc, boundary)


# --------------------------------------------------------------------------
# Stage 3: a fold and a cylindrical strip
# --------------------------------------------------------------------------
def _material(E, ramp_curve):
    """"prestrain elastic" around neo-Hookean (v = 0.3), F0 from the map;
    `ramp` 1, on load curve 1 when `ramp_curve`."""
    ramp = '<ramp lc="1">1</ramp>' if ramp_curve else "<ramp>1</ramp>"
    return (
        '\t\t<material id="1" name="m" type="prestrain elastic">\n\t\t\t<density>1</density>\n'
        '\t\t\t<elastic type="neo-Hookean">\n\t\t\t\t<density>1</density>\n'
        f"\t\t\t\t<E>{E:g}</E>\n\t\t\t\t<v>0.3</v>\n\t\t\t</elastic>\n"
        '\t\t\t<prestrain type="prestrain gradient">\n'
        f'\t\t\t\t{ramp}\n\t\t\t\t<F0 type="map">F0_map</F0>\n'
        "\t\t\t</prestrain>\n\t\t</material>"
    )


def _surface_deck(doc, surface, template, triangles, *, E, thickness, ramp_curve, steps, nodesets, boundary, loads=()):
    """A tri3 `elastic-shell` part of "prestrain elastic" with F0 from the
    template as a map over the elements; one-based node sets by name."""
    F0 = template_prestrain_numpy(surface, template, triangles)
    node_rows = "\n".join(
        f'\t\t\t<node id="{i + 1}">{x:.17g},{y:.17g},{z:.17g}</node>' for i, (x, y, z) in enumerate(surface)
    )
    elem_rows = "\n".join(
        f'\t\t\t<elem id="{e + 1}">{",".join(str(a + 1) for a in t)}</elem>' for e, t in enumerate(triangles)
    )
    mesh = [
        f'\t\t<Nodes name="Object1">\n{node_rows}\n\t\t</Nodes>',
        f'\t\t<Elements type="tri3" name="Part1">\n{elem_rows}\n\t\t</Elements>',
        *(nodeset(name, ids) for name, ids in nodesets.items()),
    ]
    load_rows = []
    if loads:
        facets = "\n".join(
            f'\t\t\t<tri3 id="{e + 1}">{",".join(str(a + 1) for a in t)}</tri3>' for e, t in enumerate(triangles)
        )
        mesh.append(f'\t\t<Surface name="inner">\n{facets}\n\t\t</Surface>')
        load_rows = [section("Loads", *loads)]
    return deck(
        doc,
        [
            control(steps=steps, dt=1.0 / steps),
            section("Material", _material(E, ramp_curve)),
            section("Mesh", *mesh),
            section(
                "MeshDomains",
                '\t\t<ShellDomain name="Part1" mat="m" type="elastic-shell">\n'
                f"\t\t\t<shell_thickness>{thickness:g}</shell_thickness>\n\t\t</ShellDomain>",
            ),
            section("MeshData", element_data_xml(F0, "F0_map", "Part1")),
            section("Boundary", *boundary),
            *load_rows,
            # Load curve 1 only where something reads it (FEBio warns of an
            # unreferenced one).
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])) if ramp_curve or loads else "",
            output(
                '<node_data data="ux;uy;uz" delim=","/>',
                f'<element_data data="{S_VARS}" delim=","/>',
            ),
        ],
    )


#: 3a, the fold: nodes 1 and 2 on the y axis are the shared edge; node 3 is
#: on the side x < 0 and node 4 on x > 0, each facet tipped up by half the
#: fold angle, so that the two facets meet at 180 - 20 degrees.
FOLD_ANGLE = 20.0
FOLD_THICKNESS = 0.1
FOLD_TRIANGLES = np.array([[0, 1, 2], [0, 3, 1]])
#: The exact unfolding of the fold into the x-y plane.
FOLD_TEMPLATE = np.array([[0.0, 0.0], [0.0, 1.0], [-1.0, 0.5], [1.0, 0.5]])
FOLD_SCALE = 0.95


def fold_surface(angle=FOLD_ANGLE):
    """The fold's four nodes: the template's, the two facets each turned up
    by angle / 2 about the shared edge (the y axis)."""
    c, s = np.cos(np.radians(angle / 2)), np.sin(np.radians(angle / 2))
    return np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-c, 0.5, s], [c, 0.5, s]])


def fold_free(template=FOLD_TEMPLATE):
    """Two tri3 `elastic-shell` elements folded by 20 degrees on their shared
    edge, with F0 from their exact unfolding, `ramp` 1: no displacement and
    no stress.

    Nodes (0, 0, 0) and (0, 1, 0) are the shared edge; (-cos 10, 0.5, sin 10)
    and (cos 10, 0.5, sin 10) the other two, so each facet is turned up by 10
    degrees about the y axis. The template is the flat (0, 0), (0, 1),
    (-1, 0.5), (1, 0.5), so F0 of each element is the rotation that takes
    the template's triangle to the facet (materials/template_prestrain.py),
    and its third column is the facet normal, which differs by 10 degrees
    from the nodal directors on the shared edge (their average). Only the
    rigid motions are held, on the front face: node 1 in x, y and z, node 2
    in x and z, node 3 in z. `ramp` is 1 throughout (no load curve), one
    static time step. Neo-Hookean (E = 1, v = 0.3), thickness {thickness:g}.
    """
    doc = inspect.cleandoc(fold_free.__doc__).format(thickness=FOLD_THICKNESS)
    boundary = _fix("n1", "n1", "xyz", ()) + _fix("n2", "n2", "xz", ()) + _fix("n3", "n3", "z", ())
    return _surface_deck(
        doc,
        fold_surface(),
        template,
        FOLD_TRIANGLES,
        E=1.0,
        thickness=FOLD_THICKNESS,
        ramp_curve=False,
        steps=1,
        nodesets={"all": [1, 2, 3, 4], "n1": [1], "n2": [2], "n3": [3]},
        boundary=boundary,
    )


def fold_scaled(ramp_curve=False):
    """The fold of tp_fold_free with its template scaled by 0.95, held on
    both faces of every node: {what}

    F0 of each element is the facet's rotation times a stretch of 1 / 0.95
    in the template's plane (unit stretch along the normal). With every
    node held on both faces F = I, so the stress of each element is that of
    neo-Hookean (E = 1, v = 0.3) at its Fp = (1 - ramp) I + ramp F0, in the
    global frame. Thickness {thickness:g}.
    """
    if ramp_curve:
        what = (
            "`ramp` from 0 to 1 on a load curve over ten static time\nsteps, for the stress in the "
            "middle of the ramp (the rotation in F0 is mixed\nwith I there)."
        )
    else:
        what = "`ramp` 1 throughout (no load curve), one static time step."
    doc = inspect.cleandoc(fold_scaled.__doc__).format(what=what, thickness=FOLD_THICKNESS)
    return _surface_deck(
        doc,
        fold_surface(),
        FOLD_SCALE * FOLD_TEMPLATE,
        FOLD_TRIANGLES,
        E=1.0,
        thickness=FOLD_THICKNESS,
        ramp_curve=ramp_curve,
        steps=10 if ramp_curve else 1,
        nodesets={"all": [1, 2, 3, 4]},
        boundary=_fix("hold", "all", "xyz", ("sx", "sy", "sz")),
    )


#: 3b and 3c, the strip: a 90 degree arc of the cylinder of radius 10 about
#: the z axis, 2 wide along z, in 32 x 4 cells of two tri3 each (mesh edge
#: about 0.5), thickness 0.3, units mm and MPa.
STRIP_RADIUS = 10.0
STRIP_WIDTH = 2.0
STRIP_ARC = 32
STRIP_AXIAL = 4
STRIP_THICKNESS = 0.3
STRIP_E = 10.0
#: 30 mmHg in MPa (1 mmHg = 133.322387415 Pa).
STRIP_PRESSURE = 30 * 133.322387415e-6


def strip_mesh():
    """The strip's nodes on the cylinder, its tri3 (zero-based) and their
    chord-length unfolding, and the node numbers (zero-based) of the arc's
    two ends.

    Node (i, j) is at angle i * 90 / 32 degrees and z = j * 2 / 4, number
    i + 33 j. Each cell is cut on its diagonal from (i, j) to (i + 1,
    j + 1), and both tri3 are listed so that their normal points to the
    axis: the front face of the shell (its nodes) is the inner face, and the
    back face lies at R + h. The template node of (i, j) is (z_j, i c), with
    c = 2 R sin(dtheta / 2) the chord: each cell on the cylinder is a flat
    rectangle c x dz, so F0 is a rotation in every element.
    """
    n, m = STRIP_ARC, STRIP_AXIAL
    theta = np.linspace(0.0, np.pi / 2, n + 1)
    z = np.linspace(0.0, STRIP_WIDTH, m + 1)
    chord = 2 * STRIP_RADIUS * np.sin(theta[1] / 2)
    surface, template = [], []
    for j in range(m + 1):
        for i in range(n + 1):
            surface.append([STRIP_RADIUS * np.cos(theta[i]), STRIP_RADIUS * np.sin(theta[i]), z[j]])
            template.append([z[j], i * chord])
    triangles = []
    for j in range(m):
        for i in range(n):
            a, b = i + (n + 1) * j, i + 1 + (n + 1) * j
            c, d = b + n + 1, a + n + 1
            triangles += [[a, c, b], [a, d, c]]
    ends = ([(n + 1) * j for j in range(m + 1)], [n + (n + 1) * j for j in range(m + 1)])
    return np.array(surface), np.array(template), np.array(triangles), ends


def strip_free():
    """A strip of a cylinder in tri3 `elastic-shell` elements with F0 from
    its chord-length unfolding, `ramp` 1, free: no displacement and no
    stress.

    {mesh} Only the rigid motions are held, on the front face: the node at
    (10, 0, 0) in x, y and z, the node at (10, 0, 2) in x and y, the node at
    (0, 10, 0) in y. One static time step. Neo-Hookean (E = {E:g} MPa,
    v = 0.3), thickness {thickness:g} mm.
    """
    surface, template, triangles, (end0, end1) = strip_mesh()
    doc = inspect.cleandoc(strip_free.__doc__).format(mesh=_strip_text(), E=STRIP_E, thickness=STRIP_THICKNESS)
    boundary = _fix("a", "a", "xyz", ()) + _fix("b", "b", "xy", ()) + _fix("c", "c", "y", ())
    return _surface_deck(
        doc,
        surface,
        template,
        triangles,
        E=STRIP_E,
        thickness=STRIP_THICKNESS,
        ramp_curve=False,
        steps=1,
        nodesets={"a": [end0[0] + 1], "b": [end0[-1] + 1], "c": [end1[0] + 1]},
        boundary=boundary,
    )


def strip_pressure():
    """The strip of tp_cyl_strip_free at 30 mmHg on its inner face, with
    symmetry at the ends of the arc and held axially: a hoop stress of about
    p R / h.

    {mesh} A follower pressure of 30 mmHg ({p:.6g} MPa) on the front
    face of every element (the inner face; its facets' normals point to the
    axis, so the pressure pushes outward), ramped over ten static time
    steps. Symmetry: the end at y = 0 held in y and the end at x = 0 in x,
    on both faces (the directors stay in the planes of symmetry); every
    node held in z on both faces. `ramp` of the prestrain is 1 throughout.
    Neo-Hookean (E = {E:g} MPa, v = 0.3), thickness {thickness:g} mm.
    """
    surface, template, triangles, (end0, end1) = strip_mesh()
    doc = inspect.cleandoc(strip_pressure.__doc__).format(
        mesh=_strip_text(), p=STRIP_PRESSURE, E=STRIP_E, thickness=STRIP_THICKNESS
    )
    boundary = (
        _fix("axial", "all", "z", ("sz",)) + _fix("end0", "end0", "y", ("sy",)) + _fix("end1", "end1", "x", ("sx",))
    )
    load = (
        '\t\t<surface_load name="inflate" surface="inner" type="pressure">\n'
        f'\t\t\t<pressure lc="1">{STRIP_PRESSURE:.17g}</pressure>\n'
        "\t\t\t<symmetric_stiffness>1</symmetric_stiffness>\n"
        "\t\t\t<shell_bottom>0</shell_bottom>\n\t\t</surface_load>"
    )
    return _surface_deck(
        doc,
        surface,
        template,
        triangles,
        E=STRIP_E,
        thickness=STRIP_THICKNESS,
        ramp_curve=False,
        steps=10,
        nodesets={
            "all": list(range(1, len(surface) + 1)),
            "end0": [a + 1 for a in end0],
            "end1": [a + 1 for a in end1],
        },
        boundary=boundary,
        loads=(load,),
    )


def _strip_text():
    return (
        f"The strip is a 90 degree arc of the cylinder of radius {STRIP_RADIUS:g} mm about the z axis,\n"
        f"{STRIP_WIDTH:g} mm wide along z, from (10, 0, z) to (0, 10, z), in {STRIP_ARC} x {STRIP_AXIAL} cells "
        f"cut into\n{2 * STRIP_ARC * STRIP_AXIAL} tri3 (mesh edge about 0.5 mm), with its nodes on the cylinder "
        "and the\nelements' normals toward the axis. The template is the chord-length\nunfolding: each cell is "
        "a flat rectangle, so F0 is a rotation in every\nelement."
    )


def cases():
    tags = ["prestrain elastic", "elastic-shell", "tri3", "template prestrain"]
    return {
        "tp_tri3_held": (held(), 1, tags),
        "tp_tri3_relax": (relax(), 1, tags),
        "tp_fold_free": (fold_free(), 1, tags),
        "tp_fold_scaled": (fold_scaled(), 1, tags),
        "tp_fold_scaled_ramp": (fold_scaled(ramp_curve=True), 1, tags),
        "tp_cyl_strip_free": (strip_free(), 1, tags),
        "tp_cyl_strip_30mmHg": (strip_pressure(), 1, [*tags, "pressure"]),
    }
