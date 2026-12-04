"""A flat patch sewn by its rim and by a dart, and the basics before them;
written by generate.py.

Stages, simplest first (docs/design/patch_planning.md, section 6, X2):
stage 1, a nonzero offset with a shell degree of freedom as child on two
tri3 shells (`basic`: sh_patch_offset_constant, _curve, _set); stage 2, the
midsurface of a square's edge raised by one thickness, then a pressure,
pinned and clamped (`edge_lift`: sh_two_step_patch_edge_pin, _clamp);
stage 3, the rim below; stage 4, the dart below. Each function's docstring
is the comment of its inputs.

Step X2 of the patch-planning note (docs/design/patch_planning.md,
sections 4 and 6): the two ways a patch template is held while it is posed
on a suture line, each on a small patch of tri3 `elastic-shell` elements,
neo-Hookean (E = 1, v = 0.3), thickness 0.1, static, two steps of ten time
steps, so each can be compared with FEBio step for step in seconds.

    step 1  "sew":   the rim is drawn to its target, or the dart is closed
    step 2  "load":  a follower pressure on every facet, the sewing held

A shell node has the displacement u of its front face (x, y, z) and the
shell displacement w of its back face (sx, sy, sz); the point halfway
through the thickness moves by (u + w) / 2. Every `linear constraint`
boundary condition here has a front-face parent (x, y or z) and shell
degrees of freedom only as children: FEBio 4.13.0 does not find a
constraint whose parent is sx, sy or sz when it assembles an
`elastic-shell` element (docs/design/constraints.md).

The rim. A disk of radius 1 in three rings of tri3 (37 nodes, 54 elements;
the 18 nodes of the outer ring are the rim). Its midsurface target is the
rim enlarged by 5 %, tilted by 20 degrees about the x axis through the
centre of the midsurface and lifted by 0.3 (the rim moves by up to 6.6
thicknesses). m is the displacement that takes a rim node's midsurface
point to its target; the load curve 1 rises over step 1 and is constant
after. The pressure is 0.01.

    sh_two_step_patch_rim_pin    the midsurface pinned and moved, by
                                 elimination: per rim node and component,
                                 x = -sx + 2 m (parent x, child sx of the
                                 same node with value -1, offset 2 m on load
                                 curve 1). The edge is free to turn
    sh_two_step_patch_rim_clamp  both faces moved by m (prescribed
                                 displacement and prescribed shell
                                 displacement from NodeData maps, on load
                                 curve 1): the director of a rim node is
                                 kept, so the edge does not turn
    sh_two_step_patch_rim_set    the pin as a linear constraint set per rim
                                 node and component, 0.5 x + 0.5 sx = m,
                                 augmented Lagrangian, `rhs` the end value of
                                 m (one value per set, not on a load curve):
                                 the target is asked for from the first time
                                 step

The dart. A square [-1, 1] x [-1, 1] of 6 x 6 cells, each cut into two tri3
(52 nodes, 72 elements), clamped on both faces at its outer edge. A fisheye
dart along y = 0 between the tips (-2/3, 0) and (2/3, 0): the three nodes
between the tips are split into an upper copy (side A) and a lower copy
(side B), moved apart by 0.2 at x = 0 and 0.1 at x = +-1/3. The dart is
closed over step 1 by tying each copy of A to its copy of B with an offset
g on load curve 1 whose end value is X_B - X_A (the gap). The pressure is
0.005.

    sh_two_step_patch_dart_tie   by elimination, the front faces only, as
                                 FEBio 4.13.0 allows: per pair and
                                 component, x_A = x_B + g (parent on side A).
                                 The back faces of the two sides are free,
                                 so the seam is a hinge
    sh_two_step_patch_dart_set   the front and the back faces tied, as
                                 linear constraint sets, augmented
                                 Lagrangian: y_A - y_B = rhs, one set per
                                 pair and face, `rhs` the end value of g,
                                 from the first time step; and the x and z
                                 ties of every pair and face (rhs 0) as the
                                 twelve equations of one set

Tying the back faces by elimination needs a parent sx, sy or sz (with
front-face parents only, the two front faces of a pair are already parent
and child, and no front-face degree of freedom is left to be the parent of
a back-face tie), which is why the dart's both-face tie is a set here.
"""

import inspect
import math

from generate import (
    S_VARS,
    control,
    deck,
    load_curve,
    material_xml,
    nodeset,
    output,
    section,
    step_xml,
)

THICKNESS = 0.1
# The rim's target: scaled, tilted about the x axis through the centre of the
# midsurface, lifted.
SCALE, TILT, LIFT = 1.05, math.radians(20.0), 0.3
RINGS = 3
RIM_PRESSURE = 0.01
# The dart.
CELLS = 6
TIP = 2.0 / 3.0  # |x| of the dart's tips
OPEN = 0.1  # half the opening of the dart at x = 0
DART_PRESSURE = 0.005
# The augmented Lagrangian of the sets.
SET_PENALTY = 100.0
SET_TOL = 1e-4


def _tri3(name, triangles):
    rows = "\n".join(f'\t\t\t<elem id="{i}">{",".join(map(str, t))}</elem>' for i, t in enumerate(triangles, start=1))
    return f'\t\t<Elements type="tri3" name="{name}">\n{rows}\n\t\t</Elements>'


def _nodes(nodes):
    rows = "\n".join(f'\t\t\t<node id="{i}">{x:.17g},{y:.17g},{z:.17g}</node>' for i, (x, y, z) in nodes.items())
    return f'\t\t<Nodes name="Object1">\n{rows}\n\t\t</Nodes>'


def _facets(name, triangles):
    rows = "\n".join(f'\t\t\t<tri3 id="{i}">{",".join(map(str, t))}</tri3>' for i, t in enumerate(triangles, start=1))
    return f'\t\t<Surface name="{name}">\n{rows}\n\t\t</Surface>'


def _domain():
    return section(
        "MeshDomains",
        '\t\t<ShellDomain name="Patch" mat="m" type="elastic-shell">\n'
        f"\t\t\t<shell_thickness>{THICKNESS:g}</shell_thickness>\n\t\t</ShellDomain>",
    )


def _pressure(value):
    return section(
        "Loads",
        '\t\t<surface_load name="p" surface="face" type="pressure">\n'
        f'\t\t\t<pressure lc="2">{value:g}</pressure>\n'
        "\t\t\t<symmetric_stiffness>1</symmetric_stiffness>\n"
        "\t\t\t<linear>0</linear>\n\t\t\t<shell_bottom>0</shell_bottom>\n"
        "\t\t</surface_load>",
    )


def _steps_and_curves():
    return (
        section(
            "Step",
            step_xml(1, "sew", control("STATIC", steps=10, dt=0.1)),
            step_xml(2, "load", control("STATIC", steps=10, dt=0.1)),
        ),
        section("LoadData", load_curve(1, [(0, 0), (1, 1)]), load_curve(2, [(1, 0), (2, 1)])),
    )


def _bc_linear(name, dof, node, children, offset=0.0, lc=None):
    """A `linear constraint` boundary condition: dof of node = offset +
    sum value * child, children [(dof, node, value)]."""
    if lc is not None and offset != 0.0:
        off = f'\t\t\t<offset lc="{lc}">{offset:.17g}</offset>\n'
    else:
        off = f"\t\t\t<offset>{offset:.17g}</offset>\n"
    kids = "".join(
        f"\t\t\t<child_dof>\n\t\t\t\t<dof>{d}</dof>\n\t\t\t\t<node>{n}</node>\n"
        f"\t\t\t\t<value>{v:g}</value>\n\t\t\t</child_dof>\n"
        for d, n, v in children
    )
    return f'\t\t<bc name="{name}" type="linear constraint">\n\t\t\t<dof>{dof}</dof>\n\t\t\t<node>{node}</node>\n{off}{kids}\t\t</bc>'


def _set(name, rhs, equations):
    """A `linear constraint` of the Constraints section, augmented: each
    equation [(node, dof, value)] is sum value * dof = rhs (one rhs for the
    set, as FEBio has it)."""
    body = ""
    for terms in equations:
        rows = "".join(f'\n\t\t\t\t<node id="{n}" bc="{d}">{v:g}</node>' for n, d, v in terms)
        body += f"\n\t\t\t<linear_constraint>{rows}\n\t\t\t</linear_constraint>"
    return (
        f'\t\t<constraint name="{name}" type="linear constraint">\n'
        f"\t\t\t<laugon>1</laugon>\n\t\t\t<tol>{SET_TOL:g}</tol>\n"
        f"\t\t\t<penalty>{SET_PENALTY:g}</penalty>\n\t\t\t<rhs>{rhs:.17g}</rhs>\n"
        f"\t\t\t<minaug>0</minaug>\n\t\t\t<maxaug>50</maxaug>{body}\n"
        "\t\t</constraint>"
    )


# -- stages 1 and 2: the basics ----------------------------------------------


def square(n):
    """Nodes and tri3 (counterclockwise from +z) of the unit square in n x n
    cells, each cut along its diagonal; node (i, j) is 1 + i + (n + 1) j."""
    nid = lambda i, j: 1 + i + (n + 1) * j
    nodes = {nid(i, j): (i / n, j / n, 0.0) for j in range(n + 1) for i in range(n + 1)}
    triangles = []
    for j in range(n):
        for i in range(n):
            a, b, c, d = nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)
            triangles += [[a, b, c], [a, c, d]]
    return nodes, triangles, nid


def _clamp(name, nodes):
    return [
        f'\t\t<bc name="{name}" node_set="{nodes}" type="zero displacement">\n'
        "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
        f'\t\t<bc name="{name}_shell" node_set="{nodes}" type="zero shell displacement">\n'
        "\t\t\t<sx_dof>1</sx_dof><sy_dof>1</sy_dof><sz_dof>1</sz_dof>\n\t\t</bc>",
    ]


BASIC_LIFT = 0.05  # stage 1: the midsurface of the free edge raised by half a thickness
EDGE_LIFT = 0.1  # stage 2: by one thickness
EDGE_PRESSURE = 1e-3


def basic(form):
    """Stage 1: a nonzero offset with a shell degree of freedom as child, on
    two tri3 shells.

    The unit square as two tri3 `elastic-shell` elements, neo-Hookean
    (E = 1, v = 0.3), thickness 0.1, static, one step of ten time steps, no
    load. The edge x = 0 (nodes 1 and 3) is clamped on both faces. At each
    node of the edge x = 1 (nodes 2 and 4) the midsurface is raised by
    0.05, half a thickness: parent `z`, child `sz` of the same node with
    value -1, offset 0.1 (z = -sz + 2 m, m = 0.05); x and y of those nodes
    are free. The edge is free to turn. Forms:

        constant  the offset constant: asked for in full from the first
                  time step, its increment on the first right-hand side
        curve     the offset on load curve 1, a ramp over the step
        set       0.5 z + 0.5 sz = 0.05 as a linear constraint set per
                  node, augmented Lagrangian, `rhs` constant
    """
    nodes, triangles, nid = square(1)
    edge = [nid(1, 0), nid(1, 1)]
    rows, constraints = _clamp("clamp", "held"), ""
    if form in ("constant", "curve"):
        lc = 1 if form == "curve" else None
        rows += [_bc_linear(f"lift{n}", "z", n, [("sz", n, -1.0)], 2 * BASIC_LIFT, lc=lc) for n in edge]
    elif form == "set":
        constraints = section("Constraints", *[_set(f"lift{n}", BASIC_LIFT, [[(n, "z", 0.5), (n, "sz", 0.5)]]) for n in edge])
    else:
        raise ValueError(form)
    return deck(
        inspect.cleandoc(basic.__doc__) + f"\n\nThis input: the form `{form}`.",
        [
            section("Material", material_xml(1, "m", "neo_hookean")),
            section(
                "Mesh",
                _nodes(nodes),
                _tri3("Patch", triangles),
                nodeset("held", [nid(0, 0), nid(0, 1)]),
                nodeset("edge", edge),
            ),
            _domain(),
            section("Boundary", *rows),
            constraints,
            section("Step", step_xml(1, "lift", control("STATIC", steps=10, dt=0.1))),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            output('<node_data data="ux;uy;uz" delim=","/>', f'<element_data data="{S_VARS}" delim=","/>'),
        ],
    )


def edge_lift(form):
    """Stage 2: an edge whose midsurface is raised by one thickness, then a
    pressure with the edge held.

    The unit square in 3 x 3 cells, each cut into two tri3 `elastic-shell`
    elements (16 nodes, 18 elements), neo-Hookean (E = 1, v = 0.3),
    thickness 0.1, static, two steps of ten time steps. The edge x = 0 is
    clamped on both faces at zero. The edge x = 1 is held so that its
    midsurface rises by 0.1, one thickness, over step 1 (load curve 1, a
    ramp, constant after); in step 2 a follower pressure of 1e-3 on every
    facet (load curve 2), the edge held. The edges y = 0 and y = 1 are free.
    Forms:

        pin    per node of the edge and component, parent x (y, z), child
               sx (sy, sz) of the same node with value -1, offset 0 (0,
               0.2 on load curve 1): the midsurface held, the edge free to
               turn
        clamp  both faces of the edge held: x, y, sx, sy at zero, z and sz
               prescribed to 0.1 on load curve 1: the edge does not turn
    """
    n = 3
    nodes, triangles, nid = square(n)
    edge = [nid(n, j) for j in range(n + 1)]
    rows = _clamp("clamp", "held")
    if form == "pin":
        for node in edge:
            for axis in "xyz":
                offset = 2 * EDGE_LIFT if axis == "z" else 0.0
                rows.append(_bc_linear(f"pin_{axis}{node}", axis, node, [(f"s{axis}", node, -1.0)], offset, lc=1))
    elif form == "clamp":
        rows += [
            '\t\t<bc name="edge_xy" node_set="edge" type="zero displacement">\n'
            "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>0</z_dof>\n\t\t</bc>",
            '\t\t<bc name="edge_sxy" node_set="edge" type="zero shell displacement">\n'
            "\t\t\t<sx_dof>1</sx_dof><sy_dof>1</sy_dof><sz_dof>0</sz_dof>\n\t\t</bc>",
        ]
        for kind, dof in (("prescribed displacement", "z"), ("prescribed shell displacement", "sz")):
            rows.append(
                f'\t\t<bc name="edge_{dof}" node_set="edge" type="{kind}">\n'
                f"\t\t\t<dof>{dof}</dof>\n"
                f'\t\t\t<value lc="1">{EDGE_LIFT:g}</value>\n'
                "\t\t\t<relative>0</relative>\n\t\t</bc>"
            )
    else:
        raise ValueError(form)
    steps, curves = _steps_and_curves()
    return deck(
        inspect.cleandoc(edge_lift.__doc__) + f"\n\nThis input: the form `{form}`.",
        [
            section("Material", material_xml(1, "m", "neo_hookean")),
            section(
                "Mesh",
                _nodes(nodes),
                _tri3("Patch", triangles),
                nodeset("held", [nid(0, j) for j in range(n + 1)]),
                nodeset("edge", edge),
                _facets("face", triangles),
            ),
            _domain(),
            section("Boundary", *rows),
            _pressure(EDGE_PRESSURE),
            steps,
            curves,
            output('<node_data data="ux;uy;uz" delim=","/>', f'<element_data data="{S_VARS}" delim=","/>'),
        ],
    )


# -- the rim ----------------------------------------------------------------


def disk():
    """Nodes {id: (x, y, z)} and tri3 (counterclockwise seen from +z, so the
    normal is +z) of a disk of radius 1 in RINGS rings; and the rim's ids."""
    nodes, ring_ids = {1: (0.0, 0.0, 0.0)}, [[1]]
    for k in range(1, RINGS + 1):
        ids = []
        for j in range(6 * k):
            a = 2 * math.pi * j / (6 * k)
            nid = len(nodes) + 1
            nodes[nid] = (k / RINGS * math.cos(a), k / RINGS * math.sin(a), 0.0)
            ids.append(nid)
        ring_ids.append(ids)
    triangles = [[1, ring_ids[1][j], ring_ids[1][(j + 1) % 6]] for j in range(6)]
    for k in range(2, RINGS + 1):
        inner, outer = ring_ids[k - 1], ring_ids[k]
        ni, no = len(inner), len(outer)
        # Walk around both rings by angle: each triangle advances the ring
        # whose next node is at the smaller angle.
        i = j = 0
        while i < ni or j < no:
            if j < no and (i >= ni or (j + 1) / no <= (i + 1) / ni):
                triangles.append([inner[i % ni], outer[j], outer[(j + 1) % no]])
                j += 1
            else:
                triangles.append([inner[i], outer[j % no], inner[(i + 1) % ni]])
                i += 1
    for t in triangles:  # counterclockwise seen from +z
        (x0, y0, _), (x1, y1, _), (x2, y2, _) = (nodes[n] for n in t)
        assert (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0) > 0, t
    return nodes, triangles, ring_ids[RINGS]


def rim_target(x, y, z):
    """The displacement m of the midsurface point of a rim node at (x, y, z)
    (the midsurface is THICKNESS / 2 below the node, the back face being
    the node less its director)."""
    zm = z - THICKNESS / 2
    c = -THICKNESS / 2  # the centre of the midsurface
    px, py, pz = SCALE * x, SCALE * y, SCALE * (zm - c)
    ty = py * math.cos(TILT) - pz * math.sin(TILT)
    tz = py * math.sin(TILT) + pz * math.cos(TILT) + c + LIFT
    return (px - x, ty - y, tz - zm)


def rim(form):
    nodes, triangles, rim_ids = disk()
    assert len(nodes) == 37 and len(triangles) == 54, (len(nodes), len(triangles))
    m = {n: rim_target(*nodes[n]) for n in rim_ids}
    mesh = section("Mesh", _nodes(nodes), _tri3("Patch", triangles), nodeset("rim", rim_ids), _facets("face", triangles))
    rows, constraints, data = [], "", ""
    if form == "pin":
        for n in rim_ids:
            for k, axis in enumerate("xyz"):
                rows.append(_bc_linear(f"pin_{axis}{n}", axis, n, [(f"s{axis}", n, -1.0)], 2 * m[n][k], lc=1))
    elif form == "clamp":
        maps = []
        for k, axis in enumerate("xyz"):
            vals = "\n".join(f'\t\t\t<node lid="{i}">{m[n][k]:.17g}</node>' for i, n in enumerate(rim_ids, start=1))
            maps.append(f'\t\t<NodeData name="m_{axis}" data_type="scalar" node_set="rim">\n{vals}\n\t\t</NodeData>')
        data = section("MeshData", *maps)
        for kind, prefix in (("prescribed displacement", ""), ("prescribed shell displacement", "s")):
            rows += [
                f'\t\t<bc name="clamp_{prefix}{axis}" node_set="rim" type="{kind}">\n'
                f"\t\t\t<dof>{prefix}{axis}</dof>\n"
                f'\t\t\t<value lc="1" type="map">m_{axis}</value>\n'
                "\t\t\t<relative>0</relative>\n\t\t</bc>"
                for axis in "xyz"
            ]
    elif form == "set":
        sets = [
            _set(f"pin_{axis}{n}", m[n][k], [[(n, axis, 0.5), (n, f"s{axis}", 0.5)]])
            for n in rim_ids
            for k, axis in enumerate("xyz")
        ]
        constraints = section("Constraints", *sets)
    else:
        raise ValueError(form)
    steps, curves = _steps_and_curves()
    return deck(
        inspect.cleandoc(__doc__) + f"\n\nThis input: the rim, the form `{form}`.",
        [
            section("Material", material_xml(1, "m", "neo_hookean")),
            mesh,
            _domain(),
            data,
            section("Boundary", *rows) if rows else "",
            _pressure(RIM_PRESSURE),
            constraints,
            steps,
            curves,
            output(
                '<node_data data="ux;uy;uz" delim=","/>',
                f'<element_data data="{S_VARS}" delim=","/>',
            ),
        ],
    )


# -- the dart ---------------------------------------------------------------


def dart():
    """Nodes, tri3, the clamped edge, and the pairs [(A, B)] of the dart."""
    h = 2.0 / CELLS
    grid = {}
    nodes = {}

    def add(p):
        nodes[len(nodes) + 1] = p
        return len(nodes)

    mid = CELLS // 2
    split = {}
    for j in range(CELLS + 1):
        for i in range(CELLS + 1):
            x, y = -1 + i * h, -1 + j * h
            if j == mid and abs(x) < TIP - 1e-9:
                gap = OPEN * (1 - abs(x) / TIP)
                a, b = add((x, y + gap, 0.0)), add((x, y - gap, 0.0))
                split[i] = (a, b)
                grid[i, j] = None
            else:
                grid[i, j] = add((x, y, 0.0))

    def node(i, j, above):
        """The node at (i, j), from the side of the cell (above the dart's
        line or below it)."""
        if grid[i, j] is None:
            return split[i][0] if above else split[i][1]
        return grid[i, j]

    triangles = []
    for j in range(CELLS):
        for i in range(CELLS):
            above = j >= mid
            a, b = node(i, j, above), node(i + 1, j, above)
            c, d = node(i + 1, j + 1, above), node(i, j + 1, above)
            triangles += [[a, b, c], [a, c, d]]
    edge = [grid[i, j] for j in range(CELLS + 1) for i in range(CELLS + 1) if i in (0, CELLS) or j in (0, CELLS)]
    pairs = [split[i] for i in sorted(split)]
    return nodes, triangles, edge, pairs


def dart_case(form):
    nodes, triangles, edge, pairs = dart()
    assert len(nodes) == 52 and len(triangles) == 72, (len(nodes), len(triangles))
    mesh = section(
        "Mesh",
        _nodes(nodes),
        _tri3("Patch", triangles),
        nodeset("edge", edge),
        nodeset("side_a", [a for a, _ in pairs]),
        nodeset("side_b", [b for _, b in pairs]),
        _facets("face", triangles),
    )
    rows = [
        '\t\t<bc name="clamp" node_set="edge" type="zero displacement">\n'
        "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
        '\t\t<bc name="clamp_shell" node_set="edge" type="zero shell displacement">\n'
        "\t\t\t<sx_dof>1</sx_dof><sy_dof>1</sy_dof><sz_dof>1</sz_dof>\n\t\t</bc>",
    ]
    constraints = ""
    if form == "tie":
        for a, b in pairs:
            for k, axis in enumerate("xyz"):
                g = nodes[b][k] - nodes[a][k]
                rows.append(_bc_linear(f"tie_{axis}{a}", axis, a, [(axis, b, 1.0)], g, lc=1))
    elif form == "set":
        # The y ties, whose rhs differ pair by pair, one set each; the x and z
        # ties, whose rhs are 0, as the equations of one set. Alone, the z tie
        # of the middle pair has a multiplier of round-off size, and FEBio's
        # test of an augmentation, |L1 - L0| / L1, is then a ratio of
        # round-off that decides how many augmentations a time step takes.
        sets, zero = [], []
        for a, b in pairs:
            for face in ("", "s"):
                assert nodes[b][0] == nodes[a][0]
                g = nodes[b][1] - nodes[a][1]
                sets.append(_set(f"tie_{face}y{a}", g, [[(a, face + "y", 1.0), (b, face + "y", -1.0)]]))
                zero += [[(a, face + axis, 1.0), (b, face + axis, -1.0)] for axis in "xz"]
        sets.append(_set("tie_xz", 0.0, zero))
        constraints = section("Constraints", *sets)
    else:
        raise ValueError(form)
    steps, curves = _steps_and_curves()
    a_ids = ",".join(str(a) for a, _ in pairs)
    b_ids = ",".join(str(b) for _, b in pairs)
    return deck(
        inspect.cleandoc(__doc__) + f"\n\nThis input: the dart, the form `{form}`.",
        [
            section("Material", material_xml(1, "m", "neo_hookean")),
            mesh,
            _domain(),
            section("Boundary", *rows),
            _pressure(DART_PRESSURE),
            constraints,
            steps,
            curves,
            output(
                '<node_data data="ux;uy;uz" delim=","/>',
                f'<node_data data="Rx;Ry;Rz" delim=",">{a_ids},{b_ids}</node_data>',
                f'<element_data data="{S_VARS}" delim=","/>',
            ),
        ],
    )


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    tags = ["patch", "several steps", "elastic-shell", "tri3", "pressure"]
    lc = ["linear constraint", "offset", "load curve"]
    st = ["linear constraint set", "augmented Lagrangian", "rhs"]
    basic_tags = ["patch", "elastic-shell", "tri3", "shell displacement"]
    return {
        "sh_patch_offset_constant": (basic("constant"), 1, [*basic_tags, "linear constraint", "offset"]),
        "sh_patch_offset_curve": (basic("curve"), 1, [*basic_tags, *lc]),
        "sh_patch_offset_set": (basic("set"), 1, [*basic_tags, *st]),
        "sh_two_step_patch_edge_pin": (edge_lift("pin"), 2, [*tags, *lc, "shell displacement"]),
        "sh_two_step_patch_edge_clamp": (edge_lift("clamp"), 2, [*tags, "prescribed displacement"]),
        "sh_two_step_patch_rim_pin": (rim("pin"), 2, [*tags, *lc, "shell displacement"]),
        "sh_two_step_patch_rim_clamp": (rim("clamp"), 2, [*tags, "prescribed displacement", "map"]),
        "sh_two_step_patch_rim_set": (rim("set"), 2, [*tags, *st, "shell displacement"]),
        "sh_two_step_patch_dart_tie": (dart_case("tie"), 2, [*tags, *lc]),
        "sh_two_step_patch_dart_set": (dart_case("set"), 2, [*tags, *st, "shell displacement"]),
    }
