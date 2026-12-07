"""FEBio's `edge-to-surface sliding contact`, small; written by generate.py.

FEBio's FEEdgeToSurfaceSlidingContact (FEBioMech/FEEdgeToSurfaceSlidingContact.cpp)
presses the nodes of an edge onto the facets of a surface by a penalty on
the gap to the facet each node projects onto. The TPVR inputs of project 152
of the FEBio model repository hold a frame of `linear-beam` elements in two
tri3 tubes with it, and let it out against a vessel with an interface of the
type declared in each later step. No suite input uses the type. These are the
cases E3, E4, E5, E8 and E9 of handoff AE (section 4), and AF2's cases at a
surface's open end, compared with FEBio's form of the type
(tests/test_edge_to_surface_sliding.py):

    es_e3_beam_on_tri3_plate[_dynamic]
        E3: a beam pressed onto a plate of tri3 shells that deforms: the
        gap, the force, the weights at end and interior nodes, the side
    es_e4_beam_on_quad4_plate[_dynamic]
        E4: the same on quad4 shells that lie on a hyperbolic paraboloid,
        so every facet is warped
    es_e5_beam_slid_tol_0p3, es_e5_beam_slid_tol_0p01
        E5: a beam pressed onto a plate with a ridge and slid along it,
        over facet boundaries (search_tol 0.3 and 0.01), over the ridge
        between facets that face apart, and off the plate's edge
    es_e8_ring_released_in_tube[_dynamic]
        E8: a ring of beams brought to a crimped radius by prescribed
        displacement, with no contact, then let out by a tube of tri3 shells
        that moves out on a load curve, the ring following it through the
        contact
    es_e9_ring_three_steps[_dynamic]
        E9: the ring in three steps: the tube's interface in the model, an
        interface with the quad4 inner surface of a vessel declared in step
        2 and another on the same surface declared in step 3

The ring is not crimped by a tube on `normal displacement`, as the TPVR
inputs crimp the frame: a device starts from its crimped shape reached by
prescribed displacement, with no contact. It is not let go in one jump
either: as in the TPVR inputs, which move their tubes back out by the 20
they moved them in, a tube moves out on a load curve and the ring follows.

FEBio's `linear-beam` has a stiffness that is not symmetric, so every case
asks for non-symmetric storage (FEBio's build with MKL Pardiso). The
interfaces have the settings of the TPVR inputs apart from the penalty and,
in E5, `search_tol` (`tolerance` 0.1, `seg_up` 0, `search_radius` 0,
`maxaug` 0). Each case takes `refine`, which divides every element of the
beam and of the surface: the stored cases have 1.

Logged: the displacement of every node, and the reaction at the held nodes
of the plate, the tube or the vessel, whose sum is the contact force there,
and at the driven ends of the beam, whose sum is the contact force on the
beam. The held nodes are held by `prescribed displacement` 0: FEBio reports
no reaction at a `zero displacement` component.
"""

import inspect
import math

from generate import _facet_surface, deck, load_curve, nodeset, section, step_xml


def _beam(mid, density):
    """FEBio's `linear-beam`, a round wire of radius about 0.056."""
    return (
        f'\t\t<material id="{mid}" name="wire" type="linear-beam">\n'
        f"\t\t\t<density>{density:g}</density>\n\t\t\t<E>1000</E>\n\t\t\t<G>400</G>\n"
        "\t\t\t<A>0.01</A>\n\t\t\t<A1>0.01</A1>\n\t\t\t<A2>0.01</A2>\n"
        "\t\t\t<I1>1e-05</I1>\n\t\t\t<I2>1e-05</I2>\n\t\t</material>"
    )


def _neo_hookean(mid, name, E):
    return (
        f'\t\t<material id="{mid}" name="{name}" type="neo-Hookean">\n'
        f"\t\t\t<density>1</density>\n\t\t\t<E>{E:g}</E>\n\t\t\t<v>0.3</v>\n\t\t</material>"
    )


def _control(steps, dt, analysis="STATIC"):
    """FEBio's defaults with full Newton, and non-symmetric storage for the
    beam. A dynamic step takes FEBio's generalized-alpha rule with spectral
    radius 0.5 (`rhoi`), which damps the chatter of the penalty contact of a
    light beam; with the default Newmark rule neither code converges through
    it."""
    rhoi = "\t\t\t\t\t<rhoi>0.5</rhoi>\n" if analysis == "DYNAMIC" else ""
    return (
        "\t\t\t<Control>\n"
        f"\t\t\t\t<analysis>{analysis}</analysis>\n"
        f"\t\t\t\t<time_steps>{steps}</time_steps>\n"
        f"\t\t\t\t<step_size>{dt:g}</step_size>\n"
        '\t\t\t\t<solver type="solid">\n'
        f"{rhoi}"
        "\t\t\t\t\t<symmetric_stiffness>non-symmetric</symmetric_stiffness>\n"
        "\t\t\t\t\t<max_refs>25</max_refs>\n"
        "\t\t\t\t\t<dtol>1e-7</dtol>\n"
        "\t\t\t\t\t<etol>1e-12</etol>\n"
        "\t\t\t\t\t<rtol>0</rtol>\n"
        "\t\t\t\t\t<lstol>0.9</lstol>\n"
        '\t\t\t\t\t<qn_method type="BFGS">\n'
        "\t\t\t\t\t\t<max_ups>0</max_ups>\n"
        "\t\t\t\t\t</qn_method>\n"
        "\t\t\t\t</solver>\n"
        "\t\t\t</Control>"
    )


def _sliding(name, surface, penalty, search_tol=0.01, indent="\t\t", seg_up=0):
    """One `edge-to-surface sliding contact` with the settings of the TPVR
    inputs but the penalty, `search_tol` and `seg_up`."""
    rows = [
        ("tolerance", 0.1), ("penalty", penalty), ("minaug", 0), ("maxaug", 0),
        ("search_tol", search_tol), ("seg_up", seg_up), ("search_radius", 0), ("edgelist", "wire"),
    ]  # fmt: skip
    body = "".join(f"{indent}\t<{k}>{v}</{k}>\n" for k, v in rows)
    return (
        f'{indent}<constraint name="{name}" surface="{surface}" type="edge-to-surface sliding contact">\n'
        f"{body}{indent}</constraint>"
    )


def _nodes(name, points, first=1):
    rows = "\n".join(
        f'\t\t\t<node id="{first + i}">{x:.15g},{y:.15g},{z:.15g}</node>' for i, (x, y, z) in enumerate(points)
    )
    return f'\t\t<Nodes name="{name}">\n{rows}\n\t\t</Nodes>'


def _elements(kind, name, connectivity, first=1):
    rows = "\n".join(f'\t\t\t<elem id="{first + i}">{",".join(map(str, c))}</elem>' for i, c in enumerate(connectivity))
    return f'\t\t<Elements type="{kind}" name="{name}">\n{rows}\n\t\t</Elements>'


def _edge(nodes, closed=False):
    pairs = list(zip(nodes[:-1], nodes[1:])) + ([(nodes[-1], nodes[0])] if closed else [])
    rows = "\n".join(f'\t\t\t<line2 id="{k + 1}">{a},{b}</line2>' for k, (a, b) in enumerate(pairs))
    return f'\t\t<Edge name="wire">\n{rows}\n\t\t</Edge>', pairs


def _bc(name, node_set, kind, dofs):
    flags = "".join(f"<{d}_dof>1</{d}_dof>" for d in dofs)
    return f'\t\t<bc name="{name}" node_set="{node_set}" type="{kind}">\n\t\t\t{flags}\n\t\t</bc>'


def _held(name, node_set):
    """x, y and z held at zero by `prescribed displacement`, not `zero
    displacement`: FEBio reports a reaction only at a prescribed component
    (a fixed one has no equation)."""
    return "\n".join(_prescribed(f"{name}_{d}", node_set, d, 0, 1) for d in "xyz")


def _prescribed(name, node_set, dof, value, lc, indent="\t\t"):
    return (
        f'{indent}<bc name="{name}" node_set="{node_set}" type="prescribed displacement">\n'
        f"{indent}\t<dof>{dof}</dof>\n{indent}\t<value lc=\"{lc}\">{value:g}</value>\n"
        f"{indent}\t<relative>0</relative>\n{indent}</bc>"
    )


def _mapped(name, node_set, dof, data, lc, indent="\t\t\t\t", kind="prescribed displacement"):
    return (
        f'{indent}<bc name="{name}" node_set="{node_set}" type="{kind}">\n'
        f'{indent}\t<dof>{dof}</dof>\n{indent}\t<value lc="{lc}" type="map">{data}</value>\n'
        f"{indent}\t<relative>0</relative>\n{indent}</bc>"
    )


def _node_data(name, node_set, values):
    rows = "\n".join(f'\t\t\t<node lid="{i}">{v:.17g}</node>' for i, v in enumerate(values, start=1))
    return f'\t\t<NodeData name="{name}" data_type="scalar" node_set="{node_set}">\n{rows}\n\t\t</NodeData>'


def _output(*records):
    plot = (
        '\t\t<plotfile type="febio">\n\t\t\t<var type="displacement"/>\n'
        '\t\t\t<var type="reaction forces"/>\n\t\t</plotfile>'
    )
    log = "\t\t<logfile>\n" + "\n".join(f"\t\t\t{r}" for r in records) + "\n\t\t</logfile>"
    return section("Output", plot, log)


def _plate(cells, quads, height):
    """A square plate of shells, 2 x 2 in x and y, `cells` per side: tri3
    (each cell cut along a diagonal that alternates, so the facets have no
    common direction) or quad4, its nodes on z = height(x, y). Facet normals
    point up (+z). Returns nodes, facets and the boundary nodes, 1-based."""
    h = 2.0 / cells
    nid = {}
    points = []
    for j in range(cells + 1):
        for i in range(cells + 1):
            x, y = i * h, j * h
            nid[i, j] = len(points) + 1
            points.append((x, y, height(x, y)))
    facets = []
    for j in range(cells):
        for i in range(cells):
            a, b, c, d = nid[i, j], nid[i + 1, j], nid[i + 1, j + 1], nid[i, j + 1]
            if quads:
                facets.append((a, b, c, d))
            elif (i + j) % 2 == 0:
                facets += [(a, b, c), (a, c, d)]
            else:
                facets += [(a, b, d), (b, c, d)]
    boundary = [nid[i, j] for (i, j) in nid if i in (0, cells) or j in (0, cells)]
    return points, facets, sorted(boundary)


def _nodal_load(name, node_set, dof, value, lc):
    return (
        f'\t\t<nodal_load name="{name}" node_set="{node_set}" type="nodal_load">\n'
        f"\t\t\t<relative>0</relative>\n\t\t\t<dof>{dof}</dof>\n"
        f'\t\t\t<scale lc="{lc}">{value:.15g}</scale>\n\t\t</nodal_load>'
    )


def beam_on_plate(refine=1, quads=False, dynamic=False, slide=None, seg_up=0):
    """{title}

    A plate of {kind} shells, 2 x 2 (neo-Hookean, E = 100, v = 0.3, density
    1, thickness 0.1), {cells} cells a side{shape}, its boundary nodes held
    (x, y, z by `prescribed displacement` 0, for their reaction). Facet
    normals point up, toward the beam: FEBio's side of the surface is that
    of the facet normal.

    A straight cantilever of FEBio's `linear-beam` (E = 1000, G = 400,
    A = 0.01, I = 1e-5, density 1), {segments} line2 elements along x from
    x = 0.35 to 1.55 at y = {y}, {above}; its nodes do not line up with the
    plate's. The root (x = 0.35) is clamped: rotation fixed, x, y and z
    prescribed{drive}. Every other node carries a nodal force of -{force:.6g}
    in z (0.42 in all){when}, which bends the beam down onto the plate{lies}.
    The other nodes are guided in y (zero displacement): without that the
    beam slides sideways off the plate where it sags (frictionless), and
    neither FEBio nor FEBio-Warp converges.

    The constraint is FEBio's `edge-to-surface sliding contact` of the edge of
    the beam on the plate's top surface, penalty {penalty}, `search_tol` {tol},
    with the other settings of the TPVR inputs. FEBio puts a contact point at
    each node of the edge with half the current length of each of its
    segments as weight (FE_LINE2NI), so the free tip carries half the weight
    of an interior node.

    {analysis}, {steps} time steps of {dt:g}, full Newton. The beam's
    stiffness is not symmetric: non-symmetric storage, FEBio's build with
    Pardiso.
    """
    cells, segments = 4 * refine, 6 * refine
    tol = 0.01 if slide is None else slide
    penalty = 1000 if slide is None else SLIDE_PENALTY
    if slide is not None:

        def height(x, y):
            return -RIDGE * abs(x - 1.0)

        shape = (
            f", its nodes on z = -{RIDGE:g} |x - 1|: a ridge along y at x = 1, on a column of nodes, between "
            "facets that face apart"
        )
        y, above = 0.8, (
            "its nodes on the plate (bent at the ridge, gap zero: from 0.05 above, FEBio's first time step "
            "throws the beam through the plate and fails)"
        )
        title = (
            f"A cantilever pressed onto a tri3 plate with a ridge and slid along it, search_tol {slide:g}: "
            "facet boundaries, the ridge, the plate's edge."
        )
        if seg_up:
            title += (
                f" With seg_up {seg_up}: a node changes facet only in the first {seg_up + 1} iterations of a "
                "time step, and after them is projected on the facet it has, inside or not."
            )
        drive = (
            f": held, and moved by 0.6 along x and {0.6 * RIDGE:g} up, along the plate's slope, from t = 0.5 to 1, so "
            "that the beam slides across facets and the ridge and its "
            "tip leaves the plate over its edge at x = 2 (the edge of the surface: a node beyond it has no "
            "facet and is let go)"
        )
        when = ", on from t = 0 to 0.5 and then held"
        lies = ""
        steps, dt = 20, 0.05
        root = [
            _prescribed("slide", "root", "x", 0.6, 2),
            _prescribed("root_y", "root", "y", 0, 1),
            _prescribed("root_z", "root", "z", 0.6 * RIDGE, 2),
        ]
        curves = [load_curve(1, [(0, 0), (0.5, 1), (1, 1)]), load_curve(2, [(0, 0), (0.5, 0), (1, 1)])]
    else:
        warp = 0.15 if quads else 0.0

        def height(x, y):
            return warp * (x - 1.0) * (y - 1.0)

        shape = ", its nodes on z = 0.15 (x - 1)(y - 1), so every facet is warped" if quads else ""
        y = 0.6 if quads else 0.8
        above = "0.05 above the plate"
        title = (
            "A cantilever pressed onto a plate of warped quad4 shells"
            if quads
            else "A cantilever pressed onto a plate of tri3 shells"
        ) + (", dynamic." if dynamic else ".")
        drive = " at zero (for its reaction)"
        when = ", on a ramp over the step"
        lies = ": it lies on it from near the root to its free tip, and the plate gives way under it"
        steps, dt = (20, 0.05) if dynamic else (10, 0.1)
        root = [_held("root", "root")]
        curves = [load_curve(1, [(0, 0), (1, 1)])]
    points, facets, boundary = _plate(cells, quads, height)
    plate_n = len(points)
    xs = [0.35 + 1.2 * k / segments for k in range(segments + 1)]
    beam = [(x, y, height(x, y) + (0.0 if slide is not None else 0.05)) for x in xs]
    beam_ids = list(range(plate_n + 1, plate_n + len(beam) + 1))
    edge_xml, pairs = _edge(beam_ids)
    force = 0.42 / segments
    doc = inspect.cleandoc(beam_on_plate.__doc__).format(
        title=title,
        kind="quad4" if quads else "tri3",
        cells=cells,
        shape=shape,
        segments=segments,
        y=y,
        above=above,
        drive=drive,
        force=force,
        when=when,
        lies=lies,
        tol=tol,
        penalty=penalty,
        analysis="Dynamic (generalized alpha, `rhoi` 0.5), from rest" if dynamic else "Static",
        steps=steps,
        dt=dt,
    )
    if refine != 1:
        doc += f"\n\nRefined by {refine} (not a stored case)."
    shell = "quad4" if quads else "tri3"
    return deck(
        doc,
        [
            section("Material", _neo_hookean(1, "plate", 100), _beam(2, 1)),
            section(
                "Mesh",
                _nodes("Plate", points),
                _nodes("Beam", beam, first=plate_n + 1),
                _elements(shell, "Plate", facets),
                _elements("line2", "Beam", pairs, first=len(facets) + 1),
                nodeset("rim", boundary),
                nodeset("root", beam_ids[:1]),
                nodeset("loaded", beam_ids[1:]),
                edge_xml,
                _facet_surface("plate_top", facets),
            ),
            section(
                "MeshDomains",
                '\t\t<ShellDomain name="Plate" mat="plate">\n\t\t\t<shell_thickness>0.1</shell_thickness>\n'
                "\t\t</ShellDomain>",
                '\t\t<BeamDomain name="Beam" mat="wire" type="linear-beam"/>',
            ),
            section(
                "Boundary",
                _held("fix", "rim"),
                _bc("clamp", "root", "zero rotation", "uvw"),
                *root,
                _bc("guide", "loaded", "zero displacement", "y"),
            ),
            section("Loads", _nodal_load("press", "loaded", "z", -force, 1)),
            section("Constraints", _sliding("beam_on_plate", "plate_top", penalty, search_tol=tol, seg_up=seg_up)),
            section("Step", step_xml(1, "press", _control(steps, dt, "DYNAMIC" if dynamic else "STATIC"))),
            section("LoadData", *curves),
            _output(
                '<node_data data="ux;uy;uz" delim=","/>',
                '<node_data data="Rx;Ry;Rz" delim="," node_set="rim"/>',
                '<node_data data="Rx;Ry;Rz" delim="," node_set="root"/>',
            ),
        ],
    )


def _ring(count, radius, first):
    """A ring of `count` nodes in the plane z = 0, the first on the x axis."""
    return [
        (radius * math.cos(2 * math.pi * k / count), radius * math.sin(2 * math.pi * k / count), 0.0)
        for k in range(count)
    ], list(range(first, first + count))


def _tube_tri3(around, along, radius, half, first, inward=True, shift=0.0):
    """A tube of tri3 facets about z, from z = shift - half to shift + half,
    offset by half a cell in angle from the ring. Normals point toward the
    axis if `inward`."""
    nid, points = {}, []
    for j in range(along + 1):
        for i in range(around):
            angle = 2 * math.pi * (i + 0.5) / around
            nid[i, j] = first + len(points)
            points.append((radius * math.cos(angle), radius * math.sin(angle), shift - half + 2 * half * j / along))
    facets = []
    for j in range(along):
        for i in range(around):
            a, b, c, d = nid[i, j], nid[(i + 1) % around, j], nid[(i + 1) % around, j + 1], nid[i, j + 1]
            # (a, b, c) turns counterclockwise seen from outside: its normal
            # points outward. Reversed for inward.
            tris = [(a, b, c), (a, c, d)] if (i + j) % 2 == 0 else [(a, b, d), (b, c, d)]
            facets += [t[::-1] if inward else t for t in tris]
    return points, facets


def _vessel(around, layers, r_in, r_out, half, first_node, shift=0.0):
    """A tube of hex8 about z, one element through the wall, offset by half a
    cell in angle. Returns nodes, elements, the inner surface (quad4, normals
    into the lumen) and the outer nodes."""
    nid, points = {}, []
    for k in range(layers + 1):
        for j in range(around):
            angle = 2 * math.pi * (j + 0.5) / around
            for i, r in enumerate((r_in, r_out)):
                nid[i, j, k] = first_node + len(points)
                points.append((r * math.cos(angle), r * math.sin(angle), shift - half + 2 * half * k / layers))
    elems, inner = [], []
    for k in range(layers):
        for j in range(around):
            jn = (j + 1) % around
            elems.append(
                [nid[0, j, k], nid[1, j, k], nid[1, jn, k], nid[0, jn, k],
                 nid[0, j, k + 1], nid[1, j, k + 1], nid[1, jn, k + 1], nid[0, jn, k + 1]]
            )  # fmt: skip
            # z x theta = -r: the normal points toward the axis, into the lumen.
            inner.append((nid[0, j, k], nid[0, j, k + 1], nid[0, jn, k + 1], nid[0, jn, k]))
    outer = [nid[1, j, k] for j in range(around) for k in range(layers + 1)]
    return points, elems, inner, outer


#: The slope of the plate on either side of the ridge of E5.
RIDGE = 0.1

#: The penalty of E5's interface. With 1000, as in E3 and E4, FEBio fails
#: on E5 or not by the number of time steps (20, 40, 60 or 80) and of
#: threads, with a residual that jumps by about 1e6 in one iteration as
#: nodes change facet; with 300 it converges with 20 at 1, 2 and 4 threads.
SLIDE_PENALTY = 300

#: The crimped radius of the ring, reached by prescribed displacement.
CRIMPED = 0.9

#: The tube's radius at the end of the crimp is this much inside the
#: ring's, about the penetration at which the ring, let go, rests against
#: it (its hoop force against a penalty of 1000): so the release starts
#: near balance and in contact. At a gap of zero, this code's tangent has
#: no contact term, FEBio's has, and this code's first iteration of the
#: release throws the ring out.
OVERLAP = 0.001


def ring_released(refine=1, three_steps=False, dynamic=False):
    """{title}

    A ring of {count} line2 `linear-beam` elements (E = 1000, G = 400,
    A = 0.01, I = 1e-5, density 1), radius 1, in the plane z = 0. It is held
    in that plane (z and the rotations about x and y fixed at every node),
    and against rigid motion in it by x fixed at the nodes on the y axis and
    y at those on the x axis, which leave its radius free.

    A tube of {facets} tri3 shells (neo-Hookean, E = 0.01, v = 0.3,
    thickness 0.05) about the z axis, from z = -0.25 to 0.35: soft, so that
    the reaction at its nodes, which are all prescribed, is the contact
    force and not its own stretch. Its cells are offset by
    half a cell in angle from the ring's nodes, so each node of the ring
    faces the middle of a cell, and its rows of nodes are off the plane of
    the ring (on it, every node of the ring would be on an edge between two
    facets). Its facet normals point toward the axis, as on the tubes of the
    TPVR inputs, so the ring inside it is on the side of the normal. Its
    radius is given below as that of the middle of its cells (its nodes are
    farther out by 1 / cos(pi / {around})). It is moved along the radius by
    `prescribed displacement` of every node (NodeData maps, x and y, on one
    load curve; z held), and its shells' back face with it (`prescribed
    shell displacement`), so its reaction is the contact force.

    Step 1 (static, ten time steps of 0.1) brings the ring to a radius of
    {crimped:g} by `prescribed displacement` of every node toward the axis
    (NodeData maps), with no contact: a device starts from its crimped
    shape. The condition is declared in the step, so the ring is free from
    step 2 on. It is not let go in one jump: the tube is then just inside
    the crimped radius, and it moves out on a load curve while the ring follows
    it through the contact, as the TPVR inputs release the frame by moving
    their tubes back out.

    {steps}
    The beam's stiffness is not symmetric: non-symmetric storage, FEBio's
    build with Pardiso.
    """
    count, around = 24 * refine, 24 * refine
    later = "DYNAMIC" if dynamic else "STATIC"
    later_text = "dynamic (generalized alpha, `rhoi` 0.5, from rest)" if dynamic else "static"
    ring, ring_ids = _ring(count, 1.0, 1)
    on_y = [ring_ids[k] for k in (count // 4, 3 * count // 4)]
    on_x = [ring_ids[k] for k in (0, count // 2)]
    moved_x = [n for n in ring_ids if n not in on_y]
    moved_y = [n for n in ring_ids if n not in on_x]
    shrink = CRIMPED - 1.0
    crimp = section(
        "Boundary",
        _mapped("crimp_x", "moved_x", "x", "crimp_dx", 1),
        _mapped("crimp_y", "moved_y", "y", "crimp_dy", 1),
    )
    edge_xml, pairs = _edge(ring_ids, closed=True)
    # The middle of a cell is at cos(pi / around) of its nodes' radius.
    to_nodes = 1.0 / math.cos(math.pi / around)
    start = 1.05 if three_steps else CRIMPED - OVERLAP
    tube, tube_facets = _tube_tri3(around, 2 * refine, start * to_nodes, 0.3, len(ring) + 1, shift=0.05)
    tube_ids = list(range(len(ring) + 1, len(ring) + len(tube) + 1))
    points = ring + tube
    radial = [(x / math.hypot(x, y) * to_nodes, y / math.hypot(x, y) * to_nodes) for x, y, _ in tube]
    maps = [
        _node_data("crimp_dx", "moved_x", [shrink * ring[n - 1][0] for n in moved_x]),
        _node_data("crimp_dy", "moved_y", [shrink * ring[n - 1][1] for n in moved_y]),
        _node_data("tube_dx", "tube", [r[0] for r in radial]),
        _node_data("tube_dy", "tube", [r[1] for r in radial]),
    ]
    elements = [_elements("line2", "Ring", pairs), _elements("tri3", "Tube", tube_facets, first=len(pairs) + 1)]
    sets = [
        nodeset("ring", ring_ids), nodeset("on_y", on_y), nodeset("on_x", on_x),
        nodeset("moved_x", moved_x), nodeset("moved_y", moved_y), nodeset("tube", tube_ids),
    ]  # fmt: skip
    surfaces = [edge_xml, _facet_surface("tube", tube_facets)]
    materials = [_beam(1, 1), _neo_hookean(2, "tube", 0.01)]
    domains = [
        '\t\t<BeamDomain name="Ring" mat="wire" type="linear-beam"/>',
        '\t\t<ShellDomain name="Tube" mat="tube">\n\t\t\t<shell_thickness>0.05</shell_thickness>\n\t\t</ShellDomain>',
    ]
    log = ['<node_data data="ux;uy;uz" delim=","/>', '<node_data data="Rx;Ry;Rz" delim="," node_set="tube"/>']
    fixed = [
        _mapped("tube_x", "tube", "x", "tube_dx", 2, indent="\t\t"),
        _mapped("tube_y", "tube", "y", "tube_dy", 2, indent="\t\t"),
        _prescribed("tube_z", "tube", "z", 0, 1),
        # The back face of the shells moves with the nodes: with it free, the
        # soft shells leave equations of almost no stiffness beside the
        # penalty, and this code fails on them at some refinements.
        _mapped("tube_sx", "tube", "sx", "tube_dx", 2, indent="\t\t", kind="prescribed shell displacement"),
        _mapped("tube_sy", "tube", "sy", "tube_dy", 2, indent="\t\t", kind="prescribed shell displacement"),
        '\t\t<bc name="tube_sz" node_set="tube" type="prescribed shell displacement">\n'
        '\t\t\t<dof>sz</dof>\n\t\t\t<value lc="1">0</value>\n\t\t\t<relative>0</relative>\n\t\t</bc>',
    ]
    if three_steps:
        title = "A ring crimped by prescribed displacement and let out by a tube against a vessel, in three steps" + (
            ", dynamic." if dynamic else "."
        )
        layers = 3 * refine
        vessel, vessel_elems, inner, outer = _vessel(around, layers, 0.95, 1.05, 0.5, len(points) + 1, shift=0.05)
        points += vessel
        elements.append(_elements("hex8", "Vessel", vessel_elems, first=len(pairs) + len(tube_facets) + 1))
        sets.append(nodeset("vessel_outer", outer))
        surfaces.append(_facet_surface("lumen", inner))
        materials.append(_neo_hookean(3, "vessel", 50))
        domains.append('\t\t<SolidDomain name="Vessel" mat="vessel"/>')
        log.append('<node_data data="Rx;Ry;Rz" delim="," node_set="vessel_outer"/>')
        fixed.append(_held("fix_vessel", "vessel_outer"))
        # The tube's radius (the middle of its cells): 1.05 to just inside
        # the crimped 0.9 in step 1, out to 1 in step 2, held in step 3.
        tube_curve = [(0, 0), (1, CRIMPED - OVERLAP - start), (2, 1.0 - start), (3, 1.0 - start)]
        text = (
            "A vessel of {vessel} hex8 (neo-Hookean, E = 50, v = 0.3) about the z axis, inner radius 0.95,\n"
            "outer 1.05, from z = -0.45 to 0.55, one element through the wall, its outer nodes held, offset as\n"
            "the tube and with its inner normals toward the axis. The ring starts inside the vessel's wall, as\n"
            "the frame of the TPVR inputs starts across the vessel. Tube and vessel do not touch each other.\n\n"
            "The tube's interface with the ring (penalty 1000) is declared in the model and acts in all three\n"
            "steps, as in the TPVR inputs. Step 1: the tube moves in from a radius of 1.05 to 0.899, 0.001\n"
            "inside the crimped ring, which stays in front of it until near the end of the step, so the\n"
            "interface carries nothing until then.\n"
            "Step 2 ({later}, ten time steps of 0.1): the tube moves out to 1 and the ring follows it, until an\n"
            "interface with the vessel's inner surface (quad4), penalty 200, declared in the step, takes it at\n"
            "0.95 and the tube goes on alone.\n"
            "Step 3 ({later}, five time steps of 0.2): the tube is held; the interface of step 2 has ended, and\n"
            "another on the same surface, penalty 400, declared in this step, takes its place: the\n"
            "penetration halves.\n"
        ).format(vessel=len(vessel_elems), later=later_text)
        step_sections = [
            step_xml(1, "crimp", _control(10, 0.1), crimp),
            step_xml(
                2, "release", _control(10, 0.1, later),
                section("Constraints", _sliding("ring_on_vessel", "lumen", 200)),
            ),
            step_xml(
                3, "stiffer", _control(5, 0.2, later),
                section("Constraints", _sliding("ring_on_vessel_2", "lumen", 400)),
            ),
        ]  # fmt: skip
        model_constraints = [section("Constraints", _sliding("ring_on_tube", "tube", 1000))]
    else:
        title = "A ring crimped by prescribed displacement, then let out by a tube of tri3 shells" + (
            ", dynamic." if dynamic else "."
        )
        steps, dt = (20, 0.05) if dynamic else (10, 0.1)
        # The tube's radius: the crimped 0.9 in step 1, which the ring passes
        # through, then out to 0.95 in step 2.
        tube_curve = [(0, 0), (1, 0), (2, 0.05 + OVERLAP)]
        text = (
            "The tube is at 0.899, 0.001 inside the crimped radius, and held there in step 1, which the ring\n"
            "passes through with no interface: the ring starts behind the tube's facets.\n"
            "Step 2 ({later}, {steps} time steps of {dt:g}): the tube's interface, FEBio's `edge-to-surface\n"
            "sliding contact` of the ring on the tube, penalty 1000, declared in the step, acts from its start,\n"
            "at the positions of the crimped ring (each of its nodes 0.001 behind a facet). The tube moves out to\n"
            "0.95, and the ring, larger than that, follows it pressed against it.\n"
        ).format(later=later_text, steps=steps, dt=dt)
        step_sections = [
            step_xml(1, "crimp", _control(10, 0.1), crimp),
            step_xml(
                2, "release", _control(steps, dt, later),
                section("Constraints", _sliding("ring_on_tube", "tube", 1000)),
            ),
        ]  # fmt: skip
        model_constraints = []
    doc = inspect.cleandoc(ring_released.__doc__).format(
        title=title, count=count, facets=len(tube_facets), around=around, crimped=CRIMPED, steps=text
    )
    if refine != 1:
        doc += f"\n\nRefined by {refine} (not a stored case)."
    return deck(
        doc,
        [
            section("Material", *materials),
            section("Mesh", _nodes("Ring", points), *elements, *sets, *surfaces),
            section("MeshDomains", *domains),
            section("MeshData", *maps),
            section(
                "Boundary",
                _bc("plane", "ring", "zero displacement", "z"),
                _bc("flat", "ring", "zero rotation", "uv"),
                _bc("hold_x", "on_y", "zero displacement", "x"),
                _bc("hold_y", "on_x", "zero displacement", "y"),
                *fixed,
            ),
            *model_constraints,
            section("Step", *step_sections),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)]), load_curve(2, tube_curve)),
            _output(*log),
        ],
    )


#: The pressing load on the beam of the open-end cases, per unit length:
#: past the end, and out and back. With 0.02 on the shorter beam of the
#: second, FEBio and FEBio-Warp alike (iterate for iterate) stall in the
#: first time step, the beam barely touching the tube, with line-search
#: steps near 0.1; with 0.1 both converge.
OPEN_END_LOAD = {False: 0.02, True: 0.1}


def beam_at_open_end(refine=1, back=False):
    """{title}

    A tube of {facets} tri3 shells (neo-Hookean, E = 100, v = 0.3, thickness
    0.05) about the z axis, from z = 0 to 2, open at both ends, radius 1 at
    the middle of its cells (12 around), its facet normals toward the axis as
    on the tubes of the TPVR inputs; every node held (x, y, z by `prescribed
    displacement` 0, for the reaction, whose sum is the contact force on the
    tube).

    A straight beam of FEBio's `linear-beam` (E = 1000, G = 400, A = 0.01,
    I = 1e-5, density 1), {segments} line2 elements along z at x = 0.95,
    y = 0, inside the tube, 0.05 from the middle of a column of its cells.
    Its root (the lower end) is clamped: rotation fixed, x, y and z
    prescribed{drive}. Every other node carries a nodal force in +x of
    {force:.6g} ({load:g} per unit length), on from t = 0 to {on:g} and then
    held, which presses the beam outward onto the tube; the other nodes are
    guided in y (zero displacement). {story}

    The constraint is FEBio's `edge-to-surface sliding contact` of the beam
    on the tube, penalty 1000, with the other settings of the TPVR inputs
    (search_tol 0.01, search_radius 0). A node past the tube's open end is
    still paired while its projection on an edge at the end falls between
    the edge's ends, a special case of FEBio's closest point search
    (FEClosestPointProjection::ProjectSpecial): here the node 0.25 past the
    end, half a cell, which, with the beam running past the end, is the
    only node in contact in the last state. The nodes beyond it are free
    and carry no force; nothing pushes along the axis.

    Static, {steps} time steps of {dt:g}, full Newton, non-symmetric storage.
    """
    around, along = 12 * refine, 4 * refine
    to_nodes = 1.0 / math.cos(math.pi / around)
    tube, facets = _tube_tri3(around, along, to_nodes, 1.0, 1, shift=1.0)
    # _tube_tri3 offsets its cells by half a cell from angle 0, so the beam
    # at angle 0 faces the middle of a column of cells.
    n = len(tube)
    h = 0.25 / refine
    if back:
        z0, segments = 0.3, 6 * refine
        title = "A beam pressed outward in a tri3 tube, drawn out past its open end and pushed back in."
        drive = (
            ", z moved by 0.75 from t = 0.25 to 0.625 and back to 0 at t = 1 (load curve 2), so that the tip, "
            "0.2 inside the end at the start, goes 0.55 past it and comes back"
        )
        story = (
            "The nodes past the end are freed one by one, bend a little outward past the tube's radius, and are "
            "paired again as they come back in, from behind the facets by the little they bent."
        )
        on, steps, dt = 0.25, 40, 0.025
        root_z = _prescribed("root_z", "root", "z", 0.75, 2)
        curves = [load_curve(1, [(0, 0), (0.25, 1), (1, 1)]), load_curve(2, [(0, 0), (0.25, 0), (0.625, 1), (1, 0)])]
    else:
        z0, segments = 0.5, 9 * refine
        title = "A beam pressed outward in a tri3 tube, running past its open end."
        drive = " at zero (for its reaction)"
        story = (
            "The beam runs from z = 0.5 to 2.75, 0.75 past the tube's end at z = 2: it lies on the tube inside it "
            "and bends outward past its radius beyond the end."
        )
        on, steps, dt = 1.0, 10, 0.1
        root_z = _prescribed("root_z", "root", "z", 0, 1)
        curves = [load_curve(1, [(0, 0), (1, 1)])]
    beam = [(0.95, 0.0, z0 + h * k) for k in range(segments + 1)]
    beam_ids = list(range(n + 1, n + len(beam) + 1))
    edge_xml, pairs = _edge(beam_ids)
    force = OPEN_END_LOAD[back] * h
    doc = inspect.cleandoc(beam_at_open_end.__doc__).format(
        title=title, facets=len(facets), segments=segments, drive=drive, force=force, load=OPEN_END_LOAD[back],
        on=on, story=story, steps=steps, dt=dt,
    )  # fmt: skip
    if refine != 1:
        doc += f"\n\nRefined by {refine} (not a stored case)."
    tube_ids = list(range(1, n + 1))
    return deck(
        doc,
        [
            section("Material", _neo_hookean(1, "tube", 100), _beam(2, 1)),
            section(
                "Mesh",
                _nodes("Tube", tube),
                _nodes("Beam", beam, first=n + 1),
                _elements("tri3", "Tube", facets),
                _elements("line2", "Beam", pairs, first=len(facets) + 1),
                nodeset("tube", tube_ids),
                nodeset("root", beam_ids[:1]),
                nodeset("loaded", beam_ids[1:]),
                edge_xml,
                _facet_surface("tube", facets),
            ),
            section(
                "MeshDomains",
                '\t\t<ShellDomain name="Tube" mat="tube">\n\t\t\t<shell_thickness>0.05</shell_thickness>\n'
                "\t\t</ShellDomain>",
                '\t\t<BeamDomain name="Beam" mat="wire" type="linear-beam"/>',
            ),
            section(
                "Boundary",
                _held("fix", "tube"),
                _bc("clamp", "root", "zero rotation", "uvw"),
                _prescribed("root_x", "root", "x", 0, 1),
                _prescribed("root_y", "root", "y", 0, 1),
                root_z,
                _bc("guide", "loaded", "zero displacement", "y"),
            ),
            section("Loads", _nodal_load("press", "loaded", "x", force, 1)),
            section("Constraints", _sliding("beam_on_tube", "tube", 1000)),
            section("Step", step_xml(1, "press", _control(steps, dt))),
            section("LoadData", *curves),
            _output(
                '<node_data data="ux;uy;uz" delim=","/>',
                '<node_data data="Rx;Ry;Rz" delim="," node_set="tube"/>',
                '<node_data data="Rx;Ry;Rz" delim="," node_set="root"/>',
            ),
        ],
    )


#: How far below the plate the held wire of the distant-facet case lies.
DEPTH = 1.0


def wire_behind_distant_facet(refine=1):
    """A held wire 1 behind a plate of tri3 facets, with search_radius 0.

    The plate of E3 (2 x 2, tri3 shells, neo-Hookean E = 100, v = 0.3,
    thickness 0.1, {cells} cells a side, flat at z = 0, facet normals up),
    every node held by `prescribed displacement` 0. A wire of FEBio's
    `linear-beam` (as in E3), {segments} line2 elements along x at y = 0.8,
    z = -{depth:g}, from x = 0.6 to 2.6: behind the plate (on the side its
    normals point away from), {depth:g} from it, and the last {past} of its
    nodes beyond the plate's edge at x = 2. Every node of the wire is held
    (x, y, z by `prescribed displacement` 0; rotations free), so nothing
    moves and the reaction at the wire's nodes is the contact force.

    The constraint is FEBio's `edge-to-surface sliding contact`, penalty
    1000, `search_radius` 0 (no limit), the other settings of the TPVR inputs.
    What it shows is FEBio's rule, not a mechanics: a node behind the
    surface is paired with the facet it projects onto, at any distance, if
    that facet is at its nearest surface node; its gap is the whole
    distance (here {depth:g}) and its force penalty x gap x weight. A node
    whose projection is outside the surface (past its edge) is free.

    Static, one time step of 1.
    """
    cells, segments = 4 * refine, 5 * refine
    points, facets, _ = _plate(cells, False, lambda x, y: 0.0)
    n = len(points)
    xs = [0.6 + 2.0 * k / segments for k in range(segments + 1)]
    wire = [(x, 0.8, -DEPTH) for x in xs]
    wire_ids = list(range(n + 1, n + len(wire) + 1))
    past = sum(x > 2.0 for x in xs)
    edge_xml, pairs = _edge(wire_ids)
    doc = inspect.cleandoc(wire_behind_distant_facet.__doc__).format(
        cells=cells, segments=segments, depth=DEPTH, past=past
    )
    if refine != 1:
        doc += f"\n\nRefined by {refine} (not a stored case)."
    return deck(
        doc,
        [
            section("Material", _neo_hookean(1, "plate", 100), _beam(2, 1)),
            section(
                "Mesh",
                _nodes("Plate", points),
                _nodes("Wire", wire, first=n + 1),
                _elements("tri3", "Plate", facets),
                _elements("line2", "Wire", pairs, first=len(facets) + 1),
                nodeset("plate", list(range(1, n + 1))),
                nodeset("wire", wire_ids),
                edge_xml,
                _facet_surface("plate_top", facets),
            ),
            section(
                "MeshDomains",
                '\t\t<ShellDomain name="Plate" mat="plate">\n\t\t\t<shell_thickness>0.1</shell_thickness>\n'
                "\t\t</ShellDomain>",
                '\t\t<BeamDomain name="Wire" mat="wire" type="linear-beam"/>',
            ),
            section("Boundary", _held("fix", "plate"), _held("hold", "wire")),
            section("Constraints", _sliding("wire_on_plate", "plate_top", 1000)),
            section("Step", step_xml(1, "hold", _control(1, 1.0))),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            _output(
                '<node_data data="ux;uy;uz" delim=","/>',
                '<node_data data="Rx;Ry;Rz" delim="," node_set="plate"/>',
                '<node_data data="Rx;Ry;Rz" delim="," node_set="wire"/>',
            ),
        ],
    )


#: The stored cases: {name: (function, keyword arguments, extra tags)}.
CASES = {
    "es_e3_beam_on_tri3_plate": (beam_on_plate, {}, ["tri3"]),
    "es_e3_beam_on_tri3_plate_dynamic": (beam_on_plate, {"dynamic": True}, ["tri3", "dynamic"]),
    "es_e4_beam_on_quad4_plate": (beam_on_plate, {"quads": True}, ["quad4"]),
    "es_e4_beam_on_quad4_plate_dynamic": (beam_on_plate, {"quads": True, "dynamic": True}, ["quad4", "dynamic"]),
    "es_e5_beam_slid_tol_0p3": (beam_on_plate, {"slide": 0.3}, ["tri3", "load curve"]),
    "es_e5_beam_slid_tol_0p01": (beam_on_plate, {"slide": 0.01}, ["tri3", "load curve"]),
    "es_aj6_beam_slid_seg_up_1": (beam_on_plate, {"slide": 0.01, "seg_up": 1}, ["tri3", "load curve", "seg_up"]),
    "es_aj6_beam_slid_seg_up_3": (beam_on_plate, {"slide": 0.01, "seg_up": 3}, ["tri3", "load curve", "seg_up"]),
    "es_e8_ring_released_in_tube": (ring_released, {}, ["tri3"]),
    "es_e8_ring_released_in_tube_dynamic": (ring_released, {"dynamic": True}, ["tri3", "dynamic"]),
    "es_e9_ring_three_steps": (ring_released, {"three_steps": True}, ["tri3", "quad4", "hex8"]),
    "es_e9_ring_three_steps_dynamic": (
        ring_released, {"three_steps": True, "dynamic": True}, ["tri3", "quad4", "hex8", "dynamic"],
    ),
    "es_af2_beam_past_tube_end": (beam_at_open_end, {}, ["tri3", "open end"]),
    "es_af2_beam_out_and_back": (beam_at_open_end, {"back": True}, ["tri3", "open end", "load curve"]),
    "es_af2_wire_behind_distant_facet": (wire_behind_distant_facet, {}, ["tri3", "open end"]),
}  # fmt: skip


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    tags = ["edge-to-surface sliding contact", "linear-beam", "line2", "elastic-shell", "non-symmetric"]
    ring = ["prescribed displacement", "NodeData", "several steps", "constraint in a step"]
    return {
        name: (function(**kwargs), 2, [*tags, *(ring if function is ring_released else []), *extra])
        for name, (function, kwargs, extra) in CASES.items()
    }
