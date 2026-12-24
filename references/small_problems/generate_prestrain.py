"""Inputs for prestrain materials, written by generate.py.

Cases
    ps_neo_hookean_point     one hex8 of "prestrain elastic" around
                             neo-Hookean under a prescribed deformation: the
                             stress and tangent of the child at F Fp
    ps_fung_point            the same around Fung-ortho-compressible with
                             material axes away from the global frame, and
                             ramp = 0.6
    ps_ogden_uncoupled_point "uncoupled prestrain elastic" around Ogden, on
                             the three-field solid
    ps_block_held            a block of 12 hex8 held at both ends while a
                             prestrain that differs by element (F0 as a map)
                             is ramped on a load curve: the solver's answer
"""

import inspect
import re

from generate import (
    C_VARS,
    F_VARS,
    S_VARS,
    Grid,
    control,
    deck,
    load_curve,
    nodeset,
    output,
    section,
    target,
)

#: The prestrain gradient of the material point cases: an axial stretch of
#: 1.3 with lateral contraction and a little shear, so that every entry of
#: F0 matters and its determinant is not 1.
F0 = ((1.3, 0.05, 0.0), (0.02, 0.9, 0.03), (0.0, 0.04, 0.88))

AXES = '<mat_axis type="vector"><a>1,2,0.5</a><d>-1,0.3,2</d></mat_axis>'
CHILDREN = {
    "neo_hookean": ("prestrain elastic", "neo-Hookean", "<E>10</E><v>0.3</v>", "", 1.0),
    "fung": (
        "prestrain elastic",
        "Fung-ortho-compressible",
        "<E1>600</E1><E2>300</E2><E3>150</E3><G12>100</G12><G23>60</G23><G31>80</G31>"
        f"<v12>0.3</v12><v23>0.25</v23><v31>0.1</v31><c>50</c><k>2000</k>{AXES}",
        "",
        0.6,
    ),
    "ogden_uncoupled": (
        "uncoupled prestrain elastic",
        "Ogden",
        "<k>1</k><c1>50</c1><m1>2</m1><c2>5</c2><m2>6</m2><c3>-10</c3><m3>-2</m3>",
        "<k>5000</k>",
        1.0,
    ),
}


def _matrix(F):
    return ",".join(f"{F[i][j]:.17g}" for i in range(3) for j in range(3))


def _material(wrapper, child, child_body, own, prestrain):
    return (
        f'\t\t<material id="1" name="m" type="{wrapper}">\n\t\t\t<density>1</density>\n'
        + (f"\t\t\t{own}\n" if own else "")
        + f'\t\t\t<elastic type="{child}">\n\t\t\t\t<density>1</density>\n\t\t\t\t{child_body}\n\t\t\t</elastic>\n'
        f'\t\t\t<prestrain type="prestrain gradient">\n{prestrain}\t\t\t</prestrain>\n\t\t</material>'
    )


def prestrain_point(key):
    """Material point check of a prestrain material: {wrapper} around {child}.

    One hex8 element, every node driven by x = F X scaled by a linear ramp
    (the "general" path of the mp_ cases), with a constant prestrain
    gradient F0 and ramp = {ramp:g}. FEBio evaluates the child at F Fp with
    Fp = (1 - ramp) I + ramp F0, so the element is under stress at the
    first state, where F = I. Log record 1: deformation gradient (of the
    mesh, without Fp). 2: Cauchy stress. 3: spatial tangent, first 21
    entries of the 6x6 stored by column.
    """
    wrapper, child, body, own, ramp = CHILDREN[key]
    grid = Grid((1, 1, 1), (1, 1, 1))
    prestrain = f"\t\t\t\t<ramp>{ramp:g}</ramp>\n\t\t\t\t<F0>{_matrix(F0)}</F0>\n"
    return deck(
        inspect.cleandoc(prestrain_point.__doc__).format(wrapper=wrapper, child=child, ramp=ramp),
        [
            control(steps=10, dt=0.1),
            section("Material", _material(wrapper, child, body, own, prestrain)),
            section("Mesh", grid.nodes_xml("Object1"), grid.elems_xml("Part1"), nodeset("all", list(grid.nodes))),
            section("MeshDomains", '\t\t<SolidDomain name="Part1" mat="m"/>'),
            section(
                "Boundary",
                '\t\t<bc name="F" node_set="all" type="prescribed deformation">\n'
                '\t\t\t<scale lc="1">1</scale>\n'
                f"\t\t\t<F>{_matrix(target('neo_hookean', 'general'))}</F>\n\t\t</bc>",
            ),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            output(
                f'<element_data data="{F_VARS}" delim=","/>',
                f'<element_data data="{S_VARS}" delim=","/>',
                f'<element_data data="{C_VARS}" delim=","/>',
            ),
        ],
    )


def _constraint(kind, extra=""):
    """A prestrain constraint: three augmentations at least, then until the
    correction changes by less than 1e-3."""
    return section(
        "Constraints",
        f'\t\t<constraint name="c" type="{kind}">\n'
        "\t\t\t<update>1</update>\n\t\t\t<tolerance>0.001</tolerance>\n"
        f"\t\t\t<min_iters>3</min_iters>\n\t\t\t<max_iters>-1</max_iters>\n{extra}"
        "\t\t</constraint>",
    )


def prestrain_block_held(constraint=False):
    """A block held at both ends while a prestrain is ramped on.

    A 3 x 2 x 2 block of hex8 (3 x 1 x 1 in size), "prestrain elastic"
    around neo-Hookean (E = 10, v = 0.3). Both end faces (x = 0 and x = 3)
    are fixed. The prestrain gradient is a map, one matrix per element: an
    axial stretch that grows along the block, from 1.15 in the first layer
    of elements to 1.35 in the last, with the lateral stretches that keep
    the volume, and a small shear in the elements of the upper half. `ramp`
    follows a load curve from 0 to 1 over ten static steps.

    This is a vessel segment held at an axial prestretch, in the smallest
    form: the ends cannot move, so the prestrain turns into axial tension,
    and the free sides draw in. Because the prestretch differs along the
    block, the interior nodes move along x as well.
    """
    grid = Grid((3, 2, 2), (3, 1, 1))
    rows = []
    for lid, cell in enumerate(sorted(grid.elems), start=1):
        nodes = grid.elems[cell]
        xs = [grid.nodes[n][0] for n in nodes]
        zs = [grid.nodes[n][2] for n in nodes]
        lam = 1.15 + 0.10 * round(min(xs))  # 1.15, 1.25, 1.35 by layer
        shear = 0.04 if min(zs) > 0.25 else 0.0
        F = ((lam, shear, 0.0), (0.0, lam**-0.5, 0.0), (0.0, 0.0, lam**-0.5))
        rows.append(f'\t\t\t<e lid="{lid}">{_matrix(F)}</e>')
    prestrain = '\t\t\t\t<ramp lc="1">1</ramp>\n\t\t\t\t<F0 type="map">F0_map</F0>\n'
    comment = inspect.cleandoc(prestrain_block_held.__doc__)
    if constraint:
        # The prestrain is on from the start, in one step, and the
        # "prestrain" constraint (FEGPAConstraint) corrects it until the
        # block stays where it is.
        prestrain = prestrain.replace(' lc="1"', "")
        comment += (
            "\n\nThis variant: the ramp is 1 from the start, one static step, and a"
            '\n"prestrain" constraint updates the prestrain until the mesh as given is'
            "\nin equilibrium, so the displacements end near zero."
        )
    fix = lambda name: (
        f'\t\t<bc name="fix_{name}" node_set="{name}" type="zero displacement">\n'
        "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>"
    )
    return deck(
        comment,
        [
            control(steps=1, dt=1) if constraint else control(steps=10, dt=0.1),
            section("Material", _material("prestrain elastic", "neo-Hookean", "<E>10</E><v>0.3</v>", "", prestrain)),
            section(
                "Mesh",
                grid.nodes_xml("Object1"),
                grid.elems_xml("Part1"),
                nodeset("x0", grid.face_nodes(0, 0)),
                nodeset("x1", grid.face_nodes(0, 1)),
            ),
            section("MeshDomains", '\t\t<SolidDomain name="Part1" mat="m"/>'),
            section(
                "MeshData",
                '\t\t<ElementData name="F0_map" elem_set="Part1" data_type="mat3">\n'
                + "\n".join(rows)
                + "\n\t\t</ElementData>",
            ),
            section("Boundary", fix("x0"), fix("x1")),
            *([_constraint("prestrain")] if constraint else [section("LoadData", load_curve(1, [(0, 0), (1, 1)]))]),
            output(
                '<node_data data="ux;uy;uz" delim=","/>',
                f'<element_data data="{S_VARS}" delim=","/>',
            ),
        ],
    )


def prestrain_in_situ_block(uncoupled=False, constraint=False):
    """A block held at both ends with an in-situ stretch along its fibers.

    The block of `ps_block_held`, of transversely isotropic Mooney-Rivlin
    with the fiber constants of the FEBio suite's prestrain problems. The
    prestrain generator is "in-situ stretch": a stretch along the fiber of
    the material. Both end faces are fixed, in one static step.

    Coupled form: "prestrain elastic" around "coupled trans-iso
    Mooney-Rivlin". The fiber is <fiber type="local">1,2</fiber>, from the
    first to the second node of each element (the x axis here), and the
    stretch is a map, 1.03, 1.05 and 1.07 by layer of elements, isochoric.

    Uncoupled form: "uncoupled prestrain elastic" around "trans iso
    Mooney-Rivlin" on the three-field solid, the fiber a constant vector
    off the axis, one stretch of 1.04 for every element, not isochoric.
    """
    grid = Grid((3, 2, 2), (3, 1, 1))
    rows = []
    for lid, cell in enumerate(sorted(grid.elems), start=1):
        xs = [grid.nodes[n][0] for n in grid.elems[cell]]
        rows.append(f'\t\t\t<e lid="{lid}">{1.03 + 0.02 * round(min(xs)):.17g}</e>')
    constants = "<c1>4.36</c1><c2>1.2</c2><c3>2.4</c3><c4>30.6</c4><c5>323</c5><lam_max>1.055</lam_max>"
    if uncoupled:
        material = _material(
            "uncoupled prestrain elastic",
            "trans iso Mooney-Rivlin",
            constants + '<k>0</k><fiber type="vector"><vector>1,0.2,0.1</vector></fiber>',
            "<k>100</k>",
            "\t\t\t\t<stretch>1.04</stretch>\n\t\t\t\t<isochoric>0</isochoric>\n",
        )
        data = []
    else:
        material = _material(
            "prestrain elastic",
            "coupled trans-iso Mooney-Rivlin",
            constants + '<k>100</k><fiber type="local"><local>1,2</local></fiber>',
            "",
            '\t\t\t\t<stretch type="map">pre_stretch</stretch>\n\t\t\t\t<isochoric>1</isochoric>\n',
        )
        data = [
            section(
                "MeshData",
                '\t\t<ElementData name="pre_stretch" elem_set="Part1">\n' + "\n".join(rows) + "\n\t\t</ElementData>",
            )
        ]
    material = material.replace('type="prestrain gradient"', 'type="in-situ stretch"')
    fix = lambda name: (
        f'\t\t<bc name="fix_{name}" node_set="{name}" type="zero displacement">\n'
        "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>"
    )
    return deck(
        inspect.cleandoc(prestrain_in_situ_block.__doc__),
        [
            control(steps=1, dt=1),
            section("Material", material),
            section(
                "Mesh",
                grid.nodes_xml("Object1"),
                grid.elems_xml("Part1"),
                nodeset("x0", grid.face_nodes(0, 0)),
                nodeset("x1", grid.face_nodes(0, 1)),
            ),
            section("MeshDomains", '\t\t<SolidDomain name="Part1" mat="m"/>'),
            *data,
            section("Boundary", fix("x0"), fix("x1")),
            *(
                [_constraint("prestrain")]
                if constraint == "prestrain"
                else [
                    _constraint(
                        "in-situ stretch", "\t\t\t<max_stretch>0</max_stretch>\n\t\t\t<isochoric>1</isochoric>\n"
                    )
                ]
                if constraint
                else []
            ),
            output(
                '<node_data data="ux;uy;uz" delim=","/>',
                f'<element_data data="{S_VARS}" delim=","/>',
            ),
        ],
    )


def prestrain_in_situ_dynamic():
    """The held block with an in-situ stretch, pulled at one end in dynamic steps.

    `ps_in_situ_constraint_block` (generate_prestrain.py) with `rhoi` 0.5, so
    that alpha_f is 2/3, and one end face moved by 0.3 along the fibers in
    five time steps. The "in-situ stretch" constraint corrects once per time
    step (`max_iters` 1), from the deformation gradient at the material
    points, which FEBio holds at alpha_f x + (1 - alpha_f) x_n.
    """
    text = prestrain_in_situ_block(constraint=True)
    text = re.sub(r"<!--.*?-->", lambda _: "<!--NOTE-->", text, count=1, flags=re.S)
    changes = (
        (control(steps=1, dt=1), control("DYNAMIC", steps=5, dt=0.1, extra="\t\t\t<rhoi>0.5</rhoi>\n")),
        (
            '\t\t<bc name="fix_x1" node_set="x1" type="zero displacement">\n\t\t\t<x_dof>1</x_dof>',
            '\t\t<bc name="move_x1" node_set="x1" type="prescribed displacement">\n'
            '\t\t\t<dof>x</dof>\n\t\t\t<value lc="1">0.3</value>\n\t\t\t<relative>0</relative>\n\t\t</bc>\n'
            '\t\t<bc name="fix_x1" node_set="x1" type="zero displacement">\n\t\t\t<x_dof>0</x_dof>',
        ),
        ("<tolerance>0.001</tolerance>", "<tolerance>1e-6</tolerance>"),
        ("<min_iters>3</min_iters>", "<min_iters>0</min_iters>"),
        ("<max_iters>-1</max_iters>", "<max_iters>1</max_iters>"),
        ("\t<Output>", section("LoadData", load_curve(1, ((0, 0), (0.5, 1)))) + "\n\t<Output>"),
    )
    for old, new in changes:
        if text.count(old) != 1:
            raise ValueError(f"{old!r} is not once in the input")
        text = text.replace(old, new)
    note = inspect.cleandoc(prestrain_in_situ_dynamic.__doc__)
    return text.replace(
        "<!--NOTE-->",
        f"<!--\n{note}\n\nGenerated by references/small_problems/generate.py "
        "(FEBio-Warp verification harness). Synthetic.\n-->",
    )


def as_tet4(text, case):
    """A hex8 block of this file with every hex8 split into six tet4.

    The six tetrahedra of a hex8 share its diagonal from node 1 to node 7,
    as `tet4_block` splits its cube. A row of element data (the prestrain
    gradient or the stretch of a hex8) is repeated for its six tetrahedra.
    A <fiber type="local">1,2</fiber> then runs from the first to the second
    node of each tetrahedron, so along x in two of the six and along a face
    or body diagonal in the others.
    """
    split = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]
    block = re.search(r'\t\t<Elements type="hex8" name="Part1">\n(.*?)\t\t</Elements>', text, flags=re.S)
    hexes = [list(map(int, row.split(","))) for row in re.findall(r"<elem id=\"\d+\">([\d,]+)</elem>", block.group(1))]
    tets = [[h[a] for a in t] for h in hexes for t in split]
    rows = "\n".join(f'\t\t\t<elem id="{i}">{",".join(map(str, t))}</elem>' for i, t in enumerate(tets, start=1))
    text = text.replace(block.group(0), f'\t\t<Elements type="tet4" name="Part1">\n{rows}\n\t\t</Elements>')
    data = re.search(r"(\t\t<ElementData [^>]*>\n)(.*?)(\t\t</ElementData>)", text, flags=re.S)
    if data:
        values = [v for v in re.findall(r"<e lid=\"\d+\">([^<]+)</e>", data.group(2)) for _ in split]
        rows = "\n".join(f'\t\t\t<e lid="{i}">{v}</e>' for i, v in enumerate(values, start=1))
        text = text.replace(data.group(0), f"{data.group(1)}{rows}\n{data.group(3)}")
    note = (
        f"This variant ({case}): every hex8 is split into six tet4 about its diagonal"
        "\nfrom node 1 to node 7, each with the element data of its hex8. tet4 has"
        "\nFEBio's one integration point (FETet4G1)."
    )
    return text.replace("\n\nGenerated by", f"\n\n{note}\n\nGenerated by", 1)


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    out = {
        f"ps_{key}_point": (prestrain_point(key), 0, [CHILDREN[key][0], CHILDREN[key][1], "prestrain gradient"])
        for key in CHILDREN
    }
    out["ps_block_held"] = (
        prestrain_block_held(),
        2,
        ["prestrain elastic", "neo-Hookean", "prestrain gradient", "ElementData mat3"],
    )
    out["ps_in_situ_block"] = (
        prestrain_in_situ_block(),
        2,
        ["prestrain elastic", "coupled trans-iso Mooney-Rivlin", "in-situ stretch", "fiber local"],
    )
    out["ps_gpa_block"] = (
        prestrain_block_held(constraint=True),
        2,
        ["prestrain elastic", "neo-Hookean", "prestrain gradient", "ElementData mat3", "constraint prestrain"],
    )
    out["ps_in_situ_constraint_block"] = (
        prestrain_in_situ_block(constraint=True),
        2,
        ["prestrain elastic", "coupled trans-iso Mooney-Rivlin", "in-situ stretch", "constraint in-situ stretch"],
    )
    out["ps_in_situ_constraint_rhoi05"] = (
        prestrain_in_situ_dynamic(),
        2,
        ["prestrain elastic", "in-situ stretch", "constraint in-situ stretch", "dynamic", "rhoi"],
    )
    out["ps_gpa_uncoupled_block"] = (
        prestrain_in_situ_block(uncoupled=True, constraint="prestrain"),
        2,
        ["uncoupled prestrain elastic", "trans iso Mooney-Rivlin", "in-situ stretch", "constraint prestrain"],
    )
    out["ps_in_situ_uncoupled_block"] = (
        prestrain_in_situ_block(uncoupled=True),
        2,
        ["uncoupled prestrain elastic", "trans iso Mooney-Rivlin", "in-situ stretch"],
    )
    # The same blocks of tet4 (the dedicated kernels and the constraints on tet4).
    out["ps_tet4_block_held"] = (
        as_tet4(prestrain_block_held(), "ps_tet4_block_held"),
        2,
        ["prestrain elastic", "neo-Hookean", "prestrain gradient", "ElementData mat3", "tet4"],
    )
    out["ps_gpa_tet4_block"] = (
        as_tet4(prestrain_block_held(constraint=True), "ps_gpa_tet4_block"),
        2,
        ["prestrain elastic", "neo-Hookean", "prestrain gradient", "constraint prestrain", "tet4"],
    )
    out["ps_in_situ_constraint_tet4_block"] = (
        as_tet4(prestrain_in_situ_block(constraint=True), "ps_in_situ_constraint_tet4_block"),
        2,
        ["prestrain elastic", "coupled trans-iso Mooney-Rivlin", "in-situ stretch", "constraint in-situ stretch", "tet4"],
    )
    return out
