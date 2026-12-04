"""Materials on shells, written by generate.py (Handoff X, step X4).

The materials a patch could use, on FEBio's `elastic-shell` with tri3 and
quad4 elements: one element on its own, and the curved tri3 sheet of
sh_tri3_patch under a follower pressure.

Cases
    sm_tri3_<material>     one tri3 shell, `type="elastic-shell"`
    sm_quad4_<material>    one quad4 shell, `type="elastic-shell"`
    sm_tri3_mooney_rivlin_default, sm_quad4_mooney_rivlin_default
                           the same without the domain's `type`: FEBio then
                           picks the domain from the element and the
                           material (FESolidDomainFactory). With an
                           uncoupled material that is "elastic-shell" on
                           tri3 and "three-field-shell" on quad4
    sm_<shape>_three_<stretch|pressure>
                           Mooney-Rivlin on one `three-field-shell` element,
                           stretched or under a small pressure: the basics
    sm_patch_<material>    the 18 tri3 of sh_tri3_patch under a pressure

The uncoupled materials (Mooney-Rivlin, Ogden, Veronda-Westmann,
Holzapfel-Gasser-Ogden, trans iso Mooney-Rivlin, Fung orthotropic) are run on
one element of each shape and on the sheet (Mooney-Rivlin on both shell
domains at three bulk moduli and as 9 quad4 without a type, the others on
`three-field-shell` at k / mu of about 16). The coupled
ones (isotropic Lee-Sacks, HGO unconstrained with axes per element,
Fung-ortho-compressible, Ogden unconstrained) on one tri3 and on the sheet.
"""

import inspect
import math

from generate import (
    MATERIALS,
    S_VARS,
    Sheet,
    _facet_surface,
    control,
    deck,
    load_curve,
    material_xml,
    nodeset,
    output,
    section,
)

THICKNESS = 0.1

#: Single element: the stretch of the free edge in x and the force in z on
#: each of its nodes, per material (chosen for strains of a few to fifteen
#: percent and a visible bending; not fits to data).
SINGLE = {
    "mooney_rivlin": (0.15, 2e-3),
    "ogden_uncoupled": (0.15, 5e-4),
    "veronda_westmann": (0.15, 1e-3),
    "hgo_uncoupled_rotated": (0.04, 5e-5),
    "trans_iso_mooney_rivlin": (0.06, 5e-5),
    "fung_orthotropic": (0.1, 1e-3),
    "lee_sacks": (0.1, 2e-3),
    "hgo_unconstrained": (0.04, 5e-5),
    "fung_ortho_compressible": (0.1, 1e-3),
    "ogden_unconstrained": (0.15, 5e-4),
}

#: Uncoupled materials, on tri3 and quad4 (Part 1 of X4).
UNCOUPLED = (
    "mooney_rivlin",
    "ogden_uncoupled",
    "veronda_westmann",
    "hgo_uncoupled_rotated",
    "trans_iso_mooney_rivlin",
    "fung_orthotropic",
)

#: Coupled patch materials, on one tri3 and on the sheet (Part 2 of X4).
#: The pressure on the sheet, per material.
COUPLED = {
    "lee_sacks": 0.3,
    "hgo_unconstrained": 2e-4,
    "fung_ortho_compressible": 0.2,
    "ogden_unconstrained": 0.1,
}

#: Sheets whose residual is small in absolute terms (HGO: c = 0.00764 under a
#: pressure of 2e-4): FEBio's default `min_residual` of 1e-20 would end the
#: iterations of a time step before dtol and etol are met, so it is lowered.
LOW_MIN_RESIDUAL = ("hgo_unconstrained", "hgo_uncoupled_rotated", "trans_iso_mooney_rivlin")

#: The sheet with Mooney-Rivlin on both shell domains (decision E7 of
#: docs/design/elements.md): the pressure, and the bulk moduli, k / mu of
#: about 1, 16 and 160 (c1 + c2 = 155, so the small-strain mu is 310).
SHEET_PRESSURE = {**COUPLED, "mooney_rivlin": 0.3}
SHEET_K = (310, 5000, 50000)

#: The other uncoupled materials on the sheet, on `three-field-shell`
#: (decision E7 of docs/design/elements.md), at k / mu of about 16 as
#: Mooney-Rivlin's 5000 / 310, with mu the small-strain shear modulus: of the
#: whole material for Ogden (sum c_i m_i / 2 = 75), Veronda-Westmann
#: (c1 c2 = 68) and Fung orthotropic (G of 60 to 100, taken as 80); of the
#: matrix for HGO (c = 0.00764) and trans iso Mooney-Rivlin (2 (c1 + c2) =
#: 11.1), whose fibers are stiffer. Per material: (pressure, k).
SHEET_UNCOUPLED = {
    "ogden_uncoupled": (0.1, 1200),
    "veronda_westmann": (0.2, 1100),
    "hgo_uncoupled_rotated": (2e-4, 0.12),
    "trans_iso_mooney_rivlin": (5e-3, 180),
    "fung_orthotropic": (0.2, 1300),
}
SHEET_PRESSURE.update({key: p for key, (p, _) in SHEET_UNCOUPLED.items()})

#: Element axes are written for these materials (ElementData mat_axis).
ELEMENT_AXES = ("hgo_unconstrained",)

# One flat-ish element, tipped out of the xy plane so that the shell's
# normal is no global axis. The edge at x = 0 is clamped on both faces.
TRI3 = {1: (0.0, 0.0, 0.0), 2: (1.0, 0.1, 0.1), 3: (0.2, 1.0, 0.05)}
TRI3_CLAMPED, TRI3_FREE = (1, 3), (2,)
QUAD4 = {1: (0.0, 0.0, 0.0), 2: (1.0, 0.05, 0.1), 3: (1.1, 1.0, 0.15), 4: (0.0, 1.0, 0.02)}
QUAD4_CLAMPED, QUAD4_FREE = (1, 4), (2, 3)


def _axes_rows(count):
    """Vectors a and d per element: a turns in the sheet by 25 degrees from
    one element to the next and tips out of it, d is neither a unit vector
    nor perpendicular to a (as in bk_hgo_element_axes)."""
    rows = []
    for lid in range(1, count + 1):
        angle = math.radians(25.0 * (lid - 1))
        a = (1.5 * math.cos(angle), 1.5 * math.sin(angle), 0.2 * ((lid % 5) - 2))
        d = (-0.7 * math.sin(angle) + 0.2, 0.7 * math.cos(angle), 0.3)
        rows.append(
            f'\t\t\t<e lid="{lid}">\n'
            f"\t\t\t\t<a>{a[0]:.12g},{a[1]:.12g},{a[2]:.12g}</a>\n"
            f"\t\t\t\t<d>{d[0]:.12g},{d[1]:.12g},{d[2]:.12g}</d>\n"
            "\t\t\t</e>"
        )
    return rows


def _domain(domain_type):
    kind = f' type="{domain_type}"' if domain_type else ""
    return section(
        "MeshDomains",
        f'\t\t<ShellDomain name="Part1" mat="m"{kind}>\n'
        f"\t\t\t<shell_thickness>{THICKNESS:g}</shell_thickness>\n\t\t</ShellDomain>",
    )


def _mesh_data(mat_key, count):
    if mat_key not in ELEMENT_AXES:
        return ""
    return section(
        "MeshData",
        '\t\t<ElementData type="mat_axis" elem_set="Part1">\n' + "\n".join(_axes_rows(count)) + "\n\t\t</ElementData>",
    )


def _clamp(node_set):
    return (
        f'\t\t<bc name="clamp_front" node_set="{node_set}" type="zero displacement">\n'
        "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
        f'\t\t<bc name="clamp_back" node_set="{node_set}" type="zero shell displacement">\n'
        "\t\t\t<sx_dof>1</sx_dof><sy_dof>1</sy_dof><sz_dof>1</sz_dof>\n\t\t</bc>",
    )


def single_element(shape, mat_key, domain_type="elastic-shell", loads=None, overrides=None, doc=None):
    """One {shape} shell element of {material}, {domain}.

    The element is tipped out of the xy plane. The edge at x = 0 is clamped
    on both faces (displacement and shell displacement). Both faces of the
    other {free} are pulled {pull:g} in x by a prescribed displacement and
    shell displacement, free in y and z, and a nodal force of {fz:g} in z
    acts on the front face of each. Both ramp over ten static steps.
    Thickness {thickness:g} from the domain.

    {why}
    """
    nodes, clamped, free = (TRI3, TRI3_CLAMPED, TRI3_FREE) if shape == "tri3" else (QUAD4, QUAD4_CLAMPED, QUAD4_FREE)
    pull, fz = loads or SINGLE[mat_key]
    ftype = MATERIALS[mat_key][0]
    if domain_type:
        domain = f'the domain of type "{domain_type}"'
        why = (
            "FEBio-Warp is compared with FEBio on the displacement of the free nodes and the stress\n"
            "of the element (the mean over its integration points)."
        )
    else:
        domain = "the domain without a type"
        why = (
            "Without a type FEBio picks the domain class from the element and the material\n"
            '(FESolidDomainFactory::CreateDomain): with an uncoupled material, "elastic-shell"\n'
            'on tri3 and "three-field-shell" on quad4 (FEModelBuilder: m_b3field_quad is\n'
            "true and m_b3field_tri false by default)."
        )
    doc = doc or inspect.cleandoc(single_element.__doc__).format(
        shape=shape,
        material=ftype,
        domain=domain,
        free="node" if len(free) == 1 else "two nodes",
        pull=pull,
        fz=fz,
        thickness=THICKNESS,
        why=why,
    )
    node_rows = "\n".join(f'\t\t\t<node id="{i}">{x:.17g},{y:.17g},{z:.17g}</node>' for i, (x, y, z) in nodes.items())
    elem = ",".join(str(i) for i in nodes)
    return deck(
        doc,
        [
            control(steps=10, dt=0.1),
            section("Material", material_xml(1, "m", mat_key, overrides)),
            section(
                "Mesh",
                f'\t\t<Nodes name="Object1">\n{node_rows}\n\t\t</Nodes>',
                f'\t\t<Elements type="{shape}" name="Part1">\n\t\t\t<elem id="1">{elem}</elem>\n\t\t</Elements>',
                nodeset("clamped", clamped),
                nodeset("free", free),
            ),
            _domain(domain_type),
            _mesh_data(mat_key, 1),
            section(
                "Boundary",
                *_clamp("clamped"),
                '\t\t<bc name="pull" node_set="free" type="prescribed displacement">\n'
                f'\t\t\t<dof>x</dof>\n\t\t\t<value lc="1">{pull:g}</value>\n'
                "\t\t\t<relative>0</relative>\n\t\t</bc>",
                '\t\t<bc name="pull_back" node_set="free" type="prescribed shell displacement">\n'
                f'\t\t\t<dof>sx</dof>\n\t\t\t<value lc="1">{pull:g}</value>\n'
                "\t\t\t<relative>0</relative>\n\t\t</bc>",
            ),
            section(
                "Loads",
                '\t\t<nodal_load name="lift" node_set="free" type="nodal_load">\n'
                "\t\t\t<relative>0</relative>\n\t\t\t<dof>z</dof>\n"
                f'\t\t\t<scale lc="1">{fz:g}</scale>\n\t\t</nodal_load>',
            ),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            output('<node_data data="ux;uy;uz" delim=","/>', f'<element_data data="{S_VARS}" delim=","/>'),
        ],
    )


#: The basic cases of `three-field-shell` (decision E7 of
#: docs/design/elements.md): Mooney-Rivlin at k / mu of about 16, one element
#: stretched, then one element under a small follower pressure.
BASIC_PULL = 0.15
BASIC_PRESSURE = 0.05


def basic(shape, load):
    """One {shape} shell element of Mooney-Rivlin on `three-field-shell`, {what}.

    The element is tipped out of the xy plane. The edge at x = 0 is clamped
    on both faces (displacement and shell displacement).
    {how}
    Ten static steps, thickness {thickness:g} from the domain, k = 5000
    against c1 + c2 = 155 (k / mu about 16).

    FEBio-Warp is compared with FEBio on the displacement of every node and
    the stress of the element (the mean over its integration points).
    """
    nodes, clamped, free = (TRI3, TRI3_CLAMPED, TRI3_FREE) if shape == "tri3" else (QUAD4, QUAD4_CLAMPED, QUAD4_FREE)
    if load == "stretch":
        what = "stretched"
        how = (
            f"Both faces of the other {'node' if len(free) == 1 else 'two nodes'} are pulled {BASIC_PULL:g} in x by a\n"
            "prescribed displacement and shell displacement, free in y and z."
        )
    else:
        what = "under a pressure"
        how = f"A follower pressure of {BASIC_PRESSURE:g} on the front face; the other nodes are free."
    doc = inspect.cleandoc(basic.__doc__).format(shape=shape, what=what, how=how, thickness=THICKNESS)
    node_rows = "\n".join(f'\t\t\t<node id="{i}">{x:.17g},{y:.17g},{z:.17g}</node>' for i, (x, y, z) in nodes.items())
    elem = [int(i) for i in nodes]
    mesh = [
        f'\t\t<Nodes name="Object1">\n{node_rows}\n\t\t</Nodes>',
        f'\t\t<Elements type="{shape}" name="Part1">\n\t\t\t<elem id="1">{",".join(map(str, elem))}</elem>\n\t\t</Elements>',
        nodeset("clamped", clamped),
    ]
    boundary = list(_clamp("clamped"))
    loads = []
    if load == "stretch":
        mesh.append(nodeset("free", free))
        for name, kind, dof in (
            ("pull", "prescribed displacement", "x"),
            ("pull_back", "prescribed shell displacement", "sx"),
        ):
            boundary.append(
                f'\t\t<bc name="{name}" node_set="free" type="{kind}">\n'
                f'\t\t\t<dof>{dof}</dof>\n\t\t\t<value lc="1">{BASIC_PULL:g}</value>\n'
                "\t\t\t<relative>0</relative>\n\t\t</bc>"
            )
    else:
        mesh.append(_facet_surface("loaded", [elem]))
        loads.append(
            section(
                "Loads",
                '\t\t<surface_load name="inflate" surface="loaded" type="pressure">\n'
                f'\t\t\t<pressure lc="1">{BASIC_PRESSURE:g}</pressure>\n'
                "\t\t\t<symmetric_stiffness>1</symmetric_stiffness>\n"
                "\t\t\t<shell_bottom>0</shell_bottom>\n\t\t</surface_load>",
            )
        )
    return deck(
        doc,
        [
            control(steps=10, dt=0.1),
            section("Material", material_xml(1, "m", "mooney_rivlin")),
            section("Mesh", *mesh),
            _domain("three-field-shell"),
            section("Boundary", *boundary),
            *loads,
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            output('<node_data data="ux;uy;uz" delim=","/>', f'<element_data data="{S_VARS}" delim=","/>'),
        ],
    )


#: The bulk moduli of the bending series (Mooney-Rivlin, c1 + c2 = 155, so the
#: small-strain shear modulus is 310): k / mu of about 1, 16 and 1600.
BEND_K = (310, 5000, 500000)
BEND_FORCE = 2e-2


def bend(shape, domain_type, k):
    """An uncoupled material bending one shell element: k = {k:g}, "{domain_type}".

    The element of the sm_{shape}_ cases held in x on both faces at the free
    {free}, bent by a nodal force of {fz:g} in z, in Mooney-Rivlin with the
    bulk modulus k = {k:g}. Run on the domain types "elastic-shell" (the
    stress of the material at each integration point, pressure U'(J) at the
    point: FEElasticShellDomain) and "three-field-shell" (the element's mean
    dilatation and one pressure per element: FE3FieldElasticShellDomain), for
    k / mu of about 1, 16 and 1600. The deflection of the first shrinks as k
    grows and that of the second moves by less than three percent:
    volumetric locking of the pointwise form.
    """
    free = "node" if shape == "tri3" else "two nodes"
    doc = inspect.cleandoc(bend.__doc__).format(k=k, domain_type=domain_type, shape=shape, free=free, fz=BEND_FORCE)
    return single_element(shape, "mooney_rivlin", domain_type, loads=(0.0, BEND_FORCE), overrides={"k": k}, doc=doc)


def patch(mat_key, domain_type="elastic-shell", overrides=None, shape="tri3", n=3):
    """The {shape} sheet of sh_tri3_patch in {material}, under a pressure.

    The curved sheet z = 0.2 x^2 + 0.1 x y over the unit square, {n} x {n} cells
    {cells} elements, thickness {thickness:g}. The
    edge x = 0 is clamped on both faces. A follower pressure of {p:g} on the
    front face of every facet, ramped over ten static steps. {axes}{residual}{k}
    """
    sheet = Sheet((n, n), lambda u, v: (u, v, 0.2 * u * u + 0.1 * u * v))
    triangles = []
    for c in sheet.elems.values():
        if shape == "quad4":
            triangles.append(list(c))
            continue
        triangles.append([c[0], c[1], c[2]])
        triangles.append([c[0], c[2], c[3]])
    axes = (
        "Each element has its own material axes (ElementData mat_axis): a turns in the sheet\n"
        "by 25 degrees from one element to the next and tips out of it."
        if mat_key in ELEMENT_AXES
        else ""
    )
    if overrides and mat_key != "mooney_rivlin":
        k = f"\n\nThe bulk modulus is k = {overrides['k']:g}, about 16 times the small-strain shear modulus"
        k += " (of the matrix)." if mat_key in ("hgo_uncoupled_rotated", "trans_iso_mooney_rivlin") else "."
    elif overrides:
        k = (
            f"\n\nThe bulk modulus is k = {overrides['k']:g}. On `elastic-shell` the material's pressure is\n"
            "U'(J) at each integration point, on `three-field-shell` one per element (U' of the\n"
            "element's mean dilatation); the deflections of the two show the locking of the first."
        )
    else:
        k = ""
    if shape == "quad4":
        k += "\n\nThe ShellDomain has no type: FEBio runs an uncoupled material on quad4 as three-field-shell."
    doc = inspect.cleandoc(patch.__doc__).format(
        shape=shape,
        n=n,
        cells=(f"cut into {2 * n * n} tri3 `{domain_type}`" if shape == "tri3" else f"as {n * n} quad4 shell"),
        material=MATERIALS[mat_key][0],
        thickness=THICKNESS,
        p=SHEET_PRESSURE[mat_key],
        k=k,
        axes=axes,
        residual=(
            "\n\nThe residual is small in absolute terms, so min_residual is 1e-40: with FEBio's\n"
            "default of 1e-20 the iterations of a time step end before dtol and etol are met."
            if mat_key in LOW_MIN_RESIDUAL
            else ""
        ),
    )
    extra = "\t\t\t<min_residual>1e-40</min_residual>\n" if mat_key in LOW_MIN_RESIDUAL else ""
    node_rows = "\n".join(
        f'\t\t\t<node id="{i}">{x:.17g},{y:.17g},{z:.17g}</node>' for i, (x, y, z) in sheet.nodes.items()
    )
    elem_rows = "\n".join(f'\t\t\t<elem id="{k + 1}">{",".join(map(str, t))}</elem>' for k, t in enumerate(triangles))
    return deck(
        doc,
        [
            control(steps=10, dt=0.1, extra=extra),
            section("Material", material_xml(1, "m", mat_key, overrides)),
            section(
                "Mesh",
                f'\t\t<Nodes name="Object1">\n{node_rows}\n\t\t</Nodes>',
                f'\t\t<Elements type="{shape}" name="Part1">\n{elem_rows}\n\t\t</Elements>',
                nodeset("clamped", sheet.edge(lambda i, j: i == 0)),
                _facet_surface("loaded", triangles),
            ),
            _domain(domain_type),
            _mesh_data(mat_key, len(triangles)),
            section("Boundary", *_clamp("clamped")),
            section(
                "Loads",
                '\t\t<surface_load name="inflate" surface="loaded" type="pressure">\n'
                f'\t\t\t<pressure lc="1">{SHEET_PRESSURE[mat_key]:g}</pressure>\n'
                "\t\t\t<symmetric_stiffness>1</symmetric_stiffness>\n"
                "\t\t\t<shell_bottom>0</shell_bottom>\n\t\t</surface_load>",
            ),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            output('<node_data data="ux;uy;uz" delim=","/>', f'<element_data data="{S_VARS}" delim=","/>'),
        ],
    )


def _name(mat_key):
    return mat_key.replace("_rotated", "")


def cases():
    out = {}
    for key in UNCOUPLED:
        ftype = MATERIALS[key][0]
        for shape in ("tri3", "quad4"):
            out[f"sm_{shape}_{_name(key)}"] = (
                single_element(shape, key),
                2,
                [ftype, "elastic-shell", shape, "uncoupled"],
            )
    for shape in ("tri3", "quad4"):
        out[f"sm_{shape}_mooney_rivlin_default"] = (
            single_element(shape, "mooney_rivlin", domain_type=None),
            2,
            ["Mooney-Rivlin", "shell domain without a type", shape, "uncoupled"],
        )
    for shape in ("tri3", "quad4"):
        for load in ("stretch", "pressure"):
            out[f"sm_{shape}_three_{load}"] = (
                basic(shape, load),
                2,
                ["Mooney-Rivlin", "three-field-shell", shape, "uncoupled", load],
            )
    for shape in ("tri3", "quad4"):
        for domain_type in ("elastic-shell", "three-field-shell"):
            for k in BEND_K:
                out[f"sm_{shape}_bend_{domain_type.split('-')[0]}_k{k}"] = (
                    bend(shape, domain_type, k),
                    2,
                    ["Mooney-Rivlin", domain_type, shape, "uncoupled", "locking"],
                )
    for key in COUPLED:
        ftype = MATERIALS[key][0]
        tags = [ftype, "elastic-shell", "tri3"] + (["ElementData mat_axis"] if key in ELEMENT_AXES else [])
        out[f"sm_tri3_{key}"] = (single_element("tri3", key), 2, tags)
        out[f"sm_patch_{key}"] = (patch(key), 2, [*tags, "pressure"])
    for key, (_, k) in SHEET_UNCOUPLED.items():
        out[f"sm_patch_{_name(key)}"] = (
            patch(key, "three-field-shell", overrides={"k": k}),
            2,
            [MATERIALS[key][0], "three-field-shell", "tri3", "uncoupled", "pressure"],
        )
    # The tri3 sheet on a finer mesh, 6 x 6 cells (72 tri3), at k / mu of 16.
    out["sm_patch_fine_mooney_rivlin_three"] = (
        patch("mooney_rivlin", "three-field-shell", overrides={"k": 5000}, n=6),
        2,
        ["Mooney-Rivlin", "three-field-shell", "tri3", "uncoupled", "pressure"],
    )
    # The same sheet as 9 quad4, without a type: FEBio's three-field shell.
    out["sm_patch_quad4_mooney_rivlin"] = (
        patch("mooney_rivlin", None, shape="quad4"),
        2,
        ["Mooney-Rivlin", "shell domain without a type", "quad4", "uncoupled", "pressure"],
    )
    for domain_type in ("elastic-shell", "three-field-shell"):
        for k in SHEET_K:
            out[f"sm_patch_mooney_rivlin_{domain_type.split('-')[0]}_k{k}"] = (
                patch("mooney_rivlin", domain_type, overrides={"k": k}),
                2,
                ["Mooney-Rivlin", domain_type, "tri3", "uncoupled", "pressure", "locking"],
            )
    return out
