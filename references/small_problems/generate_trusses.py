"""Small FEBio inputs for trusses as chordae (thread G, November 2026).

Kept apart from generate.py so that file changes by two lines; it is called
from there (`generate.py` writes every input and the index). Cases:

    ch_truss_rest_length    a truss-only network, for the rest length as a
                            parameter (decision C3, item G2 of
                            docs/design/trusses_and_springs.md)
    vl_fold_truss_chords    a valve-like case: a folded leaflet under
                            pressure with self-contact, mass damping and a
                            branched truss network, in a dynamic step (G3)
    ch_ogden_uniaxial       one hex8 of FEBio's solid "Ogden" in uniaxial
                            stress: FEBio's side of the "Ogden truss" (G5)
    ch_ogden3_uniaxial      the same cube with three Ogden terms
"""

from __future__ import annotations

import inspect
import math

from generate import (
    Sheet,
    _dynamic_control,
    control,
    deck,
    load_curve,
    material_xml,
    nodeset,
    output,
    section,
    surface,
)

#: ch_truss_rest_length: three fixed anchors and the junction they hold.
REST_LENGTH_ANCHORS = ((0.0, 0.0, 0.0), (6.0, 0.0, 0.0), (2.0, 5.0, 0.0))
REST_LENGTH_JUNCTION = (2.5, 1.5, 8.0)


def truss_rest_length():
    """Three trusses from three fixed points to one free node, pulled by a nodal load.

    A network of trusses only: the free node (a chord junction) belongs to no
    other element, so its reference position enters the solution only through
    the reference lengths of the three trusses. That makes it the FEBio
    counterpart of a model whose trusses have rest lengths that differ from
    their node distances, which FEBio cannot state: such a model, with its
    junction placed anywhere and the rest lengths set to the lengths of this
    input, has the same current positions, stresses and stretches as FEBio has
    here. Linear truss, E = 150 MPa, area 1 mm^2, as ch_truss_chords. The load
    stretches two trusses and shortens the third.
    """
    nodes = "\n".join(
        f'\t\t\t<node id="{k + 1}">{x:.17g},{y:.17g},{z:.17g}</node>'
        for k, (x, y, z) in enumerate((*REST_LENGTH_ANCHORS, REST_LENGTH_JUNCTION))
    )
    elems = "\n".join(f'\t\t\t<elem id="{k + 1}">{k + 1},4</elem>' for k in range(3))

    def load(dof, value):
        return (
            f'\t\t<nodal_load name="pull_{dof}" node_set="junction" type="nodal_load">\n'
            f"\t\t\t<relative>0</relative>\n\t\t\t<dof>{dof}</dof>\n"
            f'\t\t\t<scale lc="1">{value:g}</scale>\n\t\t</nodal_load>'
        )

    feb = deck(
        inspect.cleandoc(truss_rest_length.__doc__),
        [
            control(steps=10, dt=0.1),
            section("Material", material_xml(1, "chord", "chord_truss")),
            section(
                "Mesh",
                f'\t\t<Nodes name="Network">\n{nodes}\n\t\t</Nodes>',
                f'\t\t<Elements type="line2" name="Chords">\n{elems}\n\t\t</Elements>',
                nodeset("anchors", [1, 2, 3]),
                nodeset("junction", [4]),
            ),
            section(
                "MeshDomains",
                '\t\t<BeamDomain name="Chords" mat="chord" type="linear-truss">\n'
                "\t\t\t<cross_sectional_area>1</cross_sectional_area>\n\t\t</BeamDomain>",
            ),
            section(
                "Boundary",
                '\t\t<bc name="fix" node_set="anchors" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
            ),
            section("Loads", load("x", 6.0), load("y", -2.0), load("z", 4.0)),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            output(
                '<node_data data="ux;uy;uz" delim=",">4</node_data>',
                '<element_data data="sx;sy;sz;sxy;syz;sxz" delim="," elem_set="Chords"/>',
            ),
        ],
    )
    last = '<var type="reaction forces"/>\n'
    return feb.replace(last, last + '\t\t\t<var type="truss stretch"/>\n')


#: vl_fold_truss_chords: the first papillary tip, the junction of its
#: network, and the second tip (mm).
FOLD_TIP = (-7.0, 1.5, 0.3)
FOLD_JUNCTION = (-4.0, 1.5, 0.15)
FOLD_SECOND_TIP = (4.0, -6.0, 0.1)
#: The first tip moves away from the fold by this much (mm) over the run.
FOLD_TIP_PULL = 0.3
#: Pressure on the leaflet, kPa. The sign follows the facet normals of the
#: sheet: FEBio's pressure acts against the normal, here on the outer face.
FOLD_PRESSURE = -1.0


def fold_truss_chords():
    """A folded leaflet closing on itself, held by a branched truss network.

    The pieces of a valve closure on a small case, each as the valve models
    have it. The strip of sh_self_contact_fold: quad4 shells (isotropic
    Lee-Sacks) folded into a U, one free edge fixed and the other lowered by
    1.8 mm, so the two flaps come into self-contact under the contact
    potential (the parameters of the mitral model) at the end of the run.
    Added to it: implicit dynamics over 6 ms, mass damping on leaflet and
    chords, a pressure of 1 kPa on the outer face, and chords as linear
    trusses with the modulus of Mangine, Laurence et al. (arXiv 2411.09599),
    150 MPa, here in kPa. A network of area 0.4 mm^2 runs from a papillary
    tip beside the fold: a trunk to a junction node that only trusses use,
    and two branches from the junction to the crest of the fold. The tip
    moves 0.3 mm away from the fold over the run, as a papillary muscle
    pulls, which keeps the network in tension. One thin chord (0.02 mm^2, a
    part of its own, since FEBio has one area per truss domain) runs from a
    second, fixed tip to the flap that is lowered. It is shorter than its
    reference length for most of the run, so FEBio's linear truss carries
    compression in it: the chord a tension-only law would leave slack.
    """
    n_flap, n_fold, width = 6, 6, 3
    length, gap = 6.0, 1.0  # flap length, half the distance between flaps
    arc = math.pi * gap
    total = 2 * length + arc

    def mapping(u, v):
        s = u * total
        if s <= length:  # upper flap, from its free edge towards the fold
            return (length - s, 3.0 * v, gap)
        if s <= length + arc:
            a = (s - length) / gap
            return (-gap * math.sin(a), 3.0 * v, gap * math.cos(a))
        return (s - length - arc, 3.0 * v, -gap)

    nu = 2 * n_flap + n_fold
    breaks = (
        [length * i / n_flap for i in range(n_flap)]
        + [length + arc * i / n_fold for i in range(n_fold)]
        + [length + arc + length * i / n_flap for i in range(n_flap + 1)]
    )
    sheet = Sheet((nu, width), lambda u, v: mapping(breaks[round(u * nu)] / total, v))
    upper_edge = sheet.edge(lambda i, j: i == 0)
    lower_edge = sheet.edge(lambda i, j: i == nu)
    domain, data = sheet.domain_xml("Leaflet", "m")
    shells = len(sheet.elems)
    tip, junction, second_tip = (len(sheet.nodes) + k for k in (1, 2, 3))
    crest = nu // 2
    flap_node = sheet.nid(2, 0)
    network = [(tip, junction), (junction, sheet.nid(crest, 1)), (junction, sheet.nid(crest, 2))]
    extra_nodes = "\n".join(
        f'\t\t\t<node id="{i}">{x:.17g},{y:.17g},{z:.17g}</node>'
        for i, (x, y, z) in ((tip, FOLD_TIP), (junction, FOLD_JUNCTION), (second_tip, FOLD_SECOND_TIP))
    )
    network_rows = "\n".join(f'\t\t\t<elem id="{shells + 1 + k}">{a},{b}</elem>' for k, (a, b) in enumerate(network))
    watched = [sheet.nid(crest, 1), sheet.nid(n_flap // 2, 1), sheet.nid(nu - n_flap // 2, 1), flap_node, junction]

    def beam(name, area):
        return (
            f'\n\t\t<BeamDomain name="{name}" mat="chord" type="linear-truss">\n'
            f"\t\t\t<cross_sectional_area>{area:g}</cross_sectional_area>\n\t\t</BeamDomain>"
        )

    domains = domain.replace("\n\t</MeshDomains>", beam("Chords", 0.4) + beam("FlapChord", 0.02) + "\n\t</MeshDomains>")

    def fixed(name, dofs):
        x, y, z = dofs
        return (
            f'\t\t<bc name="fix_{name}" node_set="{name}" type="zero displacement">\n'
            f"\t\t\t<x_dof>{x}</x_dof><y_dof>{y}</y_dof><z_dof>{z}</z_dof>\n\t\t</bc>"
        )

    def moved(name, dof, value):
        return (
            f'\t\t<bc name="move_{name}" node_set="{name}" type="prescribed displacement">\n'
            f'\t\t\t<dof>{dof}</dof>\n\t\t\t<value lc="1">{value:g}</value>\n'
            "\t\t\t<relative>0</relative>\n\t\t</bc>"
        )

    def damping(part):
        return f'\t\t<body_load elem_set="{part}" type="mass damping">\n\t\t\t<C>3000</C>\n\t\t</body_load>'

    feb = deck(
        inspect.cleandoc(fold_truss_chords.__doc__),
        [
            _dynamic_control(steps=60, dt=1e-4),
            section(
                "Material",
                material_xml(1, "m", "lee_sacks"),
                material_xml(2, "chord", "chord_truss", {"E": 150000}),
            ),
            section(
                "Mesh",
                sheet.mesh_xml("Leaflet"),
                f'\t\t<Nodes name="Network">\n{extra_nodes}\n\t\t</Nodes>',
                f'\t\t<Elements type="line2" name="Chords">\n{network_rows}\n\t\t</Elements>',
                f'\t\t<Elements type="line2" name="FlapChord">\n'
                f'\t\t\t<elem id="{shells + 4}">{second_tip},{flap_node}</elem>\n\t\t</Elements>',
                nodeset("upper_edge", upper_edge),
                nodeset("lower_edge", lower_edge),
                nodeset("tip", [tip]),
                nodeset("second_tip", [second_tip]),
                surface("leaflet", list(sheet.elems.values())),
                # The same facets under a second name for the pressure. With
                # one name for both, FEBio's `surface_data` record finds the
                # surface of the load and logs a contact area of zero.
                surface("pressure_face", list(sheet.elems.values())),
                '\t\t<SurfacePair name="self">\n\t\t\t<primary>leaflet</primary>\n'
                "\t\t\t<secondary>leaflet</secondary>\n\t\t</SurfacePair>",
            ),
            domains,
            data,
            section(
                "Boundary",
                fixed("lower_edge", (1, 1, 1)),
                fixed("upper_edge", (1, 1, 0)),
                moved("upper_edge", "z", -1.8),
                fixed("tip", (0, 1, 1)),
                moved("tip", "x", -FOLD_TIP_PULL),
                fixed("second_tip", (1, 1, 1)),
            ),
            section(
                "Loads",
                '\t\t<surface_load name="p" surface="pressure_face" type="pressure">\n'
                f'\t\t\t<pressure lc="1">{FOLD_PRESSURE:g}</pressure>\n'
                "\t\t\t<symmetric_stiffness>1</symmetric_stiffness>\n"
                "\t\t\t<linear>0</linear>\n\t\t\t<shell_bottom>0</shell_bottom>\n"
                "\t\t</surface_load>",
                damping("Leaflet"),
                damping("Chords"),
                damping("FlapChord"),
            ),
            section(
                "Contact",
                '\t\t<contact name="self" surface_pair="self" type="contact potential">\n'
                "\t\t\t<kc>2</kc>\n\t\t\t<p>4</p>\n\t\t\t<R_in>0.2</R_in>\n"
                "\t\t\t<R_out>0.5</R_out>\n\t\t\t<R0_min>0</R0_min>\n"
                "\t\t\t<w_tol>0.6</w_tol>\n\t\t</contact>",
            ),
            section("LoadData", load_curve(1, [(0, 0), (0.006, 1)], interpolate="SMOOTH STEP")),
            output(
                f'<node_data data="ux;uy;uz" delim=",">{",".join(map(str, watched))}</node_data>',
                '<element_data data="sx;sy;sz;sxy;syz;sxz" delim="," elem_set="Chords"/>',
                '<element_data data="sx;sy;sz;sxy;syz;sxz" delim="," elem_set="FlapChord"/>',
                '<surface_data data="contact area" delim="," surface="leaflet"/>',
            ),
        ],
    )
    last = '<var type="reaction forces"/>\n'
    return feb.replace(last, last + '\t\t\t<var type="truss stretch"/>\n')


#: ch_ogden_uniaxial: the first Ogden term (kPa, and its exponent), the
#: bulk modulus that holds the volume, and the stretches at the two ends of
#: the path.
OGDEN_C1 = 1000.0
OGDEN_M1 = 20.0
OGDEN_K = 1.0e8
OGDEN_STRETCHES = (0.95, 1.15)
#: ch_ogden3_uniaxial: three terms (c_j in kPa, and m_j), one of them with a
#: negative exponent. The sum of the c_j is that of the one-term case.
OGDEN3_C = (600.0, 300.0, 100.0)
OGDEN3_M = (20.0, 8.0, -4.0)


def ogden3_uniaxial():
    """The cube of ch_ogden_uniaxial with three Ogden terms.

    FEBio's side of the "Ogden truss" of FEBio-Warp with more than one
    term: the same unit cube, bulk modulus, boundary conditions and path,
    with c = (600, 300, 100) kPa and m = (20, 8, -4).
    """
    terms = "".join(
        f"\t\t\t<c{j}>{c:g}</c{j}>\n\t\t\t<m{j}>{m:g}</m{j}>\n"
        for j, (c, m) in enumerate(zip(OGDEN3_C, OGDEN3_M), start=1)
    )
    one_term = f"\t\t\t<c1>{OGDEN_C1:g}</c1>\n\t\t\t<m1>{OGDEN_M1:g}</m1>\n"
    feb = ogden_uniaxial()
    assert feb.count(one_term) == 1
    feb = feb.replace(one_term, terms)
    return feb.replace(inspect.cleandoc(ogden_uniaxial.__doc__), inspect.cleandoc(ogden3_uniaxial.__doc__))


def ogden_uniaxial():
    """One hex8 of FEBio's "Ogden" pulled and pushed along x with free sides.

    FEBio's side of the "Ogden truss" of FEBio-Warp, a truss law FEBio does
    not have: a unit cube of the solid material "Ogden" with one term
    (c1 = 1000 kPa, m1 = 20, a toe and then stiffening, as chordae have) and
    a bulk modulus of 1e8 kPa, so that it is incompressible to about 1e-5.
    Three faces are held in their planes and the face x = 1 is moved, first
    to a stretch of 0.95 and then to 1.15, in 20 steps; the two other faces
    are free, so the stress is uniaxial. The reaction on the moved face is
    the axial force of a truss of unit length and unit area with the same
    law, N = tau / lambda, and sx is its Cauchy stress.
    """
    corners = [(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)]
    order = (1, 2, 4, 3, 5, 6, 8, 7)  # FEBio's hex8 node order on this numbering
    nodes = "\n".join(f'\t\t\t<node id="{k + 1}">{x},{y},{z}</node>' for k, (x, y, z) in enumerate(corners))
    face = lambda axis, value: [k + 1 for k, c in enumerate(corners) if c[axis] == value]
    fix = lambda dof, ids: (
        f'\t\t<bc name="fix_{dof}" node_set="{ids}" type="zero displacement">\n'
        f"\t\t\t<{dof}_dof>1</{dof}_dof>\n\t\t</bc>"
    )
    low, high = (stretch - 1.0 for stretch in OGDEN_STRETCHES)
    feb = deck(
        inspect.cleandoc(ogden_uniaxial.__doc__),
        [
            control(steps=20, dt=0.05),
            section(
                "Material",
                '\t\t<material id="1" name="ogden" type="Ogden">\n\t\t\t<density>1</density>\n'
                f"\t\t\t<k>{OGDEN_K:g}</k>\n\t\t\t<c1>{OGDEN_C1:g}</c1>\n\t\t\t<m1>{OGDEN_M1:g}</m1>\n"
                "\t\t</material>",
            ),
            section(
                "Mesh",
                f'\t\t<Nodes name="Cube">\n{nodes}\n\t\t</Nodes>',
                '\t\t<Elements type="hex8" name="Cube">\n'
                f'\t\t\t<elem id="1">{",".join(str(i) for i in order)}</elem>\n\t\t</Elements>',
                nodeset("x0", face(0, 0)),
                nodeset("y0", face(1, 0)),
                nodeset("z0", face(2, 0)),
                nodeset("x1", face(0, 1)),
            ),
            section("MeshDomains", '\t\t<SolidDomain name="Cube" mat="ogden"/>'),
            section(
                "Boundary",
                fix("x", "x0"),
                fix("y", "y0"),
                fix("z", "z0"),
                '\t\t<bc name="pull" node_set="x1" type="prescribed displacement">\n'
                '\t\t\t<dof>x</dof>\n\t\t\t<value lc="1">1</value>\n\t\t\t<relative>0</relative>\n\t\t</bc>',
            ),
            section("LoadData", load_curve(1, [(0, 0), (0.25, low), (1, high)])),
            output(
                '<node_data data="ux;uy;uz;Rx" delim=",">' + ",".join(str(i) for i in face(0, 1)) + "</node_data>",
                '<element_data data="sx;sy;sz;J" delim="," elem_set="Cube"/>',
            ),
        ],
    )
    return feb


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    return {
        "ch_truss_rest_length": (truss_rest_length(), 2, ["linear truss", "linear-truss", "nodal_load"]),
        "vl_fold_truss_chords": (
            fold_truss_chords(),
            2,
            ["linear truss", "contact potential", "self-contact", "pressure", "mass damping", "dynamic"],
        ),
        "ch_ogden_uniaxial": (ogden_uniaxial(), 2, ["Ogden", "prescribed displacement"]),
        "ch_ogden3_uniaxial": (ogden3_uniaxial(), 2, ["Ogden", "prescribed displacement"]),
    }
