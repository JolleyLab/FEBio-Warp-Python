"""Small FEBio inputs for sliding-elastic contact between two deformable bodies (Handoff K, thread K2, December 2026).

Kept apart from generate.py so that file changes by two lines; it is called
from there (`generate.py` writes every input and the index). FEBio's test
suite has such inputs without friction that need nothing else (co07, co41,
and co51 on shells); they are compared where the suite is at hand. These
cases are small, are stored with their FEBio references, and each isolate
one setting:

    sd_blocks_one_pass   a block with a convex face pressed onto a block
                         with a flat one and slid along it: one pass, a
                         fixed penalty, points that come into contact, leave
                         it in tension and pass from facet to facet
    sd_blocks_two_pass   the same with two passes and `auto_penalty`, under
                         a solver that asks for a symmetric stiffness: FEBio
                         then keeps one triangle of the interface's
                         stiffness, which is not symmetric
    sd_blocks_tension    one pass with `tension` 1 and an `offset`: the
                         points stay in contact when the blocks are pulled
                         apart, and are held `offset` away
    sd_blocks_friction   one pass with `fric_coeff` 0.3 and `slip_tol`: the
                         points stick while the block is pressed down and
                         slip when it is dragged along
    sd_blocks_friction_two_pass  two passes, `auto_penalty` and `fric_coeff`
                         0.5, with `slip_tol`
    sd_blocks_knmult     no friction and `knmult` 1: the higher-order terms
                         of FEBio's stiffness, which change the iterations
                         and not the result

The references are made with a FEBio build with MKL Pardiso: FEBio's skyline
solver does not take the non-symmetric matrix of the first and third, and
for the second the two solvers keep different triangles.
"""

from __future__ import annotations

import inspect

from generate import S_VARS, Grid, control, deck, load_curve, material_xml, nodeset, output, section, surface

#: The lower face of the upper block rises by this times the square of the
#: distance from its middle line (x = 1.5), in units of length.
CURVE = 0.15


def sliding_xml(penalty=5.0, two_pass=0, auto_penalty=0, tension=0, offset=0.0, fric_coeff=0.0, knmult=0, slip_tol=None):
    return (
        '\t\t<contact name="slide" surface_pair="slide" type="sliding-elastic">\n'
        "\t\t\t<laugon>PENALTY</laugon>\n\t\t\t<tolerance>0.2</tolerance>\n\t\t\t<gaptol>0</gaptol>\n"
        f"\t\t\t<penalty>{penalty:g}</penalty>\n"
        f"\t\t\t<auto_penalty>{auto_penalty}</auto_penalty>\n\t\t\t<update_penalty>0</update_penalty>\n"
        f"\t\t\t<two_pass>{two_pass}</two_pass>\n\t\t\t<knmult>{knmult}</knmult>\n"
        "\t\t\t<search_tol>0.01</search_tol>\n\t\t\t<symmetric_stiffness>0</symmetric_stiffness>\n"
        "\t\t\t<search_radius>0.5</search_radius>\n\t\t\t<seg_up>0</seg_up>\n"
        f"\t\t\t<tension>{tension}</tension>\n"
        "\t\t\t<minaug>0</minaug>\n\t\t\t<maxaug>10</maxaug>\n\t\t\t<node_reloc>0</node_reloc>\n"
        f"\t\t\t<fric_coeff>{fric_coeff:g}</fric_coeff>\n"
        + (f"\t\t\t<slip_tol>{slip_tol:g}</slip_tol>\n" if slip_tol is not None else "")
        + "\t\t\t<smooth_aug>0</smooth_aug>\n"
        "\t\t\t<flip_primary>0</flip_primary>\n\t\t\t<flip_secondary>0</flip_secondary>\n"
        "\t\t\t<shell_bottom_primary>0</shell_bottom_primary>\n"
        "\t\t\t<shell_bottom_secondary>0</shell_bottom_secondary>\n"
        f"\t\t\t<offset>{offset:g}</offset>\n\t\t</contact>"
    )


def _moved(name, dof, value, lc):
    return (
        f'\t\t<bc name="{name}" node_set="upper_top" type="prescribed displacement">\n'
        f'\t\t\t<dof>{dof}</dof>\n\t\t\t<value lc="{lc}">{value:g}</value>\n\t\t\t<relative>0</relative>\n\t\t</bc>'
    )


def _blocks(doc, contact, press, slide, symmetric=False):
    """A lower block held at its base and an upper block with a convex lower
    face, whose top is moved down on load curve 1 (`press`: its points) and
    along x on load curve 2 (`slide`)."""
    lower = Grid((4, 3, 1), (4.0, 3.0, 1.0))
    upper = Grid(
        (3, 2, 2), (1.8, 1.6, 1.0), origin=(0.6, 0.7, 1.05), first_node=41, first_elem=13,
        mapping=lambda x, y, z: (x, y, z + CURVE * (x - 1.5) ** 2 * (2.05 - z)))  # fmt: skip
    text = deck(
        doc,
        [
            control(steps=20, dt=0.1),
            section("Material", material_xml(1, "m", "neo_hookean")),
            section(
                "Mesh",
                lower.nodes_xml("Object1"),
                upper.nodes_xml("Object2"),
                lower.elems_xml("Lower"),
                upper.elems_xml("Upper"),
                nodeset("lower_bottom", lower.face_nodes(2, 0)),
                nodeset("upper_top", upper.face_nodes(2, 1)),
                surface("upper_bottom", upper.face_quads(2, 0)),
                surface("lower_top", lower.face_quads(2, 1)),
                '\t\t<SurfacePair name="slide">\n\t\t\t<primary>upper_bottom</primary>\n'
                "\t\t\t<secondary>lower_top</secondary>\n\t\t</SurfacePair>",
            ),
            section(
                "MeshDomains",
                '\t\t<SolidDomain name="Lower" mat="m"/>',
                '\t\t<SolidDomain name="Upper" mat="m"/>',
            ),
            section(
                "Boundary",
                '\t\t<bc name="hold" node_set="lower_bottom" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
                '\t\t<bc name="guide" node_set="upper_top" type="zero displacement">\n'
                "\t\t\t<x_dof>0</x_dof><y_dof>1</y_dof><z_dof>0</z_dof>\n\t\t</bc>",
                _moved("press", "z", 1.0, 1),
                _moved("slide", "x", 1.0, 2),
            ),
            section("Contact", contact),
            section("LoadData", load_curve(1, press), load_curve(2, slide)),
            output(
                '<node_data data="ux;uy;uz" delim=","/>',
                f'<element_data data="{S_VARS}" delim=","/>',
            ),
        ],
    )
    if not symmetric:
        old = "<symmetric_stiffness>symmetric</symmetric_stiffness>"
        assert text.count(old) == 1
        text = text.replace(old, "<symmetric_stiffness>non-symmetric</symmetric_stiffness>")
    return text


def sliding_blocks(two_pass=False):
    """A block with a convex face pressed onto a block with a flat one and slid along it, without friction.

    A neo-Hookean block of 4 x 3 x 1 hex8 with its base fixed. Above it a
    neo-Hookean block of 3 x 2 x 2 hex8, narrower, whose lower face is
    convex across x: 0.05 above the lower block along its middle line and
    {rise:g} more at its two edges. The top of the upper block is moved down
    by 0.3 over ten time steps, which flattens the convex face onto the
    lower block from the middle outward, and then along x by 0.9, nearly one
    facet of the lower block, over ten more. The lower face of the upper
    block is the primary of a `sliding-elastic` interface, the upper face
    of the lower block the secondary; both surfaces deform. There is no
    friction and `tension` is 0: an integration point is in contact while
    its normal traction is compressive.

    Logged: the displacement of every node and the stress of every element.
    """
    doc = inspect.cleandoc(sliding_blocks.__doc__).format(rise=CURVE * 0.9**2)
    press, slide = [(0, 0), (1, -0.3), (2, -0.3)], [(0, 0), (1, 0), (2, 0.9)]
    if not two_pass:
        doc = doc.replace("\n\nLogged:", "\n\nOne pass and a penalty of 5; the solver's matrix is non-symmetric.\n\nLogged:")
        return _blocks(doc, sliding_xml(), press, slide)
    doc = doc.replace(
        "\n\nLogged:",
        "\n\nHere with two passes and auto_penalty (penalty 1), and a solver that asks for a symmetric stiffness, "
        "under which FEBio stores one triangle of the interface's stiffness. The facets of the convex face are "
        "not aligned with an axis, so their auto penalty is not the modulus times area over volume.\n\nLogged:",
    )
    return _blocks(doc, sliding_xml(penalty=1.0, two_pass=1, auto_penalty=1), press, slide, symmetric=True)


def sliding_blocks_tension():
    """The blocks of `sd_blocks_one_pass` with tension and an offset.

    `tension` 1 and `offset` 0.03, one pass, a penalty of 5. The top of the
    upper block is moved down by 0.2 over ten time steps and then up to 0.1
    above where it started over ten more, without sliding. With `tension`
    the integration points that project on the lower block within the
    search radius act from the start and are not released when their
    traction turns tensile: the interface pulls the surfaces toward a
    distance of `offset` and holds on as the blocks are pulled apart.

    Logged: the displacement of every node and the stress of every element.
    """
    return _blocks(
        inspect.cleandoc(sliding_blocks_tension.__doc__),
        sliding_xml(tension=1, offset=0.03),
        [(0, 0), (1, -0.2), (2, 0.1)],
        [(0, 0), (2, 0)],
    )


def sliding_blocks_friction(two_pass=False):
    """The blocks of `sd_blocks_one_pass` with friction.

    `fric_coeff` {mu:g}. The top of the upper block is moved down by 0.3
    over ten time steps and then along x by 0.9 over ten more. While the
    block is pressed down, each integration point in contact is held to the
    point of the lower block it was on at the end of the time step before
    (stick): the convex face flattens and its points would move outward,
    and the friction holds them. When the block is dragged, the shear
    traction reaches `fric_coeff` times the pressure and the points slip.

    Logged: the displacement of every node and the stress of every element.
    """
    press, slide = [(0, 0), (1, -0.3), (2, -0.3)], [(0, 0), (1, 0), (2, 0.9)]
    if not two_pass:
        doc = inspect.cleandoc(sliding_blocks_friction.__doc__).format(mu=0.3)
        doc = doc.replace(
            "\n\nLogged:",
            "\n\nOne pass, a penalty of 5 and slip_tol 0.001, which rounds the slip direction off where a point "
            "hardly moves in a time step: without it FEBio 4.13.0 does not converge in the time step in which the "
            "blocks first touch. The solver's matrix is non-symmetric.\n\nLogged:",
        )
        return _blocks(doc, sliding_xml(fric_coeff=0.3, slip_tol=0.001), press, slide)
    doc = inspect.cleandoc(sliding_blocks_friction.__doc__).format(mu=0.5)
    doc = doc.replace(
        "\n\nLogged:",
        "\n\nTwo passes, auto_penalty (penalty 1) and slip_tol 0.001, which rounds the slip direction off where "
        "a point hardly moves in a time step; the solver's matrix is non-symmetric.\n\nLogged:",
    )
    return _blocks(doc, sliding_xml(penalty=1.0, two_pass=1, auto_penalty=1, fric_coeff=0.5, slip_tol=0.001), press, slide)


def sliding_blocks_knmult():
    """The blocks of `sd_blocks_one_pass` with knmult 1.

    No friction. `knmult` 1 adds to FEBio's stiffness the terms that are of
    higher order in the gap (FEBio sets it itself when there is friction).
    The forces are the same, so the result is that of `sd_blocks_one_pass`
    to the convergence tolerance, by other iterates.

    Logged: the displacement of every node and the stress of every element.
    """
    return _blocks(
        inspect.cleandoc(sliding_blocks_knmult.__doc__),
        sliding_xml(knmult=1),
        [(0, 0), (1, -0.3), (2, -0.3)],
        [(0, 0), (1, 0), (2, 0.9)],
    )


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    tags = ["sliding-elastic", "deformable secondary"]
    return {
        "sd_blocks_one_pass": (sliding_blocks(), 2, [*tags, "non-symmetric"]),
        "sd_blocks_two_pass": (sliding_blocks(two_pass=True), 2, [*tags, "two_pass", "auto_penalty"]),
        "sd_blocks_tension": (sliding_blocks_tension(), 2, [*tags, "tension", "offset"]),
        "sd_blocks_friction": (sliding_blocks_friction(), 2, [*tags, "fric_coeff", "slip_tol"]),
        "sd_blocks_friction_two_pass": (
            sliding_blocks_friction(two_pass=True), 2, [*tags, "fric_coeff", "two_pass", "auto_penalty", "slip_tol"]),  # fmt: skip
        "sd_blocks_knmult": (sliding_blocks_knmult(), 2, [*tags, "knmult"]),
    }
