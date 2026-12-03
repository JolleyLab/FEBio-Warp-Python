"""Small FEBio inputs for tied-elastic contact (Handoff K, thread K2, December 2026).

Kept apart from generate.py so that file changes by two lines; it is called
from there (`generate.py` writes every input and the index). FEBio's test
suite has six inputs with `tied-elastic`: two with a fluid, two with shells
on solids, and co52 and co53, which have a rigid body with free components,
two steps and augmented Lagrangian. None runs here yet, so the interface is
compared on generated cases:

    te_blocks            two blocks whose faces do not match, 0.1 apart,
                         tied at that separation and then sheared and
                         pulled: one pass, the interface's non-symmetric
                         stiffness, a non-symmetric solver
    te_blocks_two_pass   the same with two passes and FEBio's default for
                         the interface, its symmetric stiffness
    te_blocks_stored     one pass with the non-symmetric stiffness under a
                         solver that asks for a symmetric matrix, in which
                         FEBio keeps one triangle of it
    te_blocks_in_step    the interface declared in the second of two steps:
                         the separation kept is the one the blocks have
                         when that step starts

The references are made with a FEBio build with MKL Pardiso: FEBio's skyline
solver does not take a non-symmetric matrix, and for a symmetric one the two
solvers keep different triangles of a stiffness that is not symmetric.
"""

from __future__ import annotations

import inspect

from generate import S_VARS, Grid, control, deck, load_curve, material_xml, nodeset, output, section, step_xml, surface

#: The distance between the two faces in the reference configuration.
SEPARATION = 0.1


def tied_elastic_xml(penalty="<penalty>20</penalty>", two_pass=0, symmetric=0):
    return (
        '\t\t<contact name="tie" surface_pair="tie" type="tied-elastic">\n'
        "\t\t\t<laugon>PENALTY</laugon>\n\t\t\t<tolerance>0.2</tolerance>\n\t\t\t<gaptol>0</gaptol>\n"
        f"\t\t\t{penalty}\n"
        "\t\t\t<auto_penalty>0</auto_penalty>\n\t\t\t<update_penalty>0</update_penalty>\n"
        f"\t\t\t<two_pass>{two_pass}</two_pass>\n\t\t\t<knmult>1</knmult>\n"
        "\t\t\t<search_tol>0.01</search_tol>\n"
        f"\t\t\t<symmetric_stiffness>{symmetric}</symmetric_stiffness>\n"
        "\t\t\t<search_radius>0.5</search_radius>\n"
        "\t\t\t<minaug>0</minaug>\n\t\t\t<maxaug>10</maxaug>\n\t\t</contact>"
    )


def _moved(name, dof, value):
    return (
        f'\t\t<bc name="{name}" node_set="upper_top" type="prescribed displacement">\n'
        f'\t\t\t<dof>{dof}</dof>\n\t\t\t<value lc="1">{value:g}</value>\n\t\t\t<relative>0</relative>\n\t\t</bc>'
    )


def _blocks(doc, contact, solver_symmetric=False, steps=10):
    """A lower block held at its base and a narrower upper block SEPARATION
    above it, whose top is moved in x (0.3), y (-0.1) and z (0.25) on load
    curve 1."""
    lower = Grid((2, 2, 1), (2.0, 2.0, 1.0))
    upper = Grid((3, 3, 1), (1.5, 1.6, 0.8), origin=(0.2, 0.25, 1.0 + SEPARATION), first_node=19, first_elem=5)
    text = deck(
        doc,
        [
            control(steps=steps, dt=0.1),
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
                '\t\t<SurfacePair name="tie">\n\t\t\t<primary>upper_bottom</primary>\n'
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
                _moved("move_x", "x", 0.3),
                _moved("move_y", "y", -0.1),
                _moved("move_z", "z", 0.25),
            ),
            section("Contact", contact) if contact else "",
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            output(
                '<node_data data="ux;uy;uz" delim=","/>',
                f'<element_data data="{S_VARS}" delim=","/>',
            ),
        ],
    )
    if not solver_symmetric:
        old = "<symmetric_stiffness>symmetric</symmetric_stiffness>"
        assert text.count(old) == 1
        text = text.replace(old, "<symmetric_stiffness>non-symmetric</symmetric_stiffness>")
    return text


BASE = """Two elastic blocks held at the separation they start with, by tied-elastic contact.

A neo-Hookean block of 2 x 2 x 1 hex8 with its base fixed. {gap:g} above it
a neo-Hookean block of 3 x 3 x 1 hex8, narrower and off center, so the
faces do not match. The lower face of the upper block is the primary of a
`tied-elastic` interface and the upper face of the lower block the
secondary: each integration point of the primary is tied to the point of
the secondary it projects on along its normal when the interface is
activated, and the vector between the two is kept. The top of the upper
block is then moved sideways and up over ten time steps, which shears and
stretches both blocks through the interface while the faces stay {gap:g} apart.
"""
LOGGED = "\nLogged: the displacement of every node and the stress of every element."


def tied_elastic_blocks(kind="one_pass"):
    doc = BASE.format(gap=SEPARATION)
    if kind == "one_pass":
        doc += "\nOne pass, the interface's non-symmetric stiffness (symmetric_stiffness 0), a non-symmetric solver.\n"
        return _blocks(doc + LOGGED, tied_elastic_xml())
    if kind == "two_pass":
        doc += (
            "\nTwo passes and the interface's symmetric stiffness (symmetric_stiffness 1, FEBio's default for "
            "this interface), under a solver that asks for a symmetric matrix.\n"
        )
        return _blocks(doc + LOGGED, tied_elastic_xml(two_pass=1, symmetric=1), solver_symmetric=True)
    doc += (
        "\nOne pass and the interface's non-symmetric stiffness under a solver that asks for a symmetric matrix: "
        "FEBio then stores one triangle of the interface's stiffness.\n"
    )
    return _blocks(doc + LOGGED, tied_elastic_xml(), solver_symmetric=True)


def tied_elastic_in_step():
    """A tied-elastic interface declared in the second of two steps.

    The blocks of `te_blocks`. Step 1 has no interface and moves the top of
    the upper block, which is otherwise free, by half the displacement: the
    block translates, sideways and away from the lower block. Step 2
    declares the interface, with its penalty on a load curve that rises
    over the step, and moves the top on. FEBio projects the integration
    points when step 2 starts, so the separation that is kept is the one of
    that moment, 0.225 and no longer 0.1, between the points that are over
    each other then.

    Logged: the displacement of every node and the stress of every element.
    """
    text = _blocks(
        inspect.cleandoc(tied_elastic_in_step.__doc__),
        tied_elastic_xml(penalty='<penalty lc="2">20</penalty>'),
        steps=5,
    )
    for old, new in (
        ("<pt>1,1</pt>", "<pt>0.5,0.5</pt>\n\t\t\t\t<pt>1,1</pt>"),
        ("\t</LoadData>", load_curve(2, [(0, 0), (0.5, 0.2), (1, 1)]) + "\n\t</LoadData>"),
    ):
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    head, rest = text.split("\t<Control>", 1)
    control_body, rest = rest.split("\t</Control>\n", 1)
    before, rest = rest.split("\t<Contact>\n", 1)
    contact_body, after = rest.split("\t</Contact>\n", 1)
    one = "\t<Control>" + control_body + "\t</Control>"
    steps = section(
        "Step",
        step_xml(1, "move", one),
        step_xml(2, "tie", one, "\t<Contact>\n" + contact_body + "\t</Contact>"),
    )
    load_data = after.index("\t<LoadData>")
    return head + before + after[:load_data] + steps + "\n" + after[load_data:]


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    tags = ["tied-elastic"]
    return {
        "te_blocks": (tied_elastic_blocks(), 2, [*tags, "non-symmetric"]),
        "te_blocks_two_pass": (tied_elastic_blocks("two_pass"), 2, [*tags, "two_pass", "symmetric_stiffness"]),
        "te_blocks_stored": (tied_elastic_blocks("stored"), 2, [*tags, "symmetric solver"]),
        "te_blocks_in_step": (tied_elastic_in_step(), 2, [*tags, "several steps", "parameter load curve"]),
    }
