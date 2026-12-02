"""Small FEBio inputs for tied contact, node on facet (Handoff K, thread K2, December 2026).

Kept apart from generate.py so that file changes by two lines; it is called
from there (`generate.py` writes every input and the index). FEBio's test
suite has one input with `tied-node-on-facet`, co26: two blocks with
matching faces that touch, tied with the default settings. These cases add
what it does not reach:

    ti_blocks               faces that do not match and start apart: the
                            whole gap vector is closed by the penalty
    ti_blocks_max_distance  the same with `max_distance`: the nodes farther
                            from the other face than that are not tied
    ti_blocks_in_step       the interface declared in the second of two
                            steps, after the upper block has been moved:
                            each node is tied to the point it projects on
                            when the step starts
    ti_ridge                a secondary surface with a ridge and nodes above
                            it that project inside neither facet at the
                            ridge: tied to the ridge by the special cases
                            of the projection (`special` 1, the default)
    ti_ridge_not_special    the same with `special` 0: those nodes are not tied
    ti_shell_on_block       a shell tied to the face of a block with
                            `offset_shells`: each node is held half a shell
                            thickness from the face, along the facet normal
"""

from __future__ import annotations

import inspect

from generate import S_VARS, Grid, Sheet, control, deck, load_curve, material_xml, nodeset, output, section, step_xml, surface

PENALTY = 50.0
#: ti_blocks: the lower face of the upper block rises by this per unit of x.
TILT = 0.08
MAX_DISTANCE = 0.07
#: ti_ridge: the rise of the ridge of the lower block over its half width.
RIDGE = 0.3
#: ti_shell_on_block: the shell thickness.
SHELL_THICKNESS = 0.1


def tied_xml(penalty=f"<penalty>{PENALTY:g}</penalty>", max_distance=0.0, special=1, offset_shells=0, node_reloc=0):
    return (
        '\t\t<contact name="tie" surface_pair="tie" type="tied-node-on-facet">\n'
        "\t\t\t<laugon>PENALTY</laugon>\n\t\t\t<tolerance>0.01</tolerance>\n"
        f"\t\t\t{penalty}\n"
        "\t\t\t<minaug>0</minaug>\n\t\t\t<maxaug>10</maxaug>\n"
        "\t\t\t<search_tolerance>0.0001</search_tolerance>\n"
        f"\t\t\t<offset_shells>{offset_shells}</offset_shells>\n"
        f"\t\t\t<max_distance>{max_distance:g}</max_distance>\n"
        f"\t\t\t<special>{special}</special>\n"
        f"\t\t\t<node_reloc>{node_reloc}</node_reloc>\n\t\t</contact>"
    )


PAIR = (
    '\t\t<SurfacePair name="tie">\n\t\t\t<primary>upper_bottom</primary>\n'
    "\t\t\t<secondary>lower_top</secondary>\n\t\t</SurfacePair>"
)


def _fixed(name, nodes):
    return (
        f'\t\t<bc name="{name}" node_set="{nodes}" type="zero displacement">\n'
        "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>"
    )


def _moved(name, nodes, dof, value, lc=1):
    return (
        f'\t\t<bc name="{name}" node_set="{nodes}" type="prescribed displacement">\n'
        f'\t\t\t<dof>{dof}</dof>\n\t\t\t<value lc="{lc}">{value:g}</value>\n\t\t\t<relative>0</relative>\n\t\t</bc>'
    )


def _two_blocks(doc, contact, lower=None, upper=None, steps=10):
    """A lower block held at its base and an upper block whose top face is
    moved in x (0.3), y (-0.1) and z (0.2) on load curve 1, with `contact`
    between the lower face of the upper block (primary) and the upper face of
    the lower block (secondary)."""
    lower = lower or Grid((2, 2, 1), (2.0, 2.0, 1.0))
    upper = upper or Grid(
        (3, 3, 1), (1.5, 1.6, 0.8), origin=(0.2, 0.25, 1.0), first_node=19, first_elem=5,
        mapping=lambda x, y, z: (x, y, z + TILT * (x - 0.2) * (1.8 - z) / 0.8))  # fmt: skip
    return deck(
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
                PAIR,
            ),
            section(
                "MeshDomains",
                '\t\t<SolidDomain name="Lower" mat="m"/>',
                '\t\t<SolidDomain name="Upper" mat="m"/>',
            ),
            section(
                "Boundary",
                _fixed("hold", "lower_bottom"),
                _moved("move_x", "upper_top", "x", 0.3),
                _moved("move_y", "upper_top", "y", -0.1),
                _moved("move_z", "upper_top", "z", 0.2),
            ),
            section("Contact", contact) if contact else "",
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            output(
                '<node_data data="ux;uy;uz" delim=","/>',
                f'<element_data data="{S_VARS}" delim=","/>',
            ),
        ],
    )


def tied_blocks(max_distance=0.0):
    """Two elastic blocks with faces that do not match and start apart, tied node on facet.

    A neo-Hookean block of 2 x 2 x 1 hex8 with its base fixed. Above it a
    neo-Hookean block of 3 x 3 x 1 hex8, narrower and off center, whose
    lower face is tilted: it touches the lower block at one edge and is
    {gap:g} above it at the other. The lower face of the upper block is the
    primary (16 nodes), the upper face of the lower block the secondary
    (4 quad4). The interface ties every primary node to the point it
    projects on at time zero and holds the whole gap vector to zero, so the
    first time step already pulls the faces together; the top of the upper
    block is then moved sideways and up over ten time steps.

    Logged: the displacement of every node and the stress of every element.
    """
    doc = inspect.cleandoc(tied_blocks.__doc__).format(gap=1.5 * TILT)
    if max_distance:
        doc = doc.replace(
            "\n\nLogged:",
            f"\n\nHere with max_distance {max_distance:g}: the 8 nodes of the two rows that start farther than "
            "that from the lower block are not tied.\n\nLogged:",
        )
    return _two_blocks(doc, tied_xml(max_distance=max_distance))


def tied_blocks_in_step():
    """A tied interface declared in the second of two steps, after the blocks have moved.

    The blocks of `ti_blocks`. Step 1 has no interface and moves the top of
    the upper block, which is otherwise free, by half the displacement: the
    block translates. Step 2 declares the interface, with its penalty on a
    load curve that rises over the step, and moves the top on. FEBio
    projects the primary nodes when step 2 starts, at the positions step 1
    ended in, so each node is tied to the point it is over then, not to the
    one it was over at time zero.

    Logged: the displacement of every node and the stress of every element.
    """
    text = _two_blocks(
        inspect.cleandoc(tied_blocks_in_step.__doc__),
        tied_xml(penalty=f'<penalty lc="2">{PENALTY:g}</penalty>'),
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


def tied_ridge(special=1):
    """Nodes above a ridge of the secondary surface, tied node on facet.

    The lower block of `ti_blocks` with its upper face raised to a ridge
    along y at x = 1 ({rise:g} high). Above it a block of 2 x 3 x 1 hex8
    whose lower face is flat, 0.2 above the ridge. The four nodes of its
    middle row are 0.02 beside the ridge line: the nearest secondary node
    of each is on the ridge, and the point projects inside neither of the
    facets at that node, since both slope away from it. FEBio's closest
    point projection then goes through its special cases
    (FEClosestPointProjection::ProjectSpecial) and finds the projection on
    the ridge edge. With `special` 1, the default, the four nodes are tied
    to the ridge; with 0 they are not tied. The other eight nodes project on
    a slope and are tied either way.

    Logged: the displacement of every node and the stress of every element.
    """
    doc = inspect.cleandoc(tied_ridge.__doc__).format(rise=RIDGE)
    if not special:
        doc = doc.replace("\n\nLogged:", "\n\nHere with special 0.\n\nLogged:")
    lower = Grid((2, 2, 1), (2.0, 2.0, 1.0), mapping=lambda x, y, z: (x, y, z * (1.0 + RIDGE * (1.0 - abs(x - 1.0)))))
    upper = Grid((2, 3, 1), (1.5, 1.6, 0.8), origin=(0.27, 0.25, 1.0 + RIDGE + 0.2), first_node=19, first_elem=5)
    return _two_blocks(doc, tied_xml(special=special), lower=lower, upper=upper)


def tied_shell_on_block():
    """A shell tied to the face of a block with offset_shells.

    A neo-Hookean block of 2 x 2 x 1 hex8 with its base fixed. Half a shell
    thickness ({h:g} / 2) above its upper face lies a patch of 3 x 3 quad4
    neo-Hookean shells, narrower than the block and off center. The patch
    surface is the primary, the upper face of the block the secondary, and
    `offset_shells` is 1: each shell node is held half a thickness from the
    point it projects on, along the normal of that facet as it is now. The
    nodes of one edge of the patch are moved sideways and up over ten time
    steps, which shears the block and tilts its upper face, so the normal
    the offset is along turns.

    Logged: the displacement of every node and the stress of the elements
    of each part.
    """
    n = 3
    sheet = Sheet((n, n), lambda u, v: (0.2 + 1.5 * u, 0.25 + 1.6 * v, 1.0 + 0.5 * SHELL_THICKNESS))
    block = Grid((2, 2, 1), (2.0, 2.0, 1.0), first_node=(n + 1) ** 2 + 1, first_elem=n * n + 1)
    nodes_xml, elements_xml = sheet.mesh_xml("Patch").split("\n\t\t<Elements", 1)
    t = ",".join([f"{SHELL_THICKNESS:g}"] * 4)
    thickness = (
        '\t\t<ElementData type="shell thickness" elem_set="Patch">\n'
        + "\n".join(f'\t\t\t<e lid="{i}">{t}</e>' for i in sheet.elems)
        + "\n\t\t</ElementData>"
    )
    return deck(
        inspect.cleandoc(tied_shell_on_block.__doc__).format(h=SHELL_THICKNESS),
        [
            control(steps=10, dt=0.1),
            section("Material", material_xml(1, "m", "neo_hookean")),
            section(
                "Mesh",
                nodes_xml,
                block.nodes_xml("Object2"),
                "\t\t<Elements" + elements_xml,
                block.elems_xml("Block"),
                nodeset("base", block.face_nodes(2, 0)),
                nodeset("edge", sheet.edge(lambda i, j: i == n)),
                surface("upper_bottom", list(sheet.elems.values())),
                surface("lower_top", block.face_quads(2, 1)),
                PAIR,
            ),
            section(
                "MeshDomains",
                '\t\t<ShellDomain name="Patch" mat="m" type="elastic-shell">\n'
                "\t\t\t<shell_thickness>0</shell_thickness>\n"
                "\t\t\t<shell_normal_nodal>1</shell_normal_nodal>\n\t\t</ShellDomain>",
                '\t\t<SolidDomain name="Block" mat="m"/>',
            ),
            section("MeshData", thickness),
            section(
                "Boundary",
                _fixed("hold", "base"),
                _moved("move_x", "edge", "x", 0.3),
                _moved("move_z", "edge", "z", 0.15),
            ),
            section("Contact", tied_xml(offset_shells=1)),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            output(
                '<node_data data="ux;uy;uz" delim=","/>',
                f'<element_data data="{S_VARS}" delim=","/>',
            ),
        ],
    )


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    tags = ["tied-node-on-facet"]
    return {
        "ti_blocks": (tied_blocks(), 2, [*tags, "initial gap"]),
        "ti_blocks_max_distance": (tied_blocks(max_distance=MAX_DISTANCE), 2, [*tags, "max_distance"]),
        "ti_blocks_in_step": (tied_blocks_in_step(), 2, [*tags, "several steps", "parameter load curve"]),
        "ti_ridge": (tied_ridge(), 2, [*tags, "special"]),
        "ti_ridge_not_special": (tied_ridge(special=0), 2, [*tags, "special"]),
        "ti_shell_on_block": (tied_shell_on_block(), 2, [*tags, "offset_shells", "elastic-shell"]),
    }
