"""Small inputs for a `rigid` node set declared in a step (Handoff AG, piece 4a, December 2026).

The boundary condition `rigid` (FERigidNodeSet) makes the nodes of a node set
nodes of a rigid body. Declared in a step it is activated when the step
starts, where each node keeps the place it has then in the frame of the
body, and deactivated when the step ends, where the node is free again with
the displacement it has. Each case is `bk_rigid_tied_nodes` of generate.py
(a skewed neo-Hookean block of 2 x 2 x 2 hex8, its bottom face fixed, and a
rigid hex8 "lid" beside it) in two steps of five time steps each:

    rn_grab_moved       step 1: the lid is moved in x and turned about z by
                        the input, and a nodal force pushes the upper face of
                        the block in y. Step 2: the upper face is tied to the
                        lid, which goes on moving and turning. The nodes are
                        taken where they are, displaced, by a body that is
                        displaced and turned
    rn_grab_free        the same with the rotation of the lid about z
                        prescribed in step 1 only: in step 2 it is open, and
                        the lid, a body with an unknown, turns as the block
                        it has taken lets it
    rn_release_moved    step 1: the upper face is tied to the lid, which the
                        input moves and turns. Step 2: the face is free
                        again, from where the lid left it, under a nodal
                        force in y
    rn_release_free     the same with the rotation of the lid open in step 1
                        and fixed in step 2 (a body with an unknown while it
                        holds the nodes)
    rn_grab_moved_dynamic, rn_grab_free_dynamic, rn_release_moved_dynamic,
    rn_release_free_dynamic
                        the four with both steps dynamic
"""

from __future__ import annotations

import inspect


def rigid_nodes_in_step(grab: bool, free: bool, dynamic: bool = False) -> str:
    """One input of this module (see the module docstring).

    Args:
        grab: True for a tie declared in step 2, False for one in step 1.
        free: True if the rotation of the lid about z is an unknown in the
            step of the tie.
        dynamic: True for dynamic steps.
    """
    from generate import (
        S_VARS,
        Grid,
        control,
        deck,
        load_curve,
        material_xml,
        nodeset,
        output,
        section,
        step_xml,
    )

    grid = Grid((2, 2, 2), (1, 1, 1), mapping=lambda x, y, z: (x + 0.1 * z, y, z * (1 + 0.1 * x)))
    lid = Grid((1, 1, 1), (0.5, 0.5, 0.5), origin=(1.6, 0.2, 1.3), first_node=28, first_elem=9)
    dofs = "".join(
        f"\n\t\t\t<{d}_dof>{int(d in ('Ry', 'Rz', 'Ru', 'Rv'))}</{d}_dof>" for d in ("Rx", "Ry", "Rz", "Ru", "Rv", "Rw")
    )
    moved = lambda name, kind, dof, value: (  # noqa: E731
        f'\t\t<rigid_bc name="{name}" type="{kind}">\n\t\t\t<rb>lid</rb>\n\t\t\t<dof>{dof}</dof>\n'
        f'\t\t\t<value lc="1">{value:g}</value>\n\t\t\t<relative>0</relative>\n\t\t</rigid_bc>'
    )
    twist = moved("twist", "rigid_rotation", "Rw", 0.15)
    hold = (
        '\t\t<rigid_bc name="hold" type="rigid_fixed">\n\t\t\t<rb>lid</rb>\n\t\t\t<Rx_dof>0</Rx_dof>\n'
        "\t\t\t<Ry_dof>0</Ry_dof>\n\t\t\t<Rz_dof>0</Rz_dof>\n\t\t\t<Ru_dof>0</Ru_dof>\n\t\t\t<Rv_dof>0</Rv_dof>\n"
        "\t\t\t<Rw_dof>1</Rw_dof>\n\t\t</rigid_bc>"
    )
    tie = section("Boundary", '\t\t<bc name="tie" node_set="top" type="rigid">\n\t\t\t<rb>lid</rb>\n\t\t</bc>')
    rigid = [
        f'\t\t<rigid_bc name="f1" type="rigid_fixed">\n\t\t\t<rb>lid</rb>{dofs}\n\t\t</rigid_bc>',
        moved("x", "rigid_displacement", "x", 0.1),
    ]
    # What each step declares beside its Control.
    own = [[], []]
    own[1 if grab else 0].append(tie)
    if not free:
        rigid.append(twist)
    elif grab:
        own[0].append(section("Rigid", twist))  # open in step 2
    else:
        own[1].append(section("Rigid", hold))  # open in step 1
    # The force: ramped in step 1 and held (grab), or ramped in step 2 (release).
    force = [(0, 0), (1, 1), (2, 1)] if grab else [(0, 0), (1, 0), (2, 1)]
    analysis = "DYNAMIC" if dynamic else "STATIC"
    return deck(
        inspect.cleandoc(__doc__),
        [
            section(
                "Material",
                material_xml(1, "m", "neo_hookean"),
                '\t\t<material id="2" name="lid" type="rigid body">\n'
                "\t\t\t<density>1</density>\n\t\t\t<E>1</E>\n\t\t\t<v>0</v>\n\t\t</material>",
            ),
            section(
                "Mesh",
                grid.nodes_xml("Object1"),
                lid.nodes_xml("Object2"),
                grid.elems_xml("Part1"),
                lid.elems_xml("Part2"),
                nodeset("bottom", grid.face_nodes(2, 0)),
                nodeset("top", grid.face_nodes(2, 1)),
                nodeset("all", list(grid.nodes) + list(lid.nodes)),
            ),
            section(
                "MeshDomains",
                '\t\t<SolidDomain name="Part1" mat="m"/>',
                '\t\t<SolidDomain name="Part2" mat="lid"/>',
            ),
            section(
                "Boundary",
                '\t\t<bc name="bottom" node_set="bottom" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
            ),
            section("Rigid", *rigid),
            section(
                "Loads",
                '\t\t<nodal_load name="push" node_set="top" type="nodal_load">\n'
                "\t\t\t<relative>0</relative>\n\t\t\t<dof>y</dof>\n"
                '\t\t\t<scale lc="2">0.004</scale>\n\t\t</nodal_load>',
            ),
            section(
                "Step",
                step_xml(1, "one", control(analysis, steps=5, dt=0.2), *own[0]),
                step_xml(2, "two", control(analysis, steps=5, dt=0.2), *own[1]),
            ),
            section("LoadData", load_curve(1, [(0, 0), (2, 2)]), load_curve(2, force)),
            output(
                '<node_data data="ux;uy;uz" delim="," node_set="all"/>',
                f'<element_data data="{S_VARS}" delim="," elem_set="Part1"/>',
            ),
        ],
    )


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    out = {}
    for dynamic in (False, True):
        for grab in (True, False):
            for free in (False, True):
                name = f"rn_{'grab' if grab else 'release'}_{'free' if free else 'moved'}{'_dynamic' if dynamic else ''}"
                tags = ["rigid body", "rigid node set", "several steps"]
                tags += ["unknowns"] if free else []
                tags += ["DYNAMIC"] if dynamic else []
                out[name] = (rigid_nodes_in_step(grab, free, dynamic), 2, tags)
    return out
