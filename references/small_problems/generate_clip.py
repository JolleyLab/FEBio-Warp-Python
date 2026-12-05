"""Small FEBio inputs for the edge-to-edge clip on the forward path (Handoff T, December 2026).

Kept apart from generate.py so that file changes by two lines; it is called
from there (`generate.py` writes every input and the index). The published
clip procedure (Aslan et al., arXiv 2509.22865; FEBio model repository,
project 134, `Dilation_Mitral.feb` for its step 1) moves rigid clip bodies
against shell leaflets under a `contact potential`. FEBio's test suite has
no input with a contact potential against a rigid surface. These cases add
it, small:

    cp_strip_moved_block   a shell strip, clamped at one end, and a rigid
                           block that the input moves into it, up and
                           turned, then back down; a contact potential
                           between the two
    rl_lock_*              two rigid blocks joined, from the second step, by
                           a `rigid lock`, one of them on an elastic block:
                           the joining of the arms to the base at the last
                           stage of the clip procedure
    mc_clip_*              the mini clip: two shell strips as leaflets and a
                           clip of three rigid bodies, through the steps of
                           the published procedure, one stage at a time
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass

from generate import (
    step_xml,
    S_VARS,
    THICKNESS,
    Grid,
    Sheet,
    control,
    deck,
    load_curve,
    material_xml,
    nodeset,
    output,
    section,
    surface,
)

#: The contact potential of the clip inputs: that of the leaflets of
#: Dilation_Mitral.feb (kc 2, p 4, R_in 0.25, R_out 0.5), without w_tol.
POTENTIAL = {"kc": 2, "p": 4, "R_in": 0.25, "R_out": 0.5, "R0_min": 0, "w_tol": 0}


def stepped_control(steps, dt, must_curve, extra=""):
    """`control` with FEBio's time stepper, set so that it changes nothing
    while every time step converges: dtmax is the step and opt_iter 100, so
    the step never shrinks for its iteration count and never grows past dt.
    It acts only on a step that fails, which it cuts by half (at most five
    times, to dt / 32). The smooth contact potential needs that where its
    step rule (no node moves farther than R_out in one iterate) rejects an
    iterate; FEBio's form of the law does not have that rule. dtmax is on
    the load curve `must_curve` (`must_points`), whose points are the times
    of the grid: a run that cuts a step comes back to the grid, so its
    states are compared at FEBio's times."""
    stepper = (
        '\t\t<time_stepper type="default">\n'
        "\t\t\t<max_retries>5</max_retries>\n\t\t\t<opt_iter>100</opt_iter>\n"
        f'\t\t\t<dtmin>{dt / 32:g}</dtmin>\n\t\t\t<dtmax lc="{must_curve}">{dt:g}</dtmax>\n'
        "\t\t\t<aggressiveness>0</aggressiveness>\n\t\t\t<cutback>0.5</cutback>\n"
        "\t\t\t<dtforce>0</dtforce>\n\t\t</time_stepper>\n"
    )
    text = control(steps=steps, dt=dt, extra=extra)
    return text.replace('\t\t<solver type="solid">', stepper + '\t\t<solver type="solid">')


def must_points(cid, steps, dt):
    """The load curve of `stepped_control`: value 1 at every time of the grid,
    so dtmax is dt throughout and each time is a must point."""
    return load_curve(cid, [(k * dt, 1) for k in range(steps + 1)], interpolate="STEP")


def potential_xml(name, pair, params=None, kc_curve=None):
    params = {**POTENTIAL, **(params or {})}
    rows = []
    for k, v in params.items():
        lc = f' lc="{kc_curve}"' if k == "kc" and kc_curve else ""
        rows.append(f"\t\t\t<{k}{lc}>{v:g}</{k}>")
    return f'\t\t<contact name="{name}" surface_pair="{pair}" type="contact potential">\n' + "\n".join(rows) + "\n\t\t</contact>"


#: cp_strip_moved_block: the pressure on the strip at time 1 (kPa), toward the block.
STRIP_PRESSURE = 0.04


#: cp_strip_moved_block: kc of the contact potential. At the 2 of the valve
#: FEBio does not get past the first step with contact on this soft, unloaded
#: strip (nor at pressure 0.004 or 0.04); at 0.1 and 0.01 it completes.
STRIP_KC = 0.1


def strip_moved_block(pressure=STRIP_PRESSURE, kc=STRIP_KC, joined=False):
    """A shell strip and a rigid block that the input moves into it, under a contact potential.

    The contact of a clip arm with a leaflet in small. A strip of 10 x 2 quad4
    Lee-Sacks shells, 10 mm by 2 mm, thickness 0.396, in the plane z = 0 and
    clamped along its edge x = 0 (displacement and shell rotation). A
    pressure on the strip, rising linearly to 0.04 at time 1, presses it down
    toward the block; without a load on the strip the first correction of a
    step is zero, since only the block moves, and FEBio's relative
    displacement norm then has nothing to measure against. Below the free half
    of the strip a rigid block of 2 x 2 x 1 hex8 (3 x 3 x 1 mm), its upper face
    0.8 below the strip, beyond R_out. The input moves the block
    (rigid_displacement z and rigid_rotation Ru, the other four components
    fixed; relative 0): up by 2 mm while it turns by 10 degrees about x
    through its center of mass over the first ten time steps, so that its
    upper face reaches the strip in the second step and lifts it by about 2 mm
    and tilts it, then back down and level over the next ten, the strip
    following it under the pressure. A contact potential between the strip
    (primary) and the upper face of the block (secondary), with p, R_in and
    R_out of the leaflet interface of Dilation_Mitral.feb (4, 0.25, 0.5),
    w_tol 0, and kc 0.1 in place of its 2 (STRIP_KC). Static, twenty steps
    of 0.05, with a time stepper that acts only on a step that fails
    (`stepped_control`). Logged: the displacement of the strip nodes and the stress of
    the strip elements.

    """
    nu, nv = 10, 2
    sheet = Sheet((nu, nv), lambda u, v: (10 * u, 2 * v, 0.0))
    clamped = sheet.edge(lambda i, j: i == 0)
    first_node = (nu + 1) * (nv + 1) + 1
    first_elem = nu * nv + 1
    block = Grid((2, 2, 1), (3.0, 3.0, 1.0), origin=(5.5, -0.5, -1.8), first_node=first_node, first_elem=first_elem)
    post = Grid((1, 1, 1), (1.0, 1.0, 1.0), origin=(12.0, -0.5, -3.0), first_node=first_node + 18, first_elem=first_elem + 4)
    center = (7.0, 1.0, -1.3)
    nodes_xml, elements_xml = sheet.mesh_xml("Strip").split("\n\t\t<Elements", 1)
    t = ",".join([f"{THICKNESS:g}"] * 4)
    thickness = (
        '\t\t<ElementData type="shell thickness" elem_set="Strip">\n'
        + "\n".join(f'\t\t\t<e lid="{i}">{t}</e>' for i in sheet.elems)
        + "\n\t\t</ElementData>"
    )
    fixed = "".join(f"\t\t\t<R{c}_dof>{int(c not in 'zu')}</R{c}_dof>\n" for c in "xyzuvw")
    moved = "block"
    post_material, post_mesh, post_domain, joint = "", "", "", ""
    if joined:
        moved = "post"
        fixed = "".join(f"\t\t\t<R{c}_dof>{int(c != 'z')}</R{c}_dof>\n" for c in "xyzuvw")
        post_material = (
            '\n\t\t<material id="3" name="post" type="rigid body">\n'
            "\t\t\t<density>1</density>\n\t\t\t<E>1</E>\n\t\t\t<v>0</v>\n\t\t</material>"
        )
        post_mesh = "\n" + post.nodes_xml("Object3") + "\n" + post.elems_xml("Post")
        post_domain = '\n\t\t<SolidDomain name="Post" mat="post"/>'
        joint = (
            '\n\t\t<rigid_connector name="hinge" type="rigid revolute joint">\n'
            "\t\t\t<body_a>block</body_a>\n\t\t\t<body_b>post</body_b>\n"
            "\t\t\t<laugon>0</laugon>\n"
            f"\t\t\t<force_penalty>{JOINED_PENALTY:g}</force_penalty>\n"
            f"\t\t\t<moment_penalty>{JOINED_PENALTY:g}</moment_penalty>\n"
            f"\t\t\t<joint_origin>{center[0]:g},{center[1]:g},{center[2]:g}</joint_origin>\n"
            "\t\t\t<rotation_axis>1,0,0</rotation_axis>\n\t\t\t<transverse_axis>0,1,0</transverse_axis>\n"
            "\t\t\t<prescribed_rotation>1</prescribed_rotation>\n"
            '\t\t\t<rotation lc="2">-1</rotation>\n'
            "\t\t</rigid_connector>"
        )
    return deck(
        inspect.cleandoc((strip_joined_block if joined else strip_moved_block).__doc__),
        [
            stepped_control(20, 0.05, 4, extra="\t\t\t<reform_each_time_step>1</reform_each_time_step>\n")
            if not joined
            else non_symmetric(stepped_control(20, 0.05, 4, extra="\t\t\t<reform_each_time_step>1</reform_each_time_step>\n")),
            section(
                "Material",
                material_xml(1, "m", "lee_sacks"),
                '\t\t<material id="2" name="block" type="rigid body">\n'
                "\t\t\t<density>1</density>\n\t\t\t<E>1</E>\n\t\t\t<v>0</v>\n"
                f"\t\t\t<center_of_mass>{center[0]:g},{center[1]:g},{center[2]:g}</center_of_mass>\n\t\t</material>"
                + post_material,
            ),
            section(
                "Mesh",
                nodes_xml,
                block.nodes_xml("Object2"),
                "\t\t<Elements" + elements_xml,
                block.elems_xml("Block") + post_mesh,
                nodeset("clamped", clamped),
                nodeset("strip_nodes", list(sheet.nodes)),
                surface("strip", list(sheet.elems.values())),
                surface("block_top", block.face_quads(2, 1)),
                '\t\t<SurfacePair name="touch">\n\t\t\t<primary>strip</primary>\n'
                "\t\t\t<secondary>block_top</secondary>\n\t\t</SurfacePair>",
            ),
            section(
                "MeshDomains",
                '\t\t<ShellDomain name="Strip" mat="m" type="elastic-shell">\n'
                "\t\t\t<shell_thickness>0</shell_thickness>\n"
                "\t\t\t<shell_normal_nodal>1</shell_normal_nodal>\n\t\t</ShellDomain>",
                '\t\t<SolidDomain name="Block" mat="block"/>' + post_domain,
            ),
            section("MeshData", thickness),
            section(
                "Boundary",
                '\t\t<bc name="clamp" node_set="clamped" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
                '\t\t<bc name="clamp_rotation" node_set="clamped" type="zero shell displacement">\n'
                "\t\t\t<sx_dof>1</sx_dof><sy_dof>1</sy_dof><sz_dof>1</sz_dof>\n\t\t</bc>",
            ),
            section(
                "Rigid",
                f'\t\t<rigid_bc name="hold" type="rigid_fixed">\n\t\t\t<rb>{moved}</rb>\n{fixed}\t\t</rigid_bc>',
                f'\t\t<rigid_bc name="lift" type="rigid_displacement">\n\t\t\t<rb>{moved}</rb>\n\t\t\t<dof>z</dof>\n'
                '\t\t\t<value lc="1">1</value>\n\t\t\t<relative>0</relative>\n\t\t</rigid_bc>',
                *(
                    []
                    if joined
                    else [
                        '\t\t<rigid_bc name="turn" type="rigid_rotation">\n\t\t\t<rb>block</rb>\n\t\t\t<dof>Ru</dof>\n'
                        '\t\t\t<value lc="2">1</value>\n\t\t\t<relative>0</relative>\n\t\t</rigid_bc>'
                    ]
                ),
                *([joint.lstrip("\n")] if joined else []),
            ),
            section(
                "Loads",
                '\t\t<surface_load name="press" surface="strip" type="pressure">\n'
                f'\t\t\t<pressure lc="3">{pressure:g}</pressure>\n'
                "\t\t\t<symmetric_stiffness>1</symmetric_stiffness>\n"
                "\t\t\t<linear>0</linear>\n\t\t</surface_load>",
            ),
            section("Contact", potential_xml("touch", "touch", {"kc": kc})),
            section(
                "LoadData",
                load_curve(1, [(0, 0), (0.5, 2.0), (1, 0)]),
                load_curve(2, [(0, 0), (0.5, math.radians(10.0)), (1, 0)]),
                load_curve(3, [(0, 0), (1, 1)]),
                must_points(4, 20, 0.05),
            ),
            output(
                '<node_data data="ux;uy;uz" delim="," node_set="strip_nodes"/>',
                f'<element_data data="{S_VARS}" delim="," elem_set="Strip"/>',
            ),
        ],
    )


#: cp_strip_joined_block: the penalties of the joint (PENALTY). With the
#: clip's joint (AUGLAG, penalties 5, gaptol and angtol 1e-4, auto_penalty)
#: FEBio does not converge in the second time step of this static case, the
#: first with contact (maximum of reformations, five retries).
JOINED_PENALTY = 1000


def non_symmetric(text):
    """`control` text with a non-symmetric stiffness matrix."""
    return text.replace(
        "<symmetric_stiffness>symmetric</symmetric_stiffness>", "<symmetric_stiffness>non-symmetric</symmetric_stiffness>"
    )


def strip_joined_block():
    """A shell strip and a free rigid block that a revolute joint turns into it, under a contact potential.

    The arm of the clip in small: `cp_strip_moved_block`, its strip, block,
    pressure, contact potential and time stepping, with the block free in
    all six components, a body with unknowns. A third rigid body, a post of
    one hex8 apart from both (1 mm cube, its lower corner at (12, -0.5, -3),
    center of mass computed), is held in all components but z, which the
    input lifts as it lifted the block. A `rigid revolute joint` (PENALTY,
    force and moment penalties 1000) with a prescribed rotation joins the
    block (body_a) to the post (body_b) at the block's center of mass, axis
    x, the rotation -1 on the turning curve: the block turns as before, the
    angle being that of the post relative to the block. The stiffness matrix
    is non-symmetric, as in the clip input (FEBio's symmetric formats keep
    one triangle of the joint's matrix, which one depending on the solver).
    """
    return strip_moved_block(joined=True)


#: The forms of the lock cases: {case: (laugon, penalty, auto_penalty, BFGS
#: updates, base free in step 2, body_a and body_b swapped)}. Under BFGS
#: auto_penalty fails in FEBio 4.13.0: the first augmentation raises the
#: penalties by 1e5 while the stiffness matrix stays the one formed before,
#: and the next iterate has a negative jacobian (penalty 1 and 10 alike). The
#: BFGS form therefore keeps its penalty, 100.
LOCK_FORMS = {
    "rl_lock_penalty": (0, 1, 0, 0, False, False),
    "rl_lock_auglag": (1, 1, 1, 0, False, False),
    "rl_lock_auglag_bfgs": (1, 100, 0, 10, False, False),
    "rl_lock_free_pair": (0, 1, 0, 0, True, False),
    "rl_lock_free_pair_swapped": (0, 1, 0, 0, True, True),
}


def rigid_lock(laugon=0, penalty=1, auto_penalty=0, max_ups=0, free_a=False, swapped=False):
    """Two rigid blocks that a `rigid lock` joins from the second step, one on an elastic block.

    The joining of the clip arms to the base at the last stage of the clip
    procedure, in small. A column of two hex8, 1 x 1 x 2 and skewed: the
    lower one neo-Hookean (E 1, v 0.3) with its bottom face fixed, the upper
    one the rigid body "arm" that shares its lower nodes with it. Beside it,
    apart, one hex8 of the rigid body "base". Neither material declares a
    center_of_mass, so FEBio computes them from the mesh.

        step 1  (five time steps of 0.2) the input turns the arm about z by
                0.35 and the base about z by 0.175, each about its own center
                of mass, all other components of both held
        step 2  (ten time steps of 0.1) the arm is free in all six
                components, with a `rigid_moment` about z of load_type
                TARGET that goes from the reaction of the arm at the start of
                the step to zero; the input turns the base on, about z, to
                0.2625; and a `rigid lock` (declared in step 2) joins the
                base (body_a) and the arm (body_b) at the joint origin
                (1.75, 0.5, 1.5), force and moment penalty 1 (100 in the
                BFGS form)

    FEBio's lock takes as its reference the relation of the two bodies at
    time zero, not at the start of step 2: it pulls the arm toward the
    rotation of the base against the elastic block, which pulls it toward
    zero. The base turns on in step 2 so that every time step has something
    to solve: with the base held, once the augmentations have made the lock
    stiff (auto_penalty raises the penalties to 1e7) the arm hardly moves,
    the first correction of a time step is of the order of round-off, and
    FEBio's relative displacement norm cannot be met.

    Forms (LOCK_FORMS): laugon 0 (penalty) or 1 (augmented Lagrangian,
    gaptol and angtol 1e-6, at most 50 augmentations), with auto_penalty
    under full Newton, or at penalty 100 without it under BFGS with 10
    updates; and the base free in step 2 as well (held by the lock only),
    with body_a and body_b as above or swapped. Static, symmetric stiffness.
    The nodes are numbered without gaps: with the base's nodes numbered 101
    to 108, FEBio 4.13.0 logs their displacement as zero, though the body
    turns. Logged: the displacement of every node and the stress of the
    elastic element.
    """
    column = Grid((1, 1, 2), (1.0, 1.0, 2.0), mapping=lambda x, y, z: (x + 0.1 * z, y, z * (1 + 0.1 * x)))
    base = Grid((1, 1, 1), (1.0, 1.0, 1.0), origin=(2.5, 0.0, 1.0), first_node=13, first_elem=3)

    def elems(name, items):
        rows = "\n".join(f'\t\t\t<elem id="{i}">{",".join(map(str, c))}</elem>' for i, c in items.items())
        return f'\t\t<Elements type="hex8" name="{name}">\n{rows}\n\t\t</Elements>'

    def fixed(name, rb, flags):
        rows = "".join(f"\n\t\t\t<{d}_dof>{int(d in flags)}</{d}_dof>" for d in ("Rx", "Ry", "Rz", "Ru", "Rv", "Rw"))
        return f'\t\t<rigid_bc name="{name}" type="rigid_fixed">\n\t\t\t<rb>{rb}</rb>{rows}\n\t\t</rigid_bc>'

    def turned(name, rb, value):
        return (
            f'\t\t<rigid_bc name="{name}" type="rigid_rotation">\n\t\t\t<rb>{rb}</rb>\n\t\t\t<dof>Rw</dof>\n'
            f'\t\t\t<value lc="1">{value:g}</value>\n\t\t\t<relative>0</relative>\n\t\t</rigid_bc>'
        )

    rigid = '\t\t<material id="{}" name="{}" type="rigid body">\n\t\t\t<density>1</density>\n\t\t\t<E>1</E>\n\t\t\t<v>0</v>\n\t\t</material>'
    a, b = ("arm", "base") if swapped else ("base", "arm")
    lock = (
        '\t\t<rigid_connector name="lock" type="rigid lock">\n'
        f"\t\t\t<body_a>{a}</body_a>\n\t\t\t<body_b>{b}</body_b>\n"
        f"\t\t\t<laugon>{laugon}</laugon>\n\t\t\t<tolerance>0</tolerance>\n"
        "\t\t\t<gaptol>1e-6</gaptol>\n\t\t\t<angtol>1e-6</angtol>\n"
        f"\t\t\t<force_penalty>{penalty:g}</force_penalty>\n\t\t\t<moment_penalty>{penalty:g}</moment_penalty>\n"
        "\t\t\t<joint_origin>1.75,0.5,1.5</joint_origin>\n"
        "\t\t\t<first_axis>1,0,0</first_axis>\n\t\t\t<second_axis>0,1,0</second_axis>\n"
        "\t\t\t<minaug>0</minaug>\n\t\t\t<maxaug>50</maxaug>\n"
        f"\t\t\t<auto_penalty>{auto_penalty}</auto_penalty>\n\t\t</rigid_connector>"
    )
    release = (
        '\t\t<rigid_load name="let go" type="rigid_moment">\n\t\t\t<rb>arm</rb>\n\t\t\t<dof>Rw</dof>\n'
        "\t\t\t<value>0</value>\n\t\t\t<load_type>TARGET</load_type>\n"
        "\t\t\t<relative>0</relative>\n\t\t</rigid_load>"
    )
    held = () if free_a else (fixed("base held", "base", ("Rx", "Ry", "Rz", "Ru", "Rv")), turned("base turned", "base", 0.175))
    step2 = control("STATIC", steps=10, dt=0.1)
    if max_ups:
        step2 = step2.replace("<max_ups>0<", f"<max_ups>{max_ups}<")
    return deck(
        inspect.cleandoc(rigid_lock.__doc__),
        [
            section("Material", material_xml(1, "m", "neo_hookean"), rigid.format(2, "arm"), rigid.format(3, "base")),
            section(
                "Mesh",
                column.nodes_xml("Object1"),
                base.nodes_xml("Object2"),
                elems("Part1", {1: column.elems[1]}),
                elems("Part2", {2: column.elems[2]}),
                base.elems_xml("Part3"),
                nodeset("bottom", column.face_nodes(2, 0)),
                nodeset("all", list(column.nodes) + list(base.nodes)),
                '\t\t<ElementSet name="soft">1</ElementSet>',
            ),
            section(
                "MeshDomains",
                '\t\t<SolidDomain name="Part1" mat="m"/>',
                '\t\t<SolidDomain name="Part2" mat="arm"/>',
                '\t\t<SolidDomain name="Part3" mat="base"/>',
            ),
            section(
                "Boundary",
                '\t\t<bc name="bottom" node_set="bottom" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
            ),
            section(
                "Step",
                step_xml(
                    1, "turn", control("STATIC", steps=5, dt=0.2),
                    section(
                        "Rigid",
                        fixed("arm held", "arm", ("Rx", "Ry", "Rz", "Ru", "Rv")),
                        turned("arm turned", "arm", 0.35),
                        fixed("base held", "base", ("Rx", "Ry", "Rz", "Ru", "Rv")),
                        turned("base turned", "base", 0.175),
                    ),
                ),
                step_xml(2, "lock", step2, section("Rigid", *held, release, lock)),
            ),  # fmt: skip
            section("LoadData", load_curve(1, [(0, 0), (1, 1), (2, 1.5)])),
            output(
                '<node_data data="ux;uy;uz" delim="," node_set="all"/>',
                f'<element_data data="{S_VARS}" delim="," elem_set="soft"/>',
            ),
        ],
    )


def _strip(name, first_node, first_elem, ys, nx=8, ny=6, width=4.0):
    """A flat strip of quad4 in z = 0 from x = -width/2 to width/2 and y from
    ys[0] to ys[1]: (nodes {id: xyz}, elems {id: (4 ids)}, node grid)."""
    nodes, grid, elems = {}, {}, {}
    nid = first_node
    for j in range(ny + 1):
        for i in range(nx + 1):
            nodes[nid] = (-width / 2 + width * i / nx, ys[0] + (ys[1] - ys[0]) * j / ny, 0.0)
            grid[i, j] = nid
            nid += 1
    eid = first_elem
    for j in range(ny):
        for i in range(nx):
            a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
            # Normals along +z whatever the side of the strip.
            elems[eid] = (a, b, c, d) if ys[1] > ys[0] else (a, d, c, b)
            eid += 1
    return nodes, elems, grid


#: The mini clip: the parameters of the published input (Dilation_Mitral.feb,
#: project 134) that it keeps.
CLIP_ROTATION = 1.22173  # rad, the opening of each arm (70 degrees)
CLIP_PRESSURE = -13.3  # kPa, on the leaflets
CLIP_DAMPING = 2000  # mass damping of the leaflets
CLIP_SHIFT = 1.0  # mm, the move of the clip in x in step 1 (2 in the valve)
CLIP_LOCK = 100  # the penalties of the rigid locks of step 4, with auto_penalty
CLIP_STICKY = 1000  # the penalty of the sticky grasps, on a curve that rises just after step 3 starts
CLIP_DENSITY = 1e-07  # the density of the clip bodies, as published
CLIP_LIFT = 2.0  # mm, the move of the clip toward the strips in step 2 (not in the published input)


@dataclass(frozen=True)
class ClipGeometry:
    """The sizes of a clip case: the two strips and the three rigid hex8
    bodies of the clip, each a `Grid` given as (cells, size, origin), the
    hinges (the joint origins and the arms' centers of mass), the move of the
    clip in x in step 1 and toward the strips in step 2.

    The strips lie in z = 0 from x = -strip_width/2 to strip_width/2, the
    anterior from y = edge to edge + strip_length and the posterior from
    -edge to -edge - strip_length, with cells (nx, ny)."""

    strip_width: float
    strip_length: float
    edge: float
    cells: tuple
    base: tuple
    arm_a: tuple
    arm_p: tuple
    hinge_a: tuple
    hinge_p: tuple
    shift: float
    lift: float


#: The mini clip of Handoff T: strips of 4 x 4 mm, a clip of a few mm.
MINI = ClipGeometry(
    strip_width=4.0,
    strip_length=4.0,
    edge=0.2,
    cells=(8, 6),
    base=((1, 1, 2), (1.0, 0.5, 2.2), (-1.5, -0.25, -3.0)),
    arm_a=((1, 1, 2), (1.0, 0.2, 2.2), (-1.5, 0.3, -3.0)),
    arm_p=((1, 1, 2), (1.0, 0.2, 2.2), (-1.5, -0.5, -3.0)),
    hinge_a=(-1.0, 0.4, -3.0),
    hinge_p=(-1.0, -0.4, -3.0),
    shift=CLIP_SHIFT,
    lift=CLIP_LIFT,
)

#: The clip at the size of the MitraClip G4 NT, as the parts of
#: Dilation_Mitral.feb have it (project 134; the SlicerHeart model of the
#: same size, `G4NT_wing.stl` and `Mitraclip_common_base.stl`, 4 x 2 x 11 and
#: 4 x 5 x 6 mm): arms 4.04 x 2.17 x 11 mm from 0.41 to 2.58 mm off the
#: midplane, from 2 mm below the hinge to 9 mm above it; joints 1.55 mm from
#: the midplane; base 4.2 x 5.18 x 6.05 mm below the hinges. In the frame of
#: the strips the clip is 10 mm lower, so that the tips of the closed arms
#: are 1 mm below the strips (the published clip is 1.3 mm from the leaflets
#: in step 1), and 2 mm back in x, which step 1 takes back (the published
#: move). The strips are 12 x 12 mm, with cells of 0.5 mm (the leaflets of
#: the valve have a median edge of 0.52 mm), and reach past the open arms
#: (the tip of an arm open by 70 degrees is 10 mm off the midplane).
G4NT = ClipGeometry(
    strip_width=12.0,
    strip_length=12.0,
    edge=0.2,
    cells=(24, 24),
    base=((8, 10, 12), (4.2, 5.18, 6.05), (-4.1, -2.59, -16.05)),
    arm_a=((8, 4, 22), (4.04, 2.17, 11.0), (-4.02, 0.41, -12.0)),
    arm_p=((8, 4, 22), (4.04, 2.17, 11.0), (-4.02, -2.58, -12.0)),
    hinge_a=(-2.0, 1.55, -10.0),
    hinge_p=(-2.0, -1.55, -10.0),
    shift=2.0,
    lift=5.0,
)

#: What each stage after the first adds to the input's comment, so that the
#: input of an earlier stage stays as it was.
MINI_CLIP_STAGES = {
    "b": """
Stage b, the published step 2 (the valve opens, the leaflets pass
between the arms): a second dynamic step of twenty time steps of 0.0005
to time 0.02, with the control of the first. A second pressure, +26.6 on
both strips, declared in the step on a SMOOTH curve from 0.01 to its
full value at 0.015, reverses the net load (+13.3, toward -z, toward the
clip). The clip moves toward the strips by `lift` in z on a curve from
0.01 to 0.02 (the published input has a clip translation curve from 0.02
to 0.03 that it does not use; the size of the move here is this case's,
chosen so that the inner face of the posterior arm comes within R_out of
the posterior strip). The rigid conditions and the second contact
potential are declared again in the step, as FEBio ends those of a step
with it; the joints, of the model, hold the arms open.
""",
    "c": """
Stage c, the published step 3 (the arms close on the leaflets): a third
step of twenty time steps to time 0.03. The joints' curve takes the arms
back to closed from 0.02 to 0.03 (from 0.04 to 0.05 in the published
input). Two `sticky` interfaces, declared in the step as published:
the inner face of each arm (primary) on its strip (secondary), penalty
1000 on a curve that rises from 0.02 to 0.021, `gap_offset` 0.2,
`flip_secondary` 1, penalty form.
""",
    "c model": """
Stage c, the published step 3 (the arms close on the leaflets): a third
step of twenty time steps to time 0.03. The joints' curve takes the arms
back to closed from 0.02 to 0.03 (from 0.04 to 0.05 in the published
input). Two `sticky` interfaces of the model, as published: the inner
face of each arm (primary) on its strip (secondary), penalty 1000 on a
curve that is zero until 0.02 and full at 0.021, `gap_offset` 0.2,
`flip_secondary` 1, penalty form. Declared in the model so that the
grasps last into step 4: FEBio ends an interface declared in a step with
its step.
""",
    "d": """
Stage d, the published step 4 (the clip is let go and the valve closes
with it): a fourth step of twenty time steps to time 0.04. Every
component of a clip body that step 3 fixed or prescribed is let go by a
`rigid_force` or `rigid_moment` of load_type TARGET with value 0, which
goes from the reaction of the body at the start of the step to zero over
the step. Each arm is joined to the base by a `rigid lock` (augmented
Lagrangian, penalties 100, auto_penalty, gaptol and angtol 1e-4, origin
at the hinge), declared in the step. The revolute joints stay, with
their angle at zero (that the published joints stay in step 4 is this
case's reading). The reversed pressure goes back to zero on a SMOOTH
curve from 0.03 to 0.035, so the strips are under the pressure of step
1 again. The second contact potential and the two sticky interfaces are
declared again in the step: FEBio ends an interface of a step with it,
so the grasps of step 3 end and new ones attach where the strips are
held at the start of step 4.
""",
    "d model": """
Stage d, the published step 4 (the clip is let go and the valve closes
with it): a fourth step of twenty time steps to time 0.04. Every
component of a clip body that step 3 fixed or prescribed is let go by a
`rigid_force` or `rigid_moment` of load_type TARGET with value 0, which
goes from the reaction of the body at the start of the step to zero over
the step. Each arm is joined to the base by a `rigid lock` (augmented
Lagrangian, penalties 100, auto_penalty, gaptol and angtol 1e-4, origin
at the hinge), declared in the step. The revolute joints stay, with
their angle at zero (that the published joints stay in step 4 is this
case's reading). The reversed pressure goes back to zero on a SMOOTH
curve from 0.03 to 0.035, so the strips are under the pressure of step
1 again. The second contact potential is declared again in the step;
the sticky interfaces, of the model, keep their grasps.
""",
}

MINI_CLIP_DENSITY = """
The clip bodies have density {density:g} in place of the published 1e-7
(kg/mm^3 in the units of the input, where the leaflet has 1.04e-6): a
setting of this test, not a physical one, some 1300 times steel. With
1e-7, 1e-3 and 8e-6 (a clip metal) FEBio develop's step 4 differs from
one thread count to another and fails; with 0.01 and more it completes
with the same iterations at 1 and 8 threads, and the released arms still
move by up to 0.42. The density changes the turning of the arms from time
zero, so this case is not a continuation of the stages stored at 1e-7.
"""


def mini_clip(
    stage="a", joints=True, lift=None, grasp="step", density=CLIP_DENSITY, geometry=MINI, pressure=CLIP_PRESSURE,
    clip_contact="published", note="", self_contact=False, chords=False,
):
    """The mini clip: the edge-to-edge clip procedure on two shell strips.

    Two strips of 8 x 6 quad4 Lee-Sacks shells (the leaflet material of
    Dilation_Mitral.feb, thickness 0.396, with tangent_scale 1 in place of
    its 10: with 10 FEBio's own Broyden iteration nearly diverges in the
    first time step, a residual of 7e13, and accepts a state with a residual
    of 4e7, and full Newton fails; the FEBio develop reference of the valve
    was made with 1 as well, references/model_repository), 4 mm in x
    and 4 mm in y, in the plane z = 0 on either side of y = 0: the
    "anterior" strip from y = 0.2 to 4.2 and the "posterior" one from -0.2 to
    -4.2, so that their free edges are 0.4 apart, within R_out of the
    leaflet potential. Each is clamped on its other three edges
    (displacement and shell rotation). Below them, the clip of three rigid
    hex8 bodies, as in the published input: the base, 1 x 0.5 x 2.2 mm,
    between the free edges, and two arms, 1 x 0.2 x 2.2 mm, beside it, each
    with its center_of_mass declared at its lower end, where a revolute
    joint (axis x) joins it to the base. The clip starts at x = -1.5 to -0.5.

    Stage a, the published step 1: dynamic (rhoi 0, so alpha_f 1),
    twenty time steps of 0.0005 to time 0.01, Broyden with 10 updates and a
    non-symmetric stiffness, dtol 0.001 and etol 0.01, the published time
    stepper with must points on the grid. The pressure -13.3 on both strips
    on a SMOOTH curve to its full value at 0.005 (toward +z, away from the
    clip), mass damping C 2000 on the strips. The joints turn the arms open
    by 1.22173 (70 degrees) on a curve to 0.01 (penalty 5, gaptol and angtol
    1e-4, auto_penalty, as published), and the clip moves by 1 in x. Contact
    potentials as published: between the strips (kc 2, p 4, R_in 0.25,
    R_out 0.5, w_tol 0.5), and between the strips and the inner face of the
    posterior arm (kc 2 on a curve that switches it on at 0.01, R_in 0.2,
    w_tol 0.2), declared in the step. Logged: the displacement of the strip
    nodes and of the arm nodes, and the stress of the strip elements.
    """
    g = geometry
    nx, ny = g.cells
    per_strip = (nx + 1) * (ny + 1)
    anterior_nodes, anterior_elems, ga = _strip(
        "anterior", 1, 1, (g.edge, g.edge + g.strip_length), nx, ny, g.strip_width
    )
    posterior_nodes, posterior_elems, gp = _strip(
        "posterior", per_strip + 1, nx * ny + 1, (-g.edge, -g.edge - g.strip_length), nx, ny, g.strip_width
    )
    strip_nodes = {**anterior_nodes, **posterior_nodes}
    strip_elems = {**anterior_elems, **posterior_elems}
    clamped = sorted(
        g_[i, j] for g_ in (ga, gp) for (i, j) in g_ if i in (0, nx) or j == ny
    )
    node, elem = 2 * per_strip + 1, 2 * nx * ny + 1
    bodies_ = []
    for cells, size, origin in (g.base, g.arm_a, g.arm_p):
        grid = Grid(cells, size, origin=origin, first_node=node, first_elem=elem)
        node += len(grid.nodes)
        elem += len(grid.elems)
        bodies_.append(grid)
    base, arm_a, arm_p = bodies_
    hinge_a, hinge_p = g.hinge_a, g.hinge_p

    def node_rows(nodes):
        return "\n".join(f'\t\t\t<node id="{i}">{x:g},{y:g},{z:g}</node>' for i, (x, y, z) in nodes.items())

    strip_mesh = (
        f'\t\t<Nodes name="Strips">\n{node_rows(strip_nodes)}\n\t\t</Nodes>'
    )
    strip_xml = (
        '\t\t<Elements type="quad4" name="Strips">\n'
        + "\n".join(f'\t\t\t<elem id="{e}">{",".join(map(str, c))}</elem>' for e, c in strip_elems.items())
        + "\n\t\t</Elements>"
    )
    t = ",".join([f"{THICKNESS:g}"] * 4)
    thickness = (
        '\t\t<ElementData type="shell thickness" elem_set="Strips">\n'
        + "\n".join(f'\t\t\t<e lid="{k + 1}">{t}</e>' for k in range(len(strip_elems)))
        + "\n\t\t</ElementData>"
    )
    rigid = (
        '\t\t<material id="{}" name="{}" type="rigid body">\n\t\t\t<density>' + f"{density:g}" + '</density>\n'
        "\t\t\t<E>1</E>\n\t\t\t<v>0</v>{}\n\t\t</material>"
    )
    com = lambda c: f"\n\t\t\t<center_of_mass>{c[0]:g},{c[1]:g},{c[2]:g}</center_of_mass>"

    def joint(name, arm, origin, rotation):
        return (
            f'\t\t<rigid_connector name="{name}" type="rigid revolute joint">\n'
            f"\t\t\t<body_a>{arm}</body_a>\n\t\t\t<body_b>Clip-Base</body_b>\n"
            "\t\t\t<laugon>1</laugon>\n\t\t\t<tolerance>0</tolerance>\n"
            "\t\t\t<gaptol>0.0001</gaptol>\n\t\t\t<angtol>0.0001</angtol>\n"
            "\t\t\t<force_penalty>5</force_penalty>\n\t\t\t<moment_penalty>5</moment_penalty>\n"
            "\t\t\t<force_damping>0</force_damping>\n\t\t\t<moment_damping>0</moment_damping>\n"
            f"\t\t\t<joint_origin>{origin[0]:g},{origin[1]:g},{origin[2]:g}</joint_origin>\n"
            "\t\t\t<rotation_axis>1,0,0</rotation_axis>\n\t\t\t<transverse_axis>1,0,0</transverse_axis>\n"
            "\t\t\t<minaug>0</minaug>\n\t\t\t<maxaug>10</maxaug>\n"
            "\t\t\t<prescribed_rotation>1</prescribed_rotation>\n"
            f'\t\t\t<rotation lc="1">{rotation:g}</rotation>\n\t\t\t<moment>0</moment>\n'
            "\t\t\t<auto_penalty>1</auto_penalty>\n\t\t</rigid_connector>"
        )

    def fixed(name, rb, flags):
        rows = "".join(f"\n\t\t\t\t\t<{d}_dof>{int(d in flags)}</{d}_dof>" for d in ("Rx", "Ry", "Rz", "Ru", "Rv", "Rw"))
        return f'\t\t\t\t<rigid_bc name="{name}" type="rigid_fixed">\n\t\t\t\t\t<rb>{rb}</rb>{rows}\n\t\t\t\t</rigid_bc>'

    def shift(name, rb):
        return (
            f'\t\t\t\t<rigid_bc name="{name}" type="rigid_displacement">\n\t\t\t\t\t<rb>{rb}</rb>\n'
            f'\t\t\t\t\t<dof>x</dof>\n\t\t\t\t\t<value lc="5">{g.shift:g}</value>\n'
            "\t\t\t\t\t<relative>0</relative>\n\t\t\t\t</rigid_bc>"
        )

    def turn(name, rb, value):
        return (
            f'\t\t\t\t<rigid_bc name="{name}" type="rigid_rotation">\n\t\t\t\t\t<rb>{rb}</rb>\n'
            f'\t\t\t\t\t<dof>Ru</dof>\n\t\t\t\t\t<value lc="1">{value:g}</value>\n'
            "\t\t\t\t\t<relative>0</relative>\n\t\t\t\t</rigid_bc>"
        )

    def potential(name, pair, kc_lc, r_in, w_tol):
        lc = f' lc="{kc_lc}"' if kc_lc else ""
        return (
            f'\t\t\t\t<contact name="{name}" surface_pair="{pair}" type="contact potential">\n'
            f"\t\t\t\t\t<kc{lc}>2</kc>\n\t\t\t\t\t<p>4</p>\n\t\t\t\t\t<R_in>{r_in:g}</R_in>\n"
            f"\t\t\t\t\t<R_out>0.5</R_out>\n\t\t\t\t\t<R0_min>0</R0_min>\n\t\t\t\t\t<w_tol>{w_tol:g}</w_tol>\n"
            "\t\t\t\t\t<check_intersections>0</check_intersections>\n"
            "\t\t\t\t\t<integration_rule>default</integration_rule>\n\t\t\t\t</contact>"
        )

    def sticky(name, tabs=4):
        t = "\t" * tabs
        return (
            f'{t}<contact name="{name}" surface_pair="{name}" type="sticky">\n'
            f"{t}\t<laugon>PENALTY</laugon>\n{t}\t<tolerance>1e-06</tolerance>\n"
            f'{t}\t<penalty lc="9">{CLIP_STICKY:g}</penalty>\n'
            f"{t}\t<minaug>2</minaug>\n{t}\t<maxaug>20</maxaug>\n"
            f"{t}\t<search_tolerance>0.02</search_tolerance>\n"
            f"{t}\t<max_traction>0</max_traction>\n{t}\t<snap_tol>0</snap_tol>\n"
            f"{t}\t<flip_secondary>1</flip_secondary>\n"
            f"{t}\t<gap_offset>0.2</gap_offset>\n{t}</contact>"
        )

    if clip_contact not in ("published", "arms"):
        raise ValueError('clip_contact is "published" or "arms"')
    # clip_contact="arms": the published contact potential between the
    # leaflets and the inner face of the posterior arm (ContactPotential4),
    # and the same, with the same values and curve, on the inner face of the
    # anterior arm ("ContactPotential4 Anterior"): the file's own interface on
    # both arms. The published input has it on the posterior arm only.
    arm_potentials = [potential("ContactPotential4", "ContactPotential4", 4, 0.2, 0.2)] + (
        [potential("ContactPotential4 Anterior", "ContactPotential4 Anterior", 4, 0.2, 0.2)]
        if clip_contact == "arms"
        else []
    )
    stepped = grasp == "step"
    grasps = [sticky("Sticky Anterior"), sticky("Sticky Posterior")] if stepped else []

    dt, steps = 0.0005, 20
    control_xml = (
        "\t\t\t<Control>\n\t\t\t\t<analysis>DYNAMIC</analysis>\n"
        f"\t\t\t\t<time_steps>{steps}</time_steps>\n\t\t\t\t<step_size>{dt:g}</step_size>\n"
        '\t\t\t\t<time_stepper type="default">\n'
        "\t\t\t\t\t<max_retries>15</max_retries>\n\t\t\t\t\t<opt_iter>15</opt_iter>\n"
        f'\t\t\t\t\t<dtmin>{dt / 32:g}</dtmin>\n\t\t\t\t\t<dtmax lc="6">{dt:g}</dtmax>\n'
        "\t\t\t\t\t<aggressiveness>0</aggressiveness>\n\t\t\t\t\t<cutback>0.5</cutback>\n"
        "\t\t\t\t\t<dtforce>0</dtforce>\n\t\t\t\t</time_stepper>\n"
        '\t\t\t\t<solver type="solid">\n'
        "\t\t\t\t\t<symmetric_stiffness>non-symmetric</symmetric_stiffness>\n"
        "\t\t\t\t\t<lstol>0.9</lstol>\n\t\t\t\t\t<lsmin>0.01</lsmin>\n\t\t\t\t\t<lsiter>5</lsiter>\n"
        "\t\t\t\t\t<max_refs>15</max_refs>\n\t\t\t\t\t<reform_each_time_step>1</reform_each_time_step>\n"
        "\t\t\t\t\t<reform_augment>0</reform_augment>\n\t\t\t\t\t<diverge_reform>1</diverge_reform>\n"
        "\t\t\t\t\t<min_residual>1e-20</min_residual>\n\t\t\t\t\t<max_residual>0</max_residual>\n"
        "\t\t\t\t\t<dtol>0.001</dtol>\n\t\t\t\t\t<etol>0.01</etol>\n\t\t\t\t\t<rtol>0</rtol>\n"
        "\t\t\t\t\t<rhoi>0</rhoi>\n\t\t\t\t\t<alpha>1</alpha>\n\t\t\t\t\t<beta>0.25</beta>\n"
        "\t\t\t\t\t<gamma>0.5</gamma>\n"
        '\t\t\t\t\t<qn_method type="Broyden">\n\t\t\t\t\t\t<max_ups>10</max_ups>\n'
        "\t\t\t\t\t\t<max_buffer_size>0</max_buffer_size>\n\t\t\t\t\t\t<cycle_buffer>1</cycle_buffer>\n"
        "\t\t\t\t\t\t<cmax>100000</cmax>\n\t\t\t\t\t</qn_method>\n"
        "\t\t\t\t</solver>\n\t\t\t</Control>"
    )
    step1 = (
        '\t\t<step id="1" name="Step01">\n' + control_xml + "\n\t\t\t<Rigid>\n"
        + "\n".join(
            [
                fixed("Step 1 Clip Posterior - Fixed", "Clip-Posterior", ("Ry", "Rz", "Rv", "Rw")),
                fixed("Step 1 Clip Anterior - Fixed", "Clip-Anterior", ("Ry", "Rz", "Rv", "Rw")),
                fixed("Step 1 Clip Base -Fixed", "Clip-Base", ("Ry", "Rz", "Ru", "Rv", "Rw")),
                shift("Step 1 clip-posterior-x-disp", "Clip-Posterior"),
                shift("Step 1 clip-anterior-x-disp", "Clip-Anterior"),
                shift("Step 1 clip-base-x-disp", "Clip-Base"),
            ]
            + (
                []
                if joints
                else [
                    turn("Step 1 clip-anterior-turn", "Clip-Anterior", -CLIP_ROTATION),
                    turn("Step 1 clip-posterior-turn", "Clip-Posterior", CLIP_ROTATION),
                ]
            )
        )
        + "\n\t\t\t</Rigid>\n\t\t\t<Contact>\n"
        + "\n".join(arm_potentials)
        + "\n\t\t\t</Contact>\n\t\t</step>"
    )
    later = []
    if stage >= "b":
        lift = g.lift if lift is None else lift

        def lifted(name, rb):
            return (
                f'\t\t\t\t<rigid_bc name="{name}" type="rigid_displacement">\n\t\t\t\t\t<rb>{rb}</rb>\n'
                f'\t\t\t\t\t<dof>z</dof>\n\t\t\t\t\t<value lc="7">{lift:g}</value>\n'
                "\t\t\t\t\t<relative>0</relative>\n\t\t\t\t</rigid_bc>"
            )

        bodies = ("Clip-Posterior", "Clip-Anterior", "Clip-Base")

        def later_step(n, contacts=()):
            return (
                f'\t\t<step id="{n}" name="Step0{n}">\n' + control_xml + "\n\t\t\t<Loads>\n"
                '\t\t\t\t<surface_load name="Valve Pressure - Reversed" surface="leaflets" type="pressure">\n'
                f'\t\t\t\t\t<pressure lc="8">{-2 * pressure:g}</pressure>\n'
                "\t\t\t\t\t<symmetric_stiffness>1</symmetric_stiffness>\n"
                "\t\t\t\t\t<linear>0</linear>\n\t\t\t\t\t<shell_bottom>0</shell_bottom>\n\t\t\t\t</surface_load>\n"
                "\t\t\t</Loads>\n\t\t\t<Rigid>\n"
                + "\n".join(
                    [
                        fixed(f"Step {n} Clip Posterior - Fixed", "Clip-Posterior", ("Ry", "Rv", "Rw")),
                        fixed(f"Step {n} Clip Anterior - Fixed", "Clip-Anterior", ("Ry", "Rv", "Rw")),
                        fixed(f"Step {n} Clip Base -Fixed", "Clip-Base", ("Ry", "Ru", "Rv", "Rw")),
                    ]
                    + [shift(f"Step {n} {rb.lower()}-x-disp", rb) for rb in bodies]
                    + [lifted(f"Step {n} {rb.lower()}-z-disp", rb) for rb in bodies]
                    + (
                        []
                        if joints
                        else [
                            turn(f"Step {n} clip-anterior-turn", "Clip-Anterior", -CLIP_ROTATION),
                            turn(f"Step {n} clip-posterior-turn", "Clip-Posterior", CLIP_ROTATION),
                        ]
                    )
                )
                + "\n\t\t\t</Rigid>\n\t\t\t<Contact>\n"
                + "\n".join([*arm_potentials, *contacts])
                + "\n\t\t\t</Contact>\n\t\t</step>"
            )

        later.append(later_step(2))
        if stage >= "c":
            later.append(later_step(3, grasps))
        if stage >= "d":
            # Step 4: each component that step 3 fixed or prescribed is let go
            # by a TARGET force or moment that goes from its reaction to zero
            # over the step; the arms are locked to the base.
            held = {
                "Clip-Posterior": ("Rx", "Ry", "Rz", "Rv", "Rw") + (() if joints else ("Ru",)),
                "Clip-Anterior": ("Rx", "Ry", "Rz", "Rv", "Rw") + (() if joints else ("Ru",)),
                "Clip-Base": ("Rx", "Ry", "Rz", "Ru", "Rv", "Rw"),
            }
            release = [
                f'\t\t\t\t<rigid_load name="Step 4 {rb.lower()} {d}" type="{"rigid_force" if d in ("Rx", "Ry", "Rz") else "rigid_moment"}">\n'
                f"\t\t\t\t\t<rb>{rb}</rb>\n\t\t\t\t\t<dof>{d}</dof>\n\t\t\t\t\t<value>0</value>\n"
                "\t\t\t\t\t<load_type>TARGET</load_type>\n\t\t\t\t\t<relative>0</relative>\n\t\t\t\t</rigid_load>"
                for rb, dofs in held.items()
                for d in dofs
            ]

            def lock(name, arm, origin):
                return (
                    f'\t\t\t\t<rigid_connector name="{name}" type="rigid lock">\n'
                    f"\t\t\t\t\t<body_a>{arm}</body_a>\n\t\t\t\t\t<body_b>Clip-Base</body_b>\n"
                    "\t\t\t\t\t<laugon>1</laugon>\n\t\t\t\t\t<tolerance>0</tolerance>\n"
                    "\t\t\t\t\t<gaptol>0.0001</gaptol>\n\t\t\t\t\t<angtol>0.0001</angtol>\n"
                    f"\t\t\t\t\t<force_penalty>{CLIP_LOCK:g}</force_penalty>\n"
                    f"\t\t\t\t\t<moment_penalty>{CLIP_LOCK:g}</moment_penalty>\n"
                    f"\t\t\t\t\t<joint_origin>{origin[0]:g},{origin[1]:g},{origin[2]:g}</joint_origin>\n"
                    "\t\t\t\t\t<first_axis>1,0,0</first_axis>\n\t\t\t\t\t<second_axis>0,1,0</second_axis>\n"
                    "\t\t\t\t\t<minaug>0</minaug>\n\t\t\t\t\t<maxaug>10</maxaug>\n"
                    "\t\t\t\t\t<auto_penalty>1</auto_penalty>\n\t\t\t\t</rigid_connector>"
                )

            later.append(
                '\t\t<step id="4" name="Step04">\n' + control_xml + "\n\t\t\t<Loads>\n"
                '\t\t\t\t<surface_load name="Valve Pressure - Reversed" surface="leaflets" type="pressure">\n'
                f'\t\t\t\t\t<pressure lc="10">{-2 * pressure:g}</pressure>\n'
                "\t\t\t\t\t<symmetric_stiffness>1</symmetric_stiffness>\n"
                "\t\t\t\t\t<linear>0</linear>\n\t\t\t\t\t<shell_bottom>0</shell_bottom>\n\t\t\t\t</surface_load>\n"
                "\t\t\t</Loads>\n\t\t\t<Rigid>\n"
                + "\n".join(
                    release
                    + [lock("Lock Anterior", "Clip-Anterior", hinge_a), lock("Lock Posterior", "Clip-Posterior", hinge_p)]
                )
                + "\n\t\t\t</Rigid>\n\t\t\t<Contact>\n"
                + "\n".join(
                    [
                        *arm_potentials,
                        *grasps,
                    ]
                )
                + "\n\t\t\t</Contact>\n\t\t</step>"
            )
    stage_curves = (
        [
            load_curve(7, [(0.01, 0), (0.02, 1)]),
            load_curve(8, [(0.01, 0), (0.015, 1)], interpolate="SMOOTH"),
        ]
        if stage >= "b"
        else []
    ) + ([load_curve(9, [(0.02, 0), (0.021, 1)])] if stage >= "c" else []) + (
        [load_curve(10, [(0.03, 1), (0.035, 0)], interpolate="SMOOTH")] if stage >= "d" else []
    )
    # The arms open by 0.01 and stay open; from stage c they close again in
    # step 3 (the published curve closes them from 0.04 to 0.05).
    if stage < "c":
        opening = [(0, 0), (0.01, 1), (0.03, 1), (0.04, 1), (0.05, 0)]
    else:
        opening = [(0, 0), (0.01, 1), (0.02, 1), (0.03, 0)]
    # The inner face of the posterior arm (toward y = 0), which turns up to
    # face the strips when the arm opens.
    arm_p_inner = arm_p.face_quads(1, 1)
    # From stage c, the sticky grasps: each arm's inner face (primary) on its
    # strip (secondary), as in the published input.
    grasp = (
        [
            surface("arm_a_inner", arm_a.face_quads(1, 0)),
            '\t\t<SurfacePair name="Sticky Anterior">\n\t\t\t<primary>arm_a_inner</primary>\n'
            "\t\t\t<secondary>anterior</secondary>\n\t\t</SurfacePair>",
            '\t\t<SurfacePair name="Sticky Posterior">\n\t\t\t<primary>arm_p_inner</primary>\n'
            "\t\t\t<secondary>posterior</secondary>\n\t\t</SurfacePair>",
        ]
        if stage >= "c"
        else []
    )
    # self_contact: each strip's surface in contact with itself, with the
    # values of the folded leaflet of vl_fold_truss_chords (generate_trusses.py),
    # beside the strip-to-strip potential: the leaflet self-contact of the
    # valve models.
    selves = (
        [
            '\t\t<SurfacePair name="Self Anterior">\n\t\t\t<primary>anterior</primary>\n'
            "\t\t\t<secondary>anterior</secondary>\n\t\t</SurfacePair>",
            '\t\t<SurfacePair name="Self Posterior">\n\t\t\t<primary>posterior</primary>\n'
            "\t\t\t<secondary>posterior</secondary>\n\t\t</SurfacePair>",
        ]
        if self_contact
        else []
    )
    self_contacts = [
        f'\t\t<contact name="{name}" surface_pair="{name}" type="contact potential">\n'
        "\t\t\t<kc>2</kc>\n\t\t\t<p>4</p>\n\t\t\t<R_in>0.2</R_in>\n"
        "\t\t\t<R_out>0.5</R_out>\n\t\t\t<R0_min>0</R0_min>\n\t\t\t<w_tol>0.6</w_tol>\n\t\t</contact>"
        for name in (("Self Anterior", "Self Posterior") if self_contact else ())
    ]
    # chords: linear trusses (the material and area of the network of
    # vl_fold_truss_chords: 150 MPa, 0.4 mm^2) from two nodes of each strip's
    # free edge, beside the clip, to one fixed papillary tip per strip below
    # the clip. FEBio has no contact of trusses, so the chords are placed
    # where they do not cross the clip at any time: from the two free-edge
    # nodes next to the clamped end at +x (the clip stays on the -x side of
    # them), to a tip below them, outside the strip's edge in y.
    tip_nodes, chord_elems = [], []
    if chords:
        held = (nx - 2, nx - 1)
        tip_x = g.strip_width * (sum(held) / 2 / nx - 0.5)
        tip_y = 2 * g.edge + g.strip_length / 4
        tip_z = min(c[2][2] for c in (g.base, g.arm_a, g.arm_p)) - g.strip_length / 2
        for k, (grid, side) in enumerate(((ga, 1.0), (gp, -1.0))):
            tip = node + k
            tip_nodes.append((tip, (tip_x, side * tip_y, tip_z)))
            for i in held:
                chord_elems.append((elem + len(chord_elems), grid[i, 0], tip))
    chord_mesh = (
        [
            '\t\t<Nodes name="Papillary">\n'
            + "\n".join(f'\t\t\t<node id="{i}">{x:g},{y:g},{z:g}</node>' for i, (x, y, z) in tip_nodes)
            + "\n\t\t</Nodes>",
            '\t\t<Elements type="line2" name="Chords">\n'
            + "\n".join(f'\t\t\t<elem id="{e}">{a},{b}</elem>' for e, a, b in chord_elems)
            + "\n\t\t</Elements>",
            nodeset("papillary", [i for i, _ in tip_nodes]),
        ]
        if chords
        else []
    )
    return deck(
        inspect.cleandoc(mini_clip.__doc__)
        + "".join(
            "\n\n" + inspect.cleandoc(MINI_CLIP_STAGES[k + ("" if stepped or k == "b" else " model")])
            for k in ("b", "c", "d")
            if k <= stage
        )
        + ("" if density == CLIP_DENSITY else "\n\n" + inspect.cleandoc(MINI_CLIP_DENSITY.format(density=density)))
        + ("\n\n" + inspect.cleandoc(note) if note else ""),
        [
            section(
                "Material",
                material_xml(1, "Valve", "lee_sacks", {"tangent_scale": 1}),
                rigid.format(2, "Clip-Posterior", com(hinge_p)),
                rigid.format(3, "Clip-Anterior", com(hinge_a)),
                rigid.format(4, "Clip-Base", ""),
                *([material_xml(5, "Chord", "chord_truss", {"E": 150000})] if chords else []),
            ),
            section(
                "Mesh",
                strip_mesh,
                base.nodes_xml("Base"),
                arm_a.nodes_xml("ArmA"),
                arm_p.nodes_xml("ArmP"),
                strip_xml,
                base.elems_xml("Base"),
                arm_a.elems_xml("ArmA"),
                arm_p.elems_xml("ArmP"),
                *chord_mesh,
                nodeset("clamped", clamped),
                nodeset("strip_nodes", list(strip_nodes)),
                nodeset("arm_nodes", list(arm_a.nodes) + list(arm_p.nodes)),
                surface("leaflets", list(strip_elems.values())),
                surface("anterior", list(anterior_elems.values())),
                surface("posterior", list(posterior_elems.values())),
                surface("arm_p_inner", arm_p_inner),
                '\t\t<SurfacePair name="ContactPotential - Leaflets">\n\t\t\t<primary>anterior</primary>\n'
                "\t\t\t<secondary>posterior</secondary>\n\t\t</SurfacePair>",
                '\t\t<SurfacePair name="ContactPotential4">\n\t\t\t<primary>leaflets</primary>\n'
                "\t\t\t<secondary>arm_p_inner</secondary>\n\t\t</SurfacePair>",
                *grasp,
                *(
                    [
                        surface("arm_a_inner", arm_a.face_quads(1, 0)),
                        '\t\t<SurfacePair name="ContactPotential4 Anterior">\n\t\t\t<primary>leaflets</primary>\n'
                        "\t\t\t<secondary>arm_a_inner</secondary>\n\t\t</SurfacePair>",
                    ]
                    if clip_contact == "arms" and stage < "c"
                    else []
                ),
                *(
                    [
                        '\t\t<SurfacePair name="ContactPotential4 Anterior">\n\t\t\t<primary>leaflets</primary>\n'
                        "\t\t\t<secondary>arm_a_inner</secondary>\n\t\t</SurfacePair>",
                    ]
                    if clip_contact == "arms" and stage >= "c"
                    else []
                ),
                *selves,
            ),
            section(
                "MeshDomains",
                '\t\t<ShellDomain name="Strips" mat="Valve" type="elastic-shell">\n'
                "\t\t\t<shell_thickness>0</shell_thickness>\n"
                "\t\t\t<shell_normal_nodal>1</shell_normal_nodal>\n\t\t</ShellDomain>",
                '\t\t<SolidDomain name="Base" mat="Clip-Base"/>',
                '\t\t<SolidDomain name="ArmP" mat="Clip-Posterior"/>',
                '\t\t<SolidDomain name="ArmA" mat="Clip-Anterior"/>',
                *(
                    [
                        '\t\t<BeamDomain name="Chords" mat="Chord" type="linear-truss">\n'
                        "\t\t\t<cross_sectional_area>0.4</cross_sectional_area>\n\t\t</BeamDomain>"
                    ]
                    if chords
                    else []
                ),
            ),
            section("MeshData", thickness),
            section(
                "Boundary",
                '\t\t<bc name="clamp" node_set="clamped" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
                '\t\t<bc name="clamp_rotation" node_set="clamped" type="zero shell displacement">\n'
                "\t\t\t<sx_dof>1</sx_dof><sy_dof>1</sy_dof><sz_dof>1</sz_dof>\n\t\t</bc>",
                *(
                    [
                        '\t\t<bc name="papillary" node_set="papillary" type="zero displacement">\n'
                        "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>"
                    ]
                    if chords
                    else []
                ),
            ),
            section(
                "Rigid",
                joint("Revolute Anterior", "Clip-Anterior", hinge_a, CLIP_ROTATION),
                joint("Revolute Posterior", "Clip-Posterior", hinge_p, -CLIP_ROTATION),
            )
            if joints
            else "",
            section(
                "Loads",
                '\t\t<surface_load name="Valve Pressure - Initial" surface="leaflets" type="pressure">\n'
                f'\t\t\t<pressure lc="2">{pressure:g}</pressure>\n'
                "\t\t\t<symmetric_stiffness>1</symmetric_stiffness>\n"
                "\t\t\t<linear>0</linear>\n\t\t\t<shell_bottom>0</shell_bottom>\n\t\t</surface_load>",
                f'\t\t<body_load elem_set="Strips" type="mass damping">\n\t\t\t<C lc="3">{CLIP_DAMPING:g}</C>\n'
                "\t\t</body_load>",
                *(
                    [
                        f'\t\t<body_load elem_set="Chords" type="mass damping">\n\t\t\t<C lc="3">{CLIP_DAMPING:g}</C>\n'
                        "\t\t</body_load>"
                    ]
                    if chords
                    else []
                ),
            ),
            section(
                "Contact",
                '\t\t<contact name="ContactPotential - Leaflets" surface_pair="ContactPotential - Leaflets" '
                'type="contact potential">\n\t\t\t<kc>2</kc>\n\t\t\t<p>4</p>\n\t\t\t<R_in>0.25</R_in>\n'
                "\t\t\t<R_out>0.5</R_out>\n\t\t\t<R0_min>0</R0_min>\n\t\t\t<w_tol>0.5</w_tol>\n"
                "\t\t\t<check_intersections>0</check_intersections>\n"
                "\t\t\t<integration_rule>default</integration_rule>\n\t\t</contact>",
                *([sticky("Sticky Anterior", 2), sticky("Sticky Posterior", 2)] if stage >= "c" and not stepped else []),
                *self_contacts,
            ),
            section("Step", step1, *later),
            section(
                "LoadData",
                load_curve(1, opening),
                load_curve(2, [(0, 0), (0.005, 1)], interpolate="SMOOTH"),
                load_curve(3, [(0, 1), (0.05, 1)]),
                load_curve(4, [(0, 0), (0.0099, 0), (0.01, 1)]),
                load_curve(5, [(0, 0), (0.01, 1)]),
                must_points(6, steps * (1 + len(later)), dt),
                *stage_curves,
            ),
            output(
                '<node_data data="ux;uy;uz" delim="," node_set="strip_nodes"/>',
                '<node_data data="ux;uy;uz" delim="," node_set="arm_nodes"/>',
                f'<element_data data="{S_VARS}" delim="," elem_set="Strips"/>',
                *([f'<element_data data="{S_VARS}" delim="," elem_set="Chords"/>'] if chords else []),
            ),
        ],
    )


#: What the valve-sized clip adds to the input's comment (`mc_clip_valve`).
VALVE_CLIP_NOTE = """
The valve-sized clip (Handoff AA, rung 2): the same procedure with the clip
at the size of the MitraClip G4 NT as the parts of Dilation_Mitral.feb have
it (arms 4.04 x 2.17 x 11 mm, joints 1.55 mm off the midplane, base 4.2 x
5.18 x 6.05 mm; the SlicerHeart model of that size is 4 x 2 x 11 and 4 x 5
x 6), its tips 1 mm below the strips, moved 2 mm in x in step 1 (the
published move) and 5 mm toward the strips in step 2. The strips are 12 x
12 mm in cells of 0.5 mm, the median edge of the valve's leaflets. Pressure,
damping, contact, joint, sticky and lock values are those of the mini clip
(the published ones); the clip has density 0.01, as `mc_clip_d`. There is
no FEBio reference: FEBio does not pass the strips' contact at kc 2 (Handoff
T), and this input is for this code's own runs with the smooth contact
form. The published contact acts on the inner face of the posterior arm
only, so the anterior strip passes into the anterior arm.
"""


def valve_clip(stage="d", clip_contact="published"):
    """The valve-sized clip through `stage`, grasps of the model."""
    return mini_clip(
        stage, grasp="model" if stage >= "c" else "step", density=0.01, geometry=G4NT, clip_contact=clip_contact,
        note=VALVE_CLIP_NOTE,
    )  # fmt: skip


#: What the clip with chords and self-contact adds to the input's comment.
CHORDS_CLIP_NOTE = """
With chords and self-contact (Handoff AA, rung 2b): each strip's surface is
in contact with itself (kc 2, p 4, R_in 0.2, R_out 0.5, w_tol 0.6, the
folded leaflet of vl_fold_truss_chords), beside the strip-to-strip
potential, and two chords hold each strip's free edge: linear trusses of
150 MPa and 0.4 mm^2 (the network of vl_fold_truss_chords) from its two
free-edge nodes next to the clamped end at +x to a fixed papillary tip below
the clip, damped as the strips. The chords stay on the +x side of the clip
at all times, since FEBio has no contact of trusses. The clip has density
0.01, as `mc_clip_d`. No FEBio reference: this input is for this code's own
runs with the smooth contact form.
"""


def chords_clip(stage="d", geometry=MINI, clip_contact="published"):
    """The mini clip (or another geometry) with chords and self-contact."""
    return mini_clip(
        stage, grasp="model" if stage >= "c" else "step", density=0.01, geometry=geometry,
        clip_contact=clip_contact, self_contact=True, chords=True, note=CHORDS_CLIP_NOTE,
    )  # fmt: skip


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    return {
        "cp_strip_moved_block": (
            strip_moved_block(), 2, ["contact potential", "rigid body", "rigid_displacement", "rigid_rotation",
                                     "elastic-shell"]),  # fmt: skip
        "cp_strip_joined_block": (
            strip_joined_block(), 2, ["contact potential", "rigid body", "rigid_displacement",
                                                "rigid revolute joint", "elastic-shell"]),  # fmt: skip
        **{
            name: (rigid_lock(*form), 2, ["rigid lock", "rigid_connector", "rigid_rotation", "rigid_moment TARGET"])
            for name, form in LOCK_FORMS.items()
        },
        "mc_clip_a_turned": (
            mini_clip("a", joints=False), 2, ["contact potential", "rigid_rotation", "mass damping", "elastic-shell",
                                              "dynamic", "rigid_displacement"]),  # fmt: skip
        "mc_clip_a": (
            mini_clip("a"), 2, ["contact potential", "rigid revolute joint", "mass damping", "elastic-shell",
                                "dynamic", "rigid_displacement"]),  # fmt: skip
        "mc_clip_b_turned": (
            mini_clip("b", joints=False), 2, ["contact potential", "rigid_rotation", "mass damping", "elastic-shell",
                                              "dynamic", "rigid_displacement", "multiple steps"]),  # fmt: skip
        "mc_clip_b": (
            mini_clip("b"), 2, ["contact potential", "rigid revolute joint", "mass damping", "elastic-shell",
                                "dynamic", "rigid_displacement", "multiple steps"]),  # fmt: skip
        "mc_clip_c_turned": (
            mini_clip("c", joints=False), 2, ["contact potential", "sticky", "rigid_rotation", "mass damping",
                                              "elastic-shell", "dynamic", "rigid_displacement",
                                              "multiple steps"]),  # fmt: skip
        "mc_clip_c": (
            mini_clip("c"), 2, ["contact potential", "sticky", "rigid revolute joint", "mass damping",
                                "elastic-shell", "dynamic", "rigid_displacement", "multiple steps"]),  # fmt: skip
        "mc_clip_chords": (
            chords_clip("d"), 2, ["contact potential", "self-contact", "linear truss", "sticky",
                                  "rigid revolute joint", "rigid lock", "rigid_force TARGET", "rigid_moment TARGET",
                                  "mass damping", "elastic-shell", "dynamic", "rigid_displacement",
                                  "multiple steps"]),  # fmt: skip
        "mc_clip_valve_b": (
            valve_clip("b"), 2, ["contact potential", "rigid revolute joint", "mass damping", "elastic-shell",
                                 "dynamic", "rigid_displacement", "multiple steps"]),  # fmt: skip
        "mc_clip_d": (
            mini_clip("d", grasp="model", density=0.01), 2, ["contact potential", "sticky", "rigid revolute joint",
                                                             "rigid lock", "rigid_force TARGET", "rigid_moment TARGET",
                                                             "mass damping", "elastic-shell", "dynamic",
                                                             "rigid_displacement", "multiple steps"]),  # fmt: skip
    }
