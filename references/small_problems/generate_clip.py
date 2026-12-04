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
"""

from __future__ import annotations

import inspect
import math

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


def strip_moved_block(pressure=STRIP_PRESSURE, kc=STRIP_KC):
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
    center = (7.0, 1.0, -1.3)
    nodes_xml, elements_xml = sheet.mesh_xml("Strip").split("\n\t\t<Elements", 1)
    t = ",".join([f"{THICKNESS:g}"] * 4)
    thickness = (
        '\t\t<ElementData type="shell thickness" elem_set="Strip">\n'
        + "\n".join(f'\t\t\t<e lid="{i}">{t}</e>' for i in sheet.elems)
        + "\n\t\t</ElementData>"
    )
    fixed = "".join(f"\t\t\t<R{c}_dof>{int(c not in 'zu')}</R{c}_dof>\n" for c in "xyzuvw")
    return deck(
        inspect.cleandoc(strip_moved_block.__doc__),
        [
            stepped_control(20, 0.05, 4, extra="\t\t\t<reform_each_time_step>1</reform_each_time_step>\n"),
            section(
                "Material",
                material_xml(1, "m", "lee_sacks"),
                '\t\t<material id="2" name="block" type="rigid body">\n'
                "\t\t\t<density>1</density>\n\t\t\t<E>1</E>\n\t\t\t<v>0</v>\n"
                f"\t\t\t<center_of_mass>{center[0]:g},{center[1]:g},{center[2]:g}</center_of_mass>\n\t\t</material>",
            ),
            section(
                "Mesh",
                nodes_xml,
                block.nodes_xml("Object2"),
                "\t\t<Elements" + elements_xml,
                block.elems_xml("Block"),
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
                '\t\t<SolidDomain name="Block" mat="block"/>',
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
                f'\t\t<rigid_bc name="hold" type="rigid_fixed">\n\t\t\t<rb>block</rb>\n{fixed}\t\t</rigid_bc>',
                '\t\t<rigid_bc name="lift" type="rigid_displacement">\n\t\t\t<rb>block</rb>\n\t\t\t<dof>z</dof>\n'
                '\t\t\t<value lc="1">1</value>\n\t\t\t<relative>0</relative>\n\t\t</rigid_bc>',
                '\t\t<rigid_bc name="turn" type="rigid_rotation">\n\t\t\t<rb>block</rb>\n\t\t\t<dof>Ru</dof>\n'
                '\t\t\t<value lc="2">1</value>\n\t\t\t<relative>0</relative>\n\t\t</rigid_bc>',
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


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    return {
        "cp_strip_moved_block": (
            strip_moved_block(), 2, ["contact potential", "rigid body", "rigid_displacement", "rigid_rotation",
                                     "elastic-shell"]),  # fmt: skip
        **{
            name: (rigid_lock(*form), 2, ["rigid lock", "rigid_connector", "rigid_rotation", "rigid_moment TARGET"])
            for name, form in LOCK_FORMS.items()
        },
    }
