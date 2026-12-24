"""Small inputs for the slide-line: a secondary line of beams, and a slide-line declared in a step.

The secondary line of FEBio's `slide-line` is an Edge, and the segments of
the Edge can be those of a `linear-beam` part: a curve that is a part of its
own, with no other element at its nodes. FESlideLineConstraint puts the
force on the displacements of the two segment nodes and none on their
rotations. FEBio's test suite has no problem with a slide-line.

    sl_beam_target         a clamped shell patch whose free edge is drawn to
                           a curve of eight free beams, dynamic. The beams
                           are held by nothing: their mass holds the curve
                           (density and section constants 1, as some inputs
                           write a target curve)
    sl_beam_target_soft    the same with half the penalty
    sl_beam_target_stiff   the same with ten times the penalty
    sl_beam_target_nonsym  the same input stored non-symmetric: the
                           stiffness of FEBio's beam is not symmetric
    sl_beam_static         static, the two ends of the curve held in
                           displacement and rotation: the force on the beams
                           is seen in their deflection, with no inertia

A slide-line in the Constraints section of a step is activated when the step
starts (FESlideLineConstraint::Activate, which projects the points) and
deactivated when it ends (FEAnalysis::Deactivate). Two static steps of
`sl_moving_curve` with a small load on the free edge that stays:

    sl_two_steps_second    free in step 1, drawn to the curve in step 2, from
                           the deformed state step 1 ends in
    sl_al_two_steps        the same by augmented Lagrangian (`laugon` 1,
                           `tolerance` 0.01)
    sl_two_steps_first     drawn to the curve in step 1 and let go in step 2
"""

from __future__ import annotations

import inspect
import math
import re

#: The penalty of `sl_beam_target`, N/mm^2, at the end of its load curve.
PENALTY = 100


def beam_curve_patch(note: str, static: bool = False, penalty: float = PENALTY, symmetric: bool = True) -> str:
    """The input text of one case."""
    from generate import (
        S_VARS,
        THICKNESS,
        Sheet,
        control,
        deck,
        load_curve,
        material_xml,
        nodeset,
        output,
        section,
    )

    n, m = 6, 8
    sheet = Sheet((n, n), lambda u, v: (10 * u, 10 * v, 0.0))
    clamped = sheet.edge(lambda i, j: j == 0)
    free = [sheet.nid(i, n) for i in range(n + 1)]
    first = (n + 1) ** 2 + 1
    curve = list(range(first, first + m + 1))

    def point(s):
        # The curve of sl_fixed_curve: beyond the free edge, above the plane
        # and shorter than the edge, whose end nodes project onto its ends.
        return 0.8 + 8.0 * s, 10.6 + 0.5 * math.sin(math.pi * s), 0.6 + 0.9 * math.sin(math.pi * s) + 0.3 * s

    curve_nodes = "\n".join(
        '\t\t\t<node id="{}">{:.17g},{:.17g},{:.17g}</node>'.format(i, *point(k / m)) for k, i in enumerate(curve)
    )
    segments = list(zip(curve[:-1], curve[1:]))
    beams = "\n".join(f'\t\t\t<elem id="{n * n + 1 + k}">{a},{b}</elem>' for k, (a, b) in enumerate(segments))
    nodes_xml, elements_xml = sheet.mesh_xml("Leaflet").split("\n\t\t<Elements", 1)

    def edge(name, pairs):
        rows = "\n".join(f'\t\t\t<line2 id="{k}">{a},{b}</line2>' for k, (a, b) in enumerate(pairs, start=1))
        return f'\t\t<Edge name="{name}">\n{rows}\n\t\t</Edge>'

    # Dynamic: the constants of a target curve that only has to stay in place.
    # Static: a section with which the curve bends by a few percent of its length.
    E, G, A, inertia = (1000, 400, 1, 0.1) if static else (1, 1, 1, 1)
    beam_material = (
        '\t\t<material id="2" name="curve" type="linear-beam">\n\t\t\t<density>1</density>\n'
        f"\t\t\t<E>{E}</E>\n\t\t\t<G>{G}</G>\n\t\t\t<A>{A}</A>\n\t\t\t<A1>{A}</A1>\n\t\t\t<A2>{A}</A2>\n"
        f"\t\t\t<I1>{inertia}</I1>\n\t\t\t<I2>{inertia}</I2>\n\t\t</material>"
    )
    thickness = "\n".join(
        f'\t\t\t<e lid="{i}">{",".join([f"{THICKNESS:g}"] * 4)}</e>' for i in range(1, n * n + 1)
    )

    def fix(name, node_set, kind, dofs):
        rows = "".join(f"<{d}_dof>1</{d}_dof>" for d in dofs)
        return f'\t\t<bc name="{name}" node_set="{node_set}" type="{kind}">\n\t\t\t{rows}\n\t\t</bc>'

    boundary = [
        fix("clamp", "clamped", "zero displacement", ("x", "y", "z")),
        fix("clamp_shell", "clamped", "zero shell displacement", ("sx", "sy", "sz")),
    ]
    if static:
        run = control(steps=10, dt=0.1)
        end = 1.0
        boundary += [
            fix("ends", "ends", "zero displacement", ("x", "y", "z")),
            fix("ends_turn", "ends", "zero rotation", ("u", "v", "w")),
        ]
    else:
        # The time integration of the public shape-enforcement inputs.
        run = control(
            "DYNAMIC",
            steps=20,
            dt=5e-4,
            extra="\t\t\t<rhoi>-2</rhoi>\n\t\t\t<alpha>1</alpha>\n\t\t\t<beta>0.25</beta>\n\t\t\t<gamma>0.5</gamma>\n",
        )
        end = 0.01
    if not symmetric:
        run = run.replace(">symmetric</symmetric_stiffness>", ">non-symmetric</symmetric_stiffness>")
    return deck(
        inspect.cleandoc(__doc__) + f"\n\nThis input: {note}",
        [
            run,
            section("Material", material_xml(1, "m", "lee_sacks"), beam_material),
            section(
                "Mesh",
                nodes_xml,
                f'\t\t<Nodes name="Object2">\n{curve_nodes}\n\t\t</Nodes>',
                "\t\t<Elements" + elements_xml,
                f'\t\t<Elements type="line2" name="Curve">\n{beams}\n\t\t</Elements>',
                edge("free_edge", list(zip(free[:-1], free[1:]))),
                edge("target_curve", segments),
                nodeset("clamped", clamped),
                nodeset("ends", (curve[0], curve[-1])),
            ),
            section(
                "MeshDomains",
                '\t\t<ShellDomain name="Leaflet" mat="m" type="elastic-shell">\n'
                "\t\t\t<shell_thickness>0</shell_thickness>\n"
                "\t\t\t<shell_normal_nodal>1</shell_normal_nodal>\n\t\t</ShellDomain>",
                '\t\t<BeamDomain name="Curve" mat="curve" type="linear-beam"/>',
            ),
            section(
                "MeshData",
                f'\t\t<ElementData type="shell thickness" elem_set="Leaflet">\n{thickness}\n\t\t</ElementData>',
            ),
            section("Boundary", *boundary),
            # On the shells only: FEBio 4.13.0 ends on mass damping of a beam part.
            ""
            if static
            else section("Loads", '\t\t<body_load elem_set="Leaflet" type="mass damping">\n\t\t\t<C>2000</C>\n\t\t</body_load>'),
            section(
                "Constraints",
                '\t\t<constraint name="free_edge_to_curve" type="slide-line">\n'
                "\t\t\t<laugon>PENALTY</laugon>\n\t\t\t<tolerance>0</tolerance>\n"
                f'\t\t\t<penalty lc="1">{4 if static else penalty:g}</penalty>\n'
                "\t\t\t<gaptol>0</gaptol>\n\t\t\t<minaug>0</minaug>\n\t\t\t<maxaug>10</maxaug>\n"
                "\t\t\t<seg_up>0</seg_up>\n"
                "\t\t\t<primary>free_edge</primary>\n\t\t\t<secondary>target_curve</secondary>\n"
                "\t\t</constraint>",
            ),
            section("LoadData", load_curve(1, [(0, 0), (end, 1)])),
            output(
                '<node_data data="ux;uy;uz" delim=","/>',
                f'<element_data data="{S_VARS}" delim="," elem_set="Leaflet"/>',
            ),
        ],
    )


def two_steps(note: str, constrained: int, augmented: bool = False) -> str:
    """`sl_moving_curve` in two steps, its slide-line declared in step `constrained` (1 or 2)."""
    from generate import section, slide_line_moving_curve

    text = slide_line_moving_curve()

    def take(tag):
        nonlocal text
        (block,) = re.findall(rf"\t<{tag}>.*?</{tag}>\n", text, re.S)
        text = text.replace(block, "")
        return block

    run = take("Control").replace("<time_steps>10<", "<time_steps>5<")
    constraint = take("Constraints")
    if augmented:
        constraint = constraint.replace("<laugon>PENALTY<", "<laugon>1<").replace("<tolerance>0<", "<tolerance>0.01<")
    steps = "\n".join(
        f'\t\t<step id="{i}" name="Step{i}">\n{run}{constraint if i == constrained else ""}\t\t</step>' for i in (1, 2)
    )
    (edge,) = re.findall(r'<Edge name="free_edge">.*?</Edge>', text, re.S)
    free = sorted({int(n) for pair in re.findall(r">(\d+,\d+)<", edge) for n in pair.split(",")})
    load = section(
        "Loads",
        '\t\t<nodal_load name="lift" node_set="free_nodes" type="nodal_load">\n\t\t\t<dof>z</dof>\n'
        '\t\t\t<scale lc="2">0.02</scale>\n\t\t\t<relative>0</relative>\n\t\t</nodal_load>',
    )
    text = text.replace(
        "\t</Mesh>", f'\t\t<NodeSet name="free_nodes">{",".join(map(str, free))}</NodeSet>\n\t</Mesh>', 1
    )
    text = text.replace("\t<LoadData>\n", f"{load}\n" + section("Step", steps) + "\n\t<LoadData>\n", 1)
    # The penalty rises over the step that has the constraint; the load over step 1.
    start = 0 if constrained == 1 else 0.5
    text = re.sub(r"<pt>[^<]*</pt>\s*<pt>[^<]*</pt>", f"<pt>{start:g},0</pt>\n\t\t\t\t<pt>{start + 0.5:g},1</pt>", text)
    curve = re.search(r'\t\t<load_controller id="1".*?</load_controller>\n', text, re.S).group(0)
    second = re.sub(r"<pt>[\d.]+,0</pt>", "<pt>0,0</pt>", curve.replace('id="1"', 'id="2"'))
    second = re.sub(r"<pt>[\d.]+,1</pt>", "<pt>0.5,1</pt>", second)
    text = text.replace(curve, curve + second, 1)
    head, rest = text.split("<!--\n", 1)
    _, rest = rest.split("\n\nGenerated by", 1)
    return f"{head}<!--\n{inspect.cleandoc(__doc__)}\n\nThis input: {note}\n\nGenerated by{rest}"


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    tags = ["slide-line", "linear-beam", "Edge", "elastic-shell"]
    dynamic = [*tags, "dynamic", "mass damping"]
    make = beam_curve_patch
    return {
        "sl_beam_target": (make("sl_beam_target"), 2, dynamic),
        "sl_beam_target_soft": (make("sl_beam_target_soft", penalty=PENALTY / 2), 2, dynamic),
        "sl_beam_target_stiff": (make("sl_beam_target_stiff", penalty=10 * PENALTY), 2, dynamic),
        "sl_beam_target_nonsym": (make("sl_beam_target_nonsym", symmetric=False), 2, [*dynamic, "non-symmetric"]),
        "sl_beam_static": (make("sl_beam_static", static=True), 2, tags),
        "sl_two_steps_second": (two_steps("sl_two_steps_second", 2), 2, ["slide-line", "several steps", "Edge"]),
        "sl_al_two_steps": (
            two_steps("sl_al_two_steps", 2, augmented=True), 2, ["slide-line", "several steps", "augmented Lagrangian"]),  # fmt: skip
        "sl_two_steps_first": (two_steps("sl_two_steps_first", 1), 2, ["slide-line", "several steps", "Edge", "release"]),
    }
