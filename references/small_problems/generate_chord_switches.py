"""Small FEBio inputs for chord switches: a load curve on a chord's stiffness
(Handoff AG, piece AG2, December 2026).

Kept apart from generate.py, which calls it (`generate.py` writes every input
and the index). In FEBio a load curve on a material parameter multiplies it:
the value is set at the time of each time step (FESolver::InitStep), so a
curve that goes to zero and back cuts a chord and restores it. Cases:

    cs_truss_cut          a "linear truss" whose E follows a linear curve
                          to zero and back, beside one that holds the node
    cs_truss_cut_step     the same with a STEP curve
    cs_spring_cut         a "nonlinear spring" whose scale follows a STEP
                          curve to zero and back
    cs_linear_springs     a "linear spring" and a "tension-only linear
                          spring", each with a curve on E that weakens it
                          and restores it (FEBio refuses E = 0 for these two)
    cs_spring_math        a "nonlinear spring" with a `math` force function
"""

from __future__ import annotations

import inspect

from generate import Grid, control, deck, load_curve, material_xml, nodeset, section

#: The node held by the chords, between two fixed anchors on the x axis, and
#: off the axis so that the chords turn as it moves (mm).
ANCHORS = ((0.0, 0.0, 0.0), (20.0, 0.0, 0.0))
FREE = (10.0, 2.0, 0.0)
#: The cut: the curve on the switched chord's parameter.
CUT_LINEAR = [(0, 1), (0.3, 1), (0.4, 0), (0.6, 0), (0.7, 1), (1, 1)]
CUT_STEP = [(0, 1), (0.3, 1), (0.6, 0), (1, 1)]
#: The weakening of the linear springs (to a tenth, as E must stay positive).
WEAKEN = [(0, 1), (0.3, 1), (0.4, 0.1), (0.6, 0.1), (0.7, 1), (1, 1)]


def _nodes():
    points = (ANCHORS[0], FREE, ANCHORS[1])
    return "\n".join(f'\t\t\t<node id="{k + 1}">{x:g},{y:g},{z:g}</node>' for k, (x, y, z) in enumerate(points))


def _load(fx=12.0, fy=-6.0):
    """A nodal load on the free node, ramped by curve 1; it stays in the
    plane z = 0, which is held."""
    rows = []
    for dof, value in (("x", fx), ("y", fy)):
        rows.append(
            f'\t\t<nodal_load name="pull_{dof}" node_set="free" type="nodal_load">\n'
            f"\t\t\t<relative>0</relative>\n\t\t\t<dof>{dof}</dof>\n"
            f'\t\t\t<scale lc="1">{value:g}</scale>\n\t\t</nodal_load>'
        )
    return section("Loads", *rows)


def _boundary():
    return section(
        "Boundary",
        '\t\t<bc name="fix" node_set="fixed" type="zero displacement">\n'
        "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
        '\t\t<bc name="plane" node_set="free" type="zero displacement">\n'
        "\t\t\t<x_dof>0</x_dof><y_dof>0</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
    )


def _output(records):
    plot = '\t\t<plotfile type="febio">\n\t\t\t<var type="displacement"/>\n\t\t</plotfile>'
    log = "\t\t<logfile>\n" + "\n".join(f"\t\t\t{r}" for r in records) + "\n\t\t</logfile>"
    return section("Output", plot, log)


def _truss_deck(doc, curve, interpolate):
    switched = material_xml(1, "switched", "chord_truss").replace("<E>150</E>", '<E lc="2">150</E>')
    held = material_xml(2, "held", "chord_truss", {"E": 50})
    return deck(
        doc,
        [
            control(steps=10, dt=0.1),
            section("Material", switched, held),
            section(
                "Mesh",
                f'\t\t<Nodes name="Points">\n{_nodes()}\n\t\t</Nodes>',
                '\t\t<Elements type="line2" name="Switched">\n\t\t\t<elem id="1">1,2</elem>\n\t\t</Elements>',
                '\t\t<Elements type="line2" name="Held">\n\t\t\t<elem id="2">2,3</elem>\n\t\t</Elements>',
                nodeset("fixed", [1, 3]),
                nodeset("free", [2]),
            ),
            section(
                "MeshDomains",
                *(
                    f'\t\t<BeamDomain name="{part}" mat="{mat}" type="linear-truss">\n'
                    "\t\t\t<cross_sectional_area>0.5</cross_sectional_area>\n\t\t</BeamDomain>"
                    for part, mat in (("Switched", "switched"), ("Held", "held"))
                ),
            ),
            _boundary(),
            _load(),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)]), load_curve(2, curve, interpolate)),
            _output(
                [
                    '<node_data data="ux;uy" delim=",">2</node_data>',
                    '<element_data data="sx;sy;sxy" delim="," elem_set="Switched"/>',
                    '<element_data data="sx;sy;sxy" delim="," elem_set="Held"/>',
                ]
            ),
        ],
    )


def truss_cut():
    """Two linear trusses hold a node between two anchors; the stiffness of one is cut and restored.

    A node at (10, 2, 0) between anchors at (0, 0, 0) and (20, 0, 0), held
    in the plane z = 0, under a nodal load (12, -6) ramped over the run.
    Linear truss, area 0.5 mm^2: the switched one E = 150 MPa times load
    curve 2 (1 up to t = 0.3, linear to 0 at t = 0.4, 0 up to t = 0.6, back
    to 1 at t = 0.7), the held one E = 50 MPa. While the curve is 0 the
    switched truss carries nothing and the held one takes the load. FEBio
    checks E > 0 on the value of the input and not on the scaled one
    (FEParamDoubleValidator reads the constant of an FEParamDouble without
    its scale factor), so the run goes on with E = 0.
    """
    return _truss_deck(inspect.cleandoc(truss_cut.__doc__), CUT_LINEAR, "LINEAR")


def truss_cut_step():
    """The case cs_truss_cut with a STEP curve on E: 1 up to t = 0.3, 0 after it, 1 after t = 0.6.

    FEBio's STEP curve takes the value of the first point whose time is
    greater than t (materials/schedule.py): through (0, 1), (0.3, 1),
    (0.6, 0), (1, 1) it is 1 up to t = 0.3, 0 for 0.3 < t <= 0.6 and 1
    after. The switched truss is cut at once and restored at once.
    """
    return _truss_deck(inspect.cleandoc(truss_cut_step.__doc__), CUT_STEP, "STEP")


def _spring_deck(doc, materials, curves, log_sets, load=(2.0, -1.0)):
    """Two discrete sets, `switched` (node 1 to 2) and `held` (2 to 3), with
    the materials given, and a fixed block that FEBio needs as a part."""
    block = Grid((1, 1, 1), (1, 1, 1), origin=(30.0, 0.0, 0.0), first_node=4)
    sets = (
        '\t\t<DiscreteSet name="switched">\n\t\t\t<delem>1,2</delem>\n\t\t</DiscreteSet>\n'
        '\t\t<DiscreteSet name="held">\n\t\t\t<delem>2,3</delem>\n\t\t</DiscreteSet>'
    )
    data = "discrete element elongation;discrete element force"
    return deck(
        doc,
        [
            control(steps=10, dt=0.1),
            section("Material", material_xml(1, "block", "neo_hookean")),
            section(
                "Mesh",
                f'\t\t<Nodes name="Points">\n{_nodes()}\n\t\t</Nodes>',
                block.nodes_xml("Block"),
                block.elems_xml("Block"),
                nodeset("fixed", [1, 3, *block.nodes]),
                nodeset("free", [2]),
                sets,
            ),
            section("MeshDomains", '\t\t<SolidDomain name="Block" mat="block"/>'),
            _boundary(),
            _load(*load),
            section(
                "Discrete",
                *materials,
                '\t\t<discrete dmat="1" discrete_set="switched"/>',
                '\t\t<discrete dmat="2" discrete_set="held"/>',
            ),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)]), *curves),
            _output(
                ['<node_data data="ux;uy" delim=",">2</node_data>']
                + [f'<element_data data="{data}" delim="," elem_set="{name}"/>' for name in log_sets]
            ),
        ],
    )


CHORD_CURVE = (
    '\t\t\t<force type="point">\n'
    "\t\t\t\t<interpolate>linear</interpolate>\n"
    "\t\t\t\t<extend>extrapolate</extend>\n"
    "\t\t\t\t<points>\n\t\t\t\t\t<pt>0,0</pt>\n\t\t\t\t\t<pt>0.1,0.1</pt>\n"
    "\t\t\t\t\t<pt>1.1,2.1</pt>\n\t\t\t\t</points>\n\t\t\t</force>\n"
)


def spring_cut():
    """Two springs hold a node between two anchors; the scale of a nonlinear spring is cut and restored.

    The geometry of cs_truss_cut, with springs as the chords and a load of
    (2, -1). The switched one is a "nonlinear spring" with a three-point
    curve (a slope of 1 up to an elongation of 0.1 mm, then 2, extrapolated)
    and scale 15 N/mm times load curve 2, a STEP curve: 1 up to
    t = 0.3, 0 for 0.3 < t <= 0.6, 1 after. The held one is a "linear
    spring" of E = 5 N/mm. FEBio's `scale` has no range check, so a scale
    of 0 is a valid input.
    """
    switched = (
        '\t\t<discrete_material id="1" name="switched" type="nonlinear spring">\n'
        '\t\t\t<scale lc="2">15</scale>\n\t\t\t<measure>elongation</measure>\n'
        + CHORD_CURVE
        + "\t\t</discrete_material>"
    )
    held = '\t\t<discrete_material id="2" name="held" type="linear spring">\n\t\t\t<E>5</E>\n\t\t</discrete_material>'
    return _spring_deck(
        inspect.cleandoc(spring_cut.__doc__), [switched, held], [load_curve(2, CUT_STEP, "STEP")], ["switched", "held"]
    )


def linear_springs():
    """A tension-only linear spring and a linear spring, each with a load curve on E that weakens it and restores it.

    The geometry of cs_truss_cut, with a load of (0.5, 2) that stretches
    both springs. The switched one is a "tension-only linear spring",
    E = 15 N/mm times load curve 2, slack length 0 (taut from the start: a
    slack chord would leave the node without stiffness across the held
    spring in the first iteration); the
    held one a "linear spring", E = 5 N/mm times load curve 3. Curve 2 goes linearly to 0.1 between t = 0.3 and 0.4 and back
    between 0.6 and 0.7; curve 3 rises linearly from 1 to 2 over the run.
    E of both laws is a plain double in FEBio, checked E > 0 at each time
    step after the curve has scaled it (FESolver::InitStep validates the
    materials again), so a curve may weaken these springs and not cut them.
    """
    switched = (
        '\t\t<discrete_material id="1" name="switched" type="tension-only linear spring">\n'
        '\t\t\t<E lc="2">15</E>\n\t\t\t<slack_length>0</slack_length>\n\t\t</discrete_material>'
    )
    held = (
        '\t\t<discrete_material id="2" name="held" type="linear spring">\n'
        '\t\t\t<E lc="3">5</E>\n\t\t</discrete_material>'
    )
    return _spring_deck(
        inspect.cleandoc(linear_springs.__doc__),
        [switched, held],
        [load_curve(2, WEAKEN), load_curve(3, [(0, 1), (1, 2)])],
        ["switched", "held"],
        (0.5, 2.0),
    )


#: cs_spring_math: the force of the switched spring, a function of the elongation x.
MATH_FORCE = "4*(exp(0.8*x) - 1) + x^3"


def spring_math():
    """A nonlinear spring whose force is a math expression of the elongation, beside a linear spring.

    The geometry of cs_truss_cut, with a load of (0.5, 2) that stretches
    both springs. The switched spring is a "nonlinear spring" with scale 1.5
    and the force function of type "math", 4 (exp(0.8 x) - 1) + x^3 of the
    elongation x: stiffer as it is stretched. FEBio parses the expression
    and takes its derivative symbolically for the stiffness
    (FEMathFunction). The held one is a "linear spring" of E = 5 N/mm.
    """
    switched = (
        '\t\t<discrete_material id="1" name="switched" type="nonlinear spring">\n'
        "\t\t\t<scale>1.5</scale>\n\t\t\t<measure>elongation</measure>\n"
        f'\t\t\t<force type="math">\n\t\t\t\t<math>{MATH_FORCE}</math>\n\t\t\t</force>\n'
        "\t\t</discrete_material>"
    )
    held = '\t\t<discrete_material id="2" name="held" type="linear spring">\n\t\t\t<E>5</E>\n\t\t</discrete_material>'
    return _spring_deck(inspect.cleandoc(spring_math.__doc__), [switched, held], [], ["switched", "held"], (0.5, 2.0))


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    return {
        "cs_truss_cut": (truss_cut(), 1, ["linear truss", "load curve on a parameter"]),
        "cs_truss_cut_step": (truss_cut_step(), 1, ["linear truss", "load curve on a parameter", "STEP"]),
        "cs_spring_cut": (spring_cut(), 1, ["nonlinear spring", "linear spring", "load curve on a parameter"]),
        "cs_linear_springs": (
            linear_springs(),
            1,
            ["tension-only linear spring", "linear spring", "load curve on a parameter"],
        ),
        "cs_spring_math": (spring_math(), 1, ["nonlinear spring", "math", "linear spring"]),
    }
