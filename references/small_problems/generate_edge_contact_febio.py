"""FEBio's `edge-to-surface sliding contact`, the kernel cases; written by generate.py.

Cases E1, E2, E6 and E7 of handoff AE (section 4), for FEBio's form of the
interface (contact/edge_to_surface_sliding.py): one segment of wire on one
facet, so that the gap, its sign, the force and the two half weights are
seen with nothing else in the way. The other cases of the handoff (E3, E4,
E5, E8, E9) are in generate_edge_sliding.py.

    es_e1_segment_through_tri3
        E1: a truss segment moved through a tri3 facet and back
    es_e2_segment_through_warped_quad4
        E2: the same over a warped quad4 facet, off its center: the twist
        term of the stiffness
    es_e6_segment_search_radius
        E6: E1 with `search_radius` 0.3, one end within it of a facet node
        and the other beyond: that end passes through the facet freely
    es_e7_slide_with_retries
        E7: E5's beam slid fast over a flat plate with `max_refs` 5 and
        FEBio's time stepper: time steps that fail and are tried again while
        nodes change facet

The wire is driven: both of its nodes have every component prescribed, so
the time step's solve is that of the support under the contact force. The
facet is the top face of one solid element whose top nodes are free in z
only: the force shows in their displacement and in the reaction at the
bottom nodes, held by `prescribed displacement` 0, whose sum is the contact
force on the facet. (FEBio's reaction at the wire's prescribed nodes
includes the contact force too, FEResidualVector::Assemble; it is not
logged here.)
"""

import inspect

from generate import _facet_surface, deck, load_curve, nodeset, section
import generate_edge_sliding as _ridge
from generate_edge_sliding import _edge, _elements, _held, _neo_hookean, _nodes, _output, _prescribed, _sliding

#: The interface's penalty: the facet moves by a few hundredths under it.
PENALTY = 100
#: How far the wire is driven down (and back up).
TRAVEL = 0.2


def _truss(mid):
    return (
        f'\t\t<material id="{mid}" name="wire" type="linear truss">\n'
        "\t\t\t<density>1</density>\n\t\t\t<E>1000</E>\n\t\t</material>"
    )


def _control():
    return (
        "\t<Control>\n"
        "\t\t<analysis>STATIC</analysis>\n"
        "\t\t<time_steps>20</time_steps>\n"
        "\t\t<step_size>0.05</step_size>\n"
        '\t\t<solver type="solid">\n'
        "\t\t\t<symmetric_stiffness>symmetric</symmetric_stiffness>\n"
        "\t\t\t<max_refs>25</max_refs>\n"
        "\t\t\t<dtol>1e-7</dtol>\n"
        "\t\t\t<etol>1e-12</etol>\n"
        "\t\t\t<rtol>0</rtol>\n"
        "\t\t\t<lstol>0.9</lstol>\n"
        '\t\t\t<qn_method type="BFGS">\n\t\t\t\t<max_ups>0</max_ups>\n\t\t\t</qn_method>\n'
        "\t\t</solver>\n"
        "\t</Control>"
    )


def segment_search_radius():
    """E6 of handoff AE: E1 with `search_radius` {radius:g}.

    The end of the wire at {a} is within {radius:g} of the facet's node at
    the origin all the way down and is paired; the end at {b} is at least
    0.54 from every node of the facet, so its search finds no node and it
    stays free: it passes through the facet with no force, and only the
    first end presses. FEBio compares the squared distance to the nearest
    node with the squared radius (FEClosestPointProjection::Project).

    Otherwise as E1:
    """
    a, b, radius = (0.1, 0.1), (0.45, 0.3), 0.3
    text = segment_through_facet(a=a, b=b)
    setting = "<search_radius>0</search_radius>"
    assert text.count(setting) == 1
    text = text.replace(setting, f"<search_radius>{radius:g}</search_radius>")
    head = inspect.cleandoc(segment_search_radius.__doc__).format(
        radius=radius, a=f"({a[0]:g}, {a[1]:g})", b=f"({b[0]:g}, {b[1]:g})"
    )
    return text.replace("<!--\n", f"<!--\n{head}\n\n", 1)


def slide_with_retries():
    """E7 of handoff AE: time steps that fail and are tried again while the
    nodes of the edge change facet.

    E5's beam slid over a plate of tri3 shells (generate_edge_sliding.py,
    `beam_on_plate(slide=0.3)`), with three changes: the plate is flat (no
    ridge, so that no node is over an edge between facets that face apart,
    where the facet is chosen by rounding: see E5); the root moves its 0.6
    along x from t = 0.5 to 0.6 instead of to 1, so that the beam crosses
    several facets in one time step and its tip leaves the plate; and
    `max_refs` is 5 with FEBio's time stepper (`max_retries` 10, `opt_iter`
    10, `dtmin` 1e-5, `dtmax` 0.05). The first time step and the first
    time steps of the slide take more than 5 iterations: they fail and are
    tried again with a smaller step (27 retries in all), the slide's while
    the beam's nodes change facet. FEBio keeps (r, s) of the last converged
    state and the facet of the failed attempt (the facet is a pointer and
    is not written to its dump).

    E5's description, with the ridge's height 0 here:
    """
    saved = _ridge.RIDGE
    _ridge.RIDGE = 0.0
    try:
        text = _ridge.beam_on_plate(slide=0.3)
    finally:
        _ridge.RIDGE = saved
    edits = [
        ("<pt>0.5,0</pt>\n\t\t\t\t<pt>1,1</pt>", "<pt>0.5,0</pt>\n\t\t\t\t<pt>0.6,1</pt>\n\t\t\t\t<pt>1,1</pt>"),
        ("<max_refs>25</max_refs>", "<max_refs>5</max_refs>"),
        (
            '\t\t\t\t<solver type="solid">',
            '\t\t\t\t<time_stepper type="default">\n\t\t\t\t\t<max_retries>10</max_retries>\n'
            "\t\t\t\t\t<opt_iter>10</opt_iter>\n\t\t\t\t\t<dtmin>1e-05</dtmin>\n\t\t\t\t\t<dtmax>0.05</dtmax>\n"
            '\t\t\t\t</time_stepper>\n\t\t\t\t<solver type="solid">',
        ),
    ]
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    head = inspect.cleandoc(slide_with_retries.__doc__)
    return text.replace("<!--\n", f"<!--\n{head}\n\n", 1)


def tip_off_flat_plate():
    """AF2, case 3: E5's beam slid off a flat plate's edge (row 14m).

    E5 (generate_edge_sliding.py, `beam_on_plate(slide=0.3)`) with the plate
    flat: no ridge, so that no node is over an edge between facets that
    face apart, where the facet is chosen by rounding. The root moves 0.6
    along x from t = 0.5 to 1 and the beam's tip leaves the plate over its
    edge at x = 2: a node beyond the edge of the surface has no facet and is
    let go.

    E5's description, with the ridge's height 0 here:
    """
    saved = _ridge.RIDGE
    _ridge.RIDGE = 0.0
    try:
        text = _ridge.beam_on_plate(slide=0.3)
    finally:
        _ridge.RIDGE = saved
    return text.replace("<!--\n", f"<!--\n{inspect.cleandoc(tip_off_flat_plate.__doc__)}\n\n", 1)


def segment_through_facet(quads=False, a=None, b=None):
    """A truss segment driven through one {kind} facet and back{where}.

    The facet is the top face of one {solid} (neo-Hookean, E = 100,
    v = 0.3){top}, its normal up, toward the wire. The bottom nodes are held
    (x, y, z by `prescribed displacement` 0, for their reaction); the top
    nodes are held in x and y (zero displacement) and free in z.

    The wire is one `linear truss` segment (E = 1000, area 0.01) from
    {a} to {b}, {above} above the facet; its ends do not lie over the same
    point of the facet and are not at the same height, so they cross it at
    different times. Both of its nodes are prescribed in x and y at zero and
    in z by -{travel:g} times a curve 0 -> 1 -> 0.05 over t = 0, 0.5, 1: the
    wire goes down through the facet and comes back. It moves without
    stretching, so it carries no force of its own. On the way down the
    lower end reaches the facet exactly at a time step (gap 0, where FEBio's
    stiffness has its penalty part and the force is zero); on the way back
    the curve does not return to 0, so that it leaves the facet between
    time steps and not at a gap of round-off size, whose sign would decide
    the iterations of the next time step.

    The constraint is FEBio's `edge-to-surface sliding contact` of the
    wire on the facet, penalty {penalty}, with the other settings of the
    TPVR inputs. A node of the wire presses while it is behind the facet
    (gap above zero), with half the current length of the segment as weight
    (FE_LINE2NI); in front it carries nothing.

    Static, 20 time steps of 0.05, full Newton, symmetric storage (the
    interface's stiffness is symmetric).
    """
    if quads:
        # The top face on z = 0.1 (2x - 1)(2y - 1) over the unit square: a
        # warped quad4 (its corners alternate 0.1 above and below).
        def height(x, y):
            return 0.1 * (2.0 * x - 1.0) * (2.0 * y - 1.0)

        top = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        support = [(x, y, -1.0) for x, y in top] + [(x, y, height(x, y)) for x, y in top]
        solid, connectivity, facet = "hex8", [[1, 2, 3, 4, 5, 6, 7, 8]], [5, 6, 7, 8]
        bottom, upper = [1, 2, 3, 4], [5, 6, 7, 8]
        a, b = (0.6, 0.3), (0.85, 0.55)
        shape = ", its top nodes on z = 0.1 (2x - 1)(2y - 1) over the unit square, so the facet is warped"
        where = ", off the facet's center"
    else:

        def height(x, y):
            return 0.0

        top = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
        support = [(0.25, 0.25, -1.0)] + [(x, y, 0.0) for x, y in top]
        solid, connectivity, facet = "tet4", [[1, 2, 3, 4]], [2, 3, 4]
        bottom, upper = [1], [2, 3, 4]
        a, b = a or (0.2, 0.2), b or (0.45, 0.3)
        shape = ", its top face the unit right triangle at z = 0"
        where = ""
    wire = [(a[0], a[1], height(*a) + 0.1), (b[0], b[1], height(*b) + 0.15)]
    first = len(support) + 1
    wire_ids = [first, first + 1]
    edge_xml, _ = _edge(wire_ids)
    doc = inspect.cleandoc(segment_through_facet.__doc__).format(
        kind="warped quad4" if quads else "tri3",
        where=where,
        solid=solid,
        top=shape,
        a=f"({a[0]:g}, {a[1]:g})",
        b=f"({b[0]:g}, {b[1]:g})",
        above="0.1 and 0.15",
        travel=TRAVEL,
        penalty=PENALTY,
    )
    return deck(
        doc,
        [
            _control(),
            section("Material", _neo_hookean(1, "support", 100), _truss(2)),
            section(
                "Mesh",
                _nodes("Support", support),
                _nodes("Wire", wire, first=first),
                _elements(solid, "Support", connectivity),
                _elements("line2", "Wire", [wire_ids], first=2),
                edge_xml,
                _facet_surface("facet", [facet]),
                nodeset("bottom", bottom),
                nodeset("top", upper),
                nodeset("wire", wire_ids),
            ),
            section(
                "MeshDomains",
                '\t\t<SolidDomain name="Support" mat="support"/>',
                '\t\t<BeamDomain name="Wire" mat="wire" type="linear-truss">\n'
                "\t\t\t<cross_sectional_area>0.01</cross_sectional_area>\n\t\t</BeamDomain>",
            ),
            section(
                "Boundary",
                _held("bottom", "bottom"),
                '\t\t<bc name="top_xy" node_set="top" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof>\n\t\t</bc>",
                _prescribed("wire_x", "wire", "x", 0, 1),
                _prescribed("wire_y", "wire", "y", 0, 1),
                _prescribed("wire_z", "wire", "z", -TRAVEL, 1),
            ),
            section("Constraints", _sliding("wire_on_facet", "facet", PENALTY)),
            section("LoadData", load_curve(1, [(0, 0), (0.5, 1), (1, 0.05)])),
            _output(
                f'<node_data data="ux;uy;uz" delim=",">{",".join(map(str, upper + wire_ids))}</node_data>',
                f'<node_data data="Rx;Ry;Rz" delim=",">{",".join(map(str, bottom))}</node_data>',
            ),
        ],
    )


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    tags = ["edge-to-surface sliding contact", "linear truss", "line2", "prescribed displacement"]
    return {
        "es_e1_segment_through_tri3": (segment_through_facet(), 1, [*tags, "tet4", "tri3"]),
        "es_e2_segment_through_warped_quad4": (segment_through_facet(quads=True), 1, [*tags, "hex8", "quad4"]),
        "es_e6_segment_search_radius": (segment_search_radius(), 1, [*tags, "tet4", "tri3"]),
        "es_af2_tip_off_flat_plate": (
            tip_off_flat_plate(), 1, ["edge-to-surface sliding contact", "linear-beam", "tri3"]),  # fmt: skip
        "es_e7_slide_with_retries": (
            slide_with_retries(), 1,
            ["edge-to-surface sliding contact", "linear-beam", "tri3", "time_stepper", "max_retries"]),  # fmt: skip
    }
