"""Small FEBio inputs for springs (thread G, November 2026).

Kept apart from generate.py so that file changes by two lines; it is called
from there (`generate.py` writes every input and the index). Cases:

    ch_spring_zero_lengths    a spring that collapses to zero length and a
                              spring of zero rest length: what FEBio writes
                              for them (0, -1, inf and NaN are its values)
"""

from __future__ import annotations

import inspect

from generate import Grid, control, deck, load_curve, material_xml, nodeset, section

#: ch_spring_zero_lengths: the stiffness of the three springs, the node pairs
#: (fixed end, moved end) and what moves the second node along x by time 1.
ZERO_LENGTH_E = 7.0
ZERO_LENGTH_SPRINGS = {
    "collapsing": (((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), "prescribed -1"),
    "zero_rest_length": (((0.0, 1.0, 0.0), (0.0, 1.0, 0.0)), "prescribed 0.5"),
    "loaded": (((0.0, 2.0, 0.0), (1.0, 2.0, 0.0)), "nodal load 2"),
}
DISCRETE_PLOT_VARIABLES = (
    "discrete element force",
    "discrete element signed force",
    "discrete element elongation",
    "discrete element stretch",
    "discrete element percent elongation",
    "discrete element length",
    "discrete element direction",
)


def spring_zero_lengths():
    """Three linear springs along x, each from a fixed node: one that collapses, one of zero rest length, one loaded.

    For FEBio's spring outputs where a length is zero. FEBio guards a spring
    of zero current length in its stiffness only (FESpringMaterial::Stiffness:
    F = 0, Lt = 1, e = (1, 1, 1)); its plot and log variables are computed
    from the node positions without a guard. So for the spring that is closed
    to zero length at time 1 (rest length 1) it writes length 0, elongation
    -1, stretch 0, percent elongation -1, direction (0, 0, 0) and no force;
    and for the spring between two coincident nodes (rest length 0), opened
    to 0.5, a stretch and a percent elongation of NaN at time 0 and inf
    after. The third spring is an ordinary one under a nodal load, which
    gives the model an equation to solve: u = 2 t / 7. The block is fixed and
    carries nothing; FEBio does not read node sets without a part.
    Linear spring, E = 7 N/mm.
    """
    block = Grid((1, 1, 1), (1, 1, 1), origin=(5.0, 0.0, 0.0), first_node=7)
    points = [x for ends, _ in ZERO_LENGTH_SPRINGS.values() for x in ends]
    nodes = "\n".join(f'\t\t\t<node id="{k + 1}">{x:g},{y:g},{z:g}</node>' for k, (x, y, z) in enumerate(points))
    sets = "\n".join(
        f'\t\t<DiscreteSet name="{name}">\n\t\t\t<delem>{2 * k + 1},{2 * k + 2}</delem>\n\t\t</DiscreteSet>'
        for k, name in enumerate(ZERO_LENGTH_SPRINGS)
    )

    def prescribed(name, node_set, value):
        return (
            f'\t\t<bc name="{name}" node_set="{node_set}" type="prescribed displacement">\n'
            f'\t\t\t<dof>x</dof>\n\t\t\t<value lc="1">{value:g}</value>\n'
            "\t\t\t<relative>0</relative>\n\t\t</bc>"
        )

    plot = (
        '\t\t<plotfile type="febio">\n\t\t\t<var type="displacement"/>\n'
        + "".join(f'\t\t\t<var type="{name}"/>\n' for name in DISCRETE_PLOT_VARIABLES)
        + "\t\t</plotfile>"
    )
    data = "discrete element elongation;discrete element stretch;discrete element force"
    log = (
        "\t\t<logfile>\n"
        '\t\t\t<node_data data="ux" delim=",">2,4,6</node_data>\n'
        + "".join(f'\t\t\t<element_data data="{data}" delim="," elem_set="{name}"/>\n' for name in ZERO_LENGTH_SPRINGS)
        + "\t\t</logfile>"
    )
    return deck(
        inspect.cleandoc(spring_zero_lengths.__doc__),
        [
            control(steps=4, dt=0.25),
            section("Material", material_xml(1, "block", "neo_hookean")),
            section(
                "Mesh",
                f'\t\t<Nodes name="Points">\n{nodes}\n\t\t</Nodes>',
                block.nodes_xml("Block"),
                block.elems_xml("Block"),
                nodeset("fixed", [1, 3, 5, *block.nodes]),
                nodeset("moved", [2, 4, 6]),
                nodeset("closing", [2]),
                nodeset("opening", [4]),
                nodeset("free", [6]),
                sets,
            ),
            section("MeshDomains", '\t\t<SolidDomain name="Block" mat="block"/>'),
            section(
                "Boundary",
                '\t\t<bc name="fix" node_set="fixed" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
                '\t\t<bc name="guide" node_set="moved" type="zero displacement">\n'
                "\t\t\t<x_dof>0</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
                prescribed("close", "closing", -1.0),
                prescribed("open", "opening", 0.5),
            ),
            section(
                "Loads",
                '\t\t<nodal_load name="pull" node_set="free" type="nodal_load">\n'
                "\t\t\t<relative>0</relative>\n\t\t\t<dof>x</dof>\n"
                '\t\t\t<scale lc="1">2</scale>\n\t\t</nodal_load>',
            ),
            section(
                "Discrete",
                f'\t\t<discrete_material id="1" name="spring" type="linear spring">\n\t\t\t<E>{ZERO_LENGTH_E:g}</E>\n'
                "\t\t</discrete_material>",
                *(f'\t\t<discrete dmat="1" discrete_set="{name}"/>' for name in ZERO_LENGTH_SPRINGS),
            ),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            section("Output", plot, log),
        ],
    )


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    return {
        "ch_spring_zero_lengths": (spring_zero_lengths(), 1, ["linear spring", "prescribed displacement", "nodal_load"]),
    }
