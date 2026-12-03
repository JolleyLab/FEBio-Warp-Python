"""Inputs for the constraints that are terms, written by generate.py.

FEBio's Constraints section holds nonlinear constraints (FENLConstraint).
Two of them are built as terms here (docs/design/constraints.md, section 8):
the node distance (FEDistanceConstraint) and the linear constraint set
(FELinearConstraintSet). The suite has the node distance in penalty form
with an absolute target of zero (nl01) and the linear constraint set with
augmented Lagrangian and rhs zero (mi01, mi19). The cases here are for what
those do not reach. All are a block of two neo-Hookean hex8, 2 x 1 x 1,
held at its lower face, static, with the displacement of every node and the
stress of both elements logged.

Cases
    bk_node_distance          two node distance constraints across the top of
                              the block, with the penalty on a load curve:
                              one relative to the distance at activation,
                              with a target of -0.2 and augmented Lagrangian;
                              one with an absolute target of 1.9 in penalty
                              form. A nodal load beside them, so the line
                              between the nodes turns.
    bk_linear_constraint_set  two linear constraint sets on the top nodes,
                              under a nodal load: one with augmented
                              Lagrangian, two equations (one of them with
                              three degrees of freedom and a coefficient that
                              is not 1) and a nonzero rhs; one in penalty
                              form with a nonzero rhs, which FEBio's penalty
                              residual does not read.
    bk_constraints_in_step    three static steps. Step 1 pulls a top corner
                              sideways. Step 2 declares a node distance,
                              relative to the distance the two nodes have
                              when the step starts, and a linear constraint
                              set, in its own Constraints section. In step 3
                              neither acts and the block returns to where
                              the load alone holds it.
"""

import inspect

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


def _block():
    grid = Grid((2, 1, 1), (2.0, 1.0, 1.0))
    base = grid.face_nodes(2, 0)
    mesh = section(
        "Mesh",
        grid.nodes_xml("Object1"),
        grid.elems_xml("Part1"),
        nodeset("base", base),
        nodeset("corner", [grid.nid(2, 1, 1)]),
    )
    fixed = section(
        "Boundary",
        '\t\t<bc name="hold" node_set="base" type="zero displacement">\n'
        "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
    )
    return grid, mesh, fixed


def _nodal_load(name, dof, value, lc=1):
    return (
        f'\t\t<nodal_load name="{name}" node_set="corner" type="nodal_load">\n'
        f"\t\t\t<relative>0</relative>\n\t\t\t<dof>{dof}</dof>\n"
        f'\t\t\t<scale lc="{lc}">{value:g}</scale>\n\t\t</nodal_load>'
    )


def _node_distance(name, a, b, laugon, penalty, target, relative, lc=None, augtol=0.01, maxaug=10):
    curve = f' lc="{lc}"' if lc else ""
    return (
        f'\t\t<constraint name="{name}" type="node distance">\n'
        f"\t\t\t<laugon>{laugon}</laugon>\n\t\t\t<augtol>{augtol:g}</augtol>\n"
        f"\t\t\t<penalty{curve}>{penalty:g}</penalty>\n\t\t\t<node>{a},{b}</node>\n"
        f"\t\t\t<minaug>0</minaug>\n\t\t\t<maxaug>{maxaug}</maxaug>\n"
        f"\t\t\t<target>{target:g}</target>\n\t\t\t<relative>{relative}</relative>\n"
        "\t\t</constraint>"
    )


def _linear_set(name, laugon, penalty, rhs, equations, tol=0.05, maxaug=50):
    body = ""
    for equation in equations:
        rows = "".join(f'\n\t\t\t\t<node id="{node}" bc="{bc}">{value:g}</node>' for node, bc, value in equation)
        body += f"\n\t\t\t<linear_constraint>{rows}\n\t\t\t</linear_constraint>"
    return (
        f'\t\t<constraint name="{name}" type="linear constraint">\n'
        f"\t\t\t<laugon>{laugon}</laugon>\n\t\t\t<tol>{tol:g}</tol>\n"
        f"\t\t\t<penalty>{penalty:g}</penalty>\n\t\t\t<rhs>{rhs:g}</rhs>\n"
        f"\t\t\t<minaug>0</minaug>\n\t\t\t<maxaug>{maxaug}</maxaug>{body}\n"
        "\t\t</constraint>"
    )


def _log(grid):
    nodes = ",".join(str(i) for i in grid.nodes)
    return output(
        f'<node_data data="ux;uy;uz" delim=",">{nodes}</node_data>',
        f'<element_data data="{S_VARS}" delim=","/>',
    )


def node_distance_block():
    """Two node distance constraints across the top of a block.

    A block of two neo-Hookean hex8 (2 x 1 x 1, E = 1), held at its lower
    face, static, 5 time steps. Two `node distance` constraints join the
    top corners along x, each over a distance of 2. "drawn", at y = 0, is
    relative to the distance at activation, with a target of -0.2, and is
    enforced by augmented Lagrangian (augtol 0.01). "held", at y = 1, has an
    absolute target of 1.9 and is a penalty. Both penalties, 2 and 3, follow
    load curve 1, a ramp. A nodal load pushes the corner (2, 1, 1) along y,
    so the line between the nodes of "held" turns and the stiffness of the
    constraint has both of its parts. Logged: the displacement of every
    node and the stress of both elements.
    """
    grid, mesh, fixed = _block()
    return deck(
        inspect.cleandoc(node_distance_block.__doc__),
        [
            control("STATIC", steps=5, dt=0.2),
            section("Material", material_xml(1, "m", "neo_hookean")),
            mesh,
            section("MeshDomains", '\t\t<SolidDomain name="Part1" mat="m"/>'),
            fixed,
            section("Loads", _nodal_load("push", "y", 0.02)),
            section(
                "Constraints",
                _node_distance("drawn", grid.nid(0, 0, 1), grid.nid(2, 0, 1), 1, 2.0, -0.2, 1, lc=1),
                _node_distance("held", grid.nid(0, 1, 1), grid.nid(2, 1, 1), 0, 3.0, 1.9, 0, lc=1),
            ),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            _log(grid),
        ],
    )


def linear_constraint_set_block():
    """Two linear constraint sets on the top nodes of a block.

    The block of bk_node_distance: two neo-Hookean hex8, held at the lower
    face, static, 5 time steps, with a nodal load of 0.05 along z on the
    corner (2, 1, 1). "tied" is enforced by augmented Lagrangian (penalty 5,
    tol 0.05) with rhs 0.01 and has two equations: uz of (0, 0, 1) minus uz
    of (2, 1, 1), and ux of (1, 0, 1) plus half of uy of (1, 1, 1) minus uz
    of (2, 0, 1). "penalized" is a penalty (laugon 0, penalty 3) with rhs
    0.02 and one equation, ux of (0, 1, 1) minus ux of (2, 1, 1). FEBio's
    penalty residual does not read rhs (FELinearConstraintSet::LoadVector
    takes the constraint value itself; Augment subtracts rhs), so
    "penalized" draws its value to zero and "tied" converges to 0.01.
    Logged: the displacement of every node and the stress of both elements.
    """
    grid, mesh, fixed = _block()
    n = grid.nid
    return deck(
        inspect.cleandoc(linear_constraint_set_block.__doc__),
        [
            control("STATIC", steps=5, dt=0.2),
            section("Material", material_xml(1, "m", "neo_hookean")),
            mesh,
            section("MeshDomains", '\t\t<SolidDomain name="Part1" mat="m"/>'),
            fixed,
            section("Loads", _nodal_load("lift", "z", 0.05)),
            section(
                "Constraints",
                _linear_set(
                    "tied", 1, 5.0, 0.01,
                    [
                        [(n(0, 0, 1), "z", 1.0), (n(2, 1, 1), "z", -1.0)],
                        [(n(1, 0, 1), "x", 1.0), (n(1, 1, 1), "y", 0.5), (n(2, 0, 1), "z", -1.0)],
                    ],
                ),
                _linear_set("penalized", 0, 3.0, 0.02, [[(n(0, 1, 1), "x", 1.0), (n(2, 1, 1), "x", -1.0)]]),
            ),  # fmt: skip
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            _log(grid),
        ],
    )


def constraints_in_a_step():
    """Constraints declared in a step: activated at its start, gone after it.

    The block of bk_node_distance in three static steps of 4 time steps
    each. A nodal load of 0.03 along x on the corner (2, 1, 1) is ramped
    over step 1 and held. Step 2 declares, in a Constraints section of its
    own, a `node distance` between the top corners (0, 0, 1) and (2, 0, 1),
    relative with a target of -0.1 (penalty 4): FEBio takes the distance of
    the two nodes when the step starts (FEDistanceConstraint::Activate), in
    the state step 1 left, and not that of the mesh. Beside it a `linear
    constraint` set with augmented Lagrangian ties uz of (0, 1, 1) to uz of
    (2, 1, 1). In step 3 neither constraint acts, and the block returns to
    where the load alone holds it. Logged: the displacement of every node
    and the stress of both elements.
    """
    grid, mesh, fixed = _block()
    n = grid.nid
    return deck(
        inspect.cleandoc(constraints_in_a_step.__doc__),
        [
            section("Material", material_xml(1, "m", "neo_hookean")),
            mesh,
            section("MeshDomains", '\t\t<SolidDomain name="Part1" mat="m"/>'),
            fixed,
            section("Loads", _nodal_load("shear", "x", 0.03)),
            section(
                "Step",
                step_xml(1, "load", control("STATIC", steps=4, dt=0.25)),
                step_xml(
                    2, "constrain", control("STATIC", steps=4, dt=0.25),
                    section(
                        "Constraints",
                        _node_distance("drawn", n(0, 0, 1), n(2, 0, 1), 0, 4.0, -0.1, 1),
                        _linear_set("level", 1, 5.0, 0.0, [[(n(0, 1, 1), "z", 1.0), (n(2, 1, 1), "z", -1.0)]]),
                    ),
                ),
                step_xml(3, "release", control("STATIC", steps=4, dt=0.25)),
            ),  # fmt: skip
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            _log(grid),
        ],
    )


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    return {
        "bk_node_distance": (node_distance_block(), 2, ["node distance", "augmented Lagrangian", "nodal_load"]),
        "bk_linear_constraint_set": (
            linear_constraint_set_block(),
            2,
            ["linear constraint", "augmented Lagrangian", "nodal_load"],
        ),
        "bk_constraints_in_step": (
            constraints_in_a_step(),
            2,
            ["node distance", "linear constraint", "Constraints in a step"],
        ),
    }
