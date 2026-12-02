"""Inputs for FEBio's "viscoelastic" material, written by generate.py.

The first material with history at the integration points
(src/febio_warp/materials/history.py, materials/viscoelastic.py). Each case
puts something of the history mechanism under FEBio's eyes.

Cases
    ve_neo_hookean_point   one hex8 under a prescribed deformation that is
                           ramped on in four time steps and then held: the
                           stress relaxes while the deformation stands
                           still, so every state after the fourth is
                           history alone. Two relaxation terms
    ve_three_terms_point   the same around "isotropic elastic", with the
                           deformation taken most of the way back; terms 1
                           and 3 are used and term 2 has a coefficient of
                           zero
    ve_block_relax         a block of 12 hex8, one end fixed and the other
                           moved and then held: the sides are free, so the
                           solver has to find the state at every time step
    ve_block_creep         the same block with a force applied to the free
                           end in one time step and then held: it creeps
    ve_block_creep_cut     the creep block with four times the force, a time
                           stepper and few reformations allowed, so that
                           FEBio fails time steps and cuts them: the history
                           of a failed attempt must leave no trace
"""

import inspect

from generate import (
    C_VARS,
    F_VARS,
    S_VARS,
    Grid,
    control,
    deck,
    load_curve,
    nodeset,
    output,
    section,
    target,
)

#: (child type, child parameters, g0, {term: (g, t)}, load curve points)
POINTS = {
    "neo_hookean": (
        "neo-Hookean",
        "<E>10</E><v>0.3</v>",
        0.4,
        {1: (0.4, 0.15), 2: (0.2, 0.6)},
        [(0, 0), (0.4, 1), (1, 1)],
    ),
    "three_terms": (
        "isotropic elastic",
        "<E>10</E><v>0.3</v>",
        1.0,
        {1: (0.3, 0.05), 3: (0.25, 2.0)},
        [(0, 0), (0.5, 1), (1, 0.2)],
    ),
}

BLOCK_TERMS = {1: (0.5, 0.1), 2: (0.3, 0.5)}


def _material(child, child_body, g0, terms):
    """The material as FEBio Studio writes it: all six times and
    coefficients, the unused ones at FEBio's defaults (t = 1, g = 0)."""
    times = "".join(f"<t{i}>{terms.get(i, (0.0, 1.0))[1]:g}</t{i}>" for i in range(1, 7))
    coefficients = "".join(f"<g{i}>{terms.get(i, (0.0, 1.0))[0]:g}</g{i}>" for i in range(1, 7))
    return (
        '\t\t<material id="1" name="m" type="viscoelastic">\n\t\t\t<density>1</density>\n'
        f"\t\t\t{times}\n\t\t\t<g0>{g0:g}</g0>{coefficients}\n"
        f'\t\t\t<elastic type="{child}">\n\t\t\t\t<density>1</density>\n\t\t\t\t{child_body}\n\t\t\t</elastic>\n'
        "\t\t</material>"
    )


def _matrix(F):
    return ",".join(f"{F[i][j]:.17g}" for i in range(3) for j in range(3))


def viscoelastic_point(key):
    """Material point check of "viscoelastic" around {child}.

    One hex8 element, every node driven by x = F X scaled by a load curve
    (the "general" path of the mp_ cases), which goes through {curve}. Ten
    static time steps of 0.1. g0 = {g0:g}; terms (g, t): {terms}. FEBio
    keeps the elastic second Piola-Kirchhoff stress of the last time step
    and one internal variable per term at each integration point. Log
    record 1: deformation gradient. 2: Cauchy stress. 3: spatial tangent,
    first 21 entries of the 6x6 stored by column.
    """
    child, body, g0, terms, curve = POINTS[key]
    grid = Grid((1, 1, 1), (1, 1, 1))
    return deck(
        inspect.cleandoc(viscoelastic_point.__doc__).format(child=child, g0=g0, terms=terms, curve=curve),
        [
            control(steps=10, dt=0.1),
            section("Material", _material(child, body, g0, terms)),
            section("Mesh", grid.nodes_xml("Object1"), grid.elems_xml("Part1"), nodeset("all", list(grid.nodes))),
            section("MeshDomains", '\t\t<SolidDomain name="Part1" mat="m"/>'),
            section(
                "Boundary",
                '\t\t<bc name="F" node_set="all" type="prescribed deformation">\n'
                '\t\t\t<scale lc="1">1</scale>\n'
                f"\t\t\t<F>{_matrix(target('neo_hookean', 'general'))}</F>\n\t\t</bc>",
            ),
            section("LoadData", load_curve(1, curve)),
            output(
                f'<element_data data="{F_VARS}" delim=","/>',
                f'<element_data data="{S_VARS}" delim=","/>',
                f'<element_data data="{C_VARS}" delim=","/>',
            ),
        ],
    )


def _cut_control():
    """Twelve time steps of 0.05 with FEBio's time stepper and at most six
    reformations a time step.""" 
    stepper = (
        '\t\t<time_stepper type="default">\n'
        "\t\t\t<max_retries>5</max_retries>\n\t\t\t<opt_iter>4</opt_iter>\n"
        "\t\t\t<dtmin>0.0125</dtmin>\n\t\t\t<dtmax>0.15</dtmax>\n"
        "\t\t\t<aggressiveness>0</aggressiveness>\n\t\t\t<cutback>0.5</cutback>\n"
        "\t\t\t<dtforce>0</dtforce>\n\t\t</time_stepper>\n"
    )
    text = control(steps=12, dt=0.05).replace("<max_refs>25</max_refs>", "<max_refs>6</max_refs>")
    return text.replace('\t\t<solver type="solid">', stepper + '\t\t<solver type="solid">')


def viscoelastic_block(drive, cut=False):
    """A block of viscoelastic material, {what}.

    A 3 x 2 x 2 block of hex8 (3 x 1 x 1 in size), "viscoelastic" around
    neo-Hookean (E = 10, v = 0.3) with g0 = 0.2 and terms (g, t) (0.5, 0.1)
    and (0.3, 0.5). The face x = 0 is fixed. {how} Twelve static time steps
    of 0.05. The sides are free, so the lateral contraction is the
    solver's, and it changes while the history relaxes.
    """
    grid = Grid((3, 2, 2), (3, 1, 1))
    fix = (
        '\t\t<bc name="fix_x0" node_set="x0" type="zero displacement">\n'
        "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>"
    )
    if drive == "relax":
        what = "stretched and then held"
        how = (
            "The face x = 3 is moved by 0.6 along x and 0.15 along y in the first four time steps, "
            "and held there: the stress relaxes."
        )
        move = lambda dof, value: (
            f'\t\t<bc name="move_{dof}" node_set="x1" type="prescribed displacement">\n'
            f'\t\t\t<dof>{dof}</dof>\n\t\t\t<value lc="1">{value:g}</value>\n'
            "\t\t\t<relative>0</relative>\n\t\t</bc>"
        )
        hold_z = (
            '\t\t<bc name="hold_z" node_set="x1" type="zero displacement">\n'
            "\t\t\t<x_dof>0</x_dof><y_dof>0</y_dof><z_dof>1</z_dof>\n\t\t</bc>"
        )
        drive_sections = [
            section("Boundary", fix, hold_z, move("x", 0.6), move("y", 0.15)),
            section("LoadData", load_curve(1, [(0, 0), (0.2, 1), (0.6, 1)])),
        ]
    else:
        force = (1.0, 0.2, 0.0) if cut else (0.25, 0.05, 0.0)
        what = "pulled by a force that is then held"
        how = (
            f"A force of ({force[0]:g}, {force[1]:g}, 0) on each node of the face x = 3 is applied in the first "
            "time step and held: the block creeps."
        )
        if cut:
            how += (
                " This variant: a time stepper (max_retries 5, opt_iter 4, dtmin 0.0125, dtmax 0.15) and"
                " max_refs 6, so that time steps fail and are cut."
            )
        drive_sections = [
            section("Boundary", fix),
            section(
                "Loads",
                '\t\t<nodal_load name="pull" node_set="x1" type="nodal_force">\n'
                "\t\t\t<relative>0</relative>\n"
                f'\t\t\t<value lc="1">{force[0]:g},{force[1]:g},0</value>\n'
                "\t\t\t<shell_bottom>0</shell_bottom>\n\t\t</nodal_load>",
            ),
            section("LoadData", load_curve(1, [(0, 0), (0.05, 1), (0.6, 1)])),
        ]
    return deck(
        inspect.cleandoc(viscoelastic_block.__doc__).format(what=what, how=how),
        [
            _cut_control() if cut else control(steps=12, dt=0.05),
            section("Material", _material("neo-Hookean", "<E>10</E><v>0.3</v>", 0.2, BLOCK_TERMS)),
            section(
                "Mesh",
                grid.nodes_xml("Object1"),
                grid.elems_xml("Part1"),
                nodeset("x0", grid.face_nodes(0, 0)),
                nodeset("x1", grid.face_nodes(0, 1)),
            ),
            section("MeshDomains", '\t\t<SolidDomain name="Part1" mat="m"/>'),
            *drive_sections,
            output(
                '<node_data data="ux;uy;uz" delim=","/>',
                f'<element_data data="{S_VARS}" delim=","/>',
            ),
        ],
    )


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    out = {f"ve_{key}_point": (viscoelastic_point(key), 0, ["viscoelastic", POINTS[key][0]]) for key in POINTS}
    out["ve_block_relax"] = (viscoelastic_block("relax"), 2, ["viscoelastic", "neo-Hookean"])
    out["ve_block_creep"] = (viscoelastic_block("creep"), 2, ["viscoelastic", "neo-Hookean", "nodal_force"])
    out["ve_block_creep_cut"] = (
        viscoelastic_block("creep", cut=True),
        2,
        ["viscoelastic", "neo-Hookean", "nodal_force", "time_stepper"],
    )
    return out
