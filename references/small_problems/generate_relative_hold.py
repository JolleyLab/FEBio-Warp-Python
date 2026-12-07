"""An edge moved in one step and held where it went in the next; written by generate.py.

A valve repair can move part of the annulus in a first analysis step and
then hold the whole annulus where that step left it while the valve is
loaded. FEBio writes the hold as `prescribed displacement` and `prescribed
shell displacement` conditions declared in the second step with `relative`
1 and a value of zero: when the step starts, each component keeps the value
it has (FEPrescribedNodeSet::Activate, m_rval) and the condition's value is
added to it. The conditions that moved the arc are declared in the first
step, so they end with it (FEPrescribedNodeSet::Deactivate) and their
components are released.

The ring of the suture cases (generate_suture_ring.py): 36 x 2 quad4 shells
of the Lee-Sacks leaflet material, thickness 0.396, between radii 6 and 10,
the inner edge 1 above the outer. The inner edge is pinned, front and back
face. The outer edge is the annulus.

    step 1  "move": the front face of an arc of 19 annulus nodes, from 0 to
            180 degrees, is moved toward the axis, in the plane of the
            annulus, by 1.0 sin(theta), one `prescribed displacement` per node
            and component, declared in the step, on a curve that rises over
            the step. The rest of the annulus and every back face are free.
    step 2  "load": the whole annulus, front and back face (x, y, z and sx,
            sy, sz), held with `relative` 1, declared in the step; a pressure
            of 3 kPa on the ring.

Cases
    sh_relative_hold_ring_static     both steps static
    sh_relative_hold_ring_dynamic    both steps dynamic, mass damping C = 3000,
                                     ten time steps of 0.001 each
    sh_relative_hold_ring_value      static; the hold of step 2 also moves the
                                     annulus by 0.3 in x, front and back face, on
                                     a curve that rises over the step: the
                                     value is added to where step 1 left it
    sh_relative_hold_ring_top_level  static; the inner edge is held by
                                     `prescribed displacement` and `prescribed
                                     shell displacement` with `relative` 1 at
                                     the top level, value zero, in place of
                                     the zero displacement conditions: such a
                                     condition is activated at time zero,
                                     where every component is zero, so this
                                     run is the static one
"""

import inspect
import math

from generate import (
    S_VARS,
    _dynamic_control,
    control,
    deck,
    load_curve,
    material_xml,
    nodeset,
    output,
    section,
    step_xml,
    surface,
)
from generate_suture_ring import ACROSS, AROUND, domain_xml, elements, nid, nodes

ARC = range(0, AROUND // 2 + 1)  # positions of the moved arc, 0 to 180 degrees
DEPTH = 1.0  # the largest move toward the axis, at 90 degrees
SHIFT = 0.3  # the value of the hold in x, in the case `value`
PRESSURE = 3.0
DAMPING = 3000.0


def arc_moves():
    """{position: (ux, uy, uz)} of the front face of the moved arc."""
    out = {}
    for i in ARC:
        a = 2 * math.pi * i / AROUND
        d = DEPTH * math.sin(math.pi * (i - ARC[0]) / (len(ARC) - 1))
        out[i] = (-d * math.cos(a), -d * math.sin(a), 0.0)
    return out


def prescribed(name, node_set, dof, value, lc, relative, shell=False):
    kind = "prescribed shell displacement" if shell else "prescribed displacement"
    return (
        f'\t\t<bc name="{name}" node_set="{node_set}" type="{kind}">\n'
        f"\t\t\t<dof>{dof}</dof>\n"
        f'\t\t\t<value lc="{lc}">{value:.17g}</value>\n'
        f"\t\t\t<relative>{relative}</relative>\n\t\t</bc>"
    )


def hold(node_set, lc, x=0.0, prefix="hold"):
    """x, y, z and sx, sy, sz of a node set with `relative` 1; x and sx move by `x`."""
    rows = [prescribed(f"{prefix}_{d}", node_set, d, x if d == "x" else 0.0, lc, 1) for d in "xyz"]
    rows += [prescribed(f"{prefix}_s{d}", node_set, f"s{d}", x if d == "x" else 0.0, lc, 1, shell=True) for d in "xyz"]
    return rows


def ring(case):
    dynamic = case == "dynamic"
    # Step 1 runs over [0, T], step 2 over [T, 2T].
    T = 0.01 if dynamic else 1.0
    rows = "\n".join(f'\t\t\t<node id="{i}">{x:.17g},{y:.17g},{z:.17g}</node>' for i, (x, y, z) in nodes().items())
    elems = "\n".join(f'\t\t\t<elem id="{i}">{",".join(map(str, c))}</elem>' for i, c in elements().items())
    inner = [nid(i, ACROSS) for i in range(AROUND)]
    annulus = [nid(i, 0) for i in range(AROUND)]
    moves = arc_moves()
    domain, data = domain_xml()
    pin = "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n"
    spin = "\t\t\t<sx_dof>1</sx_dof><sy_dof>1</sy_dof><sz_dof>1</sz_dof>\n"
    if case == "top_level":
        top = hold("inner", 1, prefix="pin")
    else:
        top = [
            f'\t\t<bc name="pin" node_set="inner" type="zero displacement">\n{pin}\t\t</bc>',
            f'\t\t<bc name="pin_shell" node_set="inner" type="zero shell displacement">\n{spin}\t\t</bc>',
        ]
    move = [
        prescribed(f"move_{d}_{i}", f"arc_{i}", d, u[k], 1, 0) for i, u in moves.items() for k, d in enumerate("xyz")
    ]
    loads = [
        '\t\t<surface_load name="p" surface="face" type="pressure">\n'
        f'\t\t\t<pressure lc="2">-{PRESSURE:g}</pressure>\n'
        "\t\t\t<symmetric_stiffness>1</symmetric_stiffness>\n"
        "\t\t\t<linear>0</linear>\n\t\t\t<shell_bottom>0</shell_bottom>\n"
        "\t\t</surface_load>"
    ]
    if dynamic:
        loads.append(f'\t\t<body_load elem_set="Ring" type="mass damping">\n\t\t\t<C>{DAMPING:g}</C>\n\t\t</body_load>')
    step = _dynamic_control(steps=10, dt=T / 10) if dynamic else control("STATIC", steps=10, dt=T / 10)
    return deck(
        inspect.cleandoc(__doc__) + f"\n\nThis input: the case `{case}`.",
        [
            section("Material", material_xml(1, "m", "lee_sacks")),
            section(
                "Mesh",
                f'\t\t<Nodes name="Object1">\n{rows}\n\t\t</Nodes>',
                f'\t\t<Elements type="quad4" name="Ring">\n{elems}\n\t\t</Elements>',
                nodeset("inner", inner),
                nodeset("annulus", annulus),
                *(nodeset(f"arc_{i}", [nid(i, 0)]) for i in moves),
                surface("face", list(elements().values())),
            ),
            domain,
            data,
            section("Boundary", *top),
            section("Loads", *loads),
            section(
                "Step",
                step_xml(1, "move", step, section("Boundary", *move)),
                step_xml(2, "load", step, section("Boundary", *hold("annulus", 3, SHIFT if case == "value" else 0.0))),
            ),
            section(
                "LoadData",
                load_curve(1, [(0, 0), (T, 1)]),
                load_curve(2, [(T, 0), (2 * T, 1)]),
                load_curve(3, [(T, 0), (2 * T, 1)]),
            ),
            output(
                '<node_data data="ux;uy;uz" delim=","/>',
                f'<node_data data="Rx;Ry;Rz" delim=",">{",".join(map(str, annulus))}</node_data>',
                f'<element_data data="{S_VARS}" delim=","/>',
            ),
        ],
    )


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    tags = [
        "several steps",
        "elastic-shell",
        "pressure",
        "prescribed displacement",
        "prescribed shell displacement",
        "relative",
    ]
    return {
        "sh_relative_hold_ring_static": (ring("static"), 2, tags),
        "sh_relative_hold_ring_dynamic": (ring("dynamic"), 2, [*tags, "dynamic", "mass damping"]),
        "sh_relative_hold_ring_value": (ring("value"), 2, [*tags, "load curve"]),
        "sh_relative_hold_ring_top_level": (ring("top_level"), 2, tags),
    }
