"""A prestrain from a flat template on a tri3 shell, written by generate.py.

Handoff X, step X3, the prestrain route (docs/design/patch_planning.md,
section 6): the mesh is the planned 3D surface, and each element carries
the prestrain gradient F0 that takes its triangle in a flat template to its
triangle on the surface (materials/template_prestrain.py). The basics, on one
tri3 `elastic-shell` element of "prestrain elastic" around neo-Hookean, F0
as a map over the elements (<F0 type="map">, a "mat3" <ElementData>).

Cases
    tp_tri3_held    the element tipped out of the xy plane, every node held
                    on both faces, `ramp` from 0 to 1 on a load curve: the
                    stress is the child's at Fp = (1 - ramp) I + ramp F0
    tp_tri3_relax   the element in the xy plane, free to take the shape of
                    its template in that plane: the ramp from 0 to 1, and at
                    the end no stress and the template's shape
"""

import inspect

import numpy as np
from generate import S_VARS, control, deck, load_curve, nodeset, output, section

from febio_warp.materials.template_prestrain import element_data_xml, template_prestrain_numpy

THICKNESS = 0.1
MATERIAL = (
    '\t\t<material id="1" name="m" type="prestrain elastic">\n\t\t\t<density>1</density>\n'
    '\t\t\t<elastic type="neo-Hookean">\n\t\t\t\t<density>1</density>\n'
    "\t\t\t\t<E>1</E>\n\t\t\t\t<v>0.3</v>\n\t\t\t</elastic>\n"
    '\t\t\t<prestrain type="prestrain gradient">\n'
    '\t\t\t\t<ramp lc="1">1</ramp>\n\t\t\t\t<F0 type="map">F0_map</F0>\n'
    "\t\t\t</prestrain>\n\t\t</material>"
)

#: tp_tri3_held: the surface is the element of the sm_tri3_ cases (tipped
#: out of the xy plane); the template is a triangle of other edge lengths
#: and angles, so that F0 has a rotation, two stretches and a shear.
HELD_SURFACE = np.array([[0.0, 0.0, 0.0], [1.0, 0.1, 0.1], [0.2, 1.0, 0.05]])
HELD_TEMPLATE = np.array([[0.0, 0.0], [0.9, 0.0], [0.1, 1.1]])

#: tp_tri3_relax: the surface is the right triangle with unit legs in the xy
#: plane; the template has node 2 on the x axis, so that the element can
#: take its shape with node 1 held and node 2 on y = 0.
RELAX_SURFACE = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
RELAX_TEMPLATE = np.array([[0.0, 0.0], [0.85, 0.0], [0.15, 1.1]])


def _shell(surface, template, doc, boundary):
    F0 = template_prestrain_numpy(surface, template, [[0, 1, 2]])
    node_rows = "\n".join(
        f'\t\t\t<node id="{i + 1}">{x:.17g},{y:.17g},{z:.17g}</node>' for i, (x, y, z) in enumerate(surface)
    )
    return deck(
        doc,
        [
            control(steps=10, dt=0.1),
            section("Material", MATERIAL),
            section(
                "Mesh",
                f'\t\t<Nodes name="Object1">\n{node_rows}\n\t\t</Nodes>',
                '\t\t<Elements type="tri3" name="Part1">\n\t\t\t<elem id="1">1,2,3</elem>\n\t\t</Elements>',
                nodeset("all", [1, 2, 3]),
                nodeset("n1", [1]),
                nodeset("n2", [2]),
            ),
            section(
                "MeshDomains",
                '\t\t<ShellDomain name="Part1" mat="m" type="elastic-shell">\n'
                f"\t\t\t<shell_thickness>{THICKNESS:g}</shell_thickness>\n\t\t</ShellDomain>",
            ),
            section("MeshData", element_data_xml(F0, "F0_map", "Part1")),
            section("Boundary", *boundary),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            output(
                '<node_data data="ux;uy;uz" delim=","/>',
                f'<element_data data="{S_VARS}" delim=","/>',
            ),
        ],
    )


def _fix(name, node_set, front, back):
    rows = []
    if front:
        rows.append(
            f'\t\t<bc name="{name}" node_set="{node_set}" type="zero displacement">\n'
            "\t\t\t" + "".join(f"<{d}_dof>1</{d}_dof>" for d in front) + "\n\t\t</bc>"
        )
    if back:
        rows.append(
            f'\t\t<bc name="{name}_back" node_set="{node_set}" type="zero shell displacement">\n'
            "\t\t\t" + "".join(f"<{d}_dof>1</{d}_dof>" for d in back) + "\n\t\t</bc>"
        )
    return rows


def held():
    """One tri3 `elastic-shell` element of "prestrain elastic", held.

    The element is tipped out of the xy plane (nodes at (0, 0, 0),
    (1, 0.1, 0.1) and (0.2, 1, 0.05)); its template is the flat triangle
    (0, 0), (0.9, 0), (0.1, 1.1). F0 = [s1 s2 n] [t1 t2 e3]^-1 takes the
    template's edges to the element's and e3 to its normal
    (materials/template_prestrain.py), given as a map over the elements.
    Every node is held on both faces, and `ramp` goes from 0 to 1 over ten
    static steps on a load curve, so F = I throughout and the stress is that
    of neo-Hookean (E = 1, v = 0.3) at Fp = (1 - ramp) I + ramp F0.
    Thickness {thickness:g} from the domain.
    """
    doc = inspect.cleandoc(held.__doc__).format(thickness=THICKNESS)
    return _shell(HELD_SURFACE, HELD_TEMPLATE, doc, _fix("hold", "all", "xyz", ("sx", "sy", "sz")))


def relax():
    """One tri3 `elastic-shell` element of "prestrain elastic", let go.

    The element is the right triangle (0, 0, 0), (1, 0, 0), (0, 1, 0); its
    template is (0, 0), (0.85, 0), (0.15, 1.1), with F0 as in tp_tri3_held.
    Node 1 is held in x and y on both faces, node 2 in y on both faces, and
    every node in z on both faces, which leaves the element free to deform in
    its plane and holds its rigid motions. `ramp` goes from 0 to 1 over ten
    static steps on a load curve. At the end the element has taken its
    template's shape, front and back faces alike: node 2 at (0.85, 0, 0),
    node 3 at (0.15, 1.1, 0), and the stress is zero. Neo-Hookean (E = 1,
    v = 0.3), thickness {thickness:g} from the domain.
    """
    doc = inspect.cleandoc(relax.__doc__).format(thickness=THICKNESS)
    boundary = (
        _fix("plane", "all", "z", ("sz",)) + _fix("n1", "n1", "xy", ("sx", "sy")) + _fix("n2", "n2", "y", ("sy",))
    )
    return _shell(RELAX_SURFACE, RELAX_TEMPLATE, doc, boundary)


def cases():
    return {
        "tp_tri3_held": (held(), 1, ["prestrain elastic", "elastic-shell", "tri3", "template prestrain"]),
        "tp_tri3_relax": (relax(), 1, ["prestrain elastic", "elastic-shell", "tri3", "template prestrain"]),
    }
