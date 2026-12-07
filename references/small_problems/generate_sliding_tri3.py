"""Small inputs for sliding-elastic contact with tri3 facets between two bodies that move (Handoff AG, piece 4c, December 2026).

The blocks of generate_sliding.py (`sd_blocks_*`) with the hex8 of one or
both blocks cut into two penta6 wedges along a diagonal of their bottom
face, so that the faces in contact are tri3 facets. In stages, from one
element to the blocks:

    st_wedges_press      one hex8 of the upper block cut into two wedges
                         (two tri3 primary facets) pressed onto one hex8
                         (a quad4 secondary facet) and slid a little; one
                         pass
    st_blocks_tri3_primary
                         the blocks of `sd_blocks_one_pass` with the upper
                         block in wedges: tri3 primary facets on a quad4
                         secondary surface, one pass, points that come into
                         contact, leave it in tension and pass from facet
                         to facet
    st_blocks_tri3_secondary
                         the lower block in wedges: quad4 primary facets on
                         a tri3 secondary surface
    st_blocks_two_pass   both blocks in wedges, two passes, under a solver
                         that asks for a symmetric stiffness (FEBio keeps
                         the lower triangle of the interface's stiffness)
    st_blocks_mixed      half of each block in wedges: surfaces of tri3 and
                         quad4 facets, two passes
    st_blocks_tension    the upper block in wedges with `tension` 1 and an
                         `offset`, pressed and pulled apart

The references are made with a FEBio build with MKL Pardiso, as those of
generate_sliding.py.
"""

from __future__ import annotations

import inspect

from generate import S_VARS, Grid, control, deck, load_curve, material_xml, nodeset, output, section
from generate_sliding import CURVE, sliding_xml


def _wedges(cells):
    """Each hex8 cut along the diagonal 0-2 of its bottom face into two penta6
    (FEBio's node order: the lower triangle, then the upper one)."""
    out = []
    for c in cells:
        out.append([c[0], c[1], c[2], c[4], c[5], c[6]])
        out.append([c[0], c[2], c[3], c[4], c[6], c[7]])
    return out


def _tri_bottom(c):
    """The two tri3 facets of the bottom face of a hex8 cut into wedges, facing -z."""
    return [[c[0], c[2], c[1]], [c[0], c[3], c[2]]]


def _tri_top(c):
    """The two tri3 facets of the top face of a hex8 cut into wedges, facing +z."""
    return [[c[4], c[5], c[6]], [c[4], c[6], c[7]]]


def _quad_bottom(c):
    return [c[3], c[2], c[1], c[0]]


def _quad_top(c):
    return [c[4], c[5], c[6], c[7]]


class _Part:
    """A block of hex8, some cut into penta6: its Elements sections and the
    facets of its bottom (side 0) or top (side 1) face."""

    def __init__(self, grid, name, wedge, first_elem):
        self.grid, self.name = grid, name
        self.hexes = {e: c for e, c in grid.elems.items() if not wedge(grid, c)}
        self.cut = {e: c for e, c in grid.elems.items() if wedge(grid, c)}
        self.first_elem = first_elem

    def elements_xml(self):
        rows, e = [], self.first_elem
        out = []
        if self.hexes:
            rows = []
            for c in self.hexes.values():
                rows.append(f'\t\t\t<elem id="{e}">{",".join(map(str, c))}</elem>')
                e += 1
            out.append(f'\t\t<Elements type="hex8" name="{self.name}Hex">\n' + "\n".join(rows) + "\n\t\t</Elements>")
        if self.cut:
            rows = []
            for w in _wedges(self.cut.values()):
                rows.append(f'\t\t\t<elem id="{e}">{",".join(map(str, w))}</elem>')
                e += 1
            out.append(
                f'\t\t<Elements type="penta6" name="{self.name}Wedge">\n' + "\n".join(rows) + "\n\t\t</Elements>"
            )
        self.next_elem = e
        return out

    def domains(self):
        return [
            f'\t\t<SolidDomain name="{self.name}{kind}" mat="m"/>'
            for kind, part in (("Hex", self.hexes), ("Wedge", self.cut))
            if part
        ]

    def face(self, side):
        """(tag, nodes) of the facets of the bottom (0) or top (1) face, in the order of the cells."""
        nz = self.grid.n[2]
        layer = 0 if side == 0 else nz - 1
        nx, ny = self.grid.n[0], self.grid.n[1]
        out = []
        for e, c in self.grid.elems.items():
            k = (e - self.grid.first_elem) // (nx * ny)
            if k != layer:
                continue
            if e in self.cut:
                out += [("tri3", f) for f in (_tri_bottom(c) if side == 0 else _tri_top(c))]
            else:
                out.append(("quad4", _quad_bottom(c) if side == 0 else _quad_top(c)))
        return out


def _surface(name, facets):
    rows = "\n".join(f'\t\t\t<{tag} id="{i + 1}">{",".join(map(str, f))}</{tag}>' for i, (tag, f) in enumerate(facets))
    return f'\t\t<Surface name="{name}">\n{rows}\n\t\t</Surface>'


def _moved(name, dof, value, lc):
    return (
        f'\t\t<bc name="{name}" node_set="upper_top" type="prescribed displacement">\n'
        f'\t\t\t<dof>{dof}</dof>\n\t\t\t<value lc="{lc}">{value:g}</value>\n\t\t\t<relative>0</relative>\n\t\t</bc>'
    )


def _blocks(doc, contact, press, slide, upper_wedge, lower_wedge, symmetric=False, single=False):
    """The blocks of generate_sliding.py (`single`: one hex8 each), with the
    cells for which `upper_wedge` / `lower_wedge` is true cut into wedges."""
    if single:
        lower = Grid((1, 1, 1), (2.0, 2.0, 1.0))
        upper = Grid((1, 1, 1), (1.0, 1.0, 0.5), origin=(0.4, 0.5, 1.05), first_node=9)
        steps = 10
    else:
        lower = Grid((4, 3, 1), (4.0, 3.0, 1.0))
        upper = Grid(
            (3, 2, 2), (1.8, 1.6, 1.0), origin=(0.6, 0.7, 1.05), first_node=41,
            mapping=lambda x, y, z: (x, y, z + CURVE * (x - 1.5) ** 2 * (2.05 - z)))  # fmt: skip
        steps = 20
    low = _Part(lower, "Lower", lower_wedge, 1)
    low_xml = low.elements_xml()
    up = _Part(upper, "Upper", upper_wedge, low.next_elem)
    up_xml = up.elements_xml()
    text = deck(
        doc,
        [
            control(steps=steps, dt=0.1 if not single else 0.2),
            section("Material", material_xml(1, "m", "neo_hookean")),
            section(
                "Mesh",
                lower.nodes_xml("Object1"),
                upper.nodes_xml("Object2"),
                *low_xml,
                *up_xml,
                nodeset("lower_bottom", lower.face_nodes(2, 0)),
                nodeset("upper_top", upper.face_nodes(2, 1)),
                _surface("upper_bottom", up.face(0)),
                _surface("lower_top", low.face(1)),
                '\t\t<SurfacePair name="slide">\n\t\t\t<primary>upper_bottom</primary>\n'
                "\t\t\t<secondary>lower_top</secondary>\n\t\t</SurfacePair>",
            ),
            section("MeshDomains", *low.domains(), *up.domains()),
            section(
                "Boundary",
                '\t\t<bc name="hold" node_set="lower_bottom" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
                '\t\t<bc name="guide" node_set="upper_top" type="zero displacement">\n'
                "\t\t\t<x_dof>0</x_dof><y_dof>1</y_dof><z_dof>0</z_dof>\n\t\t</bc>",
                _moved("press", "z", 1.0, 1),
                _moved("slide", "x", 1.0, 2),
            ),
            section("Contact", contact),
            section("LoadData", load_curve(1, press), load_curve(2, slide)),
            output(
                '<node_data data="ux;uy;uz" delim=","/>',
                f'<element_data data="{S_VARS}" delim=","/>',
            ),
        ],
    )
    if not symmetric:
        old = "<symmetric_stiffness>symmetric</symmetric_stiffness>"
        assert text.count(old) == 1
        text = text.replace(old, "<symmetric_stiffness>non-symmetric</symmetric_stiffness>")
    return text


def _every(grid, c):
    return True


def _none(grid, c):
    return False


def _even_columns(grid, c):
    """The cells of even index along x."""
    return (c[0] - grid.first_node) % (grid.n[0] + 1) % 2 == 0


def wedges_press():
    """One hex8 cut into two penta6 wedges pressed onto one hex8 and slid along it.

    The lower block is one neo-Hookean hex8, 2 x 2 x 1, its base fixed. The
    upper block is one 1 x 1 x 0.5 hex8 cut along a diagonal of its bottom
    face into two penta6, 0.05 above it, so its bottom face is two tri3
    facets, each with FEBio's three integration points (FE_TRI3G3). Its top
    is moved down by 0.2 over five time steps of 0.2 and then along x by
    0.3 over five more. The bottom of the upper block is the primary of a
    `sliding-elastic` interface, one pass, penalty 5, no friction, `tension`
    0; the top of the lower block, one quad4, the secondary. The solver's
    matrix is non-symmetric.

    Logged: the displacement of every node and the stress of every element.
    """
    return _blocks(
        inspect.cleandoc(wedges_press.__doc__),
        sliding_xml(),
        [(0, 0), (1, -0.2), (2, -0.2)],
        [(0, 0), (1, 0), (2, 0.3)],
        _every,
        _none,
        single=True,
    )


def blocks(kind):
    """The blocks of `sd_blocks_one_pass` with {what}.

    A neo-Hookean block of 4 x 3 x 1 cells with its base fixed. Above it a
    neo-Hookean block of 3 x 2 x 2 cells, narrower, whose lower face is
    convex across x: 0.05 above the lower block along its middle line and
    {rise:g} more at its two edges. A cell cut into wedges is two penta6
    along a diagonal of its bottom face, and its bottom and top faces are
    then two tri3 facets, each with FEBio's three integration points
    (FE_TRI3G3). The top of the upper block is moved down by 0.3 over ten
    time steps and then along x by 0.9 over ten more. The lower face of the
    upper block is the primary of a `sliding-elastic` interface, the upper
    face of the lower block the secondary. No friction; {how}

    Logged: the displacement of every node and the stress of every element.
    """
    press, slide = [(0, 0), (1, -0.3), (2, -0.3)], [(0, 0), (1, 0), (2, 0.9)]
    one = "one pass, a penalty of 5, `tension` 0; the solver's matrix is non-symmetric."
    two = (
        "two passes, a penalty of 1, `tension` 0, and a solver that asks for a symmetric stiffness, under "
        "which FEBio stores one triangle of the interface's stiffness."
    )

    what, how, contact, upper, lower, symmetric = {
        "tri3_primary": ("the upper block cut into wedges: tri3 primary facets on quad4 secondary facets", one,
                         sliding_xml(), _every, _none, False),
        "tri3_secondary": ("the lower block cut into wedges: quad4 primary facets on tri3 secondary facets", one,
                           sliding_xml(), _none, _every, False),
        "two_pass": ("both blocks cut into wedges: tri3 facets on both surfaces", two,
                     sliding_xml(penalty=1.0, two_pass=1), _every, _every, True),
        "mixed": ("the cells of even index along x of both blocks cut into wedges: surfaces of tri3 and quad4 facets", two,
                  sliding_xml(penalty=1.0, two_pass=1), _even_columns, _even_columns, True),
    }[kind]  # fmt: skip
    doc = inspect.cleandoc(blocks.__doc__).format(what=what, rise=CURVE * 0.9**2, how=how)
    return _blocks(doc, contact, press, slide, upper, lower, symmetric=symmetric)


def blocks_tension():
    """The blocks of `st_blocks_tri3_primary` with tension and an offset.

    The upper block cut into wedges (tri3 primary facets, quad4 secondary
    facets); `tension` 1 and `offset` 0.03, one pass, a penalty of 5. The
    top of the upper block is moved down by 0.2 over ten time steps and then
    up to 0.1 above where it started over ten more, without sliding: the
    points that project on the lower block within the search radius act
    from the start and hold on as the blocks are pulled apart.

    Logged: the displacement of every node and the stress of every element.
    """
    return _blocks(
        inspect.cleandoc(blocks_tension.__doc__),
        sliding_xml(tension=1, offset=0.03),
        [(0, 0), (1, -0.2), (2, 0.1)],
        [(0, 0), (2, 0)],
        _every,
        _none,
    )


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    tags = ["sliding-elastic", "deformable secondary", "tri3"]
    return {
        "st_wedges_press": (wedges_press(), 2, [*tags, "penta6"]),
        "st_blocks_tri3_primary": (blocks("tri3_primary"), 2, [*tags, "penta6"]),
        "st_blocks_tri3_secondary": (blocks("tri3_secondary"), 2, [*tags, "penta6"]),
        "st_blocks_two_pass": (blocks("two_pass"), 2, [*tags, "penta6", "two_pass"]),
        "st_blocks_mixed": (blocks("mixed"), 2, [*tags, "penta6", "two_pass", "quad4"]),
        "st_blocks_tension": (blocks_tension(), 2, [*tags, "penta6", "tension", "offset"]),
    }
