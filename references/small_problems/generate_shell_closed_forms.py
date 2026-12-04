"""Shells against closed forms (Handoff X1), written by generate.py.

FEBio's `elastic-shell` on tri3 and on quad4, `isotropic elastic`
(St. Venant-Kirchhoff, E = 10 MPa, v = 0.3), on five problems whose answer is
known in closed form. Each is run once in FEBio, so a case measures two
things: FEBio-Warp against FEBio (the port), and both against the closed form
(the element). The grid of every problem is the element (tri3, quad4), the
thickness t (0.1, 0.3, 1.0 mm) and the nominal mesh edge h (1.0, 0.5 mm).
Units: mm, MPa, N.

Cases (sh_cf_<problem>_<element>_t<t>_h<h>, t01 = 0.1 mm, h05 = 0.5 mm)
    biaxial        a 10 mm square stretched by 1.05 in x and y, every face
                   held at its edge: a homogeneous membrane state, exact for
                   any element that passes the patch test.
    cantilever     a strip 10 mm long and 2 mm wide, clamped at one end,
                   with a line force across the other, uy held everywhere
                   (cylindrical bending, the plate modulus).
    clamped        a 20 mm square plate, all four edges clamped, under a
                   uniform pressure.
    simple         the same plate with its edges simply supported on the
                   midsurface.
    hencky_<rim>   a disk of radius 10 mm (a quarter, with symmetry on the
                   cut edges) under a uniform pressure, deflected
                   to 0.2 of its radius: Hencky's membrane. The rim three
                   ways: mid (the midsurface pinned), front (the front face
                   pinned, the back face free) and clamp (both faces held).

FEBio's EAS and ANS shells (December 4, 2026; step 5 of the patch order)
    The quad4 cases of biaxial, cantilever, clamped, simple and hencky_mid
    again on FEBio's `elastic-shell-eas` and `elastic-shell-ans` domains
    (FEElasticEASShellDomain, FEElasticANSShellDomain), the same mesh, loads
    and edges: sh_cf_<problem>_quad4_<eas|ans>_<t>_<h>. Only the domain type
    and a last paragraph of the comment differ; the `elastic-shell` inputs
    are as they were. FEBio-Warp does not build these domains; the
    references measure the two formulations against the closed forms
    (docs/design/elements.md, section 5, "EAS and ANS shells").

How the edge is held on a two-face shell
    A shell node carries the `displacement` u of its front face (the node
    itself) and the `shell displacement` w of its back face (the node less
    its director, d = t n). FEBio interpolates linearly between the faces,
    x = r - D (1 - eta) / 2 for eta in [-1, 1] (FESSIShellDomain::
    CoBaseVectors, FEBioMech/FESSIShellDomain.cpp at e4df3f8), so the
    midsurface moves by (u + w) / 2 and the director turns by u - w.

    clamped   `zero displacement` x, y, z and `zero shell displacement`
              sx, sy, sz: position and rotation held.
    mid pin   for each rim node and each component c, a `linear constraint`
              boundary condition (FELinearConstraint) with parent <c> and
              child s<c> of the same node, value -1, offset 0: u = -w, so the
              midsurface stays where the mesh puts it and the director is
              free to turn. This is the true simple support (and the pin of
              a membrane) at the mesh position; it needs no offset.
              The parent is the front face on purpose. With the parent on
              the shell displacement (s<c> = -<c>) FEBio 4.13.0 appears not
              to carry the parent's residual and stiffness to the child for
              an elastic-shell element: FELinearConstraintManager::
              AssembleResidual and AssembleStiffness (FECore/
              FELinearConstraintManager.cpp, lines 381, 428, 432 at e4df3f8)
              look the constraint up as m_LCT(en[nodei], i % ndn), the
              element-local position of the degree of freedom, and an
              elastic-shell element packs x, y, z, sx, sy, sz (local 3 to 5)
              where sx is global 12 (FEElasticShellDomain::UnpackLM, FEBioMech/
              FESolidModule.cpp). Parent and child swapped, the lookup finds
              the parent (local 0 to 2 equal global 0 to 2) and FEBio and
              FEBio-Warp agree. sh_cf_hencky_mid_sx_parent_tri3_t01_h10 keeps
              the other form as the record of the difference.
    front pin `zero displacement` x, y, z only; the back face is free. The
              support acts t / 2 off the midsurface, so turning the edge
              moves the midsurface in its plane: an eccentric support,
              stiffer than the midsurface pin in bending.

What is logged
    The front-face displacement of a line of probe nodes (the middle row of
    a plate, the +x radius of the disk, every node of the strip and of the
    stretched square) and the stress of the elements along that line, at
    every time step. The closed form names the midsurface; the front face
    differs from it by the change of thickness, which is second order in
    these cases (checked in FEBio-Warp, which has both faces).

Closed forms (each written into shell_closed_forms.json with its source)
    biaxial     St. Venant-Kirchhoff, F = diag(s, s, s_z), plane stress:
                E_11 = (s^2 - 1)/2, E_33 = -lambda 2 E_11 / (lambda + 2 mu),
                S_11 = lambda (2 E_11 + E_33) + 2 mu E_11, Cauchy
                sigma_xx = S_11 / s_z. Exact (FEBio manual, section 4.1.3.9,
                "isotropic elastic": W = lambda/2 (tr E)^2 + mu E:E).
    cantilever  tip deflection P L^3 / (3 D b) with D = E t^3 / (12 (1 - v^2))
                (Timoshenko and Woinowsky-Krieger, Theory of Plates and
                Shells, 1959, section 2: cylindrical bending), plus the
                shear deflection of Timoshenko's beam, P L / (kappa G b t)
                with kappa = 5/6, which is 0.9 % at t = 1 and below 0.1 %
                at t = 0.3.
    clamped     centre deflection 0.00126 q a^4 / D (Timoshenko and
                Woinowsky-Krieger, section 44, Table 35; independent of v).
    simple      centre deflection by Navier's series (Timoshenko and
                Woinowsky-Krieger, section 30, eq. 133), summed here to
                m, n = 199: 0.0040624 q a^4 / D, independent of v.
    hencky      centre deflection w0 = 0.65344 a (q a / (E t))^(1/3) at
                v = 0.3, the membrane with its rim held in its plane (Hencky,
                Z. Math. Phys. 63, 1915; Fichter, NASA TP-3658, 1997, gives
                0.653). Computed here by shooting on Hencky's equation
                S'' + 3 S'/r = -1 / (8 S^2), S'(0) = 0, (1 - v) S(1) + S'(1) = 0,
                with w0 = int_0^1 r / (2 S) dr (Foppl strains).

Regimes, and where no closed form applies
    The plate loads give a Kirchhoff deflection of 0.01 t: small deflection,
    so membrane action changes it by well under 0.1 %. Kirchhoff leaves out
    the shear deflection: at t = 1 mm (a / t = 20) Mindlin's Navier series
    adds 1.3 % for the simple support (written beside the Kirchhoff value);
    for the clamped plate the shear part is larger and is not computed here,
    so its t = 1 rows are flagged "thick". At t = 0.1 and 0.3 it is under
    0.2 %.
    Hencky's load gives w0 = 2 mm = 0.2 a (membrane strain about 3 %). That
    is 20 thicknesses at t = 0.1 (membrane), 6.7 at t = 0.3 (near membrane:
    the bending stiffness carries a few percent of the load), and 2 at
    t = 1.0, where plate and membrane act together and no closed form
    applies: those rows compare FEBio-Warp with FEBio only.

A property of the element, not of the closed form
    Because the two faces are joined by a straight line, the strain through
    the thickness is one value at each point of the midsurface. Bending
    needs it to vary (Poisson), so a bent `elastic-shell` carries sigma_zz
    = lambda kappa z and bends with lambda + 2 mu in place of
    E / (1 - v^2): its bending stiffness is that of a Kirchhoff plate with
    E' = E / (1 - v^2) and v' = v / (1 - v), and a plate deflection is
    (1 - 2 v) / (1 - v)^2 = 0.816 of Kirchhoff's at v = 0.3 (the deflections
    here depend on D alone). The membrane cases are not affected.

Mesh
    Structured quad4; tri3 is the same nodes with each quad cut along
    alternating diagonals. The disk is an O-grid: a central square of half
    side 0.45 a and four blocks blended to the rim, with an even number n of
    cells per quarter so that a node sits at the centre and the rim edge is
    about h.
"""

from __future__ import annotations

import functools
import inspect
import json
import math
from pathlib import Path

from generate import control, deck, load_curve, nodeset, section

HERE = Path(__file__).parent

E, NU = 10.0, 0.3  # MPa; isotropic elastic
LAMBDA = E * NU / ((1 + NU) * (1 - 2 * NU))
MU = E / (2 * (1 + NU))
THICKNESSES = {"t01": 0.1, "t03": 0.3, "t10": 1.0}
EDGES = {"h10": 1.0, "h05": 0.5}
ELEMENTS = ("tri3", "quad4")
SHELL = "elastic-shell"
#: FEBio's two other shell domains of quad4 (FEElasticEASShellDomain,
#: FEElasticANSShellDomain), run on the quad4 cases of the grid only, with the
#: suffix of their case names (sh_cf_<problem>_quad4_<suffix>_<t>_<h>).
FORMULATIONS = {"elastic-shell-eas": "eas", "elastic-shell-ans": "ans"}
STRETCH = 1.05  # biaxial
SQUARE = 10.0  # side of the stretched square, mm
STRIP = (10.0, 2.0)  # length and width of the cantilever strip, mm
PLATE = 20.0  # side of the plates, mm
RADIUS = 10.0  # of Hencky's disk, mm
HENCKY_W0 = 0.2  # Hencky's centre deflection over the radius
KAPPA = 5.0 / 6.0  # shear factor of Timoshenko's beam and Mindlin's plate
CLAMPED_SQUARE = 0.00126  # Timoshenko and Woinowsky-Krieger, Table 35
SMALL = 0.01  # Kirchhoff deflection of the plate cases, in thicknesses


# --------------------------------------------------------------------------
# Closed forms
# --------------------------------------------------------------------------
def plate_modulus(t):
    """Kirchhoff's D = E t^3 / (12 (1 - v^2))."""
    return E * t**3 / (12 * (1 - NU**2))


def navier_simple_square(t=None, terms=199):
    """Centre deflection of a simply supported square plate over q a^4 / D.

    Navier's series (Timoshenko and Woinowsky-Krieger, section 30, eq. 133):
    w = 16 q / (pi^6 D) sum_{m, n odd} sin(m pi/2) sin(n pi/2) / (m n (m^2 + n^2)^2) a^4.
    With a thickness t, each term takes Mindlin's shear factor
    1 + D pi^2 (m^2 + n^2) / (a^2 kappa G t) (the hard simple support).
    """
    G = E / (2 * (1 + NU))
    total = 0.0
    for m in range(1, terms + 1, 2):
        for n in range(1, terms + 1, 2):
            sign = (-1) ** ((m - 1) // 2 + (n - 1) // 2)
            term = sign / (m * n * (m * m + n * n) ** 2)
            if t is not None:
                term *= 1 + plate_modulus(t) * math.pi**2 * (m * m + n * n) / (PLATE**2 * KAPPA * G * t)
            total += term
    return 16 / math.pi**6 * total


@functools.cache
def hencky_constants(steps=4000):
    """Hencky's w0 / (a (q a / (E t))^(1/3)) and sigma_0 / (E q^2 a^2 / t^2)^(1/3).

    Shooting on S'' + 3 S'/r = -1 / (8 S^2) for the radial stress resultant
    S (over E t (q a / E t)^(2/3), r over a), with S'(0) = 0 and the rim held
    in its plane, (1 - v) S(1) + S'(1) = 0; then w0 = int_0^1 r / (2 S) dr.
    Fourth-order Runge-Kutta from r0 with the series S = S0 - r^2 / (64 S0^2),
    and bisection on S0. Pure Python, so the generator needs nothing else.
    """
    r0 = 1e-4

    def integrate(S0):
        def f(r, y):
            return (y[1], -1 / (8 * y[0] ** 2) - 3 * y[1] / r, r / (2 * y[0]))

        y = (S0 - r0**2 / (64 * S0**2), -r0 / (32 * S0**2), r0**2 / (4 * S0))
        dr = (1 - r0) / steps
        r = r0
        for _ in range(steps):
            k1 = f(r, y)
            k2 = f(r + dr / 2, tuple(a + dr / 2 * b for a, b in zip(y, k1)))
            k3 = f(r + dr / 2, tuple(a + dr / 2 * b for a, b in zip(y, k2)))
            k4 = f(r + dr, tuple(a + dr * b for a, b in zip(y, k3)))
            y = tuple(a + dr / 6 * (b + 2 * c + 2 * d + e) for a, b, c, d, e in zip(y, k1, k2, k3, k4))
            r += dr
        return y

    lo, hi = 0.2, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        S1, dS1, _ = integrate(mid)
        if (1 - NU) * S1 + dS1 > 0:
            hi = mid
        else:
            lo = mid
    S0 = (lo + hi) / 2
    return integrate(S0)[2], S0


def biaxial_stress(s=STRETCH):
    """Cauchy sigma_xx and the thickness stretch of St. Venant-Kirchhoff under
    F = diag(s, s, s_z) with sigma_zz = 0."""
    E11 = (s * s - 1) / 2
    E33 = -LAMBDA * 2 * E11 / (LAMBDA + 2 * MU)
    S11 = LAMBDA * (2 * E11 + E33) + 2 * MU * E11
    sz = math.sqrt(1 + 2 * E33)
    return S11 / sz, sz


# --------------------------------------------------------------------------
# Meshes
# --------------------------------------------------------------------------
class ShellMesh:
    """Nodes and quad4 cells of a flat sheet at z = 0, numbered from 1."""

    def __init__(self):
        self.nodes: list[tuple[float, float]] = []
        self.quads: list[list[int]] = []
        self._ids: dict[tuple[int, int], int] = {}

    def node(self, x, y):
        key = (round(x * 1e9), round(y * 1e9))
        if key not in self._ids:
            self.nodes.append((x, y))
            self._ids[key] = len(self.nodes)
        return self._ids[key]

    def cells(self, element):
        """quad4 cells, or each cut into two tri3 along alternating diagonals."""
        if element == "quad4":
            return [list(q) for q in self.quads]
        out = []
        for k, (a, b, c, d) in enumerate(self.quads):
            if k % 2 == 0:
                out += [[a, b, c], [a, c, d]]
            else:
                out += [[a, b, d], [b, c, d]]
        return out

    def find(self, pred):
        return [i + 1 for i, (x, y) in enumerate(self.nodes) if pred(x, y)]

    def xml(self, element):
        nodes = "\n".join(f'\t\t\t<node id="{i + 1}">{x:.17g},{y:.17g},0</node>' for i, (x, y) in enumerate(self.nodes))
        elems = "\n".join(
            f'\t\t\t<elem id="{k + 1}">{",".join(map(str, c))}</elem>' for k, c in enumerate(self.cells(element))
        )
        return (
            f'\t\t<Nodes name="Object1">\n{nodes}\n\t\t</Nodes>\n'
            f'\t\t<Elements type="{element}" name="Part1">\n{elems}\n\t\t</Elements>'
        )

    def centroid(self, cell):
        xs = [self.nodes[i - 1] for i in cell]
        return sum(p[0] for p in xs) / len(xs), sum(p[1] for p in xs) / len(xs)


def rectangle(lx, ly, h):
    mesh = ShellMesh()
    nx, ny = round(lx / h), round(ly / h)
    ids = [[mesh.node(lx * i / nx, ly * j / ny) for i in range(nx + 1)] for j in range(ny + 1)]
    for j in range(ny):
        for i in range(nx):
            mesh.quads.append([ids[j][i], ids[j][i + 1], ids[j + 1][i + 1], ids[j + 1][i]])
    return mesh


def disk(a, h):
    """O-grid disk of radius a centred at the origin, rim edge about h."""
    mesh = ShellMesh()
    n = 2 * round(math.pi * a / (4 * h))  # cells per quarter of the rim, even
    s = 0.45 * a
    m = math.ceil((a - s) / h)  # radial layers of the four outer blocks
    grid = [[mesh.node(-s + 2 * s * i / n, -s + 2 * s * j / n) for i in range(n + 1)] for j in range(n + 1)]
    for j in range(n):
        for i in range(n):
            mesh.quads.append([grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]])
    # The four outer blocks, counterclockwise: right, top, left, bottom.
    for side in range(4):
        c, sn = math.cos(side * math.pi / 2), math.sin(side * math.pi / 2)
        ids = []
        for k in range(m + 1):
            row = []
            for i in range(n + 1):
                tau = i / n
                px, py = s, -s + 2 * s * tau  # on the right side of the square
                th = -math.pi / 4 + math.pi / 2 * tau
                qx, qy = a * math.cos(th), a * math.sin(th)
                f = k / m
                x, y = (1 - f) * px + f * qx, (1 - f) * py + f * qy
                row.append(mesh.node(c * x - sn * y, sn * x + c * y))
            ids.append(row)
        for k in range(m):
            for i in range(n):
                mesh.quads.append([ids[k][i], ids[k + 1][i], ids[k + 1][i + 1], ids[k][i + 1]])
    return mesh


def quarter(mesh):
    """The cells of a mesh in x > 0, y > 0, renumbered."""
    out = ShellMesh()
    for cell in mesh.quads:
        cx, cy = mesh.centroid(cell)
        if cx > 0 and cy > 0:
            out.quads.append([out.node(*mesh.nodes[i - 1]) for i in cell])
    return out


# --------------------------------------------------------------------------
# XML pieces
# --------------------------------------------------------------------------
def material():
    return section(
        "Material",
        f'\t\t<material id="1" name="m" type="isotropic elastic">\n'
        f"\t\t\t<density>1</density>\n\t\t\t<E>{E:g}</E>\n\t\t\t<v>{NU:g}</v>\n\t\t</material>",
    )


def domain(t, kind=SHELL):
    return section(
        "MeshDomains",
        f'\t\t<ShellDomain name="Part1" mat="m" type="{kind}">\n'
        f"\t\t\t<shell_thickness>{t:g}</shell_thickness>\n\t\t</ShellDomain>",
    )


def element_set(name, ids):
    return f'\t\t<ElementSet name="{name}">{",".join(map(str, ids))}</ElementSet>'


def fixed(name, node_set, dofs):
    """`zero displacement` on x, y, z or `zero shell displacement` on sx, sy, sz."""
    shell = dofs[0].startswith("s")
    kind = "zero shell displacement" if shell else "zero displacement"
    flags = "".join(f"<{d}_dof>1</{d}_dof>" for d in dofs)
    return f'\t\t<bc name="{name}" node_set="{node_set}" type="{kind}">\n\t\t\t{flags}\n\t\t</bc>'


def prescribed(name, node_set, dof, value):
    kind = "prescribed shell displacement" if dof.startswith("s") else "prescribed displacement"
    return (
        f'\t\t<bc name="{name}" node_set="{node_set}" type="{kind}">\n'
        f"\t\t\t<dof>{dof}</dof>\n\t\t\t<value lc=\"1\">{value:.17g}</value>\n"
        "\t\t\t<relative>0</relative>\n\t\t</bc>"
    )


def midsurface_pin(nodes, held=None, parent="front"):
    """u = -w for each node and component: FEBio's linear constraint, offset 0.

    The parent is the front-face component (`x`) and the child the shell
    displacement (`sx`), or with parent="back" the other way round, the form
    FEBio 4.13.0 appears to assemble without the parent's residual for an
    elastic-shell element (the module docstring).

    `held` maps a node to the components a symmetry condition already holds
    on both faces; those get no constraint (FEBio refuses a parent that is
    also fixed, and the pin holds there anyway).
    """
    rows = []
    for node in nodes:
        for c in "xyz":
            if c in (held or {}).get(node, ""):
                continue
            first, second = (c, f"s{c}") if parent == "front" else (f"s{c}", c)
            rows.append(
                f'\t\t<bc name="pin{node}{c}" type="linear constraint">\n'
                f"\t\t\t<dof>{first}</dof>\n\t\t\t<node>{node}</node>\n"
                f"\t\t\t<child_dof>\n\t\t\t\t<dof>{second}</dof>\n\t\t\t\t<node>{node}</node>\n"
                "\t\t\t\t<value>-1</value>\n\t\t\t</child_dof>\n\t\t</bc>"
            )
    return rows


def rim(name, mode, nodes_name, nodes, held=None):
    """The three ways of holding an edge (see the module docstring)."""
    if mode == "clamp":
        return [fixed(f"{name}_front", nodes_name, "xyz"), fixed(f"{name}_back", nodes_name, ["sx", "sy", "sz"])]
    if mode == "front":
        return [fixed(f"{name}_front", nodes_name, "xyz")]
    return midsurface_pin(nodes, held, "back" if mode == "mid_sx" else "front")


def pressure(q):
    return section(
        "Loads",
        '\t\t<surface_load name="press" surface="loaded" type="pressure">\n'
        f'\t\t\t<pressure lc="1">{q:.17g}</pressure>\n'
        "\t\t\t<symmetric_stiffness>1</symmetric_stiffness>\n"
        "\t\t\t<shell_bottom>0</shell_bottom>\n\t\t</surface_load>",
    )


def facets(mesh, element):
    tag = element
    rows = "\n".join(
        f'\t\t\t<{tag} id="{k + 1}">{",".join(map(str, c))}</{tag}>' for k, c in enumerate(mesh.cells(element))
    )
    return f'\t\t<Surface name="loaded">\n{rows}\n\t\t</Surface>'


def logs(probe_nodes="probe", probe_elems="probe_e"):
    plot = (
        '\t\t<plotfile type="febio">\n'
        '\t\t\t<var type="displacement"/>\n\t\t\t<var type="stress"/>\n\t\t</plotfile>'
    )
    log = (
        "\t\t<logfile>\n"
        f'\t\t\t<node_data data="ux;uy;uz" delim="," node_set="{probe_nodes}"/>\n'
        f'\t\t\t<element_data data="sx;sy;sz;sxy;syz;sxz" delim="," elem_set="{probe_elems}"/>\n'
        "\t\t</logfile>"
    )
    return section("Output", plot, log)


def header(text, kind=SHELL, **values):
    """The module docstring's section for a case, filled in.

    For a domain other than `elastic-shell` a last paragraph names it; the
    inputs of `elastic-shell` are as they were (their references hold the
    hash of the input).
    """
    out = inspect.cleandoc(text).format(**values)
    if kind != SHELL:
        out += (
            f"\n\nThe shell domain is FEBio's `{kind}` in place of `elastic-shell` (the same mesh, loads and\n"
            "edges): docs/design/elements.md, section 5, \"EAS and ANS shells\"."
        )
    return out


# --------------------------------------------------------------------------
# Cases
# --------------------------------------------------------------------------
def biaxial(element, t, h, kind=SHELL):
    """Uniform biaxial stretch of {stretch} on a {side:g} mm square of {element} shells, t = {t:g}, h = {h:g}.

    The edges x = 0 and y = 0 are held in their normal direction on both
    faces (`zero displacement` and `zero shell displacement`); the edges
    x = {side:g} and y = {side:g} are moved by {d:.6g} mm along their normal, on both faces
    (`prescribed displacement` and `prescribed shell displacement`), over one
    static step. The front face is held in z at the corner (0, 0). The
    state is homogeneous: sigma_xx = sigma_yy = {sxx:.10g} MPa, sigma_zz = 0
    and the thickness stretch {sz:.10g}, exactly, for St. Venant-Kirchhoff
    (see generate_shell_closed_forms.py).
    """
    mesh = rectangle(SQUARE, SQUARE, h)
    d = (STRETCH - 1) * SQUARE
    sxx, sz = biaxial_stress()
    eps = 1e-9
    sets = {
        "left": mesh.find(lambda x, y: abs(x) < eps),
        "bottom": mesh.find(lambda x, y: abs(y) < eps),
        "right": mesh.find(lambda x, y: abs(x - SQUARE) < eps),
        "top": mesh.find(lambda x, y: abs(y - SQUARE) < eps),
        "corner": mesh.find(lambda x, y: abs(x) < eps and abs(y) < eps),
        "probe": list(range(1, len(mesh.nodes) + 1)),
    }
    doc = header(biaxial.__doc__, kind, stretch=STRETCH, side=SQUARE, element=element, t=t, h=h, d=d, sxx=sxx, sz=sz)
    return deck(
        doc,
        [
            control(steps=1, dt=1.0),
            material(),
            section(
                "Mesh",
                mesh.xml(element),
                *(nodeset(k, v) for k, v in sets.items()),
                element_set("probe_e", range(1, len(mesh.cells(element)) + 1)),
            ),
            domain(t, kind),
            section(
                "Boundary",
                fixed("left_front", "left", ["x"]),
                fixed("left_back", "left", ["sx"]),
                fixed("bottom_front", "bottom", ["y"]),
                fixed("bottom_back", "bottom", ["sy"]),
                fixed("corner_z", "corner", ["z"]),
                prescribed("pull_x", "right", "x", d),
                prescribed("pull_sx", "right", "sx", d),
                prescribed("pull_y", "top", "y", d),
                prescribed("pull_sy", "top", "sy", d),
            ),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            logs(),
        ],
    ), {"quantity": "sigma_xx of every element (MPa)", "value": sxx, "thickness_stretch": sz}


def cantilever(element, t, h, kind=SHELL):
    """A cantilever strip of {element} shells, {length:g} x {width:g} mm, t = {t:g}, h = {h:g}: tip line force.

    The end x = 0 is clamped (both faces held). uy is held on both faces of
    every node, so the strip bends cylindrically, as a strip of a wide plate.
    A force of {P:.10g} N in -z in all, spread over the front-face nodes of the end
    x = {length:g} as a uniform line force (half at the two corners), in one
    static step. Closed form: the tip deflection P L^3 / (3 D b) =
    {kirchhoff:.10g} mm (D = E t^3 / (12 (1 - v^2))), plus Timoshenko's
    shear deflection P L / (kappa G b t) = {shear:.4g} mm with kappa = 5/6.
    """
    L, b = STRIP
    mesh = rectangle(L, b, h)
    D = plate_modulus(t)
    P = SMALL * t * 3 * D * b / L**3
    kirchhoff = P * L**3 / (3 * D * b)
    shear = P * L / (KAPPA * MU * b * t)
    eps = 1e-9
    tip = mesh.find(lambda x, y: abs(x - L) < eps)
    per = P / (len(tip) - 1)
    loads = []
    for node in tip:
        y = mesh.nodes[node - 1][1]
        f = per / 2 if (abs(y) < eps or abs(y - b) < eps) else per
        loads.append(
            f'\t\t<nodal_load name="tip{node}" node_set="tip{node}" type="nodal_load">\n'
            "\t\t\t<relative>0</relative>\n\t\t\t<dof>z</dof>\n"
            f'\t\t\t<scale lc="1">{-f:.17g}</scale>\n\t\t</nodal_load>'
        )
    doc = header(cantilever.__doc__, kind, element=element, length=L, width=b, t=t, h=h, P=P, kirchhoff=kirchhoff, shear=shear)
    return deck(
        doc,
        [
            control(steps=1, dt=1.0),
            material(),
            section(
                "Mesh",
                mesh.xml(element),
                nodeset("root", mesh.find(lambda x, y: abs(x) < eps)),
                nodeset("all", list(range(1, len(mesh.nodes) + 1))),
                *(nodeset(f"tip{node}", [node]) for node in tip),
                nodeset("probe", list(range(1, len(mesh.nodes) + 1))),
                element_set("probe_e", range(1, len(mesh.cells(element)) + 1)),
            ),
            domain(t, kind),
            section(
                "Boundary",
                *rim("root", "clamp", "root", None),
                fixed("flat_front", "all", ["y"]),
                fixed("flat_back", "all", ["sy"]),
            ),
            section("Loads", *loads),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            logs(),
        ],
    ), {
        "quantity": "-uz at the tip (mm), mean over the tip nodes",
        "value": kirchhoff,
        "with_shear": kirchhoff + shear,
        "nodes": tip,
    }


def plate(element, t, h, support, kind=SHELL):
    """A {side:g} mm square plate of {element} shells, t = {t:g}, h = {h:g}, {how}, under a uniform pressure.

    {held} A follower pressure of {q:.10g} MPa on the front face (FEBio's
    `pressure`, which pushes against the facet normal, here -z), in one
    static step. Closed form: the centre deflection {coef:.7g} q a^4 / D =
    {w:.10g} mm, a hundredth of the thickness (small deflection). {note}
    """
    a = PLATE
    mesh = rectangle(a, a, h)
    D = plate_modulus(t)
    eps = 1e-9
    edge = mesh.find(lambda x, y: min(x, y, a - x, a - y) < eps)
    if support == "clamped":
        coef, how = CLAMPED_SQUARE, "clamped"
        held = "All four edges are clamped: `zero displacement` and `zero shell displacement` on every component."
        note = "Timoshenko and Woinowsky-Krieger, section 44, Table 35."
        if t >= 1.0:
            note += " At t = 1 (a / t = 20) Kirchhoff leaves out a shear deflection of some percent: flagged thick."
        extra = {}
    else:
        coef, how = navier_simple_square(), "simply supported on the midsurface"
        held = (
            "Every edge node is pinned on the midsurface: a `linear constraint` x = -sx, y = -sy,\n"
            "z = -sz (offset 0), so the midsurface stays put and the edge is free to turn."
        )
        mindlin = navier_simple_square(t)
        note = (
            "Navier's series (Timoshenko and Woinowsky-Krieger, section 30). With Mindlin's shear "
            f"deflection the coefficient is {mindlin:.7g}."
        )
    q = SMALL * t * D / (coef * a**4)
    w = coef * q * a**4 / D
    if support != "clamped":
        extra = {"with_shear": w * mindlin / coef}
    probe = mesh.find(lambda x, y: abs(y - a / 2) < eps)
    probe_e = [
        k + 1 for k, c in enumerate(mesh.cells(element)) if a / 2 < mesh.centroid(c)[1] < a / 2 + h - eps
    ]
    centre = mesh.find(lambda x, y: abs(x - a / 2) < eps and abs(y - a / 2) < eps)
    doc = header(plate.__doc__, kind, side=a, element=element, t=t, h=h, how=how, held=held, q=q, coef=coef, w=w, note=note)
    boundary = rim("edge", "clamp" if support == "clamped" else "mid", "edge", edge)
    return deck(
        doc,
        [
            control(steps=1, dt=1.0),
            material(),
            section(
                "Mesh",
                mesh.xml(element),
                nodeset("edge", edge),
                nodeset("probe", probe),
                element_set("probe_e", probe_e),
                facets(mesh, element),
            ),
            domain(t, kind),
            section("Boundary", *boundary),
            pressure(q),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            logs(),
        ],
    ), {
        "quantity": "-uz at the centre (mm)",
        "value": w,
        "nodes": centre,
        "thick": support == "clamped" and t >= 1.0,
        **extra,
    }


def hencky(element, t, h, mode, kind=SHELL):
    """Hencky's membrane: a disk of {element} shells, radius {a:g} mm, t = {t:g}, h = {h:g}, rim {how}.

    A quarter of the disk (x > 0, y > 0) with symmetry on both cut edges: on
    x = 0 the x component is held on both faces (`zero displacement` x,
    `zero shell displacement` sx), on y = 0 the y component; so the cut
    stays in its plane and the director in the plane of symmetry. {held} A follower pressure of {q:.10g} MPa on the front face, ramped over
    twenty static steps. Closed form (Hencky): the centre deflection
    w0 = {c:.6f} a (q a / (E t))^(1/3) = {w:.10g} mm at v = 0.3, with the rim held in
    its plane. {regime}
    """
    a = RADIUS
    mesh = quarter(disk(a, h))
    c, _ = hencky_constants()
    q = (HENCKY_W0 / c) ** 3 * E * t / a
    w = c * a * (q * a / (E * t)) ** (1 / 3)
    edge = mesh.find(lambda x, y: math.hypot(x, y) > a - 1e-6)
    how = {
        "mid": "pinned on the midsurface",
        "mid_sx": "pinned on the midsurface, parent on the shell displacement",
        "front": "pinned on the front face",
        "clamp": "clamped",
    }[mode]
    held = {
        "mid": "Each rim node is pinned on the midsurface: a `linear constraint` x = -sx, y = -sy,\nz = -sz (offset 0).",
        "mid_sx": (
            "Each rim node is pinned on the midsurface with the parent on the shell displacement:\n"
            "a `linear constraint` sx = -x, sy = -y, sz = -z (offset 0). The same pin as\n"
            "sh_cf_hencky_mid_tri3_t01_h10 written the other way round, which FEBio 4.13.0 appears to\n"
            "assemble without the parent's residual (generate_shell_closed_forms.py): kept as the record\n"
            "of that difference."
        ),
        "front": "The front face of the rim is held (`zero displacement`); the back face is free.",
        "clamp": "Both faces of the rim are held: `zero displacement` and `zero shell displacement`.",
    }[mode]
    ratio = w / t
    if t >= 1.0:
        regime = f"w0 / t = {ratio:.3g}: plate and membrane act together; no closed form applies."
    elif ratio < 10:
        regime = f"w0 / t = {ratio:.3g}: near the membrane regime; the bending stiffness carries a few percent."
    else:
        regime = f"w0 / t = {ratio:.3g}: the membrane regime."
    sym_x = mesh.find(lambda x, y: abs(x) < 1e-9)  # the cut x = 0
    sym_y = mesh.find(lambda x, y: abs(y) < 1e-9)  # the cut y = 0, also the probe
    held_by_symmetry = {n: "x" for n in sym_x}
    for n in sym_y:
        held_by_symmetry[n] = held_by_symmetry.get(n, "") + "y"
    probe = sorted(sym_y, key=lambda i: mesh.nodes[i - 1][0])
    probe_e = [k + 1 for k, cell in enumerate(mesh.cells(element)) if mesh.centroid(cell)[1] < h / 2]
    centre = mesh.find(lambda x, y: math.hypot(x, y) < 1e-9)
    doc = header(hencky.__doc__, kind, element=element, a=a, t=t, h=h, how=how, held=held, q=q, c=c, w=w, regime=regime)
    return deck(
        doc,
        [
            control(steps=20, dt=0.05),
            material(),
            section(
                "Mesh",
                mesh.xml(element),
                nodeset("rim", edge),
                nodeset("sym_x", sym_x),
                nodeset("sym_y", sym_y),
                nodeset("probe", probe),
                element_set("probe_e", probe_e),
                facets(mesh, element),
            ),
            domain(t, kind),
            section(
                "Boundary",
                fixed("sym_x_front", "sym_x", ["x"]),
                fixed("sym_x_back", "sym_x", ["sx"]),
                fixed("sym_y_front", "sym_y", ["y"]),
                fixed("sym_y_back", "sym_y", ["sy"]),
                *rim("rim", mode, "rim", edge, held_by_symmetry),
            ),
            pressure(q),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            logs(),
        ],
    ), {
        "quantity": "-uz at the centre (mm)",
        "value": None if t >= 1.0 else w,
        "membrane_value": w,
        "nodes": centre,
        "regime": regime,
    }


def _grid():
    """(name, builder, arguments, shell domain) of every case."""
    out = []
    for element in ELEMENTS:
        for tk, t in THICKNESSES.items():
            for hk, h in EDGES.items():
                tail = f"{element}_{tk}_{hk}"
                out.append((f"sh_cf_biaxial_{tail}", biaxial, (element, t, h), SHELL))
                out.append((f"sh_cf_cantilever_{tail}", cantilever, (element, t, h), SHELL))
                out.append((f"sh_cf_clamped_{tail}", plate, (element, t, h, "clamped"), SHELL))
                out.append((f"sh_cf_simple_{tail}", plate, (element, t, h, "simple"), SHELL))
                for mode in ("mid", "front", "clamp"):
                    out.append((f"sh_cf_hencky_{mode}_{tail}", hencky, (element, t, h, mode), SHELL))
    # The midsurface pin with the parent on the shell displacement (the module docstring).
    out.append(("sh_cf_hencky_mid_sx_parent_tri3_t01_h10", hencky, ("tri3", 0.1, 1.0, "mid_sx"), SHELL))
    # FEBio's EAS and ANS shells on the quad4 cases: the membrane patch, the
    # three bending problems and Hencky's membrane pinned on the midsurface.
    for kind, suffix in FORMULATIONS.items():
        for tk, t in THICKNESSES.items():
            for hk, h in EDGES.items():
                tail = f"quad4_{suffix}_{tk}_{hk}"
                out.append((f"sh_cf_biaxial_{tail}", biaxial, ("quad4", t, h), kind))
                out.append((f"sh_cf_cantilever_{tail}", cantilever, ("quad4", t, h), kind))
                out.append((f"sh_cf_clamped_{tail}", plate, ("quad4", t, h, "clamped"), kind))
                out.append((f"sh_cf_simple_{tail}", plate, ("quad4", t, h, "simple"), kind))
                out.append((f"sh_cf_hencky_mid_{tail}", hencky, ("quad4", t, h, "mid"), kind))
    return out


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    out = {}
    for name, build, args, kind in _grid():
        text, _ = build(*args, kind=kind)
        problem = name.split("_")[2]
        out[name] = (text, 2, [args[0], kind, "isotropic elastic", "closed form", problem])
    return out


def write_closed_forms() -> None:
    """Write shell_closed_forms.json: the closed form of every case, with its quantity."""
    forms = {}
    for name, build, args, kind in _grid():
        _, form = build(*args, kind=kind)
        element, t, h = args[:3]
        forms[name] = {"element": element, "domain": kind, "thickness": t, "edge": h, **form}
    (HERE / "shell_closed_forms.json").write_text(json.dumps(forms, indent=1) + "\n")
