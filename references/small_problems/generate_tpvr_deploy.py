"""A small three-step TPVR deployment with every piece of the project 152 inputs; written by generate.py.

The FEBio model repository project "TPVR RVOT Sensitivity Analysis and
Transannular Patch Positioning" (project 152; Maheshwari, Wu et al., arXiv
2601.05410) crimps a beam frame with two tubes and releases it into an RVOT,
one end at a time. Its baseline input, `sensitivity_baseline_sim.feb`, has
93,986 nodes. This case is the same model on generated geometry at about
1,500 nodes, with the baseline's materials, conditions, contact interfaces,
controls and output copied setting for setting, except the crimp (below).
Nothing is taken from the baseline's mesh. The axis is z; the distal end is +z
(Handoff AD, AD7).

    frame    a diamond-cell frame of `linear-beam` line2 elements with the
             published constants (E 4e7, G 1.5e7, A 0.11045, I 0.000970722,
             density 6.5e-6): a cylinder of radius 11, 9 cells around as the
             baseline's, 5 rows of vertices 8 mm apart (z from -16 to 16),
             each strut 6 elements, about 22 degrees from the axis. Its edge
             is the `Edge` "Beam" of the four contacts.
    tubes    two tri3 `neo-Hookean` shells (E 4e7, v 0.33, thickness 2),
             radius 16, the proximal one from z = -20 to 1 and the distal one
             from -1 to 20, 24 x 5 quads each split into two tri3; facet
             normals point to the axis, as in the baseline.
    vessel   a `Holzapfel-Gasser-Ogden` tube (k 1500, pressure_model
             "default", `mat_axis type="local"` 0,0,0 replaced by a
             per-element record of each part: a circumferential, d axial),
             inner radius 10.5 (the frame is 0.5 oversized), outer 13, z from
             -28 to 28, 24 around, 14 along, one through the wall, on hex8.
             Four hex8 at angle 0 are each split into two penta6 (a part of
             their own, with its own record) whose triangular faces lie on the
             inner surface, so the vessel's contact surface has quad4 and tri3
             facets as the baseline's does. Facet normals point into the
             lumen. The end faces are fixed.

The crimp. The baseline crimps the frame by contact with the tubes. Here (MJ,
December 5, 2026: the threads start from a prescribed crimp, with no
contact) step 1 moves every frame node by a `prescribed deformation`,
x = X + s (F - I) X with s on `t` and F = diag(0.6, 0.6, c): the radius goes to
6.6, and z is stretched by c (about 1.07), which keeps the length of every
line2 element, so the struts stay straight and the frame stores the energy
that opens it as bending where the struts meet. The condition is declared in
step 1 and ends with it. The tubes move in by `normal displacement` (scale 9.2
on `t`, `relative` 1) to 0.2 outside the crimped frame, so nothing touches in
step 1. Released at the start of step 2, the frame opens against the tubes
and follows each one out, as in the baseline.

Steps, all DYNAMIC with the baseline's Control (Broyden, `non-symmetric`,
PLOT_STEP_FINAL, OUTPUT_FINAL, its time stepper and tolerances):

    step 1  crimp (10 x 0.1): as above; the frame's waist row held in z.
    step 2  distal release (100 x 0.01): the distal tube out by `normal
            displacement` scale -9.2 on `t-1`, `relative` 1; the frame's
            proximal anchor row (row 1) and the proximal tube held by
            `prescribed displacement` with `relative` 1 and value 0; the
            contact of the frame with the vessel's inner surface declared in
            the step.
    step 3  proximal release (100 x 0.01): the proximal tube out by scale
            -9.2 on `t-2`, `relative` 1; the distal anchor row (row 4, the
            distal end, which is on the vessel by then) and the distal tube
            held; a second contact on the same vessel surface declared in the
            step.

The frame's waist row has `zero rotation` for the whole run. The four
`edge-to-surface sliding contact` interfaces have the baseline's parameters:
frame on each tube in the model (penalty 15000, search_tol 0.3), frame on the
vessel in steps 2 and 3 (penalty 1000, search_tol 0.01). Output: the
baseline's eight plot variables and its two `node_data` x;y;z files of five
vessel nodes each (inner surface, at the distal and the proximal anchor rows),
plus a `node_data` x;y;z of the frame's vertices in the log, which the
baseline does not have, so that the reference holds the deployed frame.

What differs from the baseline other than size: the crimp (above; 9.2 mm in
place of 20, as the radii are smaller), round tubes and a cylindrical vessel
and frame in place of the RVOT shapes, and the frame's log record.
"""

import inspect
import math

from generate import deck, load_curve, nodeset, section, step_xml

CASE = "tv_small_deploy"

# The frame.
CELLS = 9  # diamond cells around
ROWS = 4  # vertex rows 0..ROWS, ROW_H apart: tall cells, struts about 22 degrees from the axis
ROW_H = 8.0
SUB = 6  # line2 elements per strut
R_WAIST, R_END = 11.0, 11.0  # a cylinder: the crimp below keeps every element's length only on one
WAIST_ROW, PROX_ANCHOR_ROW, DIST_ANCHOR_ROW = 2, 1, 4
FRAME_SCALE = 0.6  # the radius of the frame's vertices after step 1, as a fraction of their own

# The tubes.
TUBE_AXES = (16.0, 16.0)  # half axes in x and y
TUBE_AROUND, TUBE_ALONG = 24, 5
PROX_Z, DIST_Z = (-20.0, 1.0), (-1.0, 20.0)
CRIMP = 9.2  # the tubes end 0.2 outside the crimped frame's vertices

# The vessel.
R_IN, R_OUT = 10.5, 13.0
V_AROUND, V_ALONG, V_THROUGH = 24, 14, 1
V_Z = (-28.0, 28.0)
WEDGE_COLUMN, WEDGE_Z = 0, range(5, 9)  # inner-layer hex8 split into penta6

TAB = "\t"


def frame_radius(z):
    half = ROWS * ROW_H / 2
    return R_WAIST + (R_END - R_WAIST) * (z / half) ** 2


def _sub(a, b):
    return [a[i] - b[i] for i in range(3)]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _dot(a, b):
    return sum(a[i] * b[i] for i in range(3))


class Mesh:
    def __init__(self):
        self.x = []  # node coordinates, id = index + 1

    def node(self, p):
        self.x.append(p)
        return len(self.x)

    def facet_toward_axis(self, f):
        """The facet ordered so that its normal points toward the z axis."""
        p = [self.x[n - 1] for n in f]
        n = _cross(_sub(p[1], p[0]), _sub(p[2], p[0]))
        c = [sum(q[i] for q in p) / len(p) for i in range(3)]
        return f if _dot(n, [c[0], c[1], 0.0]) < 0 else [f[0], *reversed(f[1:])]

    def solid_positive(self, e, half):
        """The element ordered so that its volume is positive (bottom face then top)."""
        p = [self.x[n - 1] for n in e]
        n = _cross(_sub(p[1], p[0]), _sub(p[2], p[0]))
        if _dot(n, _sub(p[half], p[0])) > 0:
            return e
        return [*reversed(e[:half]), *reversed(e[half:])]


def build():
    m = Mesh()
    # Frame: vertices then strut interiors.
    vid = {}
    for k in range(ROWS + 1):
        z = -ROWS * ROW_H / 2 + k * ROW_H
        r = frame_radius(z)
        for j in range(CELLS):
            a = 2 * math.pi * (j + 0.5 * (k % 2)) / CELLS
            vid[k, j] = m.node((r * math.cos(a), r * math.sin(a), z))
    vertices = list(vid.values())
    beams = []
    for k in range(ROWS):
        for j in range(CELLS):
            # Row k+1 is offset by half a cell from row k (forward for k even, back for k odd): its
            # two vertices nearest (k, j), half a cell to either side.
            ends = ((j - 1) % CELLS, j) if k % 2 == 0 else (j, (j + 1) % CELLS)
            for jj in ends:
                a, b = vid[k, j], vid[k + 1, jj]
                za, zb = m.x[a - 1][2], m.x[b - 1][2]
                ta = math.atan2(m.x[a - 1][1], m.x[a - 1][0])
                tb = math.atan2(m.x[b - 1][1], m.x[b - 1][0])
                dt = (tb - ta + math.pi) % (2 * math.pi) - math.pi
                chain = [a]
                for s in range(1, SUB):
                    f = s / SUB
                    z, t = za + f * (zb - za), ta + f * dt
                    r = frame_radius(z)
                    chain.append(m.node((r * math.cos(t), r * math.sin(t), z)))
                chain.append(b)
                beams += list(zip(chain[:-1], chain[1:]))

    def tube(z0, z1):
        ids = {}
        for k in range(TUBE_ALONG + 1):
            z = z0 + (z1 - z0) * k / TUBE_ALONG
            for j in range(TUBE_AROUND):
                a = 2 * math.pi * j / TUBE_AROUND
                ids[j, k] = m.node((TUBE_AXES[0] * math.cos(a), TUBE_AXES[1] * math.sin(a), z))
        tris = []
        for k in range(TUBE_ALONG):
            for j in range(TUBE_AROUND):
                jn = (j + 1) % TUBE_AROUND
                q = [ids[j, k], ids[jn, k], ids[jn, k + 1], ids[j, k + 1]]
                tris.append(m.facet_toward_axis([q[0], q[1], q[2]]))
                tris.append(m.facet_toward_axis([q[0], q[2], q[3]]))
        return sorted(set(ids.values())), tris

    prox_nodes, prox_tris = tube(*PROX_Z)
    dist_nodes, dist_tris = tube(*DIST_Z)

    vn = {}
    for k in range(V_ALONG + 1):
        z = V_Z[0] + (V_Z[1] - V_Z[0]) * k / V_ALONG
        for j in range(V_AROUND):
            a = 2 * math.pi * j / V_AROUND
            for i in range(V_THROUGH + 1):
                r = R_IN + (R_OUT - R_IN) * i / V_THROUGH
                vn[i, j, k] = m.node((r * math.cos(a), r * math.sin(a), z))
    hexes, wedges, inner = [], [], []
    for k in range(V_ALONG):
        for j in range(V_AROUND):
            jn = (j + 1) % V_AROUND
            for i in range(V_THROUGH):
                if i == 0 and j == WEDGE_COLUMN and k in WEDGE_Z:
                    # The inner face split on its diagonal; each triangle
                    # carried through the wall to the outer face.
                    face = [(j, k), (jn, k), (jn, k + 1), (j, k + 1)]
                    for tri in ((0, 1, 2), (0, 2, 3)):
                        ins = [vn[(0, *face[t])] for t in tri]
                        out = [vn[(1, *face[t])] for t in tri]
                        wedges.append(m.solid_positive(ins + out, 3))
                        inner.append(m.facet_toward_axis(ins))
                    continue
                e = [vn[i, j, k], vn[i + 1, j, k], vn[i + 1, jn, k], vn[i, jn, k],
                     vn[i, j, k + 1], vn[i + 1, j, k + 1], vn[i + 1, jn, k + 1], vn[i, jn, k + 1]]  # fmt: skip
                hexes.append(m.solid_positive(e, 4))
                if i == 0:
                    inner.append(m.facet_toward_axis([vn[0, j, k], vn[0, jn, k], vn[0, jn, k + 1], vn[0, j, k + 1]]))
    ends = [vn[i, j, k] for k in (0, V_ALONG) for j in range(V_AROUND) for i in range(V_THROUGH + 1)]

    def ring_z(z):
        return min(range(V_ALONG + 1), key=lambda k: abs(V_Z[0] + (V_Z[1] - V_Z[0]) * k / V_ALONG - z))

    z_dist = -ROWS * ROW_H / 2 + DIST_ANCHOR_ROW * ROW_H
    z_prox = -ROWS * ROW_H / 2 + PROX_ANCHOR_ROW * ROW_H
    top = [vn[0, j, ring_z(z_dist)] for j in range(5)]
    bottom = [vn[0, j, ring_z(z_prox)] for j in range(5)]
    return dict(
        mesh=m, vid=vid, vertices=vertices, beams=beams,
        prox=(prox_nodes, prox_tris), dist=(dist_nodes, dist_tris),
        hexes=hexes, wedges=wedges, inner=inner, ends=ends, top=top, bottom=bottom,
    )  # fmt: skip


def _axes(m, e):
    """Circumferential a and axial d at the element's centroid."""
    c = [sum(m.x[n - 1][i] for n in e) / len(e) for i in range(3)]
    t = math.atan2(c[1], c[0])
    return (-math.sin(t), math.cos(t), 0.0), (0.0, 0.0, 1.0)


def _vec(v):
    return ",".join(f"{x:.12g}" for x in v)


def _elements(kind, name, elems, first):
    rows = "\n".join(f'\t\t\t<elem id="{first + i}">{",".join(map(str, e))}</elem>' for i, e in enumerate(elems))
    return f'\t\t<Elements type="{kind}" name="{name}">\n{rows}\n\t\t</Elements>'


def _surface(name, facets):
    rows = "\n".join(
        f'\t\t\t<{"tri3" if len(f) == 3 else "quad4"} id="{i + 1}">{",".join(map(str, f))}</{"tri3" if len(f) == 3 else "quad4"}>'
        for i, f in enumerate(facets)
    )
    return f'\t\t<Surface name="{name}">\n{rows}\n\t\t</Surface>'


def _mat_axis_data(m, part, elems):
    rows = "\n".join(
        f'\t\t\t<e lid="{i + 1}">\n\t\t\t\t<a>{_vec(a)}</a>\n\t\t\t\t<d>{_vec(d)}</d>\n\t\t\t</e>'
        for i, (a, d) in enumerate(_axes(m, e) for e in elems)
    )
    return f'\t\t<ElementData type="mat_axis" elem_set="{part}">\n{rows}\n\t\t</ElementData>'


def control(steps, dt, max_retries, opt_iter, dtmin, dtmax):
    """The Control of the baseline's steps, every setting as it gives it."""
    t = "\t\t\t"
    rows = [
        "<Control>",
        "\t<analysis>DYNAMIC</analysis>",
        f"\t<time_steps>{steps}</time_steps>",
        f"\t<step_size>{dt:g}</step_size>",
        "\t<plot_zero_state>0</plot_zero_state>",
        "\t<plot_range>0,-1</plot_range>",
        "\t<plot_level>PLOT_STEP_FINAL</plot_level>",
        "\t<output_level>OUTPUT_FINAL</output_level>",
        "\t<plot_stride>1</plot_stride>",
        "\t<output_stride>1</output_stride>",
        "\t<adaptor_re_solve>1</adaptor_re_solve>",
        '\t<time_stepper type="default">',
        f"\t\t<max_retries>{max_retries}</max_retries>",
        f"\t\t<opt_iter>{opt_iter}</opt_iter>",
        f"\t\t<dtmin>{dtmin:g}</dtmin>",
        f"\t\t<dtmax>{dtmax:g}</dtmax>",
        "\t\t<aggressiveness>0</aggressiveness>",
        "\t\t<cutback>0.5</cutback>",
        "\t\t<dtforce>0</dtforce>",
        "\t</time_stepper>",
        '\t<solver type="solid">',
        "\t\t<symmetric_stiffness>non-symmetric</symmetric_stiffness>",
        "\t\t<equation_scheme>staggered</equation_scheme>",
        "\t\t<equation_order>default</equation_order>",
        "\t\t<optimize_bw>0</optimize_bw>",
        "\t\t<lstol>0.9</lstol>",
        "\t\t<lsmin>0.01</lsmin>",
        "\t\t<lsiter>5</lsiter>",
        "\t\t<ls_check_jacobians>0</ls_check_jacobians>",
        "\t\t<max_refs>50</max_refs>",
        "\t\t<check_zero_diagonal>0</check_zero_diagonal>",
        "\t\t<zero_diagonal_tol>0</zero_diagonal_tol>",
        "\t\t<force_partition>0</force_partition>",
        "\t\t<reform_each_time_step>1</reform_each_time_step>",
        "\t\t<reform_augment>0</reform_augment>",
        "\t\t<diverge_reform>1</diverge_reform>",
        "\t\t<min_residual>1e-20</min_residual>",
        "\t\t<max_residual>0</max_residual>",
        "\t\t<dtol>0.01</dtol>",
        "\t\t<etol>0.01</etol>",
        "\t\t<rtol>0</rtol>",
        "\t\t<rhoi>0</rhoi>",
        "\t\t<alpha>1</alpha>",
        "\t\t<beta>0.25</beta>",
        "\t\t<gamma>0.5</gamma>",
        "\t\t<logSolve>0</logSolve>",
        "\t\t<arc_length>0</arc_length>",
        "\t\t<arc_length_scale>0</arc_length_scale>",
        '\t\t<qn_method type="Broyden">',
        "\t\t\t<max_ups>0</max_ups>",
        "\t\t\t<max_buffer_size>0</max_buffer_size>",
        "\t\t\t<cycle_buffer>1</cycle_buffer>",
        "\t\t\t<cmax>100000</cmax>",
        "\t\t</qn_method>",
        "\t</solver>",
        "</Control>",
    ]
    return "\n".join(t + r for r in rows)


def _bc(name, target, kind, body, indent=2):
    t = TAB * indent
    attr = "surface" if kind == "normal displacement" else "node_set"
    inner = "\n".join(f"{t}\t{r}" for r in body)
    return f'{t}<bc name="{name}" {attr}="{target}" type="{kind}">\n{inner}\n{t}</bc>'


def _normal(name, surface, scale, lc):
    return _bc(name, surface, "normal displacement",
               [f'<scale lc="{lc}">{scale:g}</scale>', "<surface_hint>0</surface_hint>", "<relative>1</relative>"],
               indent=4)  # fmt: skip


def _hold(prefix, lc):
    return [
        _bc(f"{prefix}{d.upper()}", f"{prefix}{d.upper()}", "prescribed displacement",
            [f"<dof>{d}</dof>", f'<value lc="{lc}">0</value>', "<relative>1</relative>"], indent=4)
        for d in "xyz"
    ]  # fmt: skip


def _contact(name, surface, penalty, search_tol, indent):
    t = TAB * indent
    rows = [
        "<tolerance>0.1</tolerance>", f"<penalty>{penalty}</penalty>", "<minaug>0</minaug>", "<maxaug>0</maxaug>",
        f"<search_tol>{search_tol}</search_tol>", "<seg_up>0</seg_up>", "<search_radius>0</search_radius>",
        "<edgelist>Beam</edgelist>",
    ]  # fmt: skip
    body = "\n".join(f"{t}\t{r}" for r in rows)
    return f'{t}<constraint name="{name}" surface="{surface}" type="edge-to-surface sliding contact">\n{body}\n{t}</constraint>'


def _math(cid, name, expr):
    return (
        f'\t\t<load_controller id="{cid}" name="{name}" type="math">\n'
        f"\t\t\t<math>{expr}</math>\n\t\t</load_controller>"
    )


def small_deploy():
    g = build()
    m = g["mesh"]
    nodes = "\n".join(f'\t\t\t<node id="{i + 1}">{_vec(p)}</node>' for i, p in enumerate(m.x))
    prox_nodes, prox_tris = g["prox"]
    dist_nodes, dist_tris = g["dist"]
    nb, npx, nds, nh = len(g["beams"]), len(prox_tris), len(dist_tris), len(g["hexes"])
    edge = "\n".join(f'\t\t\t<line2 id="{i + 1}">{a},{b}</line2>' for i, (a, b) in enumerate(g["beams"]))
    waist = [g["vid"][WAIST_ROW, j] for j in range(CELLS)]
    prox_anchor = [g["vid"][PROX_ANCHOR_ROW, j] for j in range(CELLS)]
    dist_anchor = [g["vid"][DIST_ANCHOR_ROW, j] for j in range(CELLS)]
    materials = section(
        "Material",
        '\t\t<material id="1" name="TubeProximal" type="neo-Hookean">\n'
        "\t\t\t<density>6.5e-06</density>\n\t\t\t<E>4e+07</E>\n\t\t\t<v>0.33</v>\n\t\t</material>",
        '\t\t<material id="2" name="TubeDistal" type="neo-Hookean">\n'
        "\t\t\t<density>6.5e-06</density>\n\t\t\t<E>4e+07</E>\n\t\t\t<v>0.33</v>\n\t\t</material>",
        '\t\t<material id="3" name="Vessel" type="Holzapfel-Gasser-Ogden">\n'
        "\t\t\t<density>1.02e-06</density>\n\t\t\t<k>1500</k>\n"
        "\t\t\t<pressure_model>default</pressure_model>\n"
        "\t\t\t<c>200</c>\n\t\t\t<k1>13480</k1>\n\t\t\t<k2>1.06</k2>\n"
        "\t\t\t<kappa>0.333</kappa>\n\t\t\t<gamma>18.85</gamma>\n"
        '\t\t\t<mat_axis type="local">\n\t\t\t\t<local>0,0,0</local>\n\t\t\t</mat_axis>\n\t\t</material>',
        '\t\t<material id="4" name="Frame" type="linear-beam">\n'
        "\t\t\t<density>6.5e-06</density>\n\t\t\t<E>4e+07</E>\n\t\t\t<G>1.5e+07</G>\n"
        "\t\t\t<A>0.11045</A>\n\t\t\t<A1>0.11045</A1>\n\t\t\t<A2>0.11045</A2>\n"
        "\t\t\t<I1>0.000970722</I1>\n\t\t\t<I2>0.000970722</I2>\n\t\t</material>",
    )
    mesh = section(
        "Mesh",
        f'\t\t<Nodes name="Model">\n{nodes}\n\t\t</Nodes>',
        _elements("tri3", "TubeProximal", prox_tris, 1),
        _elements("tri3", "TubeDistal", dist_tris, 1 + npx),
        _elements("line2", "Frame", g["beams"], 1 + npx + nds),
        _elements("hex8", "Vessel", g["hexes"], 1 + npx + nds + nb),
        _elements("penta6", "VesselWedges", g["wedges"], 1 + npx + nds + nb + nh),
        nodeset("Fix Stent Z", waist),
        nodeset("FrameAll", sorted({n for e in g["beams"] for n in e})),
        *(nodeset(f"Release1StentAnchor{d}", prox_anchor) for d in "XYZ"),
        *(nodeset(f"Release2StentAnchor{d}", dist_anchor) for d in "XYZ"),
        nodeset("ZeroRotation", waist),
        *(nodeset(f"FixProximalTube{d}", prox_nodes) for d in "XYZ"),
        *(nodeset(f"FixDistalTube{d}", dist_nodes) for d in "XYZ"),
        nodeset("Fix Vessel", g["ends"]),
        nodeset("VesselNodesOfInterestTop", g["top"]),
        nodeset("VesselNodesOfInterestBottom", g["bottom"]),
        f'\t\t<Edge name="Beam">\n{edge}\n\t\t</Edge>',
        _surface("NormalDisplacementTopTube", dist_tris),
        _surface("NormalDisplacementBottomTube", prox_tris),
        _surface("NormalDisplacementExpandDistal", dist_tris),
        _surface("NormalDisplacementExpandProximal", prox_tris),
        _surface("Stent_top_tube", dist_tris),
        _surface("Stent_bottom_tube", prox_tris),
        _surface("stent_distal", g["inner"]),
        _surface("stent_proximal", g["inner"]),
    )
    domains = section(
        "MeshDomains",
        '\t\t<ShellDomain name="TubeProximal" mat="TubeProximal">\n\t\t\t<shell_thickness>2</shell_thickness>\n\t\t</ShellDomain>',
        '\t\t<ShellDomain name="TubeDistal" mat="TubeDistal">\n\t\t\t<shell_thickness>2</shell_thickness>\n\t\t</ShellDomain>',
        '\t\t<BeamDomain name="Frame" mat="Frame" type="linear-beam"/>',
        '\t\t<SolidDomain name="Vessel" mat="Vessel"/>',
        '\t\t<SolidDomain name="VesselWedges" mat="Vessel"/>',
    )
    data = section("MeshData", _mat_axis_data(m, "Vessel", g["hexes"]), _mat_axis_data(m, "VesselWedges", g["wedges"]))
    boundary = section(
        "Boundary",
        _bc("Fix Vessel", "Fix Vessel", "zero displacement", ["<x_dof>1</x_dof>", "<y_dof>1</y_dof>", "<z_dof>1</z_dof>"]),
        _bc("ZeroRotation", "ZeroRotation", "zero rotation", ["<u_dof>1</u_dof>", "<v_dof>1</v_dof>", "<w_dof>1</w_dof>"]),
    )
    constraints = section(
        "Constraints",
        _contact("Stent_top_tube", "Stent_top_tube", 15000, 0.3, 2),
        _contact("Stent_bottom_tube", "Stent_bottom_tube", 15000, 0.3, 2),
    )
    fix_z = _bc("Fix Stent Z", "Fix Stent Z", "zero displacement",
                ["<x_dof>0</x_dof>", "<y_dof>0</y_dof>", "<z_dof>1</z_dof>"], indent=4)  # fmt: skip

    # The frame is crimped by a prescribed deformation of all its nodes, x = X + s (F - I) X with
    # s on `t` and F = diag(f, f, c): the radius goes to f of its own and z to c of its own. Every
    # line2 element of the cylindrical frame spans the same angle and the same height, so one c
    # keeps the length of every element: the struts stay straight and unstretched, and the frame
    # stores the energy that opens it in bending where four struts, turned different ways, meet
    # at a vertex. Nothing touches the tubes in step 1. Declared in step 1, the condition ends
    # with it, and the frame opens onto the tubes in step 2.
    f = FRAME_SCALE
    chord = 2 * R_WAIST * math.sin(math.pi / (2 * CELLS * SUB))  # across one element
    rise = ROW_H / SUB
    c = math.sqrt(1 + (1 - f * f) * chord * chord / (rise * rise))
    crimp_frame = (
        '\t\t\t\t<bc name="CrimpFrame" node_set="FrameAll" type="prescribed deformation">\n'
        '\t\t\t\t\t<scale lc="1">1</scale>\n'
        f"\t\t\t\t\t<F>{f:.12g},0,0,0,{f:.12g},0,0,0,{c:.12g}</F>\n\t\t\t\t</bc>"
    )

    def sec(tag, *rows):
        return f"\t\t\t<{tag}>\n" + "\n".join(rows) + f"\n\t\t\t</{tag}>"

    steps = section(
        "Step",
        step_xml(
            1, "Step01", control(10, 0.1, 5, 10, 0.005, 0.1),
            sec("Boundary", fix_z, crimp_frame,
                _normal("NormalDisplacementTopTube", "NormalDisplacementTopTube", CRIMP, 1),
                _normal("NormalDisplacementBottomTube", "NormalDisplacementBottomTube", CRIMP, 1)),
        ),
        step_xml(
            2, "Step02", control(100, 0.01, 10, 30, 0.001, 0.01),
            sec("Boundary",
                _normal("NormalDisplacementExpandDistal", "NormalDisplacementExpandDistal", -CRIMP, 2),
                *_hold("Release1StentAnchor", 3), *_hold("FixProximalTube", 3)),
            sec("Constraints", _contact("stent_distal", "stent_distal", 1000, 0.01, 4)),
        ),
        step_xml(
            3, "Step03", control(100, 0.01, 10, 30, 0.001, 0.01),
            sec("Boundary",
                *_hold("Release2StentAnchor", 4),
                _normal("NormalDisplacementExpandProximal", "NormalDisplacementExpandProximal", -CRIMP, 5),
                *_hold("FixDistalTube", 4)),
            sec("Constraints", _contact("stent_proximal", "stent_proximal", 1000, 0.01, 4)),
        ),
    )  # fmt: skip
    load_data = section(
        "LoadData",
        _math(1, "LC1", "t"),
        _math(2, "LC2", "t-1"),
        load_curve(3, [(0, 0), (1, 1)]).replace('id="3"', 'id="3" name="LC3"'),
        load_curve(4, [(0, 0), (1, 1)]).replace('id="4"', 'id="4" name="LC4"'),
        _math(5, "LC5", "t-2"),
    )
    plot_vars = ["displacement", "stress", "relative volume", "contact gap", "shell thickness",
                 "contact pressure", "Lagrange strain", "reaction forces"]  # fmt: skip
    out = section(
        "Output",
        '\t\t<plotfile type="febio">\n'
        + "\n".join(f'\t\t\t<var type="{v}"/>' for v in plot_vars)
        + "\n\t\t</plotfile>",
        "\t\t<logfile>\n"
        f'\t\t\t<node_data data="x;y;z" file="{CASE}_VesselDispTop.txt" node_set="VesselNodesOfInterestTop"/>\n'
        f'\t\t\t<node_data data="x;y;z" file="{CASE}_VesselDispBottom.txt" node_set="VesselNodesOfInterestBottom"/>\n'
        f'\t\t\t<node_data data="x;y;z">{",".join(map(str, g["vertices"]))}</node_data>\n'
        "\t\t</logfile>",
    )
    text = deck(
        inspect.cleandoc(__doc__),
        [materials, mesh, domains, data, boundary, constraints, steps, load_data, out],
    )
    globals_xml = (
        '\t<Module type="solid">\n\t\t<units>mm-kg-s</units>\n\t</Module>\n'
        "\t<Globals>\n\t\t<Constants>\n\t\t\t<T>0</T>\n\t\t\t<P>0</P>\n"
        "\t\t\t<R>0.00831446</R>\n\t\t\t<Fc>0.0964853</Fc>\n\t\t</Constants>\n\t</Globals>"
    )
    return text.replace('\t<Module type="solid"/>', globals_xml)


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    tags = [
        "several steps", "dynamic", "edge-to-surface sliding contact", "linear-beam", "line2", "tri3",
        "elastic-shell", "normal displacement", "relative", "prescribed displacement", "zero rotation",
        "Holzapfel-Gasser-Ogden", "pressure_model", "mat_axis local", "ElementData mat_axis", "penta6",
        "Broyden", "PLOT_STEP_FINAL", "OUTPUT_FINAL", "load controller math",
    ]  # fmt: skip
    text = small_deploy()
    out = {CASE: (text, 3, tags)}
    out[f"{CASE}_short"] = (shortened(text), 3, tags)
    out.update(remeshed(text, tags))
    return out


#: Time steps of step 2 in the short case: its end at t = 1.3, a few minutes on a CPU.
SHORT_STEPS = 30


def shortened(text: str) -> str:
    """CASE ending early: step 2 with SHORT_STEPS of its 100 time steps (the
    release under way, the vessel's contact on), and no step 3. Everything
    else as CASE has it. The example run of the repository
    (examples/tpvr/small_deploy.toml)."""
    full = "<time_steps>100</time_steps>"
    steps = text.index(full, text.index('<step id="2"'))
    text = text[:steps] + f"<time_steps>{SHORT_STEPS}</time_steps>" + text[steps + len(full) :]
    three = text.index('\t\t<step id="3"')
    end = text.index("</step>\n", three) + len("</step>\n")
    return text[:three] + text[end:]


# The frame resampled by tools/remesh_frame.py: the input
# outside the frame unchanged, so FEBio and FEBio-Warp run each at another
# density of the same problem. {case: (remesh_frame.py arguments, tags added)}.
REMESHED = {
    f"{CASE}_sub2": (["--subdivide", "2"], []),
    f"{CASE}_line2_L05": (["--length", "0.5"], []),
    f"{CASE}_line3_L05": (["--length", "0.5", "--element", "line3"], ["line3"]),
}


def remeshed(text: str, tags: list) -> dict:
    """The REMESHED cases, made by tools/remesh_frame.py from the text of CASE,
    as `python tools/remesh_frame.py tv_small_deploy.feb out.feb ARGS` makes them."""
    import importlib.util
    from pathlib import Path

    tool = Path(__file__).resolve().parents[2] / "tools" / "remesh_frame.py"
    spec = importlib.util.spec_from_file_location("remesh_frame", tool)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = {}
    for case, (args, more) in REMESHED.items():
        a = module.parse_args(["in.feb", "out.feb", *args])
        new, _ = module.remesh(text, a.part, a.length, a.subdivide, a.element, a.corner, a.edge)
        out[case] = (new, 3, [t for t in tags if not (more and t == "line2")] + more + ["remesh_frame"])
    return out


if __name__ == "__main__":
    import sys
    from pathlib import Path

    Path(sys.argv[1] if len(sys.argv) > 1 else f"{CASE}.feb").write_text(cases()[CASE][0])
