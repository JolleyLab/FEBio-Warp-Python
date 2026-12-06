"""Three readings the TPVR inputs of model repository project 152 need, written by generate.py.

The inputs of "TPVR RVOT Sensitivity Analysis and Transannular Patch
Positioning" (Handoff AD) give their vessel as uncoupled Holzapfel-Gasser-Ogden
with `pressure_model` "default" and `<mat_axis type="local">` 0,0,0, which
per-element `<ElementData type="mat_axis">` records replace, and run three
steps with `plot_level` PLOT_STEP_FINAL and `output_level` OUTPUT_FINAL. The
suite has no input with any of the three. The vessel's constants are those
of the inputs: k 1500, c 200, k1 13480, k2 1.06, kappa 0.333, gamma 18.85.

Cases
    bk_hgo_vessel_pressure_default    one hex8 of the vessel's material with
                                      pressure_model "default", pulled 30
                                      percent in x with the sides free: J
                                      departs from 1, so U(J) decides the
                                      lateral contraction
    bk_hgo_vessel_pressure_omitted    the same with the option left out:
                                      FEBio's constructor value for this
                                      class, 3 ("Abaqus (GOH)")
    bk_hgo_local_axes                 a distorted 2 x 2 x 2 hex8 block of the
                                      vessel's material with kappa 0.1 (with
                                      0.333 the fibers are spread almost
                                      evenly and the frame hardly matters),
                                      `mat_axis type="local"` 0,0,0 (FEBio:
                                      nodes 1, 2, 4), held on x = 0 and
                                      pulled on x = 1, the other nodes free
    bk_hgo_local_axes_triple          the same with the triple 2,7,4
    bk_penta6_hgo_local_axes          sixteen distorted penta6 of the same
                                      material, local 0,0,0, same loads
    bk_hgo_local_axes_record          bk_hgo_local_axes with an ElementData
                                      mat_axis record for the part as well,
                                      which replaces the local frames in
                                      FEBio (ParseMaterialAxes)
    bk_levels_step_final_zero0        one neo-Hookean hex8 pulled in two
                                      static steps, both PLOT_STEP_FINAL and
                                      OUTPUT_FINAL, plot_zero_state 0, no time
                                      stepper
    bk_levels_step_final_zero1        the same with plot_zero_state 1
    bk_levels_mixed                   step 1 PLOT_STEP_FINAL and
                                      OUTPUT_MAJOR_ITRS, step 2
                                      PLOT_MAJOR_ITRS and OUTPUT_FINAL, with
                                      a time stepper
    bk_levels_final                   PLOT_FINAL in both steps
"""

import math

from generate import Grid, control, deck, load_curve, nodeset, section, step_xml

VESSEL = {"density": 1, "k": 1500, "c": 200, "k1": 13480, "k2": 1.06, "kappa": 0.333, "gamma": 18.85}
F_VARS = "Fxx;Fyy;Fzz;Fxy;Fyz;Fxz;Fyx;Fzy;Fzx"
S_VARS = "sx;sy;sz;sxy;syz;sxz"


def _hgo(pressure_model="default", axes='<mat_axis type="vector"><a>1,0,0</a><d>0,1,0</d></mat_axis>', **changes):
    params = {**VESSEL, **changes}
    body = "".join(f"\n\t\t\t<{k}>{v}</{k}>" for k, v in params.items())
    if pressure_model is not None:
        body += f"\n\t\t\t<pressure_model>{pressure_model}</pressure_model>"
    body += f"\n\t\t\t{axes}"
    return f'\t\t<material id="1" name="vessel" type="Holzapfel-Gasser-Ogden">{body}\n\t\t</material>'


def _output(*records, plot=("displacement", "stress")):
    vars_ = "".join(f'\n\t\t\t<var type="{v}"/>' for v in plot)
    return section(
        "Output",
        f'\t\t<plotfile type="febio">{vars_}\n\t\t</plotfile>',
        "\t\t<logfile>\n" + "\n".join(f"\t\t\t{r}" for r in records) + "\n\t\t</logfile>",
    )


def pressure_model_case(pressure_model):
    """One hex8, symmetry planes on x = 0, y = 0, z = 0, the face x = 1
    pulled 0.3 in x; the faces y = 1 and z = 1 are free, so the block
    contracts sideways as U(J) allows. Fibers along x (mat_axis vector)."""
    grid = Grid((1, 1, 1), (1, 1, 1))
    rows, bcs = [], []
    for axis, name in enumerate("xyz"):
        flags = "".join(f"<{d}_dof>{int(d == name)}</{d}_dof>" for d in "xyz")
        rows.append(nodeset(f"{name}0", grid.face_nodes(axis, 0)))
        bcs.append(f'\t\t<bc name="sym{name}" node_set="{name}0" type="zero displacement">\n\t\t\t{flags}\n\t\t</bc>')
    which = "the option left out (FEBio's 3 for this class)" if pressure_model is None else repr(pressure_model)
    return deck(
        f"{pressure_model_case.__doc__.strip()}\n\npressure_model: {which}. "
        "From references/small_problems/generate_tpvr_readers.py.",
        [
            control(steps=10, dt=0.1),
            section("Material", _hgo(pressure_model)),
            section(
                "Mesh",
                grid.nodes_xml("Object1"),
                grid.elems_xml("Part1"),
                *rows,
                nodeset("x1", grid.face_nodes(0, 1)),
            ),
            section("MeshDomains", '\t\t<SolidDomain name="Part1" mat="vessel"/>'),
            section(
                "Boundary",
                *bcs,
                '\t\t<bc name="pull" node_set="x1" type="prescribed displacement">\n'
                '\t\t\t<dof>x</dof>\n\t\t\t<value lc="1">0.3</value>\n'
                "\t\t\t<relative>0</relative>\n\t\t</bc>",
            ),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            _output(
                f'<element_data data="{F_VARS}" delim=","/>',
                f'<element_data data="{S_VARS};J" delim=","/>',
                '<node_data data="ux;uy;uz;Rx" delim=","/>',
            ),
        ],
    )


def _distort(x, y, z):
    """No two elements of the 2 x 2 x 2 block alike, no face plane."""
    return (
        x + 0.08 * y + 0.06 * y * z - 0.04 * math.sin(math.pi * z),
        y + 0.07 * z * x + 0.03 * x - 0.05 * x * x,
        z + 0.09 * x * y - 0.05 * y + 0.04 * x,
    )


def _record_rows(count):
    """A frame per element, as bk_hgo_element_axes gives them."""
    rows = []
    for lid in range(1, count + 1):
        angle = math.radians(25.0 * (lid - 1))
        a = (1.5 * math.cos(angle), 1.5 * math.sin(angle), 0.1 * (lid - 4))
        d = (-0.7 * math.sin(angle) + 0.2, 0.7 * math.cos(angle), 0.3)
        rows.append(
            f'\t\t\t<e lid="{lid}">\n'
            f"\t\t\t\t<a>{a[0]:.12g},{a[1]:.12g},{a[2]:.12g}</a>\n"
            f"\t\t\t\t<d>{d[0]:.12g},{d[1]:.12g},{d[2]:.12g}</d>\n"
            "\t\t\t</e>"
        )
    return '\t\t<ElementData type="mat_axis" elem_set="Part1">\n' + "\n".join(rows) + "\n\t\t</ElementData>"


def local_axes_case(local="0,0,0", element="hex8", record=False):
    """The distorted block, held on its x = 0 nodes and pulled 0.1 in x on
    its x = 1 nodes, which are held in y and z; every other node is free, so
    the displacements depend on the frame of each element. Vessel material
    with kappa 0.1 and pressure_model "default"."""
    grid = Grid((2, 2, 2), (1, 1, 1), mapping=_distort)
    if element == "hex8":
        elements = grid.elems_xml("Part1")
        count = len(grid.elems)
    else:
        # Each hex cell cut along a diagonal of its bottom face into two
        # wedges, as penta6_block of generate.py does.
        wedges = []
        for c in grid.elems.values():
            wedges.append([c[0], c[1], c[2], c[4], c[5], c[6]])
            wedges.append([c[0], c[2], c[3], c[4], c[6], c[7]])
        rows = "\n".join(f'\t\t\t<elem id="{k + 1}">{",".join(map(str, w))}</elem>' for k, w in enumerate(wedges))
        elements = f'\t\t<Elements type="penta6" name="Part1">\n{rows}\n\t\t</Elements>'
        count = len(wedges)
    axes = f'<mat_axis type="local">\n\t\t\t\t<local>{local}</local>\n\t\t\t</mat_axis>'
    note = f"{element}, {count} elements; mat_axis local {local}"
    if record:
        note += "; an ElementData mat_axis record for the part too, which replaces the local frames in FEBio"
    return deck(
        f"{local_axes_case.__doc__.strip()}\n\n{note}. From references/small_problems/generate_tpvr_readers.py.",
        [
            control(steps=10, dt=0.1),
            section("Material", _hgo("default", axes, kappa=0.1)),
            section(
                "Mesh",
                grid.nodes_xml("Object1"),
                elements,
                nodeset("x0", grid.face_nodes(0, 0)),
                nodeset("x1", grid.face_nodes(0, 1)),
            ),
            section("MeshDomains", '\t\t<SolidDomain name="Part1" mat="vessel"/>'),
            section("MeshData", _record_rows(count)) if record else "",
            section(
                "Boundary",
                '\t\t<bc name="hold" node_set="x0" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
                '\t\t<bc name="guide" node_set="x1" type="zero displacement">\n'
                "\t\t\t<x_dof>0</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
                '\t\t<bc name="pull" node_set="x1" type="prescribed displacement">\n'
                '\t\t\t<dof>x</dof>\n\t\t\t<value lc="1">0.1</value>\n'
                "\t\t\t<relative>0</relative>\n\t\t</bc>",
            ),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            _output(
                f'<element_data data="{S_VARS}" delim=","/>',
                '<node_data data="ux;uy;uz;Rx;Ry;Rz" delim=","/>',
            ),
        ],
    )


_STEPPER = (
    '\t\t<time_stepper type="default">\n'
    "\t\t\t<max_retries>5</max_retries>\n\t\t\t<opt_iter>10</opt_iter>\n"
    "\t\t\t<dtmin>0.01</dtmin>\n\t\t\t<dtmax>{dt}</dtmax>\n"
    "\t\t\t<aggressiveness>0</aggressiveness>\n\t\t\t<cutback>0.5</cutback>\n"
    "\t\t</time_stepper>\n"
)


def _levels_control(steps, dt, plot, out, zero=0, stepper=False):
    extra = (
        f"\t\t<plot_zero_state>{zero}</plot_zero_state>\n"
        f"\t\t<plot_level>{plot}</plot_level>\n"
        f"\t\t<output_level>{out}</output_level>\n"
    )
    if stepper:
        extra += _STEPPER.format(dt=f"{dt:g}")
    text = control("STATIC", steps=steps, dt=dt)
    return text.replace('\t\t<solver type="solid">', extra + '\t\t<solver type="solid">', 1)


def levels_case(levels, zero=0, stepper=False):
    """One neo-Hookean hex8 (E 1, v 0.3) with symmetry planes, pulled in x
    in two static steps: to 0.1 in 5 time steps of 0.2 (time 0 to 1), then
    to 0.2 in 4 of 0.25 (time 1 to 2). Logged: the nodes of the face x = 1,
    in the log and in a file of their own (file=)."""
    grid = Grid((1, 1, 1), (1, 1, 1))
    rows, bcs = [], []
    for axis, name in enumerate("xyz"):
        flags = "".join(f"<{d}_dof>{int(d == name)}</{d}_dof>" for d in "xyz")
        rows.append(nodeset(f"{name}0", grid.face_nodes(axis, 0)))
        bcs.append(f'\t\t<bc name="sym{name}" node_set="{name}0" type="zero displacement">\n\t\t\t{flags}\n\t\t</bc>')
    (p1, o1), (p2, o2) = levels
    steps = [
        step_xml(1, "first", _levels_control(5, 0.2, p1, o1, zero, stepper)),
        step_xml(2, "second", _levels_control(4, 0.25, p2, o2, zero, stepper)),
    ]
    note = (
        f"Step 1: {p1}, {o1}. Step 2: {p2}, {o2}. plot_zero_state {zero}; "
        + ("a time stepper with dtmax the step size" if stepper else "no time stepper")
        + ". From references/small_problems/generate_tpvr_readers.py."
    )
    return deck(
        f"{levels_case.__doc__.strip()}\n\n{note}",
        [
            section(
                "Material",
                '\t\t<material id="1" name="m" type="neo-Hookean">\n'
                "\t\t\t<density>1</density>\n\t\t\t<E>1</E>\n\t\t\t<v>0.3</v>\n\t\t</material>",
            ),
            section(
                "Mesh",
                grid.nodes_xml("Object1"),
                grid.elems_xml("Part1"),
                *rows,
                nodeset("x1", grid.face_nodes(0, 1)),
            ),
            section("MeshDomains", '\t\t<SolidDomain name="Part1" mat="m"/>'),
            section(
                "Boundary",
                *bcs,
                '\t\t<bc name="pull" node_set="x1" type="prescribed displacement">\n'
                '\t\t\t<dof>x</dof>\n\t\t\t<value lc="1">0.1</value>\n'
                "\t\t\t<relative>0</relative>\n\t\t</bc>",
            ),
            "\t<Step>\n" + "\n".join(steps) + "\n\t</Step>",
            section("LoadData", load_curve(1, [(0, 0), (2, 2)])),
            _output(
                '<node_data data="ux;uy;uz" node_set="x1" delim=","/>',
                '<node_data data="x;y;z" file="levels_x1.txt" node_set="x1"/>',
                plot=("displacement",),
            ),
        ],
    )


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    hgo = ["Holzapfel-Gasser-Ogden", "three-field-solid"]
    axes = [*hgo, "mat_axis local"]
    levels = ["several steps", "plot_level", "output_level", "node_data"]
    step_final = ("PLOT_STEP_FINAL", "OUTPUT_FINAL")
    return {
        "bk_hgo_vessel_pressure_default": (pressure_model_case("default"), 2, [*hgo, "pressure_model"]),
        "bk_hgo_vessel_pressure_omitted": (pressure_model_case(None), 2, [*hgo, "pressure_model"]),
        "bk_hgo_local_axes": (local_axes_case(), 2, axes),
        "bk_hgo_local_axes_triple": (local_axes_case("2,7,4"), 2, axes),
        "bk_penta6_hgo_local_axes": (local_axes_case(element="penta6"), 2, [*axes, "penta6"]),
        "bk_hgo_local_axes_record": (local_axes_case(record=True), 2, [*axes, "ElementData mat_axis"]),
        "bk_levels_step_final_zero0": (levels_case((step_final, step_final), zero=0), 2, levels),
        "bk_levels_step_final_zero1": (levels_case((step_final, step_final), zero=1), 2, levels),
        "bk_levels_mixed": (
            levels_case(
                (("PLOT_STEP_FINAL", "OUTPUT_MAJOR_ITRS"), ("PLOT_MAJOR_ITRS", "OUTPUT_FINAL")), stepper=True
            ),
            2,
            [*levels, "time stepper"],
        ),
        "bk_levels_final": (
            levels_case((("PLOT_FINAL", "OUTPUT_MAJOR_ITRS"), ("PLOT_FINAL", "OUTPUT_MAJOR_ITRS"))),
            2,
            levels,
        ),
    }
