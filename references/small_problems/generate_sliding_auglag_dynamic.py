"""Shape enforcement by augmented Lagrangian in a dynamic run (handoff AM, AM5 follow-up, December 2026).

The static cases of generate_sliding_auglag.py, in a DYNAMIC analysis with
the solver settings of the public FINESSE inputs (FEBio model repository,
project 137: rhoi -2, BFGS with max_ups 10, reform_each_time_step), a fixed
time step and the tolerances of the static cases (dtol 1e-7, etol 1e-12),
so that a converged state does not depend on the tangent (decision F2 of
docs/design/shape_enforcement.md) and FEBio's time steps are this code's.
The penalty ramps from zero with a load curve.

    se_dyn_cantilever            two Lee-Sacks shells, one edge pinned, drawn by
                                 the penalty form (laugon 0) to a flat rigid
                                 target 0.5 mm above; 100 steps of 5e-5
    se_al_dyn_cantilever         the same with laugon 1, smooth_aug 0,
                                 tolerance 0.1, maxaug 20, to t = 0.002
    se_al_dyn_cantilever_long    the same to t = 0.005: FEBio stops with a
                                 negative Jacobian at t = 0.00235 (the
                                 multipliers of a pass in each time step
                                 overshoot the target), so it has no
                                 reference; FEBio's reports and the time of
                                 its failure are in febio/se_al_dyn_reports.json
    se_al_dyn_late               the penalty zero until t = 0.0025, then
                                 ramped, on a target that overhangs the shells
                                 by their own size (a narrower one is left by
                                 the rays of the tilted shells, where FEBio's
                                 search window and this code's differ: F3);
                                 to t = 0.0035 (FEBio fails at 0.00365)
    se_al_dyn_patch_maxaug2      the 6x6 patch of se_patch_to_target under its
                                 bump target, whose pinned edges cannot reach
                                 it, with maxaug 2; to t = 0.0009 (FEBio fails
                                 at 0.001)

The augmented runs fail in FEBio as here, at the same time: augmenting the
multipliers within each time step of a dynamic run winds them up while the
inertia keeps the gap open. That is a property of the method in this
setting, not of either code (shape_enforcement.md, section 7).
"""

from __future__ import annotations

import math
import re

from generate import THICKNESS, Sheet, deck, load_curve, material_xml, nodeset, output, section, surface

CONTROL = """\t<Control>
\t\t<analysis>DYNAMIC</analysis>
\t\t<time_steps>{steps}</time_steps>
\t\t<step_size>{dt:g}</step_size>
\t\t<plot_level>PLOT_MAJOR_ITRS</plot_level>
\t\t<solver type="solid">
\t\t\t<symmetric_stiffness>symmetric</symmetric_stiffness>
\t\t\t<lstol>0.9</lstol>
\t\t\t<lsmin>0.01</lsmin>
\t\t\t<lsiter>5</lsiter>
\t\t\t<max_refs>15</max_refs>
\t\t\t<reform_each_time_step>1</reform_each_time_step>
\t\t\t<reform_augment>0</reform_augment>
\t\t\t<diverge_reform>1</diverge_reform>
\t\t\t<min_residual>1e-20</min_residual>
\t\t\t<dtol>1e-07</dtol>
\t\t\t<etol>1e-12</etol>
\t\t\t<rtol>0</rtol>
\t\t\t<rhoi>-2</rhoi>
\t\t\t<alpha>1</alpha>
\t\t\t<beta>0.25</beta>
\t\t\t<gamma>0.5</gamma>
\t\t\t<qn_method type="BFGS">
\t\t\t\t<max_ups>10</max_ups>
\t\t\t\t<max_buffer_size>0</max_buffer_size>
\t\t\t\t<cycle_buffer>1</cycle_buffer>
\t\t\t\t<cmax>100000</cmax>
\t\t\t</qn_method>
\t\t</solver>
\t</Control>"""

#: The step size of every case.
DT = 5e-5
def bump(x: float, y: float) -> float:
    """The target of se_patch_to_target."""
    a, b = (x - 5.0) / 5.0, (y - 5.0) / 5.0
    return 0.5 + 0.9 * math.exp(-1.5 * (a * a + b * b)) + 0.15 * a - 0.1 * a * b


def shells_to_target(note, n=(2, 1), size=(4.0, 2.0), pin=lambda i, j: i == 0, height=lambda x, y: 0.5,
                     penalty=5.0, curve=((0, 0), (0.005, 1)), laugon=0, maxaug=20, end=0.005, wide=False):  # fmt: skip
    """Lee-Sacks shells drawn to a fixed rigid tri3 target by sliding-elastic with tension 1, dynamic."""
    nx, ny = n
    sheet = Sheet((nx, ny), lambda u, v: (size[0] * u, size[1] * v, 0.0))
    m = 18 if wide else 6
    first = (nx + 1) * (ny + 1) + 1
    tid = lambda i, j: first + i + (m + 1) * j  # noqa: E731
    # The target overhangs the shells, its grid placed so that no integration
    # point projects onto an edge of a triangle (generate.py, se_patch_to_target).
    if wide:
        sx = lambda k: -1.013 * size[0] + 3.031 * size[0] * k / m  # noqa: E731
        sy = lambda k: -1.017 * size[1] + 3.029 * size[1] * k / m  # noqa: E731
    else:
        sx = lambda k: -0.53 * size[0] / 4 + 1.27 * size[0] * k / m  # noqa: E731
        sy = lambda k: -0.41 * size[1] / 2 + 1.31 * size[1] * k / m  # noqa: E731
    nodes = {tid(i, j): (sx(i), sy(j), height(sx(i), sy(j))) for j in range(m + 1) for i in range(m + 1)}
    tris = []
    for j in range(m):
        for i in range(m):
            a, b, c, d = tid(i, j), tid(i + 1, j), tid(i + 1, j + 1), tid(i, j + 1)
            tris += [(a, c, b), (a, d, c)]  # normals down, toward the shells
    ids = range(nx * ny + 1, nx * ny + 1 + len(tris))
    nodes_xml, elements_xml = sheet.mesh_xml("Leaflet").split("\n\t\t<Elements", 1)
    target_nodes = (
        '\t\t<Nodes name="Object2">\n'
        + "\n".join(f'\t\t\t<node id="{i}">{x:.17g},{y:.17g},{z:.17g}</node>' for i, (x, y, z) in nodes.items())
        + "\n\t\t</Nodes>"
    )
    target_elements = (
        '\t\t<Elements type="tri3" name="Target">\n'
        + "\n".join(f'\t\t\t<elem id="{i}">{",".join(map(str, c))}</elem>' for i, c in zip(ids, tris))
        + "\n\t\t</Elements>"
    )
    target_surface = (
        '\t\t<Surface name="target">\n'
        + "\n".join(f'\t\t\t<tri3 id="{k}">{",".join(map(str, c))}</tri3>' for k, c in enumerate(tris, start=1))
        + "\n\t\t</Surface>"
    )
    t = ",".join([f"{THICKNESS:g}"] * 4)
    thickness = (
        '\t\t<ElementData type="shell thickness" elem_set="Leaflet">\n'
        + "\n".join(f'\t\t\t<e lid="{i}">{t}</e>' for i in sheet.elems)
        + "\n\t\t</ElementData>"
    )
    contact = (
        '\t\t<contact name="enforce" surface_pair="enforce" type="sliding-elastic">\n'
        f"\t\t\t<laugon>{laugon}</laugon>\n\t\t\t<tolerance>0.1</tolerance>\n\t\t\t<gaptol>0</gaptol>\n"
        f'\t\t\t<penalty lc="1">{penalty:g}</penalty>\n'
        "\t\t\t<auto_penalty>0</auto_penalty>\n\t\t\t<update_penalty>0</update_penalty>\n"
        "\t\t\t<two_pass>0</two_pass>\n\t\t\t<knmult>0</knmult>\n\t\t\t<search_tol>0.01</search_tol>\n"
        "\t\t\t<symmetric_stiffness>0</symmetric_stiffness>\n\t\t\t<search_radius>10</search_radius>\n"
        "\t\t\t<seg_up>0</seg_up>\n\t\t\t<tension>1</tension>\n"
        f"\t\t\t<minaug>0</minaug>\n\t\t\t<maxaug>{maxaug}</maxaug>\n"
        "\t\t\t<node_reloc>0</node_reloc>\n\t\t\t<fric_coeff>0</fric_coeff>\n\t\t\t<smooth_aug>0</smooth_aug>\n"
        "\t\t\t<flip_primary>0</flip_primary>\n\t\t\t<flip_secondary>0</flip_secondary>\n"
        "\t\t\t<shell_bottom_primary>0</shell_bottom_primary>\n"
        "\t\t\t<shell_bottom_secondary>0</shell_bottom_secondary>\n"
        "\t\t\t<offset>0</offset>\n\t\t</contact>"
    )
    return deck(
        note.strip() + "\n\n" + __doc__.split("\n\n")[1].strip(),
        [
            CONTROL.format(steps=int(round(end / DT)), dt=DT),
            section(
                "Material",
                material_xml(1, "m", "lee_sacks"),
                '\t\t<material id="2" name="target" type="rigid body">\n'
                "\t\t\t<density>1</density>\n\t\t\t<E>1</E>\n\t\t\t<v>0</v>\n\t\t</material>",
            ),
            section(
                "Mesh",
                nodes_xml,
                target_nodes,
                "\t\t<Elements" + elements_xml,
                target_elements,
                nodeset("edge", sheet.edge(pin)),
                surface("leaflet", list(sheet.elems.values())),
                target_surface,
                '\t\t<SurfacePair name="enforce">\n\t\t\t<primary>leaflet</primary>\n'
                "\t\t\t<secondary>target</secondary>\n\t\t</SurfacePair>",
            ),
            section(
                "MeshDomains",
                '\t\t<ShellDomain name="Leaflet" mat="m" type="elastic-shell">\n'
                "\t\t\t<shell_thickness>0</shell_thickness>\n"
                "\t\t\t<shell_normal_nodal>1</shell_normal_nodal>\n\t\t</ShellDomain>",
                '\t\t<ShellDomain name="Target" mat="target">\n\t\t\t<shell_thickness>0</shell_thickness>\n'
                "\t\t</ShellDomain>",
            ),
            section("MeshData", thickness),
            section(
                "Boundary",
                '\t\t<bc name="pin" node_set="edge" type="zero displacement">\n'
                "\t\t\t<x_dof>1</x_dof><y_dof>1</y_dof><z_dof>1</z_dof>\n\t\t</bc>",
            ),
            section(
                "Rigid",
                '\t\t<rigid_bc name="hold_target" type="rigid_fixed">\n\t\t\t<rb>target</rb>\n'
                + "".join(f"\t\t\t<R{c}_dof>1</R{c}_dof>\n" for c in "xyzuvw")
                + "\t\t</rigid_bc>",
            ),
            section("Contact", contact),
            section("LoadData", load_curve(1, list(curve))),
            output(
                '<node_data data="ux;uy;uz" delim=","/>',
                '<face_data data="contact gap;contact pressure" delim="," surface="leaflet"/>',
                '<element_data data="Ex;Ey;Ez;Exy;Eyz;Exz;E1;E2;E3" delim="," elem_set="Leaflet"/>',
            ),
        ],
    )


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    tags = ["sliding-elastic", "tension", "rigid body", "elastic-shell", "dynamic"]
    al = tags + ["augmented Lagrangian"]
    patch = dict(n=(6, 6), size=(10.0, 10.0), pin=lambda i, j: i in (0, 6) or j in (0, 6), height=bump, penalty=30)
    return {
        "se_dyn_cantilever": (
            shells_to_target("se_dyn_cantilever: the penalty form (generate_sliding_auglag_dynamic.py)."),
            2, tags),
        "se_al_dyn_cantilever": (
            shells_to_target("se_al_dyn_cantilever: laugon 1, to t = 0.002 (generate_sliding_auglag_dynamic.py).",
                             laugon=1, end=0.002),
            2, al),
        "se_al_dyn_cantilever_long": (
            shells_to_target("se_al_dyn_cantilever_long: laugon 1, to t = 0.005; FEBio stops at 0.00235 "
                             "(generate_sliding_auglag_dynamic.py).", laugon=1),
            2, al + ["failure"]),
        "se_al_dyn_late": (
            shells_to_target("se_al_dyn_late: the penalty zero until 0.0025, a wide target, to t = 0.0035 "
                             "(generate_sliding_auglag_dynamic.py).", laugon=1, end=0.0035, wide=True,
                             curve=((0, 0), (0.0025, 0), (0.005, 1))),
            2, al),
        "se_al_dyn_patch_maxaug2": (
            shells_to_target("se_al_dyn_patch_maxaug2: the 6x6 patch, bump target, maxaug 2, to t = 0.0009 "
                             "(generate_sliding_auglag_dynamic.py).", laugon=1, maxaug=2, end=0.0009,
                             curve=((0, 0), (0.005, 1)), **patch),
            2, al + ["maxaug"]),
    }  # fmt: skip


#: FEBio's augmentation reports and iterations of these inputs, and the time
#: of a failure (`failed_at`), read from FEBio's logs, for
#: tests/test_sliding_elastic_auglag.py.
REPORTS = "febio/se_al_dyn_reports.json"


def reports(logs: list[str]) -> dict:
    """generate_sliding_auglag.reports, with `failed_at` from a log that ends
    with "failed to converge at time" and has no totals (a fixed step: FEBio stops)."""
    import pathlib

    from generate_sliding_auglag import reports as static_reports

    out = {}
    for log in logs:
        path = pathlib.Path(log)
        text = path.read_text()
        failed = re.search(r"failed to converge at time : (\S+)", text)
        if failed:
            found = re.findall(
                r"sliding interface # \d+\n.*?\n    D multiplier :\s+(\S+)[^\n]*\n    maximum gap  :\s+(\S+)", text
            )
            out[path.stem] = {
                "iterations": None,
                "failed_at": float(failed.group(1)),
                "reports": [[float(a), float(b)] for a, b in found],
            }
        else:
            out.update(static_reports([log]))
    return out


if __name__ == "__main__":
    import json
    import pathlib
    import sys

    target = pathlib.Path(__file__).resolve().parent / REPORTS
    target.write_text(json.dumps(reports(sys.argv[1:])) + "\n")
    print(f"wrote {target}")
