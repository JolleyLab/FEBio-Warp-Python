"""FEBio's shell formulations on a pressurised cap (decision P2), written by generate.py.

A spherical cap of base radius {a} mm and rise {rise} mm, the shape of a
cardiac patch bulged by the pressure behind it, run in FEBio only on four
shell formulations, to inform decision P2 of docs/design/patch_planning.md
(which shell element a patch uses). FEBio-Warp builds nothing here.

    tri3 `elastic-shell`        FEElasticShellDomain on FEShellTri3G6
    quad4 `elastic-shell`       FEElasticShellDomain on FEShellQuad4G8
    quad4 `elastic-shell-eas`   FEElasticEASShellDomain (enhanced strains)
    quad4 `elastic-shell-ans`   FEElasticANSShellDomain (assumed strains)

Case names: sh_cap_<element>_<formulation>_t<t>_h<h>[_v45], with t01 = 0.1 mm,
h10 = a mesh edge of about 1.0 mm (coarse) and h05 = 0.5 mm (refined), and
_v45 for Poisson's ratio 0.45 in place of 0.3.

The case
    Geometry. A quarter (x > 0, y > 0) of the O-grid disk of
    generate_shell_closed_forms.py, each node lifted onto the sphere through
    the rim with the given rise: z = sqrt(R^2 - r^2) - (R - rise), R = (a^2 +
    rise^2) / (2 rise) = {R:.4g} mm. tri3 is the same nodes with each quad
    cut in two, so the two element types mesh the same cap. The nodes are
    the front face of the shell (FEBio's node, eta = 1; the back face is the
    node less the director t n). A quarter, with symmetry on the cut edges
    as in X1's Hencky case (on x = 0 the x component held on both faces,
    `zero displacement` x and `zero shell displacement` sx; on y = 0 the y
    component), keeps the refined inputs and references under the
    repository's 500 KB limit for a file; the whole cap was run first and
    gave the same readings. tri3's alternating diagonals are not mirror
    symmetric, so its quarter is a mesh of its own, not a quarter of a
    whole tri3 cap.

    Normals and the pressure. FEBio's `pressure` pushes against the facet
    normal. The cells are wound so that the normal points into the cap
    (towards the concave side, -z at the apex), so the pressure on the
    front face pushes the cap outward and inflates the dome, as the blood
    pushes a patch. A patch planner whose normals point the other way has
    to flip the sign (or the winding) to load the patch from the same side.

    Material. `isotropic elastic` (St. Venant-Kirchhoff), E = {E:g} MPa, a
    patch-like modulus chosen for this comparison (the order of a fixed
    pericardium or a polymer patch at small strain; not fitted to a
    tissue), v = 0.3, and v = 0.45 on the _v45 cases.

    The rim is pinned on the midsurface: for each rim node and component a
    `linear constraint` with parent the front face and child the shell
    displacement, x = -sx (and y, z), offset 0; the midsurface stays where
    the mesh puts it and the director is free to turn (the simple support of
    X1, generate_shell_closed_forms.py; the parent on the front face because
    FEBio 4.13.0 appears not to assemble a shell-displacement parent:
    docs/design/open_questions.md, question 33).

    Load. A follower pressure on the front face, ramped linearly with the
    time, which is the pressure in mmHg (1 mmHg = 133.322 Pa): from 0 to 30
    mmHg (4.0 kPa) in steps of 1 mmHg. FEBio's time stepper holds the step at
    1 (dtmax) and only cuts a step that fails (at most five times); the
    log is written at the must points 1, 10 and 30 mmHg only.

    Logged. At every node: the front-face displacement (ux, uy, uz), the
    shell displacement of the back face (sx, sy, sz; FEBio logs a degree of
    freedom by its name), so the midsurface moves by (u + w) / 2, and the
    reaction (Rx, Ry, Rz) at the rim. At every element the effective (von
    Mises) Cauchy stress and the largest principal one; at the elements that
    touch the rim the Cauchy stress. Each is FEBio's average over the
    element's integration points (through the thickness too).

What the table reads (summarise(), below; docs/design/patch_planning.md, P2)
    The apex displacement (front face, the node at the centre), the largest
    midsurface displacement, the largest principal stress and the largest
    effective stress over the elements, and the rim's meridional membrane
    force N = t sigma_mm, the mean over the elements that touch the rim of
    the stress along the meridian (the tangent of the reference cap at the
    element's centroid, pointing outward), times the reference thickness.

    The rim reaction as a force is not in the log: FEBio reports zero at a
    node whose degrees of freedom are all parents or children of a `linear
    constraint` (FESolidSolver2::Residual; docs/design/patch_planning.md,
    X2), and its total vertical part is fixed by statics, p pi a^2 / 4 on the quarter for every
    formulation (the integral of a follower pressure over a surface depends
    only on its boundary, here held). N at the rim is what differs between
    formulations, and stands in for it.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import re
from pathlib import Path

from generate import deck, load_curve, nodeset, section
from generate_clip import stepped_control
from generate_shell_closed_forms import disk, element_set, fixed, midsurface_pin, quarter

HERE = Path(__file__).parent

RADIUS = 10.0  # base radius of the cap, mm
RISE = 2.5  # rise of the cap, mm
SPHERE = (RADIUS**2 + RISE**2) / (2 * RISE)  # radius of the sphere, mm
E = 5.0  # MPa
NUS = {"": 0.3, "_v45": 0.45}
MMHG = 133.322e-6  # MPa per mmHg
PEAK = 30  # mmHg
REPORT = (1, 10, 30)  # mmHg, the must points written to the log
THICKNESSES = {"t01": 0.1, "t03": 0.3, "t10": 1.0}
EDGES = {"h10": 1.0, "h05": 0.5}
#: (element, FEBio shell domain, the suffix of the case name)
FORMULATIONS = (
    ("tri3", "elastic-shell", "shell"),
    ("quad4", "elastic-shell", "shell"),
    ("quad4", "elastic-shell-eas", "eas"),
    ("quad4", "elastic-shell-ans", "ans"),
)


def lift(x, y):
    """The height of the cap above the plane of its rim at (x, y)."""
    return math.sqrt(SPHERE**2 - x * x - y * y) - (SPHERE - RISE)


def cap(h):
    """(nodes as (x, y, z), quad4 cells wound with the normal into the cap) of the quarter."""
    mesh = quarter(disk(RADIUS, h))
    nodes = [(x, y, lift(x, y)) for x, y in mesh.nodes]
    quads = [list(reversed(q)) for q in mesh.quads]  # the disk is counterclockwise from +z
    return nodes, quads


def cells(quads, element):
    """quad4 cells, or each cut in two along alternating diagonals."""
    if element == "quad4":
        return [list(q) for q in quads]
    out = []
    for k, (a, b, c, d) in enumerate(quads):
        out += [[a, b, c], [a, c, d]] if k % 2 == 0 else [[a, b, d], [b, c, d]]
    return out


def control_with_must_points(steps, dt):
    """FEBio's time stepper at a fixed step (generate_clip.stepped_control),
    its dtmax on load curve 2, whose points are the must points, and the log
    written only there (output_level)."""
    text = stepped_control(steps, dt, 2)
    return text.replace("\t\t<solver", "\t\t<output_level>OUTPUT_MUST_POINTS</output_level>\n\t\t<solver", 1)


def must_points(cid):
    """The load curve of dtmax: value 1 (dtmax is the step throughout), its
    points the must points."""
    return load_curve(cid, [(p, 1) for p in sorted({0, *REPORT})], interpolate="STEP")


def case(element, kind, t, h, nu, dt=1.0):
    """The input text of one case."""
    nodes, quads = cap(h)
    elems = cells(quads, element)
    rim = [i + 1 for i, (x, y, _) in enumerate(nodes) if math.hypot(x, y) > RADIUS - 1e-6]
    rim_set = set(rim)
    rim_elems = [k + 1 for k, c in enumerate(elems) if rim_set.intersection(c)]
    sym_x = [i + 1 for i, (x, _, _) in enumerate(nodes) if abs(x) < 1e-9]
    sym_y = [i + 1 for i, (_, y, _) in enumerate(nodes) if abs(y) < 1e-9]
    held = {n: "x" for n in sym_x}
    for n in sym_y:
        held[n] = held.get(n, "") + "y"
    doc = inspect.cleandoc(__doc__).format(a=RADIUS, rise=RISE, R=SPHERE, E=E)
    doc += (
        f"\n\nThis case: {element} `{kind}`, t = {t:g} mm, mesh edge about {h:g} mm, v = {nu:g},"
        f" {len(nodes)} nodes, {len(elems)} elements, time step {dt:g} mmHg."
    )
    node_xml = "\n".join(f'\t\t\t<node id="{i + 1}">{x:.17g},{y:.17g},{z:.17g}</node>' for i, (x, y, z) in enumerate(nodes))
    elem_xml = "\n".join(f'\t\t\t<elem id="{k + 1}">{",".join(map(str, c))}</elem>' for k, c in enumerate(elems))
    facet_xml = "\n".join(f'\t\t\t<{element} id="{k + 1}">{",".join(map(str, c))}</{element}>' for k, c in enumerate(elems))
    steps = round(PEAK / dt)
    return deck(
        doc,
        [
            control_with_must_points(steps, dt),
            section(
                "Material",
                f'\t\t<material id="1" name="m" type="isotropic elastic">\n'
                f"\t\t\t<density>1</density>\n\t\t\t<E>{E:g}</E>\n\t\t\t<v>{nu:g}</v>\n\t\t</material>",
            ),
            section(
                "Mesh",
                f'\t\t<Nodes name="Object1">\n{node_xml}\n\t\t</Nodes>',
                f'\t\t<Elements type="{element}" name="Part1">\n{elem_xml}\n\t\t</Elements>',
                nodeset("rim", rim),
                nodeset("sym_x", sym_x),
                nodeset("sym_y", sym_y),
                nodeset("all", range(1, len(nodes) + 1)),
                element_set("all_e", range(1, len(elems) + 1)),
                element_set("rim_e", rim_elems),
                f'\t\t<Surface name="loaded">\n{facet_xml}\n\t\t</Surface>',
            ),
            section(
                "MeshDomains",
                f'\t\t<ShellDomain name="Part1" mat="m" type="{kind}">\n'
                f"\t\t\t<shell_thickness>{t:g}</shell_thickness>\n\t\t</ShellDomain>",
            ),
            section(
                "Boundary",
                fixed("sym_x_front", "sym_x", ["x"]),
                fixed("sym_x_back", "sym_x", ["sx"]),
                fixed("sym_y_front", "sym_y", ["y"]),
                fixed("sym_y_back", "sym_y", ["sy"]),
                *midsurface_pin(rim, held),
            ),
            section(
                "Loads",
                '\t\t<surface_load name="press" surface="loaded" type="pressure">\n'
                f'\t\t\t<pressure lc="1">{MMHG:.17g}</pressure>\n'
                "\t\t\t<symmetric_stiffness>1</symmetric_stiffness>\n"
                "\t\t\t<shell_bottom>0</shell_bottom>\n\t\t</surface_load>",
            ),
            section("LoadData", load_curve(1, [(0, 0), (PEAK, PEAK)]), must_points(2)),
            section(
                "Output",
                '\t\t<plotfile type="febio">\n\t\t\t<var type="displacement"/>\n\t\t\t<var type="stress"/>\n\t\t</plotfile>',
                "\t\t<logfile>\n"
                '\t\t\t<node_data data="ux;uy;uz;sx;sy;sz" delim="," node_set="all"/>\n'
                '\t\t\t<node_data data="Rx;Ry;Rz" delim="," node_set="rim"/>\n'
                '\t\t\t<element_data data="effective stress;s1" delim="," elem_set="all_e"/>\n'
                '\t\t\t<element_data data="sx;sy;sz;sxy;syz;sxz" delim="," elem_set="rim_e"/>\n'
                "\t\t</logfile>",
            ),
        ],
    )


#: Cases whose time step was made finer once, because FEBio did not finish
#: them at 1 mmHg (the brief: make the step finer once, then stop).
FINER: dict[str, float] = {}


def grid():
    """[(case name, element, kind, t, h, nu)] of every case."""
    out = []
    for vk, nu in NUS.items():
        for tk, t in THICKNESSES.items():
            for hk, h in EDGES.items():
                for element, kind, suffix in FORMULATIONS:
                    out.append((f"sh_cap_{element}_{suffix}_{tk}_{hk}{vk}", element, kind, t, h, nu))
    return out


def cases() -> dict:
    """{case name: (input text, tier, tags)}, as generate.py holds its own."""
    out = {}
    for name, element, kind, t, h, nu in grid():
        text = case(element, kind, t, h, nu, FINER.get(name, 1.0))
        out[name] = (text, 2, [element, kind, "isotropic elastic", "patch", "pressure", "linear constraint"])
    return out


# --------------------------------------------------------------------------
# The table (run after make_references.py, from the references and logs)
# --------------------------------------------------------------------------
def quantities(ref, t, h):
    """{mmHg: {apex, mid_max, s1_max, seff_max, rim_N}} from a reference."""
    nodes, quads = cap(h)
    apex = next(i + 1 for i, (x, y, _) in enumerate(nodes) if math.hypot(x, y) < 1e-9)
    disp, _, stress = ref["records"][:3]
    out = {}
    for k, time in enumerate(disp["times"]):
        u = {n: row for n, row in zip(disp["items"], disp["values"][k])}
        mid = max(math.sqrt(sum(((r[c] + r[c + 3]) / 2) ** 2 for c in range(3))) for r in u.values())
        a = u[apex]
        rows = stress["values"][k]
        out[round(time)] = {
            "apex": math.sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2),
            "mid_max": mid,
            "s1_max": max(r[1] for r in rows),
            "seff_max": max(r[0] for r in rows),
        }
    return out


def rim_force(ref, element, t, h):
    """The mean meridional membrane force t sigma_mm of the rim elements, per state."""
    nodes, quads = cap(h)
    elems = cells(quads, element)
    rim = {i + 1 for i, (x, y, _) in enumerate(nodes) if math.hypot(x, y) > RADIUS - 1e-6}
    ids = [k + 1 for k, c in enumerate(elems) if rim.intersection(c)]
    stress = ref["records"][3]
    out = {}
    for k, time in enumerate(stress["times"]):
        row = dict(zip(stress["items"], stress["values"][k]))
        total = 0.0
        for e in ids:
            c = elems[e - 1]
            x = sum(nodes[i - 1][0] for i in c) / len(c)
            y = sum(nodes[i - 1][1] for i in c) / len(c)
            r = math.hypot(x, y)
            z = math.sqrt(SPHERE**2 - r * r)  # on the sphere, centred at (0, 0, rise - R)
            # The meridian's tangent, outward and down: (z x/r, z y/r, -r) / R.
            m = (z * x / r / SPHERE, z * y / r / SPHERE, -r / SPHERE)
            sx, sy, sz, sxy, syz, sxz = row[e][:6]
            s = ((sx, sxy, sxz), (sxy, sy, syz), (sxz, syz, sz))
            total += sum(m[i] * s[i][j] * m[j] for i in range(3) for j in range(3))
        out[round(time)] = t * total / len(ids)
    return out


def run_stats(log: str) -> dict:
    """Iterations, reformations and times from FEBio's log file."""

    def number(pattern, cast=float):
        m = re.search(pattern, log)
        return cast(m.group(1)) if m else None

    return {
        "steps": number(r"Number of time steps completed\s*\.+\s*:\s*(\d+)", int),
        "iterations": number(r"Total number of equilibrium iterations\s*\.+\s*:\s*(\d+)", int),
        "reformations": number(r"Total number of stiffness reformations\s*\.+\s*:\s*(\d+)", int),
        "solve_time_s": number(r"Total elapsed time\s*\.+\s*:\s*\S+\s*\(([\d.eE+-]+) sec\)"),
        "retries": log.count("Retrying time step"),
        "normal": "N O R M A L   T E R M I N A T I O N" in log,
    }


def summarise(work: Path) -> dict:
    """The table of every case: quantities from the reference, run statistics from FEBio's log."""
    table = {}
    for name, element, kind, t, h, nu in grid():
        log = work / f"{name}.log"
        entry = {"element": element, "domain": kind, "thickness": t, "edge": h, "nu": nu, "dt": FINER.get(name, 1.0)}
        if log.exists():
            entry.update(run_stats(log.read_text(errors="replace")))
        ref_path = HERE / "febio" / f"{name}.json"
        if ref_path.exists():
            ref = json.loads(ref_path.read_text())
            q = quantities(ref, t, h)
            n = rim_force(ref, element, t, h)
            entry["states"] = {str(p): {**q[p], "rim_N": n[p]} for p in sorted(q)}
        table[name] = entry
    return table


#: (key, label, scale to the unit of the label) of the quantities of the table.
COLUMNS = (
    ("apex", "apex \\|u\\| (mm)", 1.0),
    ("mid_max", "largest midsurface \\|u\\| (mm)", 1.0),
    ("s1_max", "largest principal stress (kPa)", 1e3),
    ("seff_max", "largest effective stress (kPa)", 1e3),
    ("rim_N", "rim force N (N/m)", 1e3),
)
ORDER = (("tri3", "shell", "tri3"), ("quad4", "shell", "quad4"), ("quad4", "eas", "EAS"), ("quad4", "ans", "ANS"))


def spread(table, tk, vk, hk, p, key):
    """(max - min) over the formulations at one mesh, over the refined EAS value, in percent."""
    values = [table[f"sh_cap_{e}_{s}_{tk}_{hk}{vk}"].get("states", {}).get(str(p), {}).get(key) for e, s, _ in ORDER]
    ref = table[f"sh_cap_quad4_eas_{tk}_h05{vk}"].get("states", {}).get(str(p), {}).get(key)
    if None in values or ref is None:
        return None
    return 100 * (max(values) - min(values)) / abs(ref)


def markdown(table, vk=""):
    """One table per thickness, as docs/design/patch_planning.md prints them."""
    lines = []
    for tk, t in THICKNESSES.items():
        lines.append(f"**t = {t:g} mm, v = {NUS[vk]:g}.**\n")
        head = ["mmHg", "quantity"] + [f"{lab} {h:g}" for _, _, lab in ORDER for h in EDGES.values()]
        head += ["spread, h 1 (%)", "spread, h 0.5 (%)"]
        lines.append("| " + " | ".join(head) + " |")
        lines.append("|" + " --- |" * len(head))
        for p in REPORT:
            for key, label, scale in COLUMNS:
                row = [str(p), label]
                for e, s, _ in ORDER:
                    for hk in EDGES:
                        st = table[f"sh_cap_{e}_{s}_{tk}_{hk}{vk}"].get("states", {}).get(str(p))
                        row.append("failed" if st is None else f"{st[key] * scale:.4g}")
                for hk in EDGES:
                    sp = spread(table, tk, vk, hk, p, key)
                    row.append("-" if sp is None else f"{sp:.1f}")
                lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    return "\n".join(lines)


def runs_markdown(table):
    """Iterations (retries) and FEBio's elapsed time of every run."""
    lines = []
    head = ["case"] + [f"t = {t:g}, h {h:g}" for t in THICKNESSES.values() for h in EDGES.values()]
    for vk in NUS:
        lines.append("| " + " | ".join(head) + " |")
        lines.append("|" + " --- |" * len(head))
        for e, s, lab in ORDER:
            row = [f"{lab}, v = {NUS[vk]:g}"]
            for tk in THICKNESSES:
                for hk in EDGES:
                    entry = table[f"sh_cap_{e}_{s}_{tk}_{hk}{vk}"]
                    if "states" not in entry:
                        row.append("failed")
                        continue
                    retry = f", {entry['retries']} cut" if entry["retries"] else ""
                    row.append(f"{entry['iterations']}{retry}; {entry['solve_time_s']:.1f} s")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write patch_shell_compare.json from the references and FEBio's logs.")
    parser.add_argument("--work", type=Path, default=HERE / "outputs", help="the folder of FEBio's logs")
    parser.add_argument("--print", action="store_true", help="print the tables from patch_shell_compare.json")
    args = parser.parse_args()
    if args.print:
        stored = json.loads((HERE / "patch_shell_compare.json").read_text())
        for vk in NUS:
            print(markdown(stored, vk))
        print(runs_markdown(stored))
    else:
        (HERE / "patch_shell_compare.json").write_text(json.dumps(summarise(args.work), indent=1) + "\n")
