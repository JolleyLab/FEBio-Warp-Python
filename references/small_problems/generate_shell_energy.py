"""Strain energy outputs of shells, written by generate.py (step 4 of the
patch order, docs/design/patch_planning.md).

FEBio writes three strain energy outputs for an `elastic-shell` or a
`three-field-shell` element (docs/design/output.md, section 3.6):

    sed                     log element_data: the mean over the integration
                            points of the material's StrainEnergyDensity
                            (FELogElemStrainEnergyDensity, FEBioMechData.cpp)
    devsed                  log element_data: the same with
                            DevStrainEnergyDensity of an uncoupled material,
                            0 for any other (FELogElemDevStrainEnergyDensity)
    element strain energy   plot, per element: sum over the points of
                            W detJ0 w, the integral over the reference volume
                            (FEPlotElementStrainEnergy, FEBioMechPlot.cpp;
                            _writeIntegratedElementValueT, FESSIShellDomain.cpp)

The plot variable `strain energy density` is requested too, to record that
FEBio writes no value of it for a shell (its Save returns false for a domain
that is not solid), and `current element strain energy`, which integrates
the point's m_Wt: FEBio sets m_Wt only in a step at alpha_f = 1/2, so it is
zero in these static steps.

Cases (en_ for energy)
    en_biaxial_<shape>_<material>  one flat element (tri3: the right
                                   triangle of side 1; quad4: the unit
                                   square), thickness 0.1, stretched
                                   biaxially by 1.05 in two steps, every
                                   face held or moved at its edge as
                                   sh_cf_biaxial: a homogeneous membrane
                                   state with a closed form. Materials
                                   `isotropic elastic` and `neo-Hookean`
                                   (E = 10, v = 0.3) on `elastic-shell`;
                                   `Mooney-Rivlin` (c1 = 120, c2 = 35,
                                   k = 5000) on `three-field-shell`
                                   (material key mooney_rivlin_three)
    en_biaxial_quad4_viscoelastic  the same with `viscoelastic` around
                                   neo-Hookean, and with `prestrain elastic`
    en_biaxial_quad4_prestrain     around neo-Hookean (a constant prestrain
                                   gradient): FEBio's StrainEnergyDensity is
                                   0 for both
    en_pressure_<shape>            the tipped element of sm_<shape>_ cases,
                                   neo-Hookean on `elastic-shell`, clamped at
                                   one edge under a follower pressure of
                                   5e-4: bending, no closed form
    en_patch_mooney_rivlin         the 18 tri3 of sh_tri3_patch in
                                   Mooney-Rivlin (k = 5000) on
                                   `three-field-shell` under a follower
                                   pressure of 0.3 (as sm_patch_), so that
                                   sed and devsed differ by U(J) at each
                                   point (FEUncoupledMaterial::
                                   StrainEnergyDensity takes the point's J,
                                   not the element's dilatation). An
                                   uncoupled material on `elastic-shell` is
                                   refused by this code (decision E7)

Closed forms of the biaxial cases (F = diag(s, s, s_z), sigma_zz = 0)
    isotropic elastic  W = lambda/2 (tr E)^2 + mu E:E; s_z from
                       E_33 = -lambda 2 E_11 / (lambda + 2 mu)
    neo-Hookean        W = mu/2 (I1 - 3) - mu ln J + lambda/2 (ln J)^2;
                       s_z from mu (s_z^2 - 1) + lambda ln J = 0
    Mooney-Rivlin      W = c1 (I1~ - 3) + c2 (I2~ - 3) + k/2 (ln J)^2, the
                       deviatoric part alone for devsed; s_z from
                       sigma_zz = 0 (the element's dilatation is J itself,
                       the state being homogeneous)
The element strain energy is W times the reference volume (area times 0.1).
The closed forms are computed by the test (tests/test_shell_energy.py).
Units: mm, MPa, N.
"""

from __future__ import annotations

import inspect
import re

from generate import S_VARS, _facet_surface, control, deck, load_curve, nodeset, section
from generate_shell_materials import QUAD4, QUAD4_CLAMPED, TRI3, TRI3_CLAMPED, _clamp, patch

THICKNESS = 0.1
STRETCH = 1.05
PRESSURE = 5e-4
E, NU = 10.0, 0.3
MR = {"c1": 120, "c2": 35, "k": 5000}
#: The prestrain gradient: a stretch in the sheet with its thickness kept.
F0 = ((1.04, 0.0, 0.0), (0.0, 1.02, 0.0), (0.0, 0.0, 1.0 / (1.04 * 1.02)))

#: The flat elements of the biaxial cases: nodes, then the node sets of the
#: edges (left x = 0, bottom y = 0, right x = 1, top y = 1).
FLAT = {
    "tri3": ({1: (0.0, 0.0), 2: (1.0, 0.0), 3: (0.0, 1.0)}, {"left": (1, 3), "bottom": (1, 2), "right": (2,), "top": (3,)}),
    "quad4": (
        {1: (0.0, 0.0), 2: (1.0, 0.0), 3: (1.0, 1.0), 4: (0.0, 1.0)},
        {"left": (1, 4), "bottom": (1, 2), "right": (2, 3), "top": (3, 4)},
    ),
}

NEO = f"<E>{E:g}</E><v>{NU:g}</v>"


def _material(key):
    """(material XML, domain type) of a material key."""
    head = '\t\t<material id="1" name="m" type="{}">\n\t\t\t<density>1</density>\n'
    if key == "isotropic_elastic":
        return head.format("isotropic elastic") + f"\t\t\t{NEO}\n\t\t</material>", "elastic-shell"
    if key == "neo_hookean":
        return head.format("neo-Hookean") + f"\t\t\t{NEO}\n\t\t</material>", "elastic-shell"
    if key == "mooney_rivlin_three":
        body = "".join(f"<{k}>{v:g}</{k}>" for k, v in MR.items())
        return head.format("Mooney-Rivlin") + f"\t\t\t{body}\n\t\t</material>", "three-field-shell"
    child = f'\t\t\t<elastic type="neo-Hookean">\n\t\t\t\t<density>1</density>\n\t\t\t\t{NEO}\n\t\t\t</elastic>\n'
    if key == "viscoelastic":
        return (
            head.format("viscoelastic")
            + "\t\t\t<g0>1</g0><g1>0.5</g1><t1>1</t1>\n"
            + child
            + "\t\t</material>"
        ), "elastic-shell"
    if key == "prestrain":
        f0 = ",".join(f"{F0[i][j]:.17g}" for i in range(3) for j in range(3))
        return (
            head.format("prestrain elastic")
            + child
            + '\t\t\t<prestrain type="prestrain gradient">\n'
            + f"\t\t\t\t<ramp>1</ramp>\n\t\t\t\t<F0>{f0}</F0>\n\t\t\t</prestrain>\n\t\t</material>"
        ), "elastic-shell"
    raise KeyError(key)


def _domain(domain_type):
    return section(
        "MeshDomains",
        f'\t\t<ShellDomain name="Part1" mat="m" type="{domain_type}">\n'
        f"\t\t\t<shell_thickness>{THICKNESS:g}</shell_thickness>\n\t\t</ShellDomain>",
    )


def energy_output():
    """The plot variables and log records every case asks for."""
    plot = "\t\t<plotfile type=\"febio\">\n" + "\n".join(
        f'\t\t\t<var type="{v}"/>'
        for v in (
            "displacement",
            "stress",
            "relative volume",
            "element strain energy",
            "current element strain energy",
            "strain energy density",
        )
    ) + "\n\t\t</plotfile>"
    log = (
        "\t\t<logfile>\n"
        '\t\t\t<node_data data="ux;uy;uz" delim=","/>\n'
        '\t\t\t<element_data data="sed;devsed;J" delim=","/>\n'
        f'\t\t\t<element_data data="{S_VARS}" delim=","/>\n'
        "\t\t</logfile>"
    )
    return section("Output", plot, log)


def _with_energy_output(text, note):
    """An input of another generator with its output replaced by
    `energy_output` and `note` added to its comment."""
    text = re.sub(r"\t<Output>.*?</Output>", lambda _: energy_output(), text, flags=re.S)
    return text.replace("\n\nGenerated by", f"\n\n{note}\n\nGenerated by", 1)


def biaxial(shape, key):
    """One flat {shape} shell element of {material} on `{domain}`, stretched biaxially by {stretch:g}.

    Thickness {thickness:g}. The edge x = 0 is held in x and the edge y = 0
    in y, on both faces (`zero displacement`, `zero shell displacement`);
    the edges x = 1 and y = 1 are moved by {d:g} along their normal on both
    faces, over two static steps; node 1 is held in z on its front face. The
    state is homogeneous, F = diag(s, s, s_z), so the strain energy density
    has a closed form (generate_shell_energy.py). Compared: log `sed` and
    `devsed`, plot `element strain energy`.
    """
    nodes, edges = FLAT[shape]
    material, domain_type = _material(key)
    d = STRETCH - 1.0
    doc = inspect.cleandoc(biaxial.__doc__).format(
        shape=shape,
        material=re.search(r'type="([^"]+)"', material).group(1),
        domain=domain_type,
        stretch=STRETCH,
        thickness=THICKNESS,
        d=d,
    )
    node_rows = "\n".join(f'\t\t\t<node id="{i}">{x:.17g},{y:.17g},0</node>' for i, (x, y) in nodes.items())

    def held(name, nset, dof):
        kind = "zero shell displacement" if dof.startswith("s") else "zero displacement"
        return f'\t\t<bc name="{name}" node_set="{nset}" type="{kind}">\n\t\t\t<{dof}_dof>1</{dof}_dof>\n\t\t</bc>'

    def moved(name, nset, dof):
        kind = "prescribed shell displacement" if dof.startswith("s") else "prescribed displacement"
        return (
            f'\t\t<bc name="{name}" node_set="{nset}" type="{kind}">\n'
            f'\t\t\t<dof>{dof}</dof>\n\t\t\t<value lc="1">{d:.17g}</value>\n'
            "\t\t\t<relative>0</relative>\n\t\t</bc>"
        )

    return deck(
        doc,
        [
            control(steps=2, dt=0.5),
            section("Material", material),
            section(
                "Mesh",
                f'\t\t<Nodes name="Object1">\n{node_rows}\n\t\t</Nodes>',
                f'\t\t<Elements type="{shape}" name="Part1">\n\t\t\t<elem id="1">{",".join(map(str, nodes))}</elem>\n'
                "\t\t</Elements>",
                *(nodeset(k, v) for k, v in edges.items()),
                nodeset("corner", (1,)),
            ),
            _domain(domain_type),
            section(
                "Boundary",
                held("left_front", "left", "x"),
                held("left_back", "left", "sx"),
                held("bottom_front", "bottom", "y"),
                held("bottom_back", "bottom", "sy"),
                held("corner_z", "corner", "z"),
                moved("pull_x", "right", "x"),
                moved("pull_sx", "right", "sx"),
                moved("pull_y", "top", "y"),
                moved("pull_sy", "top", "sy"),
            ),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            energy_output(),
        ],
    )


def pressure(shape):
    """One {shape} shell element of neo-Hookean on `elastic-shell` under a follower pressure of {p:g}.

    The tipped element of the sm_{shape}_ cases (generate_shell_materials.py),
    clamped on both faces at its edge x = 0, the other nodes free. E = {E:g},
    v = {v:g}, thickness {thickness:g}; the pressure ramps over ten static
    steps. The element bends: no closed form; FEBio-Warp is compared with
    FEBio on the log `sed` and the plot `element strain energy`.
    """
    nodes, clamped = (TRI3, TRI3_CLAMPED) if shape == "tri3" else (QUAD4, QUAD4_CLAMPED)
    doc = inspect.cleandoc(pressure.__doc__).format(shape=shape, p=PRESSURE, E=E, v=NU, thickness=THICKNESS)
    node_rows = "\n".join(f'\t\t\t<node id="{i}">{x:.17g},{y:.17g},{z:.17g}</node>' for i, (x, y, z) in nodes.items())
    elem = [int(i) for i in nodes]
    material, domain_type = _material("neo_hookean")
    return deck(
        doc,
        [
            control(steps=10, dt=0.1),
            section("Material", material),
            section(
                "Mesh",
                f'\t\t<Nodes name="Object1">\n{node_rows}\n\t\t</Nodes>',
                f'\t\t<Elements type="{shape}" name="Part1">\n\t\t\t<elem id="1">{",".join(map(str, elem))}</elem>\n'
                "\t\t</Elements>",
                nodeset("clamped", clamped),
                _facet_surface("loaded", [elem]),
            ),
            _domain(domain_type),
            section("Boundary", *_clamp("clamped")),
            section(
                "Loads",
                '\t\t<surface_load name="inflate" surface="loaded" type="pressure">\n'
                f'\t\t\t<pressure lc="1">{PRESSURE:g}</pressure>\n'
                "\t\t\t<symmetric_stiffness>1</symmetric_stiffness>\n"
                "\t\t\t<shell_bottom>0</shell_bottom>\n\t\t</surface_load>",
            ),
            section("LoadData", load_curve(1, [(0, 0), (1, 1)])),
            energy_output(),
        ],
    )


def cases():
    out = {}
    for shape in ("tri3", "quad4"):
        for key in ("isotropic_elastic", "neo_hookean", "mooney_rivlin_three"):
            out[f"en_biaxial_{shape}_{key}"] = (biaxial(shape, key), 2, [shape, "strain energy", key, "closed form"])
    for key in ("viscoelastic", "prestrain"):
        out[f"en_biaxial_quad4_{key}"] = (biaxial("quad4", key), 2, ["quad4", "strain energy", key])
    for shape in ("tri3", "quad4"):
        out[f"en_pressure_{shape}"] = (pressure(shape), 2, [shape, "strain energy", "neo_hookean", "pressure"])
    out["en_patch_mooney_rivlin"] = (
        _with_energy_output(
            patch("mooney_rivlin", "three-field-shell", overrides={"k": 5000}),
            "Its output is that of the strain energy cases (generate_shell_energy.py).",
        ),
        2,
        ["tri3", "strain energy", "Mooney-Rivlin", "three-field-shell", "pressure"],
    )
    return out

